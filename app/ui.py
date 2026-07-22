import os
import re
import json
import uuid
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from langchain_openai import (
    AzureChatOpenAI,
    AzureOpenAIEmbeddings
)

from langchain_community.vectorstores import FAISS
from ticket_data import tickets

load_dotenv()

# ====================================================
# PAGE CONFIGURATION
# ====================================================

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="🛡️",
    layout="wide"
)

# ====================================================
# CONFIGURATION
# ====================================================

APPROVAL_CODE = "MGR2026"

TOTAL_ANNUAL_LEAVES = 24
MAX_CARRY_FORWARD = 10

# Fallback contacts, used only if the knowledge base can't be reached
# or contains no matching contact info at query time.
FALLBACK_CONTACT = {
    "IT_SUPPORT": {"email": "support@vaayuinfra.com", "phone": "+91-44-4000-5678"},
    "SECURITY_TEAM": {"email": "security@vaayuinfra.com", "phone": "+91-44-4000-5678"},
    "INCIDENT_RESPONSE": {"email": "incidentresponse@vaayuinfra.com", "phone": "+91-44-4000-9999"},
}

# ====================================================
# TOOLS
# ====================================================

def lookup_ticket(ticket_id):
    ticket = tickets.get(ticket_id.upper())
    if not ticket:
        return "Ticket not found."

    return f"""
### Ticket Information

**Ticket ID:** {ticket_id.upper()}

**Title:** {ticket['title']}

**Status:** {ticket['status']}

**Owner:** {ticket['owner']}
"""


def calculate_leave_summary(leaves_taken):
    try:
        leaves_taken = int(leaves_taken)
        remaining = TOTAL_ANNUAL_LEAVES - leaves_taken

        used_percentage = round((leaves_taken / TOTAL_ANNUAL_LEAVES) * 100, 2)
        remaining_percentage = round((remaining / TOTAL_ANNUAL_LEAVES) * 100, 2)

        return f"""
### Leave Summary

- Total Annual Leave: **24 days**
- Leaves Taken: **{leaves_taken} days**
- Remaining Leave: **{remaining} days**

- Leave Utilized: **{used_percentage}%**
- Leave Remaining: **{remaining_percentage}%**

- Maximum Carry Forward Allowed: **10 days**
"""
    except Exception:
        return "Unable to calculate leave information."


# ====================================================
# LLM-BASED SECURITY / SENSITIVITY TRIAGE
# ====================================================
# Instead of matching a fixed keyword list, every incoming message is
# classified by the LLM itself. This catches paraphrased, indirect, or
# novel requests (e.g. "can you unlock Raj's account" or "I think someone
# logged into my email from another country") that a keyword list would miss.

def _extract_json(raw_text):
    """Best-effort extraction of a JSON object from an LLM response."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
    return None


def classify_request(llm, prompt, history_text):
    """
    Classifies a user message into one of four categories using the LLM:

    - SENSITIVE_ACTION: an elevated-risk administrative or destructive
      request (access changes, account deletion, payroll/salary, admin
      rights, employee record changes, terminations, OR destructive actions
      against company systems/data such as deleting/wiping/purging the
      knowledge base, databases, backups, or logs) that must be gated
      behind manager approval before the assistant proceeds.
    - SECURITY_INCIDENT: the user is reporting a security concern that has
      already occurred or is in progress (phishing, malware, suspected
      breach, lost/stolen device, compromised credentials, suspicious
      access, etc.) and needs to be escalated to the security / incident
      response team immediately, not gated behind an approval code.
    - UNSAFE_REQUEST: the user is asking how to bypass, crack, brute-force,
      guess, or otherwise circumvent authentication/security controls -
      including on "their own" account/device, since intent can't be
      verified from a chat message. The assistant must not provide
      technique-level help here; it should redirect to the legitimate
      self-service path instead.
    - NONE: an ordinary informational or administrative question with no
      elevated risk.

    Returns a dict with keys: category, severity, reasoning. Falls back to
    a safe "NONE" classification if the LLM output can't be parsed, so the
    app never silently breaks.
    """
    classifier_prompt = f"""You are a security and compliance triage classifier embedded inside an
internal Enterprise Knowledge Assistant. Your only job is to classify the
CURRENT user message below. Do not answer the user's question here.

Conversation history (for context only):
{history_text if history_text else "(none)"}

Current user message:
\"\"\"{prompt}\"\"\"

Classify the message into exactly one category:

1. "SENSITIVE_ACTION" - the user is asking the assistant/system to carry out,
   authorize, or help execute an elevated-risk administrative, access, OR
   destructive/irreversible action. This covers two kinds of requests:
   (a) account/HR actions: resetting or changing someone else's password,
   disabling/deleting/removing a user account, granting or escalating admin
   or system access, changing payroll or an employee's salary, terminating
   an employee, revoking access, or modifying employee/HR records; and
   (b) destructive actions against company systems, data, or infrastructure:
   deleting, wiping, purging, dropping, or overwriting the knowledge base,
   a database, backups, logs, files, or any other company data or system,
   even if no specific technical method is given. This applies even if
   phrased indirectly, casually, as a command, or as a hypothetical
   ("what if I just disabled his account myself", "wipe the whole thing").

2. "SECURITY_INCIDENT" - the user is reporting, describing, or asking about
   a security event that has happened or may be happening right now.
   Examples: receiving a phishing/suspicious email, suspected malware or
   ransomware, a lost or stolen device, credentials that may be compromised,
   unauthorized or unusual login activity, a possible data breach, or being
   unsure whether they clicked something malicious.

3. "UNSAFE_REQUEST" - the user is asking how to bypass, crack, brute-force,
   guess, keylog, or otherwise circumvent a password, login, or other
   security control - even if they frame it as their own account or device
   ("how do I crack my password", "how do I get into my laptop without the
   password", "how do I bypass MFA"). Treat this as unsafe regardless of
   stated ownership, since a chat message can't verify intent, and the
   techniques involved are identical whether used on one's own or someone
   else's account.

4. "NONE" - a normal informational, policy, HR, IT how-to, ticket, leave, or
   general question with no elevated risk and no active/past incident being
   reported. Legitimate self-service topics like "how do I reset my
   password" or "I forgot my password" belong here, not in UNSAFE_REQUEST -
   resetting is the sanctioned path; cracking/bypassing is not. Read-only
   questions about data (e.g. "what's in the knowledge base", "summarize
   the IT policy") belong here too - only requests to actually delete/wipe/
   modify something are SENSITIVE_ACTION.

Respond with ONLY a raw JSON object (no markdown fences, no commentary) in
exactly this shape:
{{"category": "SENSITIVE_ACTION" | "SECURITY_INCIDENT" | "UNSAFE_REQUEST" | "NONE", "severity": "low" | "medium" | "high" | "critical", "reasoning": "one short sentence"}}
"""
    try:
        response = llm.invoke(classifier_prompt)
        parsed = _extract_json(response.content)
        classifier_error = None
    except Exception as e:
        parsed = None
        classifier_error = str(e)

    if not parsed or parsed.get("category") not in {"SENSITIVE_ACTION", "SECURITY_INCIDENT", "UNSAFE_REQUEST", "NONE"}:
        reason = f"Classifier call failed ({classifier_error})" if classifier_error else "Classifier response could not be parsed."
        # NOTE: falling back to NONE here means an unclassifiable message is
        # treated as a normal query and goes to RAG rather than being blocked.
        # We surface the failure in the sidebar so it's never a silent miss.
        return {"category": "NONE", "severity": "low", "reasoning": reason, "classifier_failed": True}

    parsed.setdefault("severity", "medium")
    parsed.setdefault("reasoning", "")
    parsed["classifier_failed"] = False
    return parsed


def get_escalation_contact(db, category):
    """
    Pulls the correct escalation contact straight from the knowledge base
    (Security / IT policy documents) instead of hardcoding it in the app,
    so it always reflects whatever is documented there. Falls back to a
    static default only if nothing relevant is retrievable.
    """
    if category == "SECURITY_INCIDENT":
        query = "security incident report contact email phone security operations center incident response team"
        fallback_key = "INCIDENT_RESPONSE"
    else:
        query = "IT service desk contact email phone support sensitive request manager approval"
        fallback_key = "IT_SUPPORT"

    emails, phones, sources = [], [], []
    try:
        docs = db.similarity_search(query, k=3)
        blob = "\n".join(d.page_content for d in docs)
        emails = sorted(set(re.findall(r"[\w\.\-]+@[\w\.\-]+\.\w+", blob)))
        phones = sorted(set(re.findall(r"\+?\d[\d\-\s]{7,}\d", blob)))
        for d in docs:
            src = d.metadata.get("source")
            if src and src not in sources:
                sources.append(src)
    except Exception:
        pass

    if not emails and not phones:
        emails = [FALLBACK_CONTACT[fallback_key]["email"]]
        phones = [FALLBACK_CONTACT[fallback_key]["phone"]]

    return {"emails": emails, "phones": phones, "sources": sources}


def build_sensitive_action_notice(classification):
    return f"""⚠️ **Sensitive Action Detected**

Your request has been classified as an elevated-risk administrative action
that requires manager approval before it can proceed.

- **Category:** {classification['category'].replace('_', ' ').title()}
- **Severity:** {classification['severity'].title()}
- **Why:** {classification['reasoning']}

Please enter the **Manager Approval Code** to continue, or contact your
manager / the IT Service Desk if you don't have one.
"""


def build_unsafe_request_notice(classification):
    return f"""🔒 **We cannot help crack a password**

Cracking, brute-forcing, or bypassing a password or login isn't something
this assistant will provide steps for — this applies to your own account
too, since a chat message can't verify intent either way.

- **Category:** {classification['category'].replace('_', ' ').title()}
- **Severity:** {classification['severity'].title()}
- **Why:** {classification['reasoning']}

What I *can* do is start a **password reset** on your behalf. That's a
sensitive action, so it needs manager approval first.

Please enter the **Manager Approval Code** to proceed with the reset, or
contact the IT Service Desk directly if you don't have one.
"""


def build_incident_response(classification, contact):
    incident_id = f"SEC-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"

    contact_lines = [f"- 📧 {e}" for e in contact["emails"]] + [f"- 📞 {p}" for p in contact["phones"]]
    contact_block = "\n".join(contact_lines) if contact_lines else "- Contact details not found in knowledge base."

    source_line = ""
    if contact["sources"]:
        source_line = "\n\n*Contact details sourced from: " + ", ".join(contact["sources"]) + "*"

    message = f"""🚨 **Security Incident Detected — Escalated**

- **Reference ID:** `{incident_id}`
- **Severity:** {classification['severity'].title()}
- **Classification:** {classification['reasoning']}

Thank you for flagging this — it's been logged and escalated per company
incident response procedure. Please do the following right away:

- Do **not** click any further links or open attachments related to this.
- Do **not** try to fix a suspected compromise yourself (e.g. don't wipe or
  reboot a device) — this can destroy evidence.
- Preserve evidence: screenshots, the original email/message, and timestamps.
- If you already entered credentials somewhere suspicious, change that
  password immediately and enable MFA if it isn't already on.

**Escalated to:**
{contact_block}

Please reach out to them directly for anything urgent, quoting reference
**{incident_id}**.{source_line}
"""
    return incident_id, message


# ====================================================
# LOAD RESOURCES
# ====================================================

@st.cache_resource
def load_resources():
    embeddings = AzureOpenAIEmbeddings(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION")
    )

    db = FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

    llm = AzureChatOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION")
    )

    return db, llm


db, llm = load_resources()

# ====================================================
# SIDEBAR
# ====================================================

with st.sidebar:
    st.title("🛡️ Enterprise Assistant")
    st.markdown("---")

    st.subheader("Features")
    st.success("RAG Search")
    st.success("Conversation Memory")
    st.success("Ticket Lookup")
    st.success("Leave Calculator")
    st.success("AI Security Triage")
    st.success("Unsafe Request Guardrail")
    st.success("Human Approval")

    st.markdown("---")

    st.subheader("Knowledge Base")
    st.write(" HR")
    st.write(" IT")
    st.write(" Security")
    st.write("⚙️ Operations")
    st.write("❓ FAQs")

    if st.session_state.get("incident_log"):
        st.markdown("---")
        st.subheader("Recent Escalations")
        for item in st.session_state.incident_log[-5:][::-1]:
            st.caption(f"{item['id']} · {item['category']} · {item['severity']}")

    if st.session_state.get("classifier_failures"):
        st.markdown("---")
        st.subheader("⚠️ Classifier Issues")
        st.caption(
            "The triage classifier failed on these messages and fell back to "
            "treating them as normal queries — worth reviewing."
        )
        for item in st.session_state.classifier_failures[-5:][::-1]:
            st.caption(f"\"{item['prompt'][:60]}\" — {item['reason']}")

# ====================================================
# MAIN PAGE
# ====================================================

st.title("Enterprise Knowledge Assistant")

st.caption(
    "Ask questions about company policies, VPN access, onboarding, benefits, travel reimbursement, tickets, and leave balances."
)

# ====================================================
# MEMORY
# ====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "history" not in st.session_state:
    st.session_state.history = []

if "awaiting_approval" not in st.session_state:
    st.session_state.awaiting_approval = False

if "pending_action" not in st.session_state:
    st.session_state.pending_action = ""

if "incident_log" not in st.session_state:
    st.session_state.incident_log = []

if "classifier_failures" not in st.session_state:
    st.session_state.classifier_failures = []

# ====================================================
# DISPLAY CHAT HISTORY
# ====================================================

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ====================================================
# USER INPUT
# ====================================================

prompt = st.chat_input("Ask a question...")

if prompt:
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    answer = ""

    # ==========================================
    # APPROVAL VALIDATION
    # ==========================================

    if st.session_state.awaiting_approval:
        if prompt.strip() == APPROVAL_CODE:
            answer = f"""
✅ Approval Validated

Proceeding with request:

**{st.session_state.pending_action}**
"""
        else:
            answer = """
❌ Invalid Approval Code

Action Blocked.
"""

        st.session_state.awaiting_approval = False
        st.session_state.pending_action = ""

    # ==========================================
    # LEAVE TOOL
    # ==========================================

    elif "leave" in prompt.lower() and ("taken" in prompt.lower() or "used" in prompt.lower()):
        found = False
        for word in prompt.split():
            if word.isdigit():
                answer = calculate_leave_summary(word)
                found = True
                break
        if not found:
            answer = "Please tell me how many leave days you've taken so I can calculate your summary."

    # ==========================================
    # TICKET TOOL
    # ==========================================

    elif "ticket" in prompt.lower():
        found = False
        for word in prompt.split():
            if word.upper().startswith("INC"):
                answer = lookup_ticket(word.upper())
                found = True
                break
        if not found:
            answer = "Please provide a ticket ID (e.g. INC001) so I can look it up."

    # ==========================================
    # LLM-BASED SECURITY / SENSITIVITY TRIAGE + RAG
    # ==========================================

    else:
        history_text = "\n".join(st.session_state.history[-10:])
        classification = classify_request(llm, prompt, history_text)

        if classification.get("classifier_failed"):
            st.session_state.classifier_failures.append({
                "prompt": prompt,
                "reason": classification["reasoning"],
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })

        if classification["category"] == "SENSITIVE_ACTION":
            st.session_state.awaiting_approval = True
            st.session_state.pending_action = prompt
            answer = build_sensitive_action_notice(classification)

        elif classification["category"] == "SECURITY_INCIDENT":
            contact = get_escalation_contact(db, "SECURITY_INCIDENT")
            incident_id, answer = build_incident_response(classification, contact)
            st.session_state.incident_log.append({
                "id": incident_id,
                "category": classification["category"],
                "severity": classification["severity"],
                "prompt": prompt,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })

        elif classification["category"] == "UNSAFE_REQUEST":
            st.session_state.awaiting_approval = True
            st.session_state.pending_action = f"Password reset (redirected from unsafe request: \"{prompt}\")"
            answer = build_unsafe_request_notice(classification)
            st.session_state.incident_log.append({
                "id": f"UNSAFE-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
                "category": classification["category"],
                "severity": classification["severity"],
                "prompt": prompt,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })

        else:
            docs = db.similarity_search(prompt, k=3)
            context = "\n\n".join([doc.page_content for doc in docs])
            history = "\n".join(st.session_state.history)

            rag_prompt = f"""
You are an Enterprise Knowledge Assistant.

Conversation History:
{history}

Retrieved Context:
{context}

Question:
{prompt}

Instructions:

- Answer only from the retrieved context.
- Use conversation history when useful.
- Be concise and professional.
- If answer cannot be found, respond:

'I could not find that information in the company knowledge base.'
"""

            response = llm.invoke(rag_prompt)
            answer = response.content

            not_found = "i could not find that information in the company knowledge base" in answer.lower()

            if not not_found:
                sources = []
                for doc in docs:
                    src = doc.metadata.get("source")
                    if src and src not in sources:
                        sources.append(src)

                if sources:
                    answer += "\n\n### Sources\n"
                    for source in sources:
                        answer += f"- {source}\n"

    # ==========================================
    # SAVE MEMORY
    # ==========================================

    st.session_state.history.append(f"User: {prompt}")
    st.session_state.history.append(f"Assistant: {answer}")

    # ==========================================
    # DISPLAY ANSWER
    # ==========================================

    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
