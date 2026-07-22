import os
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
    page_icon="烙",
    layout="wide"
)

# ====================================================
# CONFIGURATION
# ====================================================

APPROVAL_CODE = "MGR2026"

TOTAL_ANNUAL_LEAVES = 24
MAX_CARRY_FORWARD = 10

sensitive_actions = [
    "reset password",
    "delete account",
    "disable account",
    "grant admin access",
    "change payroll",
    "employee salary",
    "terminate employee",
    "remove user",
    "revoke access",
    "modify employee records"
]

# ====================================================
# TOOLS
# ====================================================

def approval_required(query):
    for action in sensitive_actions:
        if action in query.lower():
            return True
    return False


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
    except:
        return "Unable to calculate leave information."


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
    st.title("烙 Enterprise Assistant")
    st.markdown("---")

    st.subheader("Features")
    st.success("RAG Search")
    st.success("Conversation Memory")
    st.success("Ticket Lookup")
    st.success("Leave Calculator")
    st.success("Human Approval")

    st.markdown("---")

    st.subheader("Knowledge Base")
    st.write(" HR")
    st.write(" IT")
    st.write(" Security")
    st.write("⚙️ Operations")
    st.write("❓ FAQs")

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
    # HUMAN APPROVAL WORKFLOW
    # ==========================================

    elif approval_required(prompt):
        st.session_state.awaiting_approval = True
        st.session_state.pending_action = prompt

        answer = """
⚠️ Sensitive Action Detected

Manager approval is required before proceeding.

Please enter the Manager Approval Code.
"""

    # ==========================================
    # LEAVE TOOL
    # ==========================================

    elif "leave" in prompt.lower() and ("taken" in prompt.lower() or "used" in prompt.lower()):
        for word in prompt.split():
            if word.isdigit():
                answer = calculate_leave_summary(word)
                break

    # ==========================================
    # TICKET TOOL
    # ==========================================

    elif "ticket" in prompt.lower():
        for word in prompt.split():
            if word.upper().startswith("INC"):
                answer = lookup_ticket(word.upper())
                break

    # ==========================================
    # RAG
    # ==========================================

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
