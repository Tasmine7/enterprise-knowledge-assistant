import os
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import (
    AzureChatOpenAI,
    AzureOpenAIEmbeddings
)

from langchain_community.vectorstores import FAISS
from app.ticket_data import tickets

load_dotenv()

# ====================================================
# PAGE CONFIGURATION
# ====================================================

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="🤖",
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
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        temperature=0
    )

    return db, llm


db, llm = load_resources()

# ====================================================
# SIDEBAR
# ====================================================

with st.sidebar:
    st.title("🤖 Enterprise Assistant")
    st.markdown("---")

    st.subheader("Features")
    st.success("RAG Search")
    st.success("Conversation Memory")
    st.success("Ticket Lookup")
    st.success("Leave Calculator")
    st.success("Human Approval")

    st.markdown("---")

    st.subheader("Knowledge Base")
    st.write("📄 HR")
    st.write("💻 IT")
    st.write("🔒 Security")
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
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    answer = ""

    # ==========================================
    # HUMAN APPROVAL
    # ==========================================
    if approval_required(prompt):
        answer = f"""
        ⚠️ Sensitive Action Detected

        Human approval is required before this action may proceed.

        Manager Approval Code Required:
        **{APPROVAL_CODE}**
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

        - Answer only from context.
        - Use conversation history.
        - Include concise responses.
        - If answer isn't found, say:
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

    st.session_state.history.append(f"User: {prompt}")
    st.session_state.history.append(f"Assistant: {answer}")

    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

