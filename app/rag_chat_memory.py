import os

from dotenv import load_dotenv

from langchain_openai import (
    AzureChatOpenAI,
    AzureOpenAIEmbeddings
)

from langchain_community.vectorstores import FAISS

from ticket_data import tickets

load_dotenv()


# =====================================================
# CONFIGURATION
# =====================================================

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


# =====================================================
# HUMAN APPROVAL TOOL
# =====================================================

def approval_required(query):

    query = query.lower()

    for action in sensitive_actions:
        if action in query:
            return True

    return False


# =====================================================
# TICKET LOOKUP TOOL
# =====================================================

def lookup_ticket(ticket_id):

    ticket = tickets.get(ticket_id.upper())

    if not ticket:
        return "Ticket not found."

    return f"""
Ticket ID: {ticket_id.upper()}
Title: {ticket['title']}
Status: {ticket['status']}
Owner: {ticket['owner']}
"""


# =====================================================
# LEAVE CALCULATOR TOOL
# =====================================================

def calculate_leave_summary(leaves_taken):

    try:

        leaves_taken = int(leaves_taken)

        remaining_leaves = TOTAL_ANNUAL_LEAVES - leaves_taken

        used_percentage = round(
            (leaves_taken / TOTAL_ANNUAL_LEAVES) * 100,
            2
        )

        remaining_percentage = round(
            (remaining_leaves / TOTAL_ANNUAL_LEAVES) * 100,
            2
        )

        return f"""
Leave Summary

Total Annual Leave: {TOTAL_ANNUAL_LEAVES} days
Leaves Taken: {leaves_taken} days
Remaining Leave: {remaining_leaves} days

Leave Utilized: {used_percentage}%
Leave Remaining: {remaining_percentage}%

Maximum Carry Forward Allowed: {MAX_CARRY_FORWARD} days
"""

    except Exception:
        return "Unable to calculate leave information."


# =====================================================
# EMBEDDINGS
# =====================================================

embeddings = AzureOpenAIEmbeddings(
    azure_endpoint=os.getenv(
        "AZURE_OPENAI_ENDPOINT"
    ),
    api_key=os.getenv(
        "AZURE_OPENAI_API_KEY"
    ),
    azure_deployment=os.getenv(
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"
    ),
    api_version=os.getenv(
        "AZURE_OPENAI_API_VERSION"
    )
)


# =====================================================
# LOAD VECTOR STORE
# =====================================================

db = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)


# =====================================================
# CHAT MODEL
# =====================================================

llm = AzureChatOpenAI(
    azure_endpoint=os.getenv(
        "AZURE_OPENAI_ENDPOINT"
    ),
    api_key=os.getenv(
        "AZURE_OPENAI_API_KEY"
    ),
    azure_deployment=os.getenv(
        "AZURE_OPENAI_CHAT_DEPLOYMENT"
    ),
    api_version=os.getenv(
        "AZURE_OPENAI_API_VERSION"
    ),
    temperature=0
)


# =====================================================
# MEMORY
# =====================================================

chat_history = []


# =====================================================
# STARTUP
# =====================================================

print("\n========================================")
print("Enterprise Knowledge Assistant")
print("========================================")
print("Features:")
print("✅ RAG Search")
print("✅ Conversation Memory")
print("✅ Ticket Lookup Tool")
print("✅ Leave Calculator")
print("✅ Human Approval Workflow")
print("========================================")
print("Type 'exit' to quit\n")


# =====================================================
# MAIN LOOP
# =====================================================

while True:

    query = input("You: ")

    if query.lower() == "exit":

        print("\nAssistant:")
        print("Goodbye!")
        break


    # =================================================
    # HUMAN APPROVAL WORKFLOW
    # =================================================

    if approval_required(query):

        print("\nAssistant:")
        print("⚠ Sensitive action detected.")
        print("Manager approval required.")

        approval = input(
            "\nEnter Manager Approval Code: "
        )

        if approval != APPROVAL_CODE:

            print("\nAssistant:")
            print("❌ Action blocked.")
            print("Invalid approval code.\n")

            continue

        print("\nAssistant:")
        print("✅ Approval validated.")
        print("Proceeding with request.\n")


    # =================================================
    # LEAVE CALCULATOR TOOL
    # =================================================

    if (
        "leave" in query.lower()
        and (
            "taken" in query.lower()
            or "used" in query.lower()
        )
    ):

        words = query.split()

        found_number = None

        for word in words:

            if word.isdigit():
                found_number = word
                break

        if found_number:

            print("\nAssistant:")
            print(
                calculate_leave_summary(
                    found_number
                )
            )
            print()

            continue


    # =================================================
    # TICKET LOOKUP TOOL
    # =================================================

    if "ticket" in query.lower():

        words = query.split()

        ticket_id = None

        for word in words:

            if word.upper().startswith("INC"):
                ticket_id = word.upper()
                break

        if ticket_id:

            print("\nAssistant:")
            print(
                lookup_ticket(ticket_id)
            )
            print()

            continue


    # =================================================
    # RAG SEARCH
    # =================================================

    docs = db.similarity_search(
        query,
        k=3
    )

    retrieved_context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    conversation_context = "\n".join(
        chat_history
    )

    prompt = f"""
You are an Enterprise Knowledge Assistant.

Use:
1. Conversation History
2. Retrieved Context

Conversation History:
{conversation_context}

Retrieved Context:
{retrieved_context}

Question:
{query}

Instructions:

- Answer only from the retrieved context.
- Use history when useful.
- Be concise and professional.
- If answer cannot be found, respond:

'I could not find that information in the company knowledge base.'
"""

    response = llm.invoke(prompt)

    answer = response.content

    print("\nAssistant:")
    print(answer)

    # =================================================
    # MEMORY
    # =================================================

    chat_history.append(
        f"User: {query}"
    )

    chat_history.append(
        f"Assistant: {answer}"
    )

    if len(chat_history) > 20:
        chat_history = chat_history[-20:]

    # =================================================
    # SOURCES
    # =================================================

    print("\nSources:")

    shown_sources = set()

    for doc in docs:

        source = doc.metadata.get(
            "source"
        )

        if source not in shown_sources:

            print("-", source)

            shown_sources.add(source)

    print()
