import os

from dotenv import load_dotenv

from langchain_openai import (
    AzureChatOpenAI,
    AzureOpenAIEmbeddings
)

from langchain_community.vectorstores import FAISS

load_dotenv()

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

while True:

    query = input("\nAsk a question (or type exit): ")

    if query.lower() == "exit":
        break

    docs = db.similarity_search(query, k=3)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are an Enterprise Knowledge Assistant.

Answer only from the provided context.

If the answer is not present in the context, say:
'I could not find that information in the company knowledge base.'

Context:
{context}

Question:
{query}
"""

    response = llm.invoke(prompt)

    print("\nANSWER:")
    print(response.content)

    print("\nSOURCES:")

    for doc in docs:
        print("-", doc.metadata.get("source"))
