import os

from dotenv import load_dotenv
from langchain_openai import AzureOpenAIEmbeddings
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

query = input("Ask a question: ")

results = db.similarity_search(query, k=3)

for i, doc in enumerate(results, start=1):
    print("\n" + "=" * 60)
    print(f"RESULT {i}")
    print("=" * 60)

    print(doc.page_content[:800])

    print("\nSOURCE:")
    print(doc.metadata)
