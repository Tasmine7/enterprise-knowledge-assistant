import os
from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()

print("Endpoint:", os.getenv("AZURE_OPENAI_ENDPOINT"))
print("Deployment:", os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"))
print("Version:", os.getenv("AZURE_OPENAI_API_VERSION"))

client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)

try:
    response = client.embeddings.create(
        model=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
        input="Hello World"
    )

    print("\nSUCCESS")
    print("Embedding length:", len(response.data[0].embedding))

except Exception as e:
    print("\nERROR:")
    print(type(e).__name__)
    print(e)
