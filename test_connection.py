import os
from dotenv import load_dotenv

load_dotenv()

print("API KEY:", os.getenv("AZURE_OPENAI_API_KEY")[:10] + "...")
print("ENDPOINT:", os.getenv("AZURE_OPENAI_ENDPOINT"))
print("DEPLOYMENT:", os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"))
print("VERSION:", os.getenv("AZURE_OPENAI_API_VERSION"))
