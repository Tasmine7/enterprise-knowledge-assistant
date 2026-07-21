import os

from dotenv import load_dotenv

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

from langchain_openai import AzureOpenAIEmbeddings

from langchain_community.vectorstores import FAISS


load_dotenv()


def load_documents():

    print("\nLoading PDF files...\n")

    loader = DirectoryLoader(
        "knowledge_base",
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True
    )

    documents = loader.load()

    return documents


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    return chunks


def create_embeddings():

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

    return embeddings


def create_vectorstore(chunks):

    embeddings = create_embeddings()

    print("\nGenerating embeddings...\n")

    vector_db = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vector_db


def main():

    documents = load_documents()

    print(
        f"\nDocuments Loaded: {len(documents)}"
    )

    chunks = split_documents(documents)

    print(
        f"\nChunks Created: {len(chunks)}"
    )

    print(
        "\nCreating FAISS Vector Store..."
    )

    vector_db = create_vectorstore(
        chunks
    )

    os.makedirs(
        "vectorstore",
        exist_ok=True
    )

    vector_db.save_local(
        "vectorstore"
    )

    print(
        "\n✅ Vector Store Created Successfully"
    )

    print(
        "\nSaved in: vectorstore/"
    )


if __name__ == "__main__":
    main()
