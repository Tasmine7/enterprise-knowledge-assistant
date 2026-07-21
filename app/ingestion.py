import os

from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents():

    print(f"\nCurrent Working Directory: {os.getcwd()}")

    kb_path = "knowledge_base"

    pdf_files = []

    for root, dirs, files in os.walk(kb_path):
        for file in files:
            if file.endswith(".pdf"):
                pdf_files.append(os.path.join(root, file))

    print(f"\nPDF Files Found: {len(pdf_files)}")

    for file in pdf_files:
        print(file)

    loader = DirectoryLoader(
        kb_path,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True
    )

    documents = loader.load()

    return documents


def chunk_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    return chunks


def main():

    print("\nLoading documents...\n")

    documents = load_documents()

    print(f"\nTotal documents loaded: {len(documents)}")

    if len(documents) == 0:
        print("\nNo PDF documents found.")
        return

    print("\nChunking documents...\n")

    chunks = chunk_documents(documents)

    print(f"\nTotal chunks created: {len(chunks)}")

    if len(chunks) > 0:

        print("\n" + "=" * 80)
        print("SAMPLE CHUNK")
        print("=" * 80)

        print(chunks[0].page_content[:1000])

        print("\n" + "=" * 80)
        print("METADATA")
        print("=" * 80)

        print(chunks[0].metadata)


if __name__ == "__main__":
    main()

