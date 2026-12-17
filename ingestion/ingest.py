from ingestion.loader import load_documents, chunk_documents
from ingestion.vectorstore import add_chunks, get_collection


def main():
    docs = load_documents()
    if not docs:
        print("No documents found in data/documents/")
        return
    chunks = chunk_documents(docs)
    add_chunks(chunks)
    print(f"Indexed {len(chunks)} chunks from {len(docs)} pages. "
          f"Collection size: {get_collection().count()}")


if __name__ == "__main__":
    main()