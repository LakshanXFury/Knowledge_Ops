import chromadb
from langchain_openai import OpenAIEmbeddings
from config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL, TOP_K

embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
_client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection():
    return _client.get_or_create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def add_chunks(chunks: list[dict]) -> None:
    collection = get_collection()
    for i in range(0, len(chunks), 100):
        batch = chunks[i:i + 100]
        collection.upsert(  # upsert = re-running ingest won't create duplicates
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings.embed_documents([c["text"] for c in batch]),
            metadatas=[{"source": c["source"], "page": c["page"]} for c in batch],
        )


def search(question: str, k: int = TOP_K) -> list[dict]:
    result = get_collection().query(
        query_embeddings=[embeddings.embed_query(question)], n_results=k
    )
    return [
        {"text": text, "source": meta["source"], "page": meta["page"],
         "score": round(1 - dist, 3)}  # cosine distance -> similarity
        for text, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]