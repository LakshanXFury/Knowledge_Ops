from pypdf import PdfReader
from config import DOCS_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def load_documents() -> list[dict]:
    docs = []
    for path in sorted(DOCS_DIR.glob("**/*")):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(path)
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append({"text": text, "source": path.name, "page": i + 1})
        elif suffix in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8")
            if text.strip():
                docs.append({"text": text, "source": path.name, "page": 1})
    return docs


def chunk_documents(docs: list[dict]) -> list[dict]:
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for doc in docs:
        text = doc["text"]
        for n, start in enumerate(range(0, len(text), step)):
            piece = text[start:start + CHUNK_SIZE].strip()
            if piece:
                chunks.append({
                    "id": f"{doc['source']}-p{doc['page']}-c{n}",
                    "text": piece,
                    "source": doc["source"],
                    "page": doc["page"],
                })
    return chunks