from pathlib import Path
from dotenv import load_dotenv

load_dotenv(override=True)  # runs before anything creates an OpenAI client

BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "data" / "documents"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "knowledge_base"

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-5.4-mini"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 8
RELEVANCE_THRESHOLD = 0.8
MAX_RETRIES = 2