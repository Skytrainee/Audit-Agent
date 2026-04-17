from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "数据"
OUTPUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"
DEFAULT_PARSED_JSON = OUTPUT_DIR / "parsed_pages.json"
DEFAULT_CHUNKS_JSON = OUTPUT_DIR / "chunks.json"
VECTOR_STORE_DIR = OUTPUT_DIR / "vector_store"
DEFAULT_FAISS_INDEX_PATH = VECTOR_STORE_DIR / "faiss.index"
DEFAULT_FAISS_METADATA_PATH = VECTOR_STORE_DIR / "faiss_metadata.json"
HF_CACHE_DIR = OUTPUT_DIR / "huggingface_cache"
DEFAULT_EMBEDDING_MODEL = str(MODELS_DIR / "bge-small-zh-v1.5")
DEFAULT_EMBEDDING_BACKEND = "auto"
DEFAULT_RAG_TOP_K = 3
DEFAULT_LLM_MODEL = "gpt-4o-mini"
