from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "数据"
OUTPUT_DIR = BASE_DIR / "outputs"
DEFAULT_PARSED_JSON = OUTPUT_DIR / "parsed_pages.json"
DEFAULT_CHUNKS_JSON = OUTPUT_DIR / "chunks.json"
