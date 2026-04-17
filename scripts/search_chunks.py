from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HF_CACHE_BOOTSTRAP = PROJECT_ROOT / "outputs" / "huggingface_cache"
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HOME", str(HF_CACHE_BOOTSTRAP))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_BOOTSTRAP / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE_BOOTSTRAP / "transformers"))

from src.project_config import (
    DEFAULT_FAISS_INDEX_PATH,
    DEFAULT_FAISS_METADATA_PATH,
    HF_CACHE_DIR,
)
from src.retrievers.faiss_retriever import FaissRetriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Search top-k chunks from a saved FAISS index.")
    parser.add_argument("query", type=str, help="Search query.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve.")
    parser.add_argument("--index", type=Path, default=DEFAULT_FAISS_INDEX_PATH, help="FAISS index file path.")
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_FAISS_METADATA_PATH,
        help="Chunk metadata JSON path.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=HF_CACHE_DIR,
        help="Writable HuggingFace cache directory.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    retriever = FaissRetriever.load(
        index_path=args.index,
        metadata_path=args.metadata,
        cache_dir=args.cache_dir,
    )
    results = retriever.search(args.query, top_k=args.top_k)

    print(f"Query: {args.query}")
    print("=" * 80)
    for rank, result in enumerate(results, start=1):
        print(f"[{rank}] score={result.score:.4f} | {result.source} | page={result.page} | {result.chunk_id}")
        print(result.content[:320])
        print("-" * 80)


if __name__ == "__main__":
    main()
