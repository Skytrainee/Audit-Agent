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

from src.embeddings.embedding_factory import create_embedder
from src.project_config import (
    DEFAULT_CHUNKS_JSON,
    DEFAULT_EMBEDDING_BACKEND,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_FAISS_INDEX_PATH,
    DEFAULT_FAISS_METADATA_PATH,
    HF_CACHE_DIR,
)
from src.retrievers.faiss_retriever import FaissRetriever, load_chunks_for_index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a FAISS index from chunked JSON.")
    parser.add_argument("--input", type=Path, default=DEFAULT_CHUNKS_JSON, help="Chunk JSON path.")
    parser.add_argument("--index-output", type=Path, default=DEFAULT_FAISS_INDEX_PATH, help="FAISS index file.")
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=DEFAULT_FAISS_METADATA_PATH,
        help="Metadata JSON stored alongside the FAISS index.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=DEFAULT_EMBEDDING_BACKEND,
        choices=["auto", "transformer", "tfidf"],
        help="Embedding backend. 'auto' tries local transformer first, then falls back to TF-IDF.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_EMBEDDING_MODEL,
        help="Local model path or model name for the embedding backend.",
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
    chunks = load_chunks_for_index(args.input)
    embedder = create_embedder(
        backend=args.backend,
        model_name=args.model_name,
        cache_dir=args.cache_dir,
    )
    retriever = FaissRetriever.from_chunks(chunks, embedder=embedder)
    retriever.save(index_path=args.index_output, metadata_path=args.metadata_output)

    print(f"Built FAISS index with {len(chunks)} chunks.")
    print(f"Index file: {args.index_output}")
    print(f"Metadata file: {args.metadata_output}")
    print(f"Embedding backend: {embedder.to_metadata()['backend']}")
    if embedder.to_metadata()["backend"] == "transformer":
        print(f"Embedding model: {args.model_name}")


if __name__ == "__main__":
    main()
