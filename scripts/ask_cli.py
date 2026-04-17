from __future__ import annotations

import argparse
import json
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

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")

from src.project_config import (
    DEFAULT_FAISS_INDEX_PATH,
    DEFAULT_FAISS_METADATA_PATH,
    DEFAULT_LLM_MODEL,
    DEFAULT_RAG_TOP_K,
    HF_CACHE_DIR,
)
from src.services.qa_service import AuditQaService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Minimal CLI demo for audit-document RAG QA.")
    parser.add_argument("question", type=str, help="User question.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_RAG_TOP_K, help="Number of retrieved chunks.")
    parser.add_argument("--index", type=Path, default=DEFAULT_FAISS_INDEX_PATH, help="FAISS index path.")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_FAISS_METADATA_PATH, help="FAISS metadata path.")
    parser.add_argument("--cache-dir", type=Path, default=HF_CACHE_DIR, help="Embedding cache directory.")
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("OPENAI_MODEL", DEFAULT_LLM_MODEL),
        help="LLM model name.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("OPENAI_API_KEY"),
        help="LLM API key. Defaults to OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.environ.get("OPENAI_BASE_URL"),
        help="Optional OpenAI-compatible base URL. Defaults to OPENAI_BASE_URL.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.api_key:
        raise ValueError("Missing API key. Please pass --api-key or set OPENAI_API_KEY.")

    service = AuditQaService(
        index_path=args.index,
        metadata_path=args.metadata,
        cache_dir=args.cache_dir,
        llm_model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        top_k=args.top_k,
    )
    response = service.ask(args.question, top_k=args.top_k)

    print("answer")
    print("=" * 80)
    print(response.answer)
    print()
    print("retrieved_sources")
    print("=" * 80)
    print(json.dumps(response.retrieved_sources, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
