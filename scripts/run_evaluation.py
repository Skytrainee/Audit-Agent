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

from src.evaluation.evaluator import (
    evaluate_dataset,
    load_eval_dataset,
    load_retriever,
    save_evaluation_csv,
    save_evaluation_json,
)
from src.processing.chunker import build_chunks, load_parsed_pages, save_chunks
from src.project_config import (
    DEFAULT_CHUNKS_JSON,
    DEFAULT_EMBEDDING_BACKEND,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_FAISS_INDEX_PATH,
    DEFAULT_FAISS_METADATA_PATH,
    DEFAULT_PARSED_JSON,
    DEFAULT_RAG_TOP_K,
    HF_CACHE_DIR,
    OUTPUT_DIR,
)
from src.embeddings.embedding_factory import create_embedder
from src.retrievers.faiss_retriever import FaissRetriever
from src.services.qa_service import AuditQaService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run lightweight retrieval / QA evaluation.")
    parser.add_argument("--dataset", type=Path, required=True, help="Evaluation dataset JSON path.")
    parser.add_argument("--chunk-size", type=int, default=500, help="Chunk size for experiment.")
    parser.add_argument("--overlap", type=int, default=100, help="Chunk overlap for experiment.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_RAG_TOP_K, help="Retrieval top-k.")
    parser.add_argument("--run-qa", action="store_true", help="Run full QA evaluation instead of retrieval-only.")
    parser.add_argument("--parsed-json", type=Path, default=DEFAULT_PARSED_JSON, help="Parsed page JSON path.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "evaluation", help="Evaluation output dir.")
    parser.add_argument("--backend", type=str, default=DEFAULT_EMBEDDING_BACKEND, choices=["auto", "transformer", "tfidf"])
    parser.add_argument("--model-name", type=str, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--cache-dir", type=Path, default=HF_CACHE_DIR)
    parser.add_argument("--llm-model", type=str, default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--base-url", type=str, default=os.environ.get("OPENAI_BASE_URL"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = load_eval_dataset(args.dataset)

    experiment_name = f"chunk{args.chunk_size}_overlap{args.overlap}_topk{args.top_k}"
    output_dir = args.output_dir / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    pages = load_parsed_pages(args.parsed_json)
    chunks = build_chunks(pages, chunk_size=args.chunk_size, overlap=args.overlap)
    chunks_path = output_dir / "chunks.json"
    save_chunks(chunks, chunks_path)

    embedder = create_embedder(
        backend=args.backend,
        model_name=args.model_name,
        cache_dir=args.cache_dir,
    )
    retriever = FaissRetriever.from_chunks([chunk.to_dict() for chunk in chunks], embedder=embedder)
    index_path = output_dir / "faiss.index"
    metadata_path = output_dir / "faiss_metadata.json"
    retriever.save(index_path=index_path, metadata_path=metadata_path)

    if args.run_qa:
        if not args.api_key:
            raise ValueError("run_qa requires --api-key or OPENAI_API_KEY.")
        qa_service = AuditQaService(
            index_path=index_path,
            metadata_path=metadata_path,
            cache_dir=args.cache_dir,
            llm_model=args.llm_model,
            api_key=args.api_key,
            base_url=args.base_url,
            top_k=args.top_k,
        )
        result = evaluate_dataset(dataset=dataset, qa_service=qa_service, top_k=args.top_k)
    else:
        loaded_retriever = load_retriever(index_path=index_path, metadata_path=metadata_path)
        result = evaluate_dataset(dataset=dataset, retriever=loaded_retriever, top_k=args.top_k)

    result["experiment"] = {
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "top_k": args.top_k,
        "backend": args.backend,
        "model_name": args.model_name,
        "run_qa": args.run_qa,
    }

    json_path = save_evaluation_json(result, output_dir / "evaluation.json")
    csv_path = save_evaluation_csv(result, output_dir / "evaluation.csv")

    print("Evaluation completed.")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
