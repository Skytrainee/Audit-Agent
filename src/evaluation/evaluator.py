from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List

from src.chains.rag_chain_v2 import RetrievedSource
from src.project_config import (
    DEFAULT_CHUNKS_JSON,
    DEFAULT_FAISS_INDEX_PATH,
    DEFAULT_FAISS_METADATA_PATH,
    DEFAULT_RAG_TOP_K,
    HF_CACHE_DIR,
)
from src.retrievers.faiss_retriever import FaissRetriever
from src.services.qa_service import AuditQaService


TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]{2,}")


@dataclass
class EvalSample:
    question: str
    reference_answer: str
    source: str


def load_eval_dataset(path: Path | str) -> List[EvalSample]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalSample(**item) for item in payload]


def basic_correctness_check(answer: str, reference_answer: str) -> dict:
    reference_tokens = set(TOKEN_RE.findall(reference_answer))
    answer_tokens = set(TOKEN_RE.findall(answer))
    if not reference_tokens:
        return {"keyword_overlap_ratio": 0.0, "matched_keywords": []}

    matched = sorted(reference_tokens & answer_tokens)
    ratio = len(matched) / len(reference_tokens)
    return {
        "keyword_overlap_ratio": round(ratio, 4),
        "matched_keywords": matched,
    }


def answer_contains_valid_source(answer: str, retrieved_sources: Iterable[dict]) -> bool:
    normalized_answer = answer.lower()
    for item in retrieved_sources:
        filename = str(item["source"]).lower()
        page_patterns = [
            f"第 {item['page']} 页",
            f"第{item['page']}页",
            f"page {item['page']}",
        ]
        if filename in normalized_answer:
            return True
        if any(pattern.lower() in normalized_answer for pattern in page_patterns):
            return True
    return False


def retrieval_hit(sample: EvalSample, retrieved_sources: Iterable[dict]) -> bool:
    target = sample.source.lower()
    return any(target in str(item["source"]).lower() for item in retrieved_sources)


def evaluate_dataset(
    dataset: List[EvalSample],
    qa_service: AuditQaService | None = None,
    retriever: FaissRetriever | None = None,
    top_k: int = DEFAULT_RAG_TOP_K,
    correctness_checker: Callable[[str, str], dict] = basic_correctness_check,
) -> dict:
    if qa_service is None and retriever is None:
        raise ValueError("qa_service or retriever must be provided.")

    rows = []
    for sample in dataset:
        if qa_service is not None:
            response = qa_service.ask(sample.question, top_k=top_k)
            retrieved_sources = response.retrieved_sources
            answer = response.answer
        else:
            retrieval_results = retriever.search(sample.question, top_k=top_k)
            retrieved_sources = [
                RetrievedSource(
                    chunk_id=item.chunk_id,
                    source=item.source,
                    page=item.page,
                    score=item.score,
                    content=item.content,
                ).to_dict()
                for item in retrieval_results
            ]
            answer = ""

        hit = retrieval_hit(sample, retrieved_sources)
        has_source = answer_contains_valid_source(answer, retrieved_sources) if answer else False
        correctness = correctness_checker(answer, sample.reference_answer) if answer else {
            "keyword_overlap_ratio": 0.0,
            "matched_keywords": [],
        }

        rows.append(
            {
                "question": sample.question,
                "reference_answer": sample.reference_answer,
                "expected_source": sample.source,
                "retrieval_hit": hit,
                "answer_has_valid_source": has_source,
                "keyword_overlap_ratio": correctness["keyword_overlap_ratio"],
                "matched_keywords": correctness["matched_keywords"],
                "retrieved_sources": retrieved_sources,
                "answer": answer,
            }
        )

    total = len(rows) or 1
    summary = {
        "total_samples": len(rows),
        "retrieval_hit_rate": round(sum(1 for item in rows if item["retrieval_hit"]) / total, 4),
        "answer_source_rate": round(sum(1 for item in rows if item["answer_has_valid_source"]) / total, 4),
        "avg_keyword_overlap_ratio": round(sum(item["keyword_overlap_ratio"] for item in rows) / total, 4),
    }
    return {"summary": summary, "details": rows}


def save_evaluation_json(result: dict, output_path: Path | str) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination


def save_evaluation_csv(result: dict, output_path: Path | str) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question",
                "expected_source",
                "retrieval_hit",
                "answer_has_valid_source",
                "keyword_overlap_ratio",
                "answer",
            ],
        )
        writer.writeheader()
        for item in result["details"]:
            writer.writerow(
                {
                    "question": item["question"],
                    "expected_source": item["expected_source"],
                    "retrieval_hit": item["retrieval_hit"],
                    "answer_has_valid_source": item["answer_has_valid_source"],
                    "keyword_overlap_ratio": item["keyword_overlap_ratio"],
                    "answer": item["answer"],
                }
            )
    return destination


def load_retriever(index_path: Path | str = DEFAULT_FAISS_INDEX_PATH, metadata_path: Path | str = DEFAULT_FAISS_METADATA_PATH):
    return FaissRetriever.load(index_path=index_path, metadata_path=metadata_path, cache_dir=HF_CACHE_DIR)
