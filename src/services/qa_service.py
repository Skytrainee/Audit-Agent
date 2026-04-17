from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from src.chains.rag_chain_v2 import AuditRagChain, RetrievedSource
from src.project_config import (
    DEFAULT_FAISS_INDEX_PATH,
    DEFAULT_FAISS_METADATA_PATH,
    DEFAULT_LLM_MODEL,
    DEFAULT_RAG_TOP_K,
    HF_CACHE_DIR,
)
from src.retrievers.faiss_retriever import FaissRetriever


@dataclass
class QaResponse:
    answer: str
    retrieved_sources: List[dict]


class AuditQaService:
    def __init__(
        self,
        index_path: Path | str = DEFAULT_FAISS_INDEX_PATH,
        metadata_path: Path | str = DEFAULT_FAISS_METADATA_PATH,
        cache_dir: Path | str = HF_CACHE_DIR,
        llm_model: str = DEFAULT_LLM_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        top_k: int = DEFAULT_RAG_TOP_K,
    ) -> None:
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.cache_dir = cache_dir
        self.top_k = top_k
        self.retriever = FaissRetriever.load(
            index_path=index_path,
            metadata_path=metadata_path,
            cache_dir=cache_dir,
        )
        self.chain = AuditRagChain(
            model_name=llm_model,
            api_key=api_key,
            base_url=base_url,
        )

    def retrieve(self, question: str, top_k: int | None = None) -> List[dict]:
        effective_top_k = top_k or self.top_k
        retrieval_results = self.retriever.search(question, top_k=effective_top_k)
        return [
            RetrievedSource(
                chunk_id=item.chunk_id,
                source=item.source,
                page=item.page,
                score=item.score,
                content=item.content,
            ).to_dict()
            for item in retrieval_results
        ]

    def ask(self, question: str, top_k: int | None = None) -> QaResponse:
        effective_top_k = top_k or self.top_k
        sources = [RetrievedSource(**item) for item in self.retrieve(question, top_k=effective_top_k)]
        answer = self.chain.invoke(question=question, retrieved_sources=sources)
        return QaResponse(
            answer=answer,
            retrieved_sources=[item.to_dict() for item in sources],
        )
