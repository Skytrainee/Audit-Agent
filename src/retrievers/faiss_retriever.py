from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import faiss
import numpy as np

from src.embeddings.embedding_factory import load_embedder_from_metadata


@dataclass
class ChunkDocument:
    chunk_id: str
    source: str
    page: int
    content: str

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "page": self.page,
            "content": self.content,
        }


@dataclass
class RetrievalResult:
    chunk_id: str
    source: str
    page: int
    content: str
    score: float


class FaissRetriever:
    def __init__(
        self,
        embedder,
        index: faiss.Index | None = None,
        documents: List[ChunkDocument] | None = None,
    ) -> None:
        self.embedder = embedder
        self.index = index
        self.documents = documents or []

    @classmethod
    def from_chunks(
        cls,
        chunks: Sequence[dict],
        embedder,
    ) -> "FaissRetriever":
        documents = [ChunkDocument(**chunk) for chunk in chunks]
        texts = [doc.content for doc in documents]
        if hasattr(embedder, "fit"):
            embedder.fit(texts)
        embeddings = embedder.embed_texts(texts)
        embedding_matrix = np.array(embeddings, dtype="float32")

        index = faiss.IndexFlatIP(embedding_matrix.shape[1])
        index.add(embedding_matrix)

        return cls(embedder=embedder, index=index, documents=documents)

    def save(self, index_path: Path | str, metadata_path: Path | str) -> None:
        if self.index is None:
            raise ValueError("FAISS index has not been built.")

        index_file = Path(index_path)
        metadata_file = Path(metadata_path)
        index_file.parent.mkdir(parents=True, exist_ok=True)
        metadata_file.parent.mkdir(parents=True, exist_ok=True)

        serialized_index = faiss.serialize_index(self.index)
        index_file.write_bytes(serialized_index.tobytes())
        embedder_metadata = self.embedder.to_metadata()
        if embedder_metadata["backend"] == "tfidf":
            state_file = metadata_file.with_name("tfidf_vectorizer.pkl")
            self.embedder.save(state_file)
            embedder_metadata["state_path"] = state_file.name

        metadata_file.write_text(
            json.dumps(
                {
                    "documents": [doc.to_dict() for doc in self.documents],
                    "embedder": embedder_metadata,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        index_path: Path | str,
        metadata_path: Path | str,
        cache_dir: Path | str | None = None,
    ) -> "FaissRetriever":
        index_file = Path(index_path)
        metadata_file = Path(metadata_path)

        index_bytes = index_file.read_bytes()
        index = faiss.deserialize_index(np.frombuffer(index_bytes, dtype="uint8"))
        payload = json.loads(metadata_file.read_text(encoding="utf-8"))
        embedder = load_embedder_from_metadata(payload["embedder"], metadata_file.parent, cache_dir=cache_dir)
        documents = [ChunkDocument(**item) for item in payload["documents"]]
        return cls(embedder=embedder, index=index, documents=documents)

    def search(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        if self.index is None:
            raise ValueError("FAISS index has not been built or loaded.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        query_vector = np.array([self.embedder.embed_query(query)], dtype="float32")
        scores, indices = self.index.search(query_vector, min(top_k, len(self.documents)))

        results: List[RetrievalResult] = []
        for score, index_value in zip(scores[0], indices[0]):
            if index_value < 0:
                continue
            document = self.documents[index_value]
            results.append(
                RetrievalResult(
                    chunk_id=document.chunk_id,
                    source=document.source,
                    page=document.page,
                    content=document.content,
                    score=float(score),
                )
            )
        return results


def load_chunks_for_index(chunk_json_path: Path | str) -> List[dict]:
    payload = json.loads(Path(chunk_json_path).read_text(encoding="utf-8"))
    required_fields = {"chunk_id", "source", "page", "content"}
    for item in payload:
        missing = required_fields - set(item)
        if missing:
            raise ValueError(f"Chunk item missing fields: {sorted(missing)}")
    return payload
