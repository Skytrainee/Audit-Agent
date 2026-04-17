from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Iterable, List

from src.project_config import DEFAULT_EMBEDDING_MODEL, HF_CACHE_DIR


def prepare_embedding_environment(cache_dir: Path | str | None = None) -> Path:
    resolved_cache = Path(cache_dir or HF_CACHE_DIR)
    resolved_cache.mkdir(parents=True, exist_ok=True)

    os.environ["USE_TF"] = "0"
    os.environ["TRANSFORMERS_NO_TF"] = "1"
    os.environ["USE_TORCH"] = "1"
    os.environ["USE_FLAX"] = "0"
    os.environ["TRANSFORMERS_CACHE"] = str(resolved_cache / "transformers")
    os.environ.setdefault("HF_HOME", str(resolved_cache))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(resolved_cache / "hub"))

    return resolved_cache


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_dir: Path | str | None = None,
        local_files_only: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        resolved_cache = prepare_embedding_environment(cache_dir)
        self.model_name = model_name
        self.cache_dir = resolved_cache
        self.backend = "transformer"
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=str(resolved_cache),
            local_files_only=local_files_only,
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            cache_dir=str(resolved_cache),
            local_files_only=local_files_only,
        )
        self.model.eval()

    def embed_texts(self, texts: Iterable[str]) -> List[List[float]]:
        text_list = list(texts)
        return self._encode(text_list)

    def embed_query(self, query: str) -> List[float]:
        return self._encode([query])[0]

    def _encode(self, texts: List[str]) -> List[List[float]]:
        encoded_input = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with self.torch.no_grad():
            model_output = self.model(**encoded_input)

        embeddings = _mean_pooling(
            model_output.last_hidden_state,
            encoded_input["attention_mask"],
            self.torch,
        )
        normalized_embeddings = self.torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return normalized_embeddings.cpu().numpy().tolist()

    def fit(self, texts: Iterable[str]) -> None:
        return None

    def save(self, path: Path | str) -> None:
        return None

    def to_metadata(self) -> dict:
        return {
            "backend": self.backend,
            "model_name": self.model_name,
        }


class TfidfEmbedder:
    def __init__(
        self,
        analyzer: str = "char",
        ngram_range: tuple[int, int] = (2, 4),
        max_features: int = 5000,
    ) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.backend = "tfidf"
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_range,
            max_features=max_features,
        )

    def fit(self, texts: Iterable[str]) -> None:
        self.vectorizer.fit(list(texts))

    def embed_texts(self, texts: Iterable[str]) -> List[List[float]]:
        matrix = self.vectorizer.transform(list(texts))
        return matrix.astype("float32").toarray().tolist()

    def embed_query(self, query: str) -> List[float]:
        matrix = self.vectorizer.transform([query])
        return matrix.astype("float32").toarray()[0].tolist()

    def save(self, path: Path | str) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as file:
            pickle.dump(
                {
                    "analyzer": self.analyzer,
                    "ngram_range": self.ngram_range,
                    "max_features": self.max_features,
                    "vectorizer": self.vectorizer,
                },
                file,
            )

    @classmethod
    def load(cls, path: Path | str) -> "TfidfEmbedder":
        with Path(path).open("rb") as file:
            payload = pickle.load(file)
        instance = cls(
            analyzer=payload["analyzer"],
            ngram_range=tuple(payload["ngram_range"]),
            max_features=payload["max_features"],
        )
        instance.vectorizer = payload["vectorizer"]
        return instance

    def to_metadata(self) -> dict:
        return {
            "backend": self.backend,
            "analyzer": self.analyzer,
            "ngram_range": list(self.ngram_range),
            "max_features": self.max_features,
        }


def create_embedder(
    backend: str = "auto",
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    cache_dir: Path | str | None = None,
) -> object:
    if backend == "transformer":
        return SentenceTransformerEmbedder(model_name=model_name, cache_dir=cache_dir, local_files_only=True)
    if backend == "tfidf":
        return TfidfEmbedder()
    if backend == "auto":
        try:
            return SentenceTransformerEmbedder(model_name=model_name, cache_dir=cache_dir, local_files_only=True)
        except Exception:
            return TfidfEmbedder()
    raise ValueError(f"Unsupported embedding backend: {backend}")


def load_embedder_from_metadata(
    metadata: dict,
    base_dir: Path,
    cache_dir: Path | str | None = None,
):
    backend = metadata["backend"]
    if backend == "transformer":
        return SentenceTransformerEmbedder(
            model_name=metadata["model_name"],
            cache_dir=cache_dir,
            local_files_only=True,
        )
    if backend == "tfidf":
        state_path = metadata.get("state_path")
        if not state_path:
            raise ValueError("TF-IDF embedder metadata missing state_path.")
        return TfidfEmbedder.load(base_dir / state_path)
    raise ValueError(f"Unsupported embedding backend in metadata: {backend}")


def _mean_pooling(token_embeddings, attention_mask, torch_module):
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = (token_embeddings * input_mask_expanded).sum(dim=1)
    sum_mask = input_mask_expanded.sum(dim=1).clamp(min=1e-9)
    return sum_embeddings / sum_mask
