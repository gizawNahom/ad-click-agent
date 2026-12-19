"""Finds the chunks closest in meaning to a question. Vectors are cached on disk."""
import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np

from src.rag.chunker import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity: 1 = same direction


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder, cache_path: str = "cache/embeddings.json"):
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = _unit_length(self._chunk_vectors(cache_path))  # one row per chunk

    def search(self, question: str, k: int = 3) -> list[Hit]:
        question_vector = _unit_length(np.array([self.embedder.embed_query(question)]))[0]
        scores = self.vectors @ question_vector  # dot product with every chunk at once
        best = np.argsort(scores)[::-1][:k]  # indexes of the k highest scores, best first
        return [Hit(self.chunks[i], float(scores[i])) for i in best]

    def _chunk_vectors(self, cache_path: str) -> np.ndarray:
        cache = _load(cache_path)
        keys = [_key(c) for c in self.chunks]
        missing = [c for c, key in zip(self.chunks, keys) if key not in cache]
        if missing:
            for chunk, vector in zip(missing, self.embedder.embed_documents([c.text for c in missing])):
                cache[_key(chunk)] = vector
            _save(cache_path, cache)
        return np.array([cache[key] for key in keys])


def _key(chunk: Chunk) -> str:
    """Same text, same key. An edited chunk gets a new key, so it is embedded again."""
    return hashlib.sha256(chunk.text.encode()).hexdigest()


def _unit_length(vectors: np.ndarray) -> np.ndarray:
    """Divide each row by its length, so a dot product equals the cosine."""
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _load(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _save(path: str, cache: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(cache, f)
