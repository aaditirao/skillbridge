"""Vector store for postings (technique 2: embeddings + retrieval), backed by ChromaDB."""
from __future__ import annotations

import hashlib

import numpy as np

from .config import settings
from .llm import get_llm
from .schemas import JobProfile


def posting_document(profile: JobProfile) -> str:
    reqs = "; ".join(r.text for r in profile.requirements)
    return f"{profile.title}. {profile.summary} Requirements: {reqs}"


class PostingIndex:
    """Embeds each posting once and answers nearest-neighbour queries."""

    def __init__(self, profiles: dict[str, JobProfile]):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.profiles = profiles
        model = "fake" if settings.offline else settings.embed_model
        fingerprint = hashlib.sha1((model + "".join(sorted(profiles))).encode()).hexdigest()[:12]
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(settings.chroma_dir), settings=ChromaSettings(anonymized_telemetry=False))
        self.collection = client.get_or_create_collection(f"postings_{fingerprint}", metadata={"hnsw:space": "cosine"})
        if self.collection.count() < len(profiles):
            self._build()

    def _build(self) -> None:
        ids = list(self.profiles)
        docs = [posting_document(self.profiles[i]) for i in ids]
        vectors = get_llm().embed(docs)
        metas = [{"title": self.profiles[i].title, "company": self.profiles[i].company or ""} for i in ids]
        for start in range(0, len(ids), 500):
            sl = slice(start, start + 500)
            self.collection.upsert(ids=ids[sl], embeddings=vectors[sl].tolist(), documents=docs[sl], metadatas=metas[sl])

    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        k = min(k, self.collection.count())
        if k == 0:
            return []
        res = self.collection.query(query_embeddings=[vector.tolist()], n_results=k)
        return [(i, 1 - d) for i, d in zip(res["ids"][0], res["distances"][0], strict=True)]

    def search_text(self, query: str, k: int) -> list[tuple[str, float]]:
        return self.search(get_llm().embed([query])[0], k)
