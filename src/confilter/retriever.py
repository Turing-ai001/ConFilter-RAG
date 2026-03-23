"""Retriever interface and a simple in-memory implementation."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Document:
    """A retrieved document / context chunk."""

    content: str
    metadata: dict = field(default_factory=dict)
    score: float = 0.0


class BaseRetriever(abc.ABC):
    """Abstract retriever. Override `retrieve` for your own backend (FAISS, Milvus, etc.)."""

    @abc.abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[Document]:
        """Return the top-k most relevant documents for *query*."""


# ---------------------------------------------------------------------------
# Reference implementation: naive in-memory cosine-similarity retriever
# ---------------------------------------------------------------------------


class InMemoryRetriever(BaseRetriever):
    """Tiny retriever that stores (text, embedding) pairs in memory.

    Useful for prototyping and tests.  In production, swap this out for a
    proper vector DB retriever.
    """

    def __init__(self, client, model: str = "text-embedding-3-small"):
        self._client = client
        self._model = model
        self._docs: list[Document] = []
        self._embeddings: np.ndarray | None = None

    # -- ingestion ----------------------------------------------------------

    def add_documents(self, texts: list[str], metadatas: list[dict] | None = None):
        """Embed and store documents."""
        metadatas = metadatas or [{}] * len(texts)
        response = self._client.embeddings.create(input=texts, model=self._model)
        new_embs = np.array([d.embedding for d in response.data], dtype=np.float32)

        if self._embeddings is None:
            self._embeddings = new_embs
        else:
            self._embeddings = np.vstack([self._embeddings, new_embs])

        for text, meta in zip(texts, metadatas):
            self._docs.append(Document(content=text, metadata=meta))

    # -- retrieval ----------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 5) -> list[Document]:
        if self._embeddings is None or len(self._docs) == 0:
            return []

        q_emb = np.array(
            self._client.embeddings.create(input=[query], model=self._model).data[0].embedding,
            dtype=np.float32,
        )
        # cosine similarity
        norms = np.linalg.norm(self._embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        sims = (self._embeddings @ q_emb) / (norms.squeeze() * np.linalg.norm(q_emb) + 1e-8)

        top_indices = np.argsort(sims)[-top_k:][::-1]
        results: list[Document] = []
        for idx in top_indices:
            doc = Document(
                content=self._docs[idx].content,
                metadata=self._docs[idx].metadata,
                score=float(sims[idx]),
            )
            results.append(doc)
        return results
