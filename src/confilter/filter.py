"""Context filtering module — the core of ConFilter-RAG."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from confilter.retriever import Document
from confilter.utils.prompts import FILTER_PROMPT

logger = logging.getLogger(__name__)


class FilterStrategy(str, Enum):
    """Available filtering strategies."""

    LLM = "llm"  # Use an LLM to judge relevance / faithfulness
    SCORE = "score"  # Pure score-based threshold (no LLM call)
    HYBRID = "hybrid"  # Score threshold first, then LLM on borderline


class LLMClient(Protocol):
    """Minimal protocol that any LLM client must satisfy."""

    def chat(self, messages: list[dict], **kwargs) -> str: ...


@dataclass
class FilterResult:
    """Outcome of filtering a single document."""

    document: Document
    verdict: str  # "keep" or "drop"
    reason: str


class ContextFilter:
    """Filter retrieved contexts to remove noise and hallucinated content.

    Parameters
    ----------
    strategy : FilterStrategy
        Which filtering method to use.
    llm_client : LLMClient, optional
        Required when strategy is ``LLM`` or ``HYBRID``.
    score_threshold : float
        Minimum retrieval score to keep a document (used by ``SCORE`` and ``HYBRID``).
    """

    def __init__(
        self,
        strategy: FilterStrategy = FilterStrategy.SCORE,
        llm_client: LLMClient | None = None,
        score_threshold: float = 0.5,
    ):
        self.strategy = strategy
        self.llm_client = llm_client
        self.score_threshold = score_threshold

        if strategy in (FilterStrategy.LLM, FilterStrategy.HYBRID) and llm_client is None:
            raise ValueError(f"llm_client is required for strategy={strategy.value}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def filter(self, query: str, documents: list[Document]) -> list[Document]:
        """Return only the documents deemed relevant for *query*."""
        if self.strategy == FilterStrategy.SCORE:
            return self._filter_by_score(documents)
        if self.strategy == FilterStrategy.LLM:
            return self._filter_by_llm(query, documents)
        # HYBRID
        return self._filter_hybrid(query, documents)

    def filter_with_details(self, query: str, documents: list[Document]) -> list[FilterResult]:
        """Like ``filter`` but returns full FilterResult objects (useful for debugging)."""
        results: list[FilterResult] = []
        for doc in documents:
            if self.strategy == FilterStrategy.SCORE:
                verdict = "keep" if doc.score >= self.score_threshold else "drop"
                reason = f"score={doc.score:.4f} {'>=' if verdict == 'keep' else '<'} threshold={self.score_threshold}"
            elif self.strategy == FilterStrategy.LLM:
                verdict, reason = self._llm_judge(query, doc)
            else:
                # HYBRID: score first
                if doc.score >= self.score_threshold:
                    verdict, reason = "keep", f"score={doc.score:.4f} >= threshold (no LLM needed)"
                else:
                    verdict, reason = self._llm_judge(query, doc)

            results.append(FilterResult(document=doc, verdict=verdict, reason=reason))

        kept = [r for r in results if r.verdict == "keep"]
        dropped = [r for r in results if r.verdict == "drop"]
        logger.info(
            "Filtered %d docs → kept %d, dropped %d (strategy=%s)",
            len(documents),
            len(kept),
            len(dropped),
            self.strategy.value,
        )
        return results

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    def _filter_by_score(self, documents: list[Document]) -> list[Document]:
        return [d for d in documents if d.score >= self.score_threshold]

    def _filter_by_llm(self, query: str, documents: list[Document]) -> list[Document]:
        kept: list[Document] = []
        for doc in documents:
            verdict, _reason = self._llm_judge(query, doc)
            if verdict == "keep":
                kept.append(doc)
        return kept

    def _filter_hybrid(self, query: str, documents: list[Document]) -> list[Document]:
        kept: list[Document] = []
        for doc in documents:
            if doc.score >= self.score_threshold:
                kept.append(doc)
            else:
                verdict, _reason = self._llm_judge(query, doc)
                if verdict == "keep":
                    kept.append(doc)
        return kept

    def _llm_judge(self, query: str, doc: Document) -> tuple[str, str]:
        """Ask the LLM whether to keep or drop a document."""
        prompt = FILTER_PROMPT.format(question=query, context=doc.content)
        messages = [{"role": "user", "content": prompt}]

        raw = self.llm_client.chat(messages)  # type: ignore[union-attr]

        try:
            # Try to extract JSON from the response
            text = raw.strip()
            # Handle cases where response has extra text around JSON
            if "{" in text and "}" in text:
                start = text.index("{")
                end = text.rindex("}") + 1
                parsed = json.loads(text[start:end])
                return parsed.get("verdict", "drop"), parsed.get("reason", "")
        except (json.JSONDecodeError, ValueError):
            logger.warning("Failed to parse LLM filter response: %s", raw[:200])

        # Default: drop on parse failure (conservative)
        return "drop", "Failed to parse LLM response"
