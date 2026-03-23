"""Tests for the ContextFilter module (no LLM required)."""

import pytest

from confilter.filter import ContextFilter, FilterResult, FilterStrategy
from confilter.retriever import Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_docs(pairs: list[tuple[str, float]]) -> list[Document]:
    """Create documents from (content, score) pairs."""
    return [Document(content=text, score=score) for text, score in pairs]


# ---------------------------------------------------------------------------
# SCORE strategy
# ---------------------------------------------------------------------------


class TestScoreFilter:
    def test_keeps_high_score(self):
        docs = _make_docs([("good doc", 0.9), ("also good", 0.7)])
        f = ContextFilter(strategy=FilterStrategy.SCORE, score_threshold=0.5)
        result = f.filter("test query", docs)
        assert len(result) == 2

    def test_drops_low_score(self):
        docs = _make_docs([("good", 0.8), ("noisy", 0.2)])
        f = ContextFilter(strategy=FilterStrategy.SCORE, score_threshold=0.5)
        result = f.filter("test query", docs)
        assert len(result) == 1
        assert result[0].content == "good"

    def test_empty_input(self):
        f = ContextFilter(strategy=FilterStrategy.SCORE)
        assert f.filter("anything", []) == []

    def test_filter_with_details(self):
        docs = _make_docs([("keep me", 0.9), ("drop me", 0.1)])
        f = ContextFilter(strategy=FilterStrategy.SCORE, score_threshold=0.5)
        details = f.filter_with_details("q", docs)
        assert len(details) == 2
        assert details[0].verdict == "keep"
        assert details[1].verdict == "drop"


# ---------------------------------------------------------------------------
# LLM strategy
# ---------------------------------------------------------------------------


class _FakeLLM:
    """Deterministic fake LLM for testing."""

    def __init__(self, response: str = '{"verdict": "keep", "reason": "relevant"}'):
        self._response = response
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], **kwargs) -> str:
        self.calls.append(messages)
        return self._response


class TestLLMFilter:
    def test_keeps_when_llm_says_keep(self):
        llm = _FakeLLM('{"verdict": "keep", "reason": "relevant"}')
        f = ContextFilter(strategy=FilterStrategy.LLM, llm_client=llm)
        docs = _make_docs([("doc", 0.3)])
        result = f.filter("q", docs)
        assert len(result) == 1

    def test_drops_when_llm_says_drop(self):
        llm = _FakeLLM('{"verdict": "drop", "reason": "irrelevant"}')
        f = ContextFilter(strategy=FilterStrategy.LLM, llm_client=llm)
        docs = _make_docs([("doc", 0.9)])
        result = f.filter("q", docs)
        assert len(result) == 0

    def test_drops_on_parse_failure(self):
        llm = _FakeLLM("I cannot determine")
        f = ContextFilter(strategy=FilterStrategy.LLM, llm_client=llm)
        docs = _make_docs([("doc", 0.9)])
        result = f.filter("q", docs)
        assert len(result) == 0

    def test_requires_llm_client(self):
        with pytest.raises(ValueError):
            ContextFilter(strategy=FilterStrategy.LLM)


# ---------------------------------------------------------------------------
# HYBRID strategy
# ---------------------------------------------------------------------------


class TestHybridFilter:
    def test_high_score_skips_llm(self):
        llm = _FakeLLM()
        f = ContextFilter(strategy=FilterStrategy.HYBRID, llm_client=llm, score_threshold=0.5)
        docs = _make_docs([("high", 0.9)])
        result = f.filter("q", docs)
        assert len(result) == 1
        assert len(llm.calls) == 0  # LLM never called

    def test_low_score_asks_llm(self):
        llm = _FakeLLM('{"verdict": "keep", "reason": "actually relevant"}')
        f = ContextFilter(strategy=FilterStrategy.HYBRID, llm_client=llm, score_threshold=0.5)
        docs = _make_docs([("low", 0.3)])
        result = f.filter("q", docs)
        assert len(result) == 1
        assert len(llm.calls) == 1
