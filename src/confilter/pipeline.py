"""Main pipeline: Retrieve → Filter → Generate."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from confilter.filter import ContextFilter, FilterResult, FilterStrategy
from confilter.generator import Generator
from confilter.retriever import BaseRetriever, Document

logger = logging.getLogger(__name__)


@dataclass
class RAGResult:
    """Full result from a pipeline run."""

    question: str
    answer: str
    retrieved: list[Document]
    filtered: list[Document]
    filter_details: list[FilterResult]


class ConFilterPipeline:
    """Retrieve → Filter → Generate.

    Parameters
    ----------
    retriever : BaseRetriever
        Your retrieval backend.
    filter : ContextFilter
        The noise filter.
    generator : Generator
        The answer generator.
    top_k : int
        How many documents to retrieve before filtering.
    """

    def __init__(
        self,
        retriever: BaseRetriever,
        filter: ContextFilter,
        generator: Generator,
        top_k: int = 10,
    ):
        self.retriever = retriever
        self.filter = filter
        self.generator = generator
        self.top_k = top_k

    def run(self, question: str) -> RAGResult:
        """Execute the full Retrieve → Filter → Generate pipeline."""
        # 1. Retrieve
        logger.info("Retrieving top-%d docs for: %s", self.top_k, question[:80])
        documents = self.retriever.retrieve(question, top_k=self.top_k)

        # 2. Filter
        filter_details = self.filter.filter_with_details(question, documents)
        filtered = [r.document for r in filter_details if r.verdict == "keep"]
        logger.info("After filtering: %d / %d docs kept", len(filtered), len(documents))

        # 3. Generate
        contexts = [d.content for d in filtered]
        answer = self.generator.generate(question, contexts)

        return RAGResult(
            question=question,
            answer=answer,
            retrieved=documents,
            filtered=filtered,
            filter_details=filter_details,
        )
