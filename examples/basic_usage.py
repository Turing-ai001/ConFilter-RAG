"""Basic usage example for ConFilter-RAG.

Prerequisites:
    pip install -e ".[dev]"
    export OPENAI_API_KEY=sk-...
"""

from openai import OpenAI

from confilter import ConFilterPipeline, ContextFilter, FilterStrategy, InMemoryRetriever
from confilter.generator import Generator


def main():
    client = OpenAI()

    # 1. Prepare a retriever with some documents (some intentionally noisy)
    retriever = InMemoryRetriever(client=client)
    retriever.add_documents(
        texts=[
            "Python was created by Guido van Rossum and first released in 1991.",
            "Python is a compiled language that runs directly on hardware.",  # ← noise
            "The Python Software Foundation manages the CPython reference implementation.",
            "Python supports multiple paradigms including procedural, OOP, and functional.",
            "Python 4.0 was released in 2025 with major breaking changes.",  # ← noise
        ]
    )

    # 2. Set up a hybrid filter (score threshold + LLM judge)
    filter = ContextFilter(
        strategy=FilterStrategy.HYBRID,
        llm_client=_OpenAIChat(client),
        score_threshold=0.4,
    )

    # 3. Set up the generator
    generator = Generator(client=_OpenAIChat(client))

    # 4. Build and run the pipeline
    pipeline = ConFilterPipeline(
        retriever=retriever,
        filter=filter,
        generator=generator,
        top_k=5,
    )

    result = pipeline.run("Who created Python and when was it first released?")

    print(f"\n📝 Question: {result.question}")
    print(f"📚 Retrieved: {len(result.retrieved)} docs")
    print(f"✅ Kept after filtering: {len(result.filtered)} docs")
    print(f"💬 Answer: {result.answer}\n")

    # Show filter details
    print("── Filter Details ──")
    for r in result.filter_details:
        icon = "✅" if r.verdict == "keep" else "❌"
        print(f"  {icon} [{r.verdict}] score={r.document.score:.3f} | {r.reason}")
        print(f"     \"{r.document.content[:80]}...\"")
    print()


# Thin adapter so OpenAI client satisfies our ChatClient protocol
class _OpenAIChat:
    def __init__(self, client: OpenAI):
        self._client = client

    def chat(self, messages: list[dict], **kwargs) -> str:
        resp = self._client.chat.completions.create(
            messages=messages,
            model=kwargs.get("model", "gpt-4o-mini"),
            temperature=kwargs.get("temperature", 0.0),
        )
        return resp.choices[0].message.content or ""


if __name__ == "__main__":
    main()
