"""LLM generation wrapper."""

from __future__ import annotations

from typing import Protocol

from confilter.utils.prompts import GENERATION_PROMPT


class ChatClient(Protocol):
    """Minimal protocol for chat completion."""

    def chat(self, messages: list[dict], **kwargs) -> str: ...


class Generator:
    """Generate answers from filtered contexts.

    Parameters
    ----------
    client : ChatClient
        Any object with a ``.chat(messages)`` method (OpenAI, vLLM, etc.).
    model : str
        Model identifier.
    temperature : float
        Sampling temperature.
    """

    def __init__(
        self,
        client: ChatClient,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
    ):
        self.client = client
        self.model = model
        self.temperature = temperature

    def generate(self, question: str, contexts: list[str]) -> str:
        """Produce an answer from *question* and a list of context strings."""
        context_block = "\n---\n".join(contexts) if contexts else "(no relevant context found)"
        prompt = GENERATION_PROMPT.format(question=question, context=context_block)

        messages = [{"role": "user", "content": prompt}]
        return self.client.chat(messages, model=self.model, temperature=self.temperature)
