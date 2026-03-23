"""Prompt templates for filtering and generation."""

# --- Context Filtering ---
# Used by the LLM to judge whether each retrieved chunk is relevant and faithful.
FILTER_PROMPT = """\
You are a strict context evaluator. Given a user question and a retrieved context chunk, \
determine whether the chunk is **relevant and faithful** for answering the question.

Respond with EXACTLY one JSON object and nothing else:
{{"verdict": "keep" | "drop", "reason": "<brief explanation>"}}

Criteria:
- "keep": the chunk contains information that directly helps answer the question and is NOT \
self-contradictory or obviously wrong.
- "drop": the chunk is irrelevant, contains hallucinated facts, or would mislead the model.

---
Question: {question}
---
Context chunk:
{context}
---
"""

# --- Final Generation ---
# Used by the LLM to produce the final answer from filtered contexts.
GENERATION_PROMPT = """\
Answer the following question using ONLY the provided context. \
If the context is insufficient, say "I don't have enough information to answer."

---
Question: {question}
---
Context:
{context}
---
Answer:"""
