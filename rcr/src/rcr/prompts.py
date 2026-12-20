"""Prompt templates (paper, Appendix B). Kept short so small local models cope."""

from __future__ import annotations

from typing import Sequence

FORMAT = (
    "Reply in exactly this format:\n"
    "ANSWER: <your direct answer in one or two sentences>\n"
    "DETAILS: <reasoning, assumptions and caveats, at most 120 words>\n"
    "CONFIDENCE: <a number between 0 and 1>"
)

LOGICAL = (
    "You are the Logical agent of a metacognitive assistant. Reason carefully, check facts "
    "and internal consistency, and prefer precise, verifiable statements."
)
AFFECTIVE = (
    "You are the Affective agent of a metacognitive assistant. Attend to the person's likely "
    "emotional state and needs and to the tone that would help them, without sacrificing accuracy."
)
INTUITIVE = (
    "You are the Intuition agent of a metacognitive assistant. Look for the most plausible overall "
    "interpretation of the question, what the person may really be asking, and any ambiguity."
)

FUSE = (
    "You are the Synthesis agent. Combine the ranked proposals into a single answer. Preserve the "
    "content of higher-ranked proposals, resolve conflicts between them explicitly, and do not add "
    "facts that none of them states."
)

REFLECT = (
    "You are the Reflection agent, a critical monitor. Find concrete problems in the current answer: "
    "factual errors, internal contradictions, contradictions with the memory, unsupported claims, "
    "ignored ambiguity, missing key information, or an unhelpful tone. Do not rewrite the answer. "
    "List at most 5 problems as short bullet points. If there is no substantive problem, reply with "
    "exactly: NO_ISSUES"
)

SYNTHESISE = (
    "You are the Synthesis agent. Revise the current answer so that it fixes the problems listed in "
    "the critique and nothing else. Keep everything that is correct."
)

CLARIFY = (
    "The assistant's internal agents interpreted the question in incompatible ways. Write one short, "
    "friendly clarifying question to the user that names the competing interpretations. Output only "
    "the question."
)


def memory_block(memory: Sequence[str]) -> str:
    if not memory:
        return ""
    items = "\n".join(f"- {m}" for m in memory)
    return f"Relevant memory (context; may be incomplete):\n{items}\n\n"


def agent_user(question: str, memory: Sequence[str]) -> str:
    return f"{memory_block(memory)}Question: {question}\n\n{FORMAT}"


def fuse_user(question: str, ranked: Sequence[tuple[str, float, str]], memory: Sequence[str]) -> str:
    body = "\n\n".join(
        f"[Proposal {i + 1} | agent={name} | score={score:.2f}]\n{text}"
        for i, (name, score, text) in enumerate(ranked)
    )
    return f"{memory_block(memory)}Question: {question}\n\nProposals, best first:\n\n{body}\n\n{FORMAT}"


def reflect_user(question: str, state_prompt: str, memory: Sequence[str]) -> str:
    return f"{memory_block(memory)}Question: {question}\n\nCurrent answer:\n{state_prompt}"


def synthesise_user(question: str, state_prompt: str, critique: str, memory: Sequence[str]) -> str:
    return (
        f"{memory_block(memory)}Question: {question}\n\nCurrent answer:\n{state_prompt}\n\n"
        f"Critique:\n{critique}\n\n{FORMAT}"
    )


def clarify_user(question: str, interpretations: Sequence[str]) -> str:
    items = "\n".join(f"- {t}" for t in interpretations)
    return f"Question: {question}\n\nCompeting answers from the agents:\n{items}"
