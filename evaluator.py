"""Evaluator: decides whether an actor trajectory succeeded.

Reflexion needs a binary (or scalar) reward signal to decide whether to
reflect-and-retry or stop. Two evaluators are provided:

  exact_match  — deterministic, used when a gold answer is available
                 (HotpotQA / SQuAD-style normalised exact match).
  llm_judge    — heuristic self-evaluation when no gold answer exists:
                 the model is asked whether its own answer fully and
                 correctly addresses the question.

The paper uses an exact-match / environment reward where possible, and an
LLM-based heuristic where ground truth is unavailable.
"""

from __future__ import annotations

import re
import string

from .llm import chat


# ---------------------------------------------------------------------------
# Normalised exact match (HotpotQA / SQuAD metric)
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(predicted: str | None, gold: str) -> bool:
    """True iff predicted == gold after SQuAD-style normalisation."""
    if predicted is None:
        return False
    return _normalise(predicted) == _normalise(gold)


# ---------------------------------------------------------------------------
# LLM self-evaluation (no gold answer)
# ---------------------------------------------------------------------------

_JUDGE_PROMPT = """\
You are evaluating whether an answer correctly and completely addresses a question.
Reply with exactly one word: CORRECT or INCORRECT.

Question: {question}
Proposed answer: {answer}

Verdict:"""


def llm_judge(question: str, answer: str, model: str | None = None) -> bool:
    """Ask the model whether `answer` correctly addresses `question`."""
    if not answer.strip():
        return False
    verdict = chat(
        _JUDGE_PROMPT.format(question=question, answer=answer),
        model=model, temperature=0.0, max_tokens=8,
    )
    return verdict.strip().upper().startswith("CORRECT")
