"""Self-reflection generator.

Given a failed trajectory, ask the LLM to diagnose *why* it failed and write
a short, actionable plan. The resulting text is stored in ReflectionMemory and
injected into the actor's next attempt.

This is the "verbal reinforcement" step: a sparse reward (the trial failed) is
converted into dense, natural-language feedback the agent can act on.
"""

from __future__ import annotations

from .actor import Trajectory
from .llm import chat
from .prompts import REFLECTION_PROMPT


def generate_reflection(
    question: str,
    trajectory: Trajectory,
    gold: str | None = None,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 256,
) -> str:
    """Produce a verbal self-reflection for a failed trial.

    `gold` is shown to the reflector when available (it improves the quality of
    the diagnosis). When unknown, a neutral placeholder is used so the model
    still reasons about plausible failure modes.
    """
    gold_text = gold if gold else "(not provided — infer the most likely correct answer)"
    prompt = REFLECTION_PROMPT.format(
        question=question,
        trajectory=trajectory.render(),
        gold=gold_text,
    )
    reflection = chat(prompt, model=model, temperature=temperature, max_tokens=max_tokens)
    return reflection.strip()
