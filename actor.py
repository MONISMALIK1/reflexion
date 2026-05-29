"""The Actor: a ReAct-style Thought/Action/Observation loop.

This is the component that actually attempts the task. It is almost
identical to a plain ReAct agent, with one crucial addition: it accepts a
ReflectionMemory and injects past reflections into its prompt so it can
learn from earlier failed trials.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import chat
from .memory import ReflectionMemory
from .prompts import ACTOR_PROMPT
from .tools import ToolResult, execute

# ---------------------------------------------------------------------------
# Trajectory types
# ---------------------------------------------------------------------------

@dataclass
class Step:
    step_num: int
    thought: str
    action_name: str
    action_input: str
    observation: str


@dataclass
class Trajectory:
    answer: str = ""
    steps: list[Step] = field(default_factory=list)
    finished: bool = False        # True = Finish[] called; False = hit max_steps
    error: str = ""

    def render(self) -> str:
        """Render the trajectory as text for the reflection prompt."""
        lines: list[str] = []
        for s in self.steps:
            lines.append(f"Thought {s.step_num}: {s.thought}")
            lines.append(f"Action {s.step_num}: {s.action_name}[{s.action_input}]")
            if not s.observation.startswith("(finished)"):
                lines.append(f"Observation {s.step_num}: {s.observation}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

_ACTION_RE = re.compile(r"Action\s*\d*\s*:\s*(\w+)\[([^\]]*)\]", re.IGNORECASE)
_THOUGHT_RE = re.compile(r"Thought\s*\d*\s*:\s*(.*?)(?=\nAction|\Z)", re.IGNORECASE | re.DOTALL)


def _parse_action(text: str) -> tuple[str, str] | None:
    m = _ACTION_RE.search(text)
    return (m.group(1), m.group(2)) if m else None


def _parse_thought(text: str) -> str:
    matches = _THOUGHT_RE.findall(text)
    return matches[-1].strip() if matches else text.strip()


# ---------------------------------------------------------------------------
# Actor loop
# ---------------------------------------------------------------------------

def run_actor(
    question: str,
    memory: ReflectionMemory | None = None,
    model: str | None = None,
    max_steps: int = 7,
    temperature: float = 0.0,
    max_tokens: int = 256,
    verbose: bool = False,
) -> Trajectory:
    """Run one ReAct attempt at `question`, optionally guided by `memory`."""

    reflections_block = memory.format_for_prompt() if memory else ""
    # Keep a blank line around the block so the prompt reads cleanly whether
    # or not reflections are present.
    if reflections_block:
        reflections_block = "\n" + reflections_block + "\n"

    context = ACTOR_PROMPT.format(reflections=reflections_block, question=question)
    steps: list[Step] = []

    for step_num in range(1, max_steps + 1):
        stop_seqs = [f"\nObservation {step_num}:", "\nObservation:"]
        llm_out = chat(
            context, model=model, temperature=temperature,
            max_tokens=max_tokens, stop=stop_seqs,
        )

        if verbose:
            print(f"    [step {step_num}] {llm_out}")

        thought = _parse_thought(llm_out)
        parsed = _parse_action(llm_out)

        if parsed is None:
            return Trajectory(
                answer=thought, steps=steps, finished=False,
                error=f"Step {step_num}: no Action found.",
            )

        action_name, action_input = parsed
        result: ToolResult = execute(action_name, action_input)

        steps.append(Step(
            step_num=step_num,
            thought=thought,
            action_name=action_name,
            action_input=action_input,
            observation=result.observation if not result.done else f"(finished) {result.answer}",
        ))

        if result.done:
            return Trajectory(answer=result.answer, steps=steps, finished=True)

        context += (
            f"{llm_out.rstrip()}\n"
            f"Observation {step_num}: {result.observation}\n"
            f"Thought {step_num + 1}:"
        )

    return Trajectory(
        answer="", steps=steps, finished=False,
        error=f"Reached max_steps={max_steps} without Finish[].",
    )
