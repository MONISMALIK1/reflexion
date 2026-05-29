"""Episodic reflection memory — the core of Reflexion.

In Reflexion (Shinn et al., 2023), the agent does NOT update its weights.
Instead, after each failed trial it writes a verbal *self-reflection* and
stores it in memory. On the next trial, the stored reflections are placed
back into the actor's context so it can avoid repeating the same mistakes.

This is "verbal reinforcement learning": the reward signal (success/failure)
is turned into natural-language feedback rather than a gradient.

The paper uses a sliding window of the most recent reflections (default 3)
to keep the context bounded.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ReflectionMemory:
    """A bounded, ordered store of verbal self-reflections."""

    max_reflections: int = 3
    reflections: list[str] = field(default_factory=list)

    def add(self, reflection: str) -> None:
        """Append a reflection, keeping only the most recent `max_reflections`."""
        reflection = reflection.strip()
        if not reflection:
            return
        self.reflections.append(reflection)
        # Sliding window: drop the oldest when over capacity.
        if len(self.reflections) > self.max_reflections:
            self.reflections = self.reflections[-self.max_reflections:]

    def is_empty(self) -> bool:
        return not self.reflections

    def clear(self) -> None:
        self.reflections.clear()

    def format_for_prompt(self) -> str:
        """Render the reflections as a block to inject into the actor prompt.

        Returns an empty string when there are no reflections, so the actor
        prompt is unchanged on the very first trial.
        """
        if not self.reflections:
            return ""
        lines = [
            "You have attempted this question before and failed. "
            "The following reflections diagnose what went wrong and how to "
            "avoid the same mistake. Use them to do better this time:",
        ]
        for i, r in enumerate(self.reflections, 1):
            lines.append(f"Reflection {i}: {r}")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self.reflections)
