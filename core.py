"""The Reflexion loop: try → evaluate → reflect → retry.

Reference: Shinn et al. 2023, "Reflexion: Language Agents with Verbal
Reinforcement Learning", https://arxiv.org/abs/2303.11366

Algorithm
---------
    memory = empty
    for trial in 1..max_trials:
        trajectory = Actor(question, memory)          # ReAct attempt
        success    = Evaluator(trajectory, gold)      # binary reward
        if success:
            return SUCCESS
        reflection = SelfReflect(question, trajectory) # verbal feedback
        memory.add(reflection)                         # remember for next trial
    return FAILURE

The only thing that changes between trials is `memory` — the agent's weights
are never touched. Improvement comes purely from the reflections accumulated
in context.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .actor import Trajectory, run_actor
from .evaluator import exact_match, llm_judge
from .memory import ReflectionMemory
from .reflect import generate_reflection


@dataclass
class TrialRecord:
    trial: int
    answer: str
    success: bool
    reflection: str = ""        # reflection generated AFTER this trial (if failed)
    steps: int = 0


@dataclass
class ReflexionResult:
    answer: str
    success: bool
    trials: list[TrialRecord] = field(default_factory=list)
    reflections: list[str] = field(default_factory=list)

    @property
    def num_trials(self) -> int:
        return len(self.trials)


def solve(
    question: str,
    gold: str | None = None,
    max_trials: int = 3,
    max_steps: int = 7,
    model: str | None = None,
    max_reflections: int = 3,
    temperature: float = 0.0,
    verbose: bool = False,
) -> ReflexionResult:
    """Run the Reflexion loop on `question`.

    Args:
        question:        the task to solve
        gold:            ground-truth answer. If given, exact-match is used as
                         the evaluator; if None, an LLM self-judge is used.
        max_trials:      maximum attempts before giving up
        max_steps:       max ReAct steps per attempt
        max_reflections: sliding-window size of the reflection memory

    Returns a ReflexionResult.
    """
    memory = ReflectionMemory(max_reflections=max_reflections)
    trials: list[TrialRecord] = []

    for trial in range(1, max_trials + 1):
        if verbose:
            print(f"\n=== Trial {trial}/{max_trials} "
                  f"(memory: {len(memory)} reflection(s)) ===")

        # --- Actor attempt ---
        traj: Trajectory = run_actor(
            question, memory=memory, model=model,
            max_steps=max_steps, temperature=temperature, verbose=verbose,
        )

        # --- Evaluate ---
        if gold is not None:
            success = exact_match(traj.answer if traj.finished else None, gold)
        else:
            success = traj.finished and llm_judge(question, traj.answer, model=model)

        record = TrialRecord(
            trial=trial,
            answer=traj.answer,
            success=success,
            steps=len(traj.steps),
        )

        if verbose:
            mark = "SUCCESS" if success else "FAILED"
            print(f"  -> {mark}: answer={traj.answer!r}")

        if success:
            trials.append(record)
            return ReflexionResult(
                answer=traj.answer,
                success=True,
                trials=trials,
                reflections=list(memory.reflections),
            )

        # --- Reflect (only if we have trials left) ---
        if trial < max_trials:
            reflection = generate_reflection(
                question, traj, gold=gold, model=model,
            )
            memory.add(reflection)
            record.reflection = reflection
            if verbose:
                print(f"  Reflection: {reflection}")

        trials.append(record)

    # Exhausted all trials without success — return the last answer.
    last_answer = trials[-1].answer if trials else ""
    return ReflexionResult(
        answer=last_answer,
        success=False,
        trials=trials,
        reflections=list(memory.reflections),
    )
