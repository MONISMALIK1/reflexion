"""Reflexion: Language Agents with Verbal Reinforcement Learning (Shinn et al., 2023).

Public API:
    solve(question, gold=None, max_trials=3, ...)   # the full Reflexion loop
    run_actor(question, memory=None, ...)           # a single ReAct attempt
    generate_reflection(question, trajectory, ...)  # the self-reflection step
    ReflectionMemory                                # the episodic memory store
    exact_match / llm_judge                         # evaluators
    load_dev(n=None)                                # HotpotQA benchmark loader
"""

from .actor import Step, Trajectory, run_actor
from .core import ReflexionResult, TrialRecord, solve
from .evaluator import exact_match, llm_judge
from .hotpotqa import CACHE_FILE, load_dev
from .llm import DEFAULT_MODEL, chat
from .memory import ReflectionMemory
from .reflect import generate_reflection
from .tools import ToolResult, execute

__all__ = [
    "CACHE_FILE",
    "DEFAULT_MODEL",
    "ReflectionMemory",
    "ReflexionResult",
    "Step",
    "ToolResult",
    "Trajectory",
    "TrialRecord",
    "chat",
    "exact_match",
    "execute",
    "generate_reflection",
    "llm_judge",
    "load_dev",
    "run_actor",
    "solve",
]
