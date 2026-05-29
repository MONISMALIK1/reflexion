"""Tests for the Reflexion loop — actor and reflector mocked, real evaluator.

These tests verify the paper's core mechanic: a failed trial produces a
reflection that is carried into the next trial's memory, and the loop stops
as soon as the evaluator reports success.
"""

import unittest
from unittest.mock import patch

from reflexion import core as core_mod
from reflexion.actor import Step, Trajectory
from reflexion.core import ReflexionResult, solve


def _traj(answer: str, finished: bool = True) -> Trajectory:
    """Build a minimal finished trajectory returning `answer`."""
    t = Trajectory(answer=answer, finished=finished)
    t.steps = [Step(1, "thinking", "Finish", answer, f"(finished) {answer}")]
    return t


class ReflexionLoopTests(unittest.TestCase):

    def test_success_first_trial_no_reflection(self):
        """Correct on trial 1 → 1 trial, no reflections generated."""
        with patch.object(core_mod, "run_actor", return_value=_traj("Paris")), \
             patch.object(core_mod, "generate_reflection",
                          side_effect=AssertionError("should not reflect")):
            result = solve("Capital of France?", gold="Paris", max_trials=3)

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "Paris")
        self.assertEqual(result.num_trials, 1)
        self.assertEqual(result.reflections, [])

    def test_recovers_on_second_trial(self):
        """Wrong on trial 1, right on trial 2 → reflection carried forward."""
        actor_outputs = iter([_traj("London"), _traj("Paris")])

        with patch.object(core_mod, "run_actor",
                          side_effect=lambda *a, **k: next(actor_outputs)), \
             patch.object(core_mod, "generate_reflection",
                          return_value="I confused the capital; search the country directly."):
            result = solve("Capital of France?", gold="Paris", max_trials=3)

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "Paris")
        self.assertEqual(result.num_trials, 2)
        # Exactly one reflection (after the failed first trial).
        self.assertEqual(len(result.reflections), 1)
        self.assertIn("confused the capital", result.reflections[0])
        # Trial records reflect the per-trial outcome.
        self.assertFalse(result.trials[0].success)
        self.assertTrue(result.trials[1].success)

    def test_all_trials_fail(self):
        """Never correct → success False, last answer returned, N-1 reflections."""
        with patch.object(core_mod, "run_actor", return_value=_traj("Berlin")), \
             patch.object(core_mod, "generate_reflection", return_value="try again differently"):
            result = solve("Capital of France?", gold="Paris", max_trials=3)

        self.assertFalse(result.success)
        self.assertEqual(result.answer, "Berlin")
        self.assertEqual(result.num_trials, 3)
        # Reflection after trial 1 and trial 2, but NOT after the final trial 3.
        self.assertEqual(len(result.reflections), 2)

    def test_no_reflection_after_last_trial(self):
        """The final trial should not waste an LLM call on a reflection."""
        calls = {"n": 0}

        def counting_reflection(*a, **k):
            calls["n"] += 1
            return "reflection"

        with patch.object(core_mod, "run_actor", return_value=_traj("wrong")), \
             patch.object(core_mod, "generate_reflection", side_effect=counting_reflection):
            solve("Q?", gold="right", max_trials=2)

        # 2 trials → only 1 reflection (after trial 1, none after trial 2).
        self.assertEqual(calls["n"], 1)

    def test_memory_grows_across_trials(self):
        """Each failed trial's memory should contain the prior reflections."""
        seen_memory_sizes = []

        def spy_actor(question, memory=None, **k):
            seen_memory_sizes.append(len(memory) if memory else 0)
            return _traj("wrong")

        with patch.object(core_mod, "run_actor", side_effect=spy_actor), \
             patch.object(core_mod, "generate_reflection", return_value="a reflection"):
            solve("Q?", gold="right", max_trials=3)

        # Trial 1 sees 0 reflections, trial 2 sees 1, trial 3 sees 2.
        self.assertEqual(seen_memory_sizes, [0, 1, 2])

    def test_uses_llm_judge_when_no_gold(self):
        """With gold=None the loop must use llm_judge, not exact_match."""
        with patch.object(core_mod, "run_actor", return_value=_traj("some answer")), \
             patch.object(core_mod, "llm_judge", return_value=True) as judge, \
             patch.object(core_mod, "generate_reflection", return_value="r"):
            result = solve("Open question?", gold=None, max_trials=2)

        judge.assert_called_once()
        self.assertTrue(result.success)

    def test_returns_reflexion_result(self):
        with patch.object(core_mod, "run_actor", return_value=_traj("x")), \
             patch.object(core_mod, "generate_reflection", return_value="r"):
            result = solve("Q?", gold="x", max_trials=1)
        self.assertIsInstance(result, ReflexionResult)


if __name__ == "__main__":
    unittest.main()
