"""Tests for the actor — parsing + ReAct loop with mocked LLM."""

import unittest
from unittest.mock import patch

from reflexion import actor as actor_mod
from reflexion.actor import Trajectory, _parse_action, _parse_thought, run_actor
from reflexion.memory import ReflectionMemory


class ParseTests(unittest.TestCase):
    def test_parse_action(self):
        self.assertEqual(_parse_action("Action 1: Search[Tokyo]"), ("Search", "Tokyo"))

    def test_parse_action_case_insensitive(self):
        self.assertEqual(_parse_action("action 2: finish[done]"), ("finish", "done"))

    def test_parse_action_none(self):
        self.assertIsNone(_parse_action("no action here"))

    def test_parse_thought(self):
        text = "Thought 1: I should search.\nAction 1: Search[x]"
        self.assertIn("should search", _parse_thought(text))

    def test_parse_thought_last_wins(self):
        text = "Thought 1: first.\nAction 1: Search[x]\nThought 2: second.\nAction 2: Finish[y]"
        self.assertIn("second", _parse_thought(text))


class RunActorTests(unittest.TestCase):
    def _run(self, llm_outputs, memory=None):
        it = iter(llm_outputs)
        with patch.object(actor_mod, "chat", side_effect=lambda *a, **k: next(it)):
            return run_actor("What is X?", memory=memory, model="mock", max_steps=5)

    def test_finishes(self):
        traj = self._run([
            "I should search.\nAction 1: Search[X]",
            "Got it.\nAction 2: Finish[the answer]",
        ])
        self.assertTrue(traj.finished)
        self.assertEqual(traj.answer, "the answer")
        self.assertEqual(len(traj.steps), 2)

    def test_calculate_wired(self):
        traj = self._run([
            "Let me compute.\nAction 1: Calculate[6 * 7]",
            "Done.\nAction 2: Finish[42]",
        ])
        self.assertEqual(traj.steps[0].observation, "42")
        self.assertEqual(traj.answer, "42")

    def test_no_action_errors(self):
        traj = self._run(["I am confused and produce no action."])
        self.assertFalse(traj.finished)
        self.assertIn("no Action", traj.error)

    def test_max_steps(self):
        # Always search, never finish.
        loop = "Thinking.\nAction 1: Search[loop]"
        with patch.object(actor_mod, "chat", side_effect=lambda *a, **k: loop):
            traj = run_actor("Q?", model="mock", max_steps=3)
        self.assertFalse(traj.finished)
        self.assertEqual(len(traj.steps), 3)
        self.assertIn("max_steps", traj.error)

    def test_memory_injected_into_prompt(self):
        """When memory has reflections, they must appear in the actor's prompt."""
        memory = ReflectionMemory()
        memory.add("Next time, search for the specific person, not the movie.")

        captured = {}

        def fake_chat(prompt, *a, **k):
            captured["prompt"] = prompt
            return "Now I know.\nAction 1: Finish[correct]"

        with patch.object(actor_mod, "chat", side_effect=fake_chat):
            run_actor("Who directed it?", memory=memory, model="mock", max_steps=2)

        self.assertIn("specific person", captured["prompt"])
        self.assertIn("attempted this question before", captured["prompt"])

    def test_empty_memory_not_injected(self):
        captured = {}

        def fake_chat(prompt, *a, **k):
            captured["prompt"] = prompt
            return "Action 1: Finish[x]"

        with patch.object(actor_mod, "chat", side_effect=fake_chat):
            run_actor("Q?", memory=ReflectionMemory(), model="mock", max_steps=2)

        self.assertNotIn("attempted this question before", captured["prompt"])


class TrajectoryRenderTests(unittest.TestCase):
    def test_render_includes_steps(self):
        traj = Trajectory()
        from reflexion.actor import Step
        traj.steps = [
            Step(1, "I think", "Search", "Tokyo", "Tokyo is a city."),
            Step(2, "Found it", "Finish", "Japan", "(finished) Japan"),
        ]
        out = traj.render()
        self.assertIn("Thought 1: I think", out)
        self.assertIn("Action 1: Search[Tokyo]", out)
        self.assertIn("Observation 1: Tokyo is a city.", out)
        # Finished observations are omitted from the render.
        self.assertNotIn("(finished)", out)


if __name__ == "__main__":
    unittest.main()
