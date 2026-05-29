"""Tests for ReflectionMemory — the episodic reflection store."""

import unittest

from reflexion.memory import ReflectionMemory


class ReflectionMemoryTests(unittest.TestCase):
    def test_starts_empty(self):
        m = ReflectionMemory()
        self.assertTrue(m.is_empty())
        self.assertEqual(len(m), 0)
        self.assertEqual(m.format_for_prompt(), "")

    def test_add_one(self):
        m = ReflectionMemory()
        m.add("I searched too broadly.")
        self.assertFalse(m.is_empty())
        self.assertEqual(len(m), 1)

    def test_add_ignores_blank(self):
        m = ReflectionMemory()
        m.add("   ")
        m.add("")
        self.assertTrue(m.is_empty())

    def test_sliding_window(self):
        m = ReflectionMemory(max_reflections=2)
        m.add("first")
        m.add("second")
        m.add("third")
        # Oldest ("first") dropped; keep the 2 most recent.
        self.assertEqual(len(m), 2)
        self.assertEqual(m.reflections, ["second", "third"])

    def test_format_includes_all(self):
        m = ReflectionMemory()
        m.add("reflection A")
        m.add("reflection B")
        out = m.format_for_prompt()
        self.assertIn("Reflection 1: reflection A", out)
        self.assertIn("Reflection 2: reflection B", out)
        self.assertIn("attempted this question before", out)

    def test_clear(self):
        m = ReflectionMemory()
        m.add("something")
        m.clear()
        self.assertTrue(m.is_empty())

    def test_strips_whitespace_on_add(self):
        m = ReflectionMemory()
        m.add("  padded reflection  ")
        self.assertEqual(m.reflections[0], "padded reflection")


if __name__ == "__main__":
    unittest.main()
