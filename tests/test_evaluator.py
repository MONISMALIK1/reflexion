"""Tests for the evaluator — exact_match (offline) + llm_judge (mocked)."""

import unittest
from unittest.mock import patch

from reflexion import evaluator
from reflexion.evaluator import exact_match


class ExactMatchTests(unittest.TestCase):
    def test_identical(self):
        self.assertTrue(exact_match("Paris", "Paris"))

    def test_case_insensitive(self):
        self.assertTrue(exact_match("paris", "PARIS"))

    def test_strips_articles(self):
        self.assertTrue(exact_match("the Eiffel Tower", "Eiffel Tower"))
        self.assertTrue(exact_match("a cat", "cat"))
        self.assertTrue(exact_match("an apple", "apple"))

    def test_strips_punctuation(self):
        self.assertTrue(exact_match("Neil Armstrong.", "Neil Armstrong"))
        self.assertTrue(exact_match("Yes!", "yes"))

    def test_whitespace_normalised(self):
        self.assertTrue(exact_match("  William   Shakespeare ", "William Shakespeare"))

    def test_mismatch(self):
        self.assertFalse(exact_match("London", "Paris"))

    def test_none(self):
        self.assertFalse(exact_match(None, "Paris"))

    def test_empty(self):
        self.assertFalse(exact_match("", "Paris"))


class LlmJudgeTests(unittest.TestCase):
    def test_correct_verdict(self):
        with patch.object(evaluator, "chat", return_value="CORRECT"):
            self.assertTrue(evaluator.llm_judge("Q?", "an answer"))

    def test_incorrect_verdict(self):
        with patch.object(evaluator, "chat", return_value="INCORRECT"):
            self.assertFalse(evaluator.llm_judge("Q?", "an answer"))

    def test_verdict_with_extra_text(self):
        with patch.object(evaluator, "chat", return_value="CORRECT - it matches"):
            self.assertTrue(evaluator.llm_judge("Q?", "an answer"))

    def test_empty_answer_short_circuits(self):
        # Should return False WITHOUT calling the LLM.
        with patch.object(evaluator, "chat", side_effect=AssertionError("should not be called")):
            self.assertFalse(evaluator.llm_judge("Q?", "   "))


if __name__ == "__main__":
    unittest.main()
