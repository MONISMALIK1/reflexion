"""Tests for the actor's tools — calculator, dispatch, and lookup.

All offline: the safe calculator and the dispatch logic need no network, and
the Wikipedia paths are exercised only through their input guards or with the
network functions patched out.
"""

import unittest
from unittest.mock import patch

from reflexion import tools as tools_mod
from reflexion.tools import ToolResult, execute


class CalculatorTests(unittest.TestCase):
    def test_basic_arithmetic(self):
        self.assertEqual(tools_mod._calculate("6 * 7"), "42")

    def test_operator_precedence(self):
        self.assertEqual(tools_mod._calculate("2 + 3 * 4"), "14")

    def test_float_result_formatted(self):
        self.assertEqual(tools_mod._calculate("10 / 4"), "2.5")

    def test_strips_trailing_equals_and_commas(self):
        self.assertEqual(tools_mod._calculate("1,000 + 1 ="), "1001")

    def test_functions_and_constants(self):
        self.assertEqual(tools_mod._calculate("sqrt(16)"), "4")
        self.assertEqual(tools_mod._calculate("abs(-5)"), "5")
        self.assertEqual(tools_mod._calculate("round(3.14159, 2)"), "3.14")

    def test_power_and_unary(self):
        self.assertEqual(tools_mod._calculate("2 ** 10"), "1024")
        self.assertEqual(tools_mod._calculate("-3 + 5"), "2")

    # --- safety: the whitelist must reject anything dangerous ---
    def test_blocks_import(self):
        self.assertTrue(tools_mod._calculate("__import__('os')").startswith("Error"))

    def test_blocks_arbitrary_call(self):
        self.assertTrue(tools_mod._calculate("open('/etc/passwd')").startswith("Error"))

    def test_blocks_attribute_access(self):
        self.assertTrue(tools_mod._calculate("(1).__class__").startswith("Error"))

    def test_blocks_string_constant(self):
        self.assertTrue(tools_mod._calculate("'a' * 3").startswith("Error"))

    def test_blocks_unknown_name(self):
        self.assertTrue(tools_mod._calculate("foo + 1").startswith("Error"))


class DispatchTests(unittest.TestCase):
    def test_calculate_routes_through_execute(self):
        result = execute("Calculate", "6 * 7")
        self.assertIsInstance(result, ToolResult)
        self.assertEqual(result.observation, "42")
        self.assertFalse(result.done)

    def test_finish_sets_done_and_answer(self):
        result = execute("Finish", "the answer")
        self.assertTrue(result.done)
        self.assertEqual(result.answer, "the answer")

    def test_tool_name_is_case_insensitive(self):
        self.assertEqual(execute("CALCULATE", "1 + 1").observation, "2")

    def test_empty_search_guarded(self):
        # Must NOT hit the network — the guard short-circuits.
        with patch.object(tools_mod, "_wiki_search",
                          side_effect=AssertionError("network should not be called")):
            result = execute("Search", "   ")
        self.assertIn("non-empty", result.observation)

    def test_empty_calculate_guarded(self):
        result = execute("Calculate", "")
        self.assertIn("non-empty", result.observation)

    def test_unknown_tool_lists_valid_tools(self):
        result = execute("Teleport", "anywhere")
        self.assertIn("Unknown tool", result.observation)
        for name in ("Search", "Lookup", "Calculate", "Finish"):
            self.assertIn(name, result.observation)

    def test_search_dispatch_wires_to_wiki(self):
        with patch.object(tools_mod, "_wiki_search", return_value="WIKI") as ws:
            result = execute("Search", "Tokyo")
        ws.assert_called_once_with("Tokyo")
        self.assertEqual(result.observation, "WIKI")


class LookupTests(unittest.TestCase):
    def setUp(self):
        # Reset module-level Search/Lookup state before each test.
        tools_mod._last_search_sentences = []
        tools_mod._lookup_index = 0

    def test_lookup_without_prior_search(self):
        self.assertIn("No previous Search", tools_mod._wiki_lookup("anything"))

    def test_lookup_finds_next_matching_sentence(self):
        tools_mod._last_search_sentences = [
            "Tokyo is the capital of Japan.",
            "It is the most populous metropolitan area in the world.",
            "Tokyo hosted the Olympics in 2021.",
        ]
        first = tools_mod._wiki_lookup("Tokyo")
        self.assertIn("capital of Japan", first)
        # Lookup advances: the next "Tokyo" match is the Olympics sentence.
        second = tools_mod._wiki_lookup("Tokyo")
        self.assertIn("Olympics", second)

    def test_lookup_exhausted(self):
        tools_mod._last_search_sentences = ["A sentence about cats."]
        tools_mod._wiki_lookup("cats")
        self.assertIn("No (more) results", tools_mod._wiki_lookup("cats"))


if __name__ == "__main__":
    unittest.main()
