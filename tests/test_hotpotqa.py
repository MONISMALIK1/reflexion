"""Tests for the HotpotQA loader — offline, no network."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_tmp = Path(tempfile.mkdtemp())
os.environ["REFLEXION_DATA_DIR"] = str(_tmp)

import importlib
from reflexion import hotpotqa
importlib.reload(hotpotqa)


class LoadDevTests(unittest.TestCase):
    _SAMPLE = [
        {"question": "Who painted the Mona Lisa?", "answer": "Leonardo da Vinci", "type": "bridge"},
        {"question": "Which is bigger, the Sun or the Moon?", "answer": "the Sun", "type": "comparison"},
        {"question": "", "answer": "drop empty q", "type": "bridge"},
        {"question": "missing answer", "answer": "", "type": "bridge"},
    ]

    def setUp(self):
        hotpotqa.CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        hotpotqa.CACHE_FILE.write_text(json.dumps(self._SAMPLE))

    def tearDown(self):
        if hotpotqa.CACHE_FILE.exists():
            hotpotqa.CACHE_FILE.unlink()

    def test_loads_valid(self):
        data = hotpotqa.load_dev()
        self.assertEqual(len(data), 2)

    def test_skips_empty(self):
        data = hotpotqa.load_dev()
        for d in data:
            self.assertTrue(d["question"])
            self.assertTrue(d["answer"])

    def test_n_cap(self):
        self.assertEqual(len(hotpotqa.load_dev(n=1)), 1)

    def test_keys(self):
        for d in hotpotqa.load_dev():
            self.assertEqual(set(d), {"question", "answer", "type"})

    def test_download_when_missing(self):
        if hotpotqa.CACHE_FILE.exists():
            hotpotqa.CACHE_FILE.unlink()
        with patch.object(hotpotqa, "_download", side_effect=lambda: None) as dl:
            try:
                hotpotqa.load_dev()
            except Exception:
                pass
            dl.assert_called_once()


if __name__ == "__main__":
    unittest.main()
