"""HotpotQA dataset loader (benchmark used in the Reflexion paper).

Downloads and caches the dev-distractor split. The verifier lives in
evaluator.exact_match (SQuAD-style normalised match).
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

DATA_URL = "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"

CACHE_DIR = Path(
    os.environ.get("REFLEXION_DATA_DIR", str(Path.home() / ".cache" / "reflexion"))
)
CACHE_FILE = CACHE_DIR / "hotpotqa_dev_distractor.json"


def _download() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading HotpotQA dev-distractor split (~52 MB) …", flush=True)
    urllib.request.urlretrieve(DATA_URL, CACHE_FILE)
    print(f"Saved to {CACHE_FILE}", flush=True)


def load_dev(n: int | None = None) -> list[dict]:
    """Load HotpotQA dev examples as [{question, answer, type}]."""
    if not CACHE_FILE.exists():
        _download()
    with CACHE_FILE.open(encoding="utf-8") as f:
        raw = json.load(f)

    out: list[dict] = []
    for item in raw:
        q = item.get("question", "").strip()
        a = item.get("answer", "").strip()
        if not q or not a:
            continue
        out.append({"question": q, "answer": a, "type": item.get("type", "")})
        if n is not None and len(out) >= n:
            break
    return out
