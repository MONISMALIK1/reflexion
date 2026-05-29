"""CLI for reflexion.

Usage:
    # Solve a question with up to 3 self-reflection trials
    python -m reflexion "What year was the director of Inception born?"

    # Provide the gold answer so exact-match decides success (best for demos)
    python -m reflexion "Who wrote Hamlet?" --gold "William Shakespeare"

    # Show every trial, step, and reflection as it happens
    python -m reflexion "..." --verbose

    # Tune the loop
    python -m reflexion "..." --trials 5 --steps 8

    # Benchmark on HotpotQA: compare trial-1 (ReAct) vs final (Reflexion) accuracy
    python -m reflexion --bench --num 20 --trials 3

    # Download the dataset only
    python -m reflexion --download
"""

from __future__ import annotations

import argparse
import sys
import time

from .core import solve
from .hotpotqa import CACHE_FILE, load_dev
from .llm import DEFAULT_MODEL


def _bench(args, model: str) -> int:
    problems = load_dev(n=args.num)
    if not problems:
        print("No HotpotQA problems loaded.", file=sys.stderr)
        return 2

    # Track accuracy after trial 1 (=plain ReAct) and after all trials (=Reflexion).
    react_correct = 0       # solved on the very first trial
    reflexion_correct = 0   # solved within max_trials
    total_secs = 0.0

    for i, p in enumerate(problems, 1):
        t0 = time.monotonic()
        result = solve(
            p["question"], gold=p["answer"],
            max_trials=args.trials, max_steps=args.steps, model=model,
        )
        secs = time.monotonic() - t0
        total_secs += secs

        solved_trial1 = bool(result.trials) and result.trials[0].success
        react_correct += int(solved_trial1)
        reflexion_correct += int(result.success)

        mark = "OK" if result.success else "--"
        gained = " (recovered by reflection)" if result.success and not solved_trial1 else ""
        print(
            f"[{i:3d}/{len(problems)}] {mark}  trials={result.num_trials}  "
            f"pred={result.answer!r:<28s} gold={p['answer']!r:<20s} "
            f"{secs:5.1f}s{gained}",
            flush=True,
        )

    n = len(problems)
    print("\n" + "=" * 72)
    print(f"HotpotQA — {n} problems, model={model}, max_trials={args.trials}")
    print("=" * 72)
    print(f"  Trial-1 only (ReAct):   {react_correct}/{n} = {react_correct / n * 100:5.1f}%")
    print(f"  After reflection (Reflexion): {reflexion_correct}/{n} = {reflexion_correct / n * 100:5.1f}%")
    print(f"  Net gain from reflection:     +{reflexion_correct - react_correct} problems")
    print(f"  Avg time: {total_secs / n:.1f}s / problem")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        prog="reflexion",
        description="Reflexion: Verbal Reinforcement Learning (Shinn et al., 2023).",
    )
    p.add_argument("question", nargs="?", help="The question to answer.")
    p.add_argument("--gold", default=None, help="Gold answer (enables exact-match success check).")
    p.add_argument("--trials", type=int, default=3, help="Max self-reflection trials (default: 3).")
    p.add_argument("--steps", type=int, default=7, help="Max ReAct steps per trial (default: 7).")
    p.add_argument("--model", default=None, help=f"Model slug (default: {DEFAULT_MODEL}).")
    p.add_argument("--verbose", "-v", action="store_true", help="Print every trial/step/reflection.")

    p.add_argument("--bench", action="store_true", help="Benchmark on HotpotQA dev split.")
    p.add_argument("--num", type=int, default=20, help="Bench: number of problems (default: 20).")
    p.add_argument("--download", action="store_true", help="Download HotpotQA data and exit.")
    args = p.parse_args()

    if args.download:
        load_dev()
        print(f"Cached HotpotQA to {CACHE_FILE}", file=sys.stderr)
        return 0

    if args.bench:
        return _bench(args, args.model or DEFAULT_MODEL)

    if not args.question:
        p.error("provide a question, or use --bench / --download")

    print(f"\nQuestion: {args.question}", file=sys.stderr)
    print(f"Model: {args.model or DEFAULT_MODEL}  max_trials={args.trials}\n",
          file=sys.stderr, flush=True)

    result = solve(
        args.question, gold=args.gold,
        max_trials=args.trials, max_steps=args.steps,
        model=args.model, verbose=args.verbose,
    )

    print("\n" + "=" * 60)
    print(f"Answer: {result.answer}")
    print(f"Success: {result.success}   (took {result.num_trials} trial(s))")

    if result.reflections:
        print("\nReflections accumulated:")
        for i, r in enumerate(result.reflections, 1):
            print(f"  {i}. {r}")

    if not args.verbose and len(result.trials) > 1:
        print("\nPer-trial summary:")
        for t in result.trials:
            mark = "OK" if t.success else "--"
            print(f"  Trial {t.trial}: {mark}  answer={t.answer!r}  ({t.steps} steps)")

    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
