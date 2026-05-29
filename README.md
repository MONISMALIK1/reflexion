# Reflexion

[![tests](https://github.com/MONISMALIK1/reflexion/actions/workflows/test.yml/badge.svg)](https://github.com/MONISMALIK1/reflexion/actions/workflows/test.yml)

A from-scratch, dependency-free implementation of **Reflexion: Language Agents
with Verbal Reinforcement Learning** (Shinn et al., NeurIPS 2023 —
[arXiv:2303.11366](https://arxiv.org/abs/2303.11366)).

Reflexion gives a language agent a way to learn from its own mistakes **without
any weight updates**. Instead of gradient descent, the agent reinforces itself
*in words*: it attempts a task, an evaluator judges the outcome, and on failure a
self-reflection model writes a short note about what went wrong. That note is
carried into the next attempt's memory. Over a few trials, the agent talks itself
into the right answer.

```
            ┌──────────────────────────────────────────────┐
            │                                                │
            ▼                                                │
   ┌─────────────────┐   trajectory   ┌───────────────┐     │ reflection
   │  Actor (ReAct)  │───────────────▶│   Evaluator   │     │ (verbal feedback)
   │ Thought/Action/ │                │ exact_match / │     │
   │  Observation    │                │   llm_judge   │     │
   └─────────────────┘                └───────┬───────┘     │
            ▲                                  │             │
            │ memory (reflections)        fail │             │
            │                                  ▼             │
            │                          ┌───────────────┐     │
            └──────────────────────────│  Self-Reflect │─────┘
                                        └───────────────┘
                                          (skipped on success
                                           or final trial)
```

## Why it matters

The same actor that gets a question wrong on trial 1 often gets it right on
trial 2 — not because the model changed, but because the failed trajectory plus a
one-line reflection ("I searched for the movie instead of the director") becomes
context that steers the next attempt. `--bench` measures exactly this: trial-1
accuracy (plain ReAct) versus final accuracy (Reflexion) on HotpotQA.

## The four components (paper §2)

| Component        | This repo            | Role                                                        |
|------------------|----------------------|-------------------------------------------------------------|
| **Actor**        | `actor.py`           | A ReAct loop (Thought → Action → Observation) over tools.   |
| **Evaluator**    | `evaluator.py`       | Binary reward: `exact_match` (gold) or `llm_judge` (open).  |
| **Self-Reflection** | `reflect.py`      | Turns a failed trajectory into verbal feedback.             |
| **Memory**       | `memory.py`          | Episodic store of reflections (sliding window).             |

The loop that wires them together lives in `core.py` (`solve`).

## Install

Zero third-party dependencies — pure Python standard library plus an OpenRouter
HTTP call. Requires Python ≥ 3.11.

```bash
git clone https://github.com/MONISMALIK1/reflexion.git
cd reflexion
export OPENROUTER_API_KEY="sk-or-..."   # get one at https://openrouter.ai/keys
```

> **Never hard-code your key.** It is read only from the `OPENROUTER_API_KEY`
> environment variable. The default model is the free `openai/gpt-oss-120b:free`
> (override with `REFLEXION_MODEL` or `--model`).

## Usage

```bash
# Solve a question (up to 3 self-reflection trials by default)
python -m reflexion "What year was the director of Inception born?"

# Provide the gold answer so exact-match decides success (best for demos)
python -m reflexion "Who wrote Hamlet?" --gold "William Shakespeare"

# Watch every trial, step, and reflection as it happens
python -m reflexion "..." --verbose

# Tune the loop
python -m reflexion "..." --trials 5 --steps 8

# Benchmark: trial-1 (ReAct) vs final (Reflexion) accuracy on HotpotQA
python -m reflexion --bench --num 20 --trials 3
```

As a library:

```python
from reflexion import solve

result = solve("Who wrote Hamlet?", gold="William Shakespeare", max_trials=3)
print(result.answer, result.success, result.num_trials)
print(result.reflections)   # the verbal feedback accumulated across trials
```

## How a trial works

1. **Act.** `run_actor` runs a ReAct loop. The agent thinks, then takes an
   action — `Search[...]`, `Lookup[...]`, `Calculate[...]`, or `Finish[...]`.
   Search/Lookup hit Wikipedia's free MediaWiki API; Calculate is a safe
   AST-evaluated arithmetic engine. Any reflections in memory are injected into
   the prompt up front.
2. **Evaluate.** The finished answer is scored. With a gold answer we use
   SQuAD-style normalised exact match; without one we ask an LLM judge for a
   `CORRECT`/`INCORRECT` verdict.
3. **Reflect (only on failure, only if trials remain).** The failed trajectory
   and the question are handed to the self-reflection model, which writes a short
   note. It is appended to `ReflectionMemory` (a sliding window, default 3) and
   the loop tries again. The final trial never reflects — that would waste an LLM
   call no one reads.

## Tests

The suite is fully offline: the LLM and Wikipedia calls are mocked, so the
paper's mechanic is verified without a network or an API key.

```bash
# Run from the parent directory so `reflexion/` is importable
cd ..
python -m unittest discover -s reflexion/tests -t . -v
```

Key behaviours under test (`tests/test_core.py`):

- success on trial 1 produces **no** reflection;
- a wrong trial 1 followed by a right trial 2 carries exactly one reflection
  forward;
- memory grows `[0, 1, 2]` reflections across three trials;
- the final trial never triggers a reflection;
- `gold=None` routes success checking through `llm_judge`, not `exact_match`.

## Layout

```
reflexion/
├── actor.py        # ReAct loop: parse + Thought/Action/Observation
├── evaluator.py    # exact_match + llm_judge
├── reflect.py      # generate_reflection (verbal feedback)
├── memory.py       # ReflectionMemory (sliding window)
├── core.py         # solve() — the Reflexion trial loop
├── prompts.py      # ReAct + reflection prompt templates
├── tools.py        # Search / Lookup / Calculate / Finish
├── llm.py          # OpenRouter HTTP wrapper (stdlib only)
├── hotpotqa.py     # HotpotQA dev-distractor loader
├── __main__.py     # CLI (solve + --bench)
└── tests/          # offline unit tests (LLM + tools mocked)
```

## Citation

```bibtex
@inproceedings{shinn2023reflexion,
  title     = {Reflexion: Language Agents with Verbal Reinforcement Learning},
  author    = {Shinn, Noah and Cassano, Federico and Berman, Edward and
               Gopinath, Ashwin and Narasimhan, Karthik and Yao, Shunyu},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2023}
}
```

## License

MIT — see [LICENSE](LICENSE).
