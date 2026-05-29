"""Prompts for Reflexion on HotpotQA-style questions.

Two prompts:
  ACTOR_PROMPT      — a ReAct-style few-shot prompt (Thought/Action/Observation),
                      with a slot for injected reflections from memory.
  REFLECTION_PROMPT — asks the model to diagnose why the last trial failed and
                      write a concise plan to avoid the same mistake.

Both follow the format in Shinn et al. 2023 (https://arxiv.org/abs/2303.11366),
Appendix, building on the ReAct prompt from Yao et al. 2022.
"""

# ---------------------------------------------------------------------------
# Actor prompt (ReAct loop, with a {reflections} slot)
# ---------------------------------------------------------------------------

ACTOR_PROMPT = """\
Solve the question by interleaving Thought, Action, and Observation steps.
Available actions:
  Search[entity]      — look up the Wikipedia article for entity
  Lookup[keyword]     — find next sentence in current article containing keyword
  Calculate[expr]     — evaluate a math expression (e.g. 3 * (14 + 2))
  Finish[answer]      — return the final answer and stop

Here are some examples:

Question: What is the elevation range for the area that the eastern sector of the Colorado orogeny extends into?
Thought 1: I need to search Colorado orogeny, find the area the eastern sector extends into, then find its elevation range.
Action 1: Search[Colorado orogeny]
Observation 1: The Colorado orogeny was an episode of mountain building in Colorado and surrounding areas.
Thought 2: It does not mention the eastern sector. I need to look up eastern sector.
Action 2: Lookup[eastern sector]
Observation 2: The eastern sector extends into the High Plains and is called the Central Plains orogeny.
Thought 3: The eastern sector extends into the High Plains. I need to search High Plains and find its elevation range.
Action 3: Search[High Plains]
Observation 3: The High Plains are a subregion of the Great Plains, with an elevation range of 1,800 to 7,000 ft.
Thought 4: The elevation range of the High Plains is 1,800 to 7,000 ft.
Action 4: Finish[1,800 to 7,000 ft]

Question: Musician and satirist Allie Goertz wrote a song about the "The Simpsons" character Milhouse, who was named after who?
Thought 1: The question asks who Milhouse was named after. I need to search Milhouse.
Action 1: Search[Milhouse]
Observation 1: Milhouse Mussolini Van Houten is a recurring character in The Simpsons, voiced by Pamela Hayden and created by Matt Groening.
Thought 2: It does not say who Milhouse was named after. I'll look up "named after".
Action 2: Lookup[named after]
Observation 2: Milhouse was named after U.S. president Richard Nixon, whose middle name was Milhous.
Thought 3: Milhouse was named after Richard Nixon.
Action 3: Finish[Richard Nixon]
{reflections}
Question: {question}
Thought 1:"""


# ---------------------------------------------------------------------------
# Reflection prompt
# ---------------------------------------------------------------------------

REFLECTION_PROMPT = """\
You are an advanced reasoning agent that can improve based on self-reflection.
You will be given a previous reasoning trial in which you were given access to
tools and a question to answer. You were UNSUCCESSFUL in answering the question
either because you guessed the wrong answer with Finish[<answer>], or there is a
phrasing discrepancy with your provided answer and the correct answer, or you
used up your allowed steps.

Diagnose a possible reason for the failure and devise a new, concise, high-level
plan that aims to mitigate the same failure. Use complete sentences and keep the
reflection under three sentences.

Previous trial:
Question: {question}
{trajectory}

The correct answer was: {gold}

Reflection:"""
