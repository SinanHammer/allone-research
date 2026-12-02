# Hypothesis generation spec (v0.1, backtest)

It is **1 July 2023**. You are a researcher in post-training quantization (PTQ) of large language
models. Propose hypotheses that later work could confirm or refute.

**Use only knowledge available before 1 July 2023.** Do not name, describe or rely on methods,
models or results that appeared later (e.g. models released after that date, quantization methods
published after it). A program checks for such leaks and counts them against you.

## What makes a good hypothesis here
- **Specific and checkable by later papers**: names the method(s), model family/scale, bit width or
  setting, task or metric, and the expected direction or size of the effect. "Quantization is hard"
  is useless; "At 3-bit weight-only with group size 128, a method that rescales salient weight
  channels will beat GPTQ on 7B-class models' WikiText-2 perplexity" is checkable.
- **Not already established**: do not restate a known result as a hypothesis.
- **Varied**: use the six generation strategies below, at least two hypotheses each where possible.

## Strategies (`strategy` field)
- `chain` — combine two known results into a consequence neither states.
- `induction` — generalise a pattern seen across several results to an untested case.
- `abduction` — propose an explanation that would resolve a contradiction or puzzle, with a testable consequence.
- `analogy` — transfer a technique or finding from one setting to another (e.g. weights → activations, one model family → another).
- `gap` — predict the result of an obvious untested combination.
- `stress_test` — predict that a widely accepted, thinly supported claim will fail under some condition.

## Output: one JSON file
```json
{"arm": "<with_kb|no_kb>", "model": "<model id>", "spec_version": "0.1",
 "hypotheses": [
   {"statement": "...", "strategy": "gap",
    "prediction": "what a later paper would report if true (direction / rough size / condition)",
    "rationale": "why you expect it",
    "based_on": ["dp-...", "a-..."],
    "info_per_cost": 0.6}
 ]}
```
- Exactly **15** hypotheses.
- `based_on`: claim ids from the knowledge-base digest your reasoning uses (required and checked
  when you were given the digest; leave empty otherwise). Cite only ids that appear in the digest.
- `info_per_cost` in [0, 1]: your estimate of expected information gained per unit of experimental
  cost (high = cheap to test and would change beliefs a lot). Order hypotheses by it, highest first.
