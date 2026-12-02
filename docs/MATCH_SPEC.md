# Claim matching spec (v0.1)

You judge pairs of text claims (empirical findings and mechanism explanations) extracted from
LLM-quantization papers. Your labels decide whether two claims are merged into one (which makes
them count as independent confirmations when they come from different papers) or linked by a
relation. A wrong `same` inflates confidence; a wrong `contradicts` creates a false conflict.
**When unsure, choose `related`.**

## Input
`pairs.jsonl`, one pair per line: `pair_id`, and for `a` and `b`: `claim_id`, `paper`,
`granularity`, `statement`, `quote` (verbatim source sentence), `conditions`.

## Labels
- `same` — the same proposition: same subject, same direction/claim, same scope and conditions,
  same strength (a hedged "may"/"likely" claim is not the same as a flat one). Wording may differ.
- `a_refines_b` / `b_refines_a` — one is a narrower, consistent instance of the other (e.g. A says
  "for OPT-6.7B under GPTQ W4A16", B says the general pattern). Use the first-named claim as the
  more specific one.
- `contradicts` — incompatible claims about the same thing under the same or overlapping
  conditions (e.g. "calibration data choice substantially changes downstream accuracy" vs
  "modern LLMs are robust to calibration set choice" for the same methods/models). Different
  models or settings giving different results is **not** a contradiction — that is `related`.
- `related` — same topic, different propositions (including different models/settings/scope).
- `unrelated` — not about the same thing.

Judge from the two statements and quotes only, not from your own knowledge of the papers.
Citations: if one claim reports another paper's result ("X et al. reported ..."), judge the
proposition itself; say so in the rationale.

## Output: `decisions.json`
```json
{"run": "<run id>", "checker": "<model id>", "spec_version": "0.1",
 "decisions": [{"pair_id": "p0001", "label": "related",
                "a_span": "<verbatim from a.statement or a.quote>",
                "b_span": "<verbatim from b.statement or b.quote>",
                "rationale": "<one sentence specific to this pair>"}]}
```
- One decision per pair id.
- `a_span` / `b_span`: copied verbatim (whitespace may differ) from that claim's statement or
  quote — the words your label rests on. Required for every label except `unrelated`.
- A program rejects decisions whose spans are not verbatim and files where one rationale text
  repeats for more than 10% of decisions. Decide every pair individually.
