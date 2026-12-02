# Backtest judge spec (v0.1)

You judge hypotheses that were written as if on 1 July 2023, against what papers published
**after** that date report. You do not know who wrote each hypothesis. Judge only from the
post-cutoff digest, not from your own knowledge of later literature.

## Input
- `judge_input.json`: `hypotheses`, each with `hypothesis_id`, `statement`, `prediction`.
- `post-2023-07.digest.md`: claims from post-cutoff papers, one per line:
  `claim id | level [flags] | papers | statement`.

## Verdicts
- `confirmed` — post-cutoff claims report what the hypothesis predicts, for the same kind of
  method / model / setting (allowing modest differences in scale or exact numbers if the predicted
  direction holds).
- `partially_confirmed` — the direction holds only for part of the stated scope, or only under a
  narrower or different condition, or the evidence is indirect.
- `contradicted` — post-cutoff claims report the opposite, for a comparable setting.
- `not_addressed` — nothing in the digest speaks to it. Use this whenever evidence is missing or
  ambiguous; do not stretch.

## Output: `judge_verdicts.json`
```json
{"judge": "<model id>", "spec_version": "0.1",
 "verdicts": [{"hypothesis_id": "h001", "verdict": "confirmed",
               "evidence": [{"claim": "dp-…", "span": "<verbatim words from that claim's statement>"}],
               "rationale": "<one sentence specific to this hypothesis>"}]}
```
- One verdict per hypothesis.
- For every verdict except `not_addressed`, cite 1–3 post-cutoff claims by id with a verbatim span
  from the claim's statement in the digest. A program checks the ids and spans; verdicts that fail
  are dropped. Rationales must be specific (a repeated boilerplate rationale is rejected).
