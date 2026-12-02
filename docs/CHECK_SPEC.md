# Independent check spec (v0.3)

Changes from v0.2: every verdict needs `evidence` (verbatim passage); verdicts must be decided
one by one — a program rejects verdict files whose rationales are templated. `spec_version`
is `"0.3"`.

Changes from v0.1: each group also has `condition_context` (blocks the extractor cited as the
source of conditions); conditions stated there count as stated. `spec_version` is `"0.2"`.

You did not write these assertions. For each one, decide whether the cited block (and the
caption/context given with it) supports the statement **as written**, including every number
and every condition. Do not use outside knowledge about the paper or the field.

## Input
`data/extract/<key>/check_input.jsonl`, one group per line (one cited block each):
`block` (id, page, label, table, text), `context` (the table caption and up to two
neighbouring text blocks), `condition_context` (setup paragraphs etc. cited by the
extractor), and `assertions`: a list of `assertion_id`, `statement`, `quantity`,
`conditions`, `quote`, `condition_blocks`. A condition is "stated" if it appears in the
block, `context`, or one of the assertion's own `condition_blocks`.

## Output: `data/extract/<key>/check.json`
```json
{"paper": "<key>", "checker": "<model id>", "spec_version": "0.3",
 "verdicts": [{"assertion_id": "assertion:<key>-0001", "status": "supported",
               "evidence": "r2: RTN GPTQ | 4 4 | 37.28 31.12",
               "rationale": "Column 125M (r0), second value of the merged RTN GPTQ row = GPTQ 31.12."}]}
```
Exactly one verdict per assertion id in the input.

`evidence`: copied verbatim (whitespace may differ) from the block, `context`, or one of the
assertion's own `condition_blocks` — the passage your verdict rests on. For a `supported`
numeric assertion it must contain the number. A program checks this; verdicts that fail are
discarded.

**Decide every assertion individually.** You may use scripts to read and display the input
and to write the JSON, but never assign a status or rationale by default, by group, by
table, or by position. The rationale must be about that assertion (which column/row, which
condition is or isn't stated). A file where one rationale text repeats for more than 10% of
verdicts is rejected as templated.

`status`:
- `supported`: the block/context states it; numbers match exactly; each condition is stated
  in the block, caption or context.
- `partial`: the core is right but something is off: a condition is not stated or is
  over-specified, the wording overstates (e.g. "always" vs "on these models"), or a merged
  table row makes the method↔value pairing uncertain.
- `unsupported`: a number is wrong, the value belongs to another method/model/setting, or the
  text does not say this.

`rationale`: one short sentence; for `partial`/`unsupported` say exactly what is wrong.
For merged table rows (`RTN GPTQ | 4 4 | 37.28 31.12`) the order of names gives the order
of values; use the header row (r0) to identify columns.
