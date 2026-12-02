# Independent check spec (v0.5)

Changes from v0.4: standard abbreviation expansions and restated table labels are explicitly
not glosses (checkers had disagreed on RTN/QAT expansions). `spec_version` is `"0.5"`.

Changes from v0.3: explicit rule that any added gloss, definition, characterisation or carried-
over default setting not stated in the allowed blocks makes the verdict `partial` — even when the
number is right. `spec_version` is `"0.4"`.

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
{"paper": "<key>", "checker": "<model id>", "spec_version": "0.5",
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
  over-specified, the wording overstates (e.g. "always" vs "on these models") or drops a hedge,
  or a merged table row makes the method↔value pairing uncertain. **Any added gloss** — a
  parenthetical explanation, definition or characterisation of a method or setting (e.g.
  "ZeroQuant (group-wise weight and token-wise activation quantization)"), or a default setting
  carried onto a method/setting the blocks don't say uses it — is `partial` even when every
  number is right. Do not excuse it as a harmless elaboration; name the added words in the
  rationale. **Not a gloss:** the standard expansion of an abbreviation the block uses (RTN →
  round-to-nearest, QAT → quantization-aware training, PTQ → post-training quantization,
  PPL → perplexity, FP16 → 16-bit floating point), and restating a table label in other words
  (a "W3A16 g128" row as "3-bit weights, 16-bit activations, group size 128").
- `unsupported`: a number is wrong, the value belongs to another method/model/setting, or the
  text does not say this.

`rationale`: one short sentence; for `partial`/`unsupported` say exactly what is wrong.
For merged table rows (`RTN GPTQ | 4 4 | 37.28 31.12`) the order of names gives the order
of values; use the header row (r0) to identify columns.
