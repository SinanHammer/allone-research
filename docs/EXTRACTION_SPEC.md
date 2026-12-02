# Assertion extraction spec (v0.3)

Changes from v0.2: statements must not add explanatory glosses the source does not state (see
"No glosses" below); `spec_version` is now `"0.3"`.
Changes from v0.1: new field `condition_blocks` (every condition taken from a block other than
`block_id` must name that block).

**No glosses.** Name a method, setting or result only in the source's own terms. Do not add
parenthetical explanations, definitions or characterisations from your own knowledge — e.g.
"ZeroQuant (group-wise weight and token-wise activation quantization)", "PTQ (static calibrated
activation ranges)", "(straight-through style)" — unless a cited block states them for this
result. Do not carry a paper's general default setting (e.g. "group size 128") onto a method or
setting the paper does not say uses it. When in doubt, leave it out.

You read one paper's `blocks.md` and write `assertions.json`. A program then checks every item
mechanically; items that fail are dropped. Precision matters more than recall.

## Input
`data/raw/<key>/blocks.md`. Every block starts with an anchor `[b0123 p7 Table 3]` (block id,
page, and table/figure label when present). Table blocks list one row per line as
`r<i>: cell | cell | ...`. The parser sometimes merges rows: `RTN GPTQ | 4 4 | 37.28 31.12`
means RTN=37.28 and GPTQ=31.12 for that column. Split such rows by position; if the pairing is
ambiguous, skip the cell.

## What to extract
1. **Data points** (`granularity: "data_point"`, usually `claim_type: "quantitative_measurement"`):
   numeric results the paper reports, from tables in the main text (before References) and
   from the text. One assertion per (method, model, bit setting, task, metric) value. Include
   the full-precision baseline rows. Skip appendix tables (after References) in v0.1.
2. **Empirical findings** (`granularity: "empirical_finding"`, `claim_type` `comparison` or
   `qualitative_finding`): general results stated in the text, e.g. "GPTQ at 4 bits loses
   ≤0.25 perplexity on OPT-175B", "calibration data has little effect on modern LLMs".
3. **Mechanism explanations** (`granularity: "mechanism"`, `claim_type: "explanation"` or
   `"theoretical"`): why something happens, e.g. "activation outliers make per-tensor
   activation quantization hard".

Do not extract: related-work summaries that are not results, method descriptions with no
claim, future-work statements, author lists, anything inside References.

**Citations.** If the paper restates another paper's result ("X et al. report ...", numbers
marked as taken from another paper), set `is_citation: true` and `cited_reference` to the
cited work as written. A paper's own re-run of a baseline is **not** a citation.

## Output: `data/extract/<key>/assertions.json`
```json
{
  "paper": "<key>",
  "extractor": "<model id>",
  "spec_version": "0.3",
  "assertions": [
    {
      "block_id": "b0102",
      "quote": "r2: RTN GPTQ | 4 4 | 37.28 31.12 | 25.94 24.24",
      "statement": "GPTQ 4-bit OPT-125M WikiText-2 perplexity is 31.12",
      "claim_type": "quantitative_measurement",
      "granularity": "data_point",
      "is_citation": false,
      "cited_reference": null,
      "quantity": {"property": "perplexity", "value": 31.12, "unit": "", "comparator": "="},
      "conditions": {"model": "OPT-125M", "method": "GPTQ", "weight_bits": 4,
                     "activation_bits": 16, "eval_task": "wikitext2"},
      "entities": ["GPTQ", "OPT-125M", "WikiText-2", "perplexity"],
      "condition_blocks": ["b0101", "b0091"]
    }
  ]
}
```

Field rules:
- `block_id`: the block the evidence is in. Must exist; must not be in References.
- `quote`: copied **verbatim** from that block (same characters; whitespace may differ), at
  most 400 characters. For tables, copy the row line (with its `r<i>: ` prefix) or the
  part of it that contains the value. For text, copy the sentence that states the claim.
- `statement`: one self-contained sentence a reader understands without the paper: name the
  method, model, setting and metric explicitly. No "our method", "this paper", "Table 3".
- `claim_type`: one of `quantitative_measurement`, `comparison`, `qualitative_finding`,
  `explanation`, `theoretical`.
- `granularity`: one of `data_point`, `empirical_finding`, `mechanism`.
- `quantity`: required for `quantitative_measurement`, else null. `value` is a number or
  `[low, high]`; `unit` is `""` for dimensionless metrics (perplexity, accuracy in %, use
  `"%"`); `comparator` one of `=`, `<`, `<=`, `>`, `>=`, `~`.
- `conditions`: every condition the value depends on that the paper states. Use these keys
  when they apply: `model`, `method`, `weight_bits`, `activation_bits`, `kv_cache_bits`,
  `group_size` (-1 = per-channel), `calibration_data`, `calibration_samples`, `eval_task`,
  `eval_framework`, `seq_len`, `few_shot`, `hardware`. Other keys are allowed. Never guess a
  value the paper does not state; leave the key out.
- `entities`: names of models, methods, datasets, metrics, hardware mentioned.
- `condition_blocks`: ids of the blocks (other than `block_id`) that state any condition you
  put in `conditions` or any name in `statement` that the cited block itself does not
  contain: typically the table caption, the experimental-setup paragraph (calibration set and
  sample count, activation precision, per-channel/group size, evaluation dataset), or the
  sentence that names the model size. A checker sees only `block_id` plus these blocks, so a
  condition with no block listed will be marked unverified. Empty list if the cited block
  says everything.
