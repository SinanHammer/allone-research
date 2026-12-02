# Concept graph spec (v0.1)

You build the concept layer used to generate learning paths ("to understand X, first learn A, then
B…"). You read a knowledge-base digest of claims about post-training quantization (PTQ) of LLMs.

## Concepts
Pick **25–45** concepts a learner needs: techniques and methods (e.g. round-to-nearest,
GPTQ, SmoothQuant, AWQ, group-wise quantization, Hessian-based error compensation), phenomena
(e.g. activation outliers, emergent outlier features), and evaluation notions (e.g. perplexity as
a quality proxy). Each concept:
- `key`: short lower-case slug, `[a-z0-9-]+` (e.g. `gptq`, `activation-outliers`).
- `name`: display name; `kind`: `method` | `concept`.
- `summary`: 1–2 sentences **grounded in the cited claims only** — no facts the claims don't state.
- `claims`: 1–6 claim ids from the digest that best explain this concept (findings and mechanisms
  preferred over raw data points).

Methods already named in the data use these exact keys so they link to the existing entities:
`rtn`, `gptq`, `awq`, `smoothquant`, `spqr`, `llm.int8()`, `zeroquant`, `zeroquant-lkd`, `omniquant`,
`quarot`, `quip#`, `aqlm`, `os+`.

## Prerequisite edges
`{"from": "awq", "to": "activation-outliers", "why": "...", "claims": [ids]}` means *to understand
`from` you first need `to`*.
- Only add an edge when the cited claims show the dependency (e.g. a claim says AWQ selects salient
  channels by activation magnitude → AWQ requires activation outliers / salient channels).
- `why`: one sentence. `claims`: 1–3 ids from the digest that ground it.
- The graph must be acyclic. Keep it sparse: direct prerequisites only (if A needs B and B needs C,
  do not also add A→C).

## Output: `concepts.json`
```json
{"model": "<model id>", "spec_version": "0.1",
 "concepts": [{"key": "...", "name": "...", "kind": "method", "summary": "...", "claims": ["..."]}],
 "edges": [{"from": "...", "to": "...", "why": "...", "claims": ["..."]}]}
```
A program checks: unique keys, every claim id exists, every edge endpoint is a concept key, no
cycles. Items that fail are dropped.
