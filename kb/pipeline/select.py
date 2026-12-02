"""Rule-based pre-screen of candidates for the pilot scope (D-006):
LLM weight-only post-training quantization and its evaluation, 2022-2026.

The pre-screen only sorts candidates into include / review / exclude with reasons; the final
manifest is curated by hand on top of it (see data/corpus/manifest.jsonl and DECISIONS D-010).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from kb.pipeline.collect import Candidate

_LLM = re.compile(r"\b(llms?|language models?|transformers?|gpt|llama|opt|bloom|mistral|qwen|mllms?|lms?)\b", re.I)
_PTQ = re.compile(
    r"post[- ]training|ptq|weight[- ]only|\b[1-4][- ]?bits?\b|low[- ]bit|sub[- ]?\d[- ]?bit|"
    r"int[348]\b|\bw[1-8]a\d+|outlier|rotation|vector quantization|codebook|lossless|accurate",
    re.I,
)
_OFF_SCOPE = re.compile(
    r"quantization[- ]aware training|\bqat\b|diffusion|vision transformer|\bvit\b|image|speech|"
    r"recommendation|federated|graph neural|\bkv[- ]?cache\b|lora|fine[- ]?tun|quantum|"
    r"\bspiking\b|edge devices? survey|hardware accelerator|fpga|asic",
    re.I,
)
_EVAL = re.compile(r"evaluat|benchmark|empirical|study|revisit|comprehensive|scaling law|how good|does", re.I)


@dataclass(frozen=True)
class Screen:
    decision: str  # include | review | exclude
    reasons: tuple[str, ...]


def screen(c: Candidate) -> Screen:
    t = c.title
    reasons: list[str] = []
    if not (c.published and "2022-01-01" <= c.published <= "2026-12-31"):
        return Screen("exclude", ("outside 2022-2026",))
    if not _LLM.search(t):
        return Screen("exclude", ("no LLM term in title",))
    off = _OFF_SCOPE.search(t)
    if off:
        reasons.append(f"off-scope term: {off.group(0)}")
    ptq = _PTQ.search(t)
    ev = _EVAL.search(t)
    if ptq:
        reasons.append(f"ptq term: {ptq.group(0)}")
    if ev:
        reasons.append(f"evaluation term: {ev.group(0)}")
    if off:
        return Screen("review", tuple(reasons))
    if ptq or ev:
        return Screen("include", tuple(reasons))
    return Screen("review", tuple(reasons) or ("generic quantization title",))
