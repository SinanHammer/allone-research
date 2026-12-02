"""Validate extractor output against the raw blocks and turn it into Assertion records.

The extractor (a model) writes data/extract/<key>/assertions.json following
docs/EXTRACTION_SPEC.md. Nothing it says is trusted: every item must cite an existing,
non-reference block and quote it verbatim, or it is dropped (handoff §4 step 3).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from kb.pipeline.blocks import Block
from kb.schema import Assertion, ClaimType, Granularity, Locator, Provenance
from kb.schema.domain.quantization import CONDITION_KEYS

SPEC_VERSION = "0.3"
_WS = re.compile(r"\s+")
_ROW_PREFIX = re.compile(r"^r\d+:\s*")


def _norm(s: str) -> str:
    return _WS.sub(" ", s).strip()


def number_forms(x: float) -> set[str]:
    """Ways a number may be printed in a paper: 31.12, 31.1, 4, 4.0, 1.3e3, 1300, 0.5 / .5."""
    forms = {repr(x), f"{x:g}", str(x)}
    if float(x).is_integer():
        forms.add(str(int(x)))
    for d in (1, 2, 3, 4):
        forms.add(f"{x:.{d}f}")
    for d in (0, 1, 2, 3):  # 1e5, 1.8e5, 1.76e5, 1.765e5 (also 1.76e+05 / 1.76E5 via _norm_num)
        forms.add(f"{x:.{d}e}".replace("e+0", "e").replace("e+", "e").replace("e-0", "e-"))
    if float(x).is_integer() and abs(x) >= 1000:
        forms.add(f"{int(x):,}")  # 150,000
    forms |= {f.lstrip("0") for f in list(forms) if f.startswith("0.")}
    return {f for f in forms if f}


def numbers_in_text(text: str) -> list[float]:
    """All standalone numbers printed in text (after normalising exponent spellings)."""
    text = re.sub(r"(\d)[eE]\+?0*(\d)", r"\1e\2", text)
    out = []
    for m in re.finditer(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(?:e-?\d+)?(?![\d])", text):
        try:
            out.append(float(m.group(0).replace(",", "")))
        except ValueError:
            pass
    return out


def value_in_text(value, text: str) -> bool:
    """True if (each end of) the value is printed in text as a standalone number."""
    vals = value if isinstance(value, list) else [value]
    # normalise exponent spellings in the text: 1.76e+05 / 1.76E5 / 1.76×10^5 -> 1.76e5
    text = re.sub(r"(\d)[eE]\+?0*(\d)", r"\1e\2", text)
    text = re.sub(r"(\d)\s*[×x]\s*10\^?\{?(\d+)\}?", r"\1e\2", text)
    for v in vals:
        if not any(re.search(rf"(?<![\d.]){re.escape(f)}(?![\d])", text) for f in number_forms(float(v))):
            return False
    return True


@dataclass
class ValidationReport:
    accepted: list[dict] = field(default_factory=list)
    rejected: list[tuple[dict, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        reasons: dict[str, int] = {}
        for _, r in self.rejected:
            k = r.split(":")[0]
            reasons[k] = reasons.get(k, 0) + 1
        return {"accepted": len(self.accepted), "rejected": len(self.rejected), "reasons": reasons}


def _check_item(item: dict, blocks: dict[str, Block]) -> Optional[str]:
    """Return a rejection reason, or None if the item is valid."""
    for key in ("block_id", "quote", "statement", "claim_type", "granularity"):
        if not item.get(key):
            return f"missing_field: {key}"
    block = blocks.get(item["block_id"])
    if block is None:
        return f"unknown_block: {item['block_id']}"
    if block.in_references:
        return f"in_references: {item['block_id']}"
    quote = _norm(item["quote"])
    if len(quote) > 400:
        return "quote_too_long: >400 chars"
    body = _norm(block.text)
    if quote not in body and _ROW_PREFIX.sub("", quote) not in body:
        return f"quote_not_verbatim: {item['block_id']}"
    try:
        ctype = ClaimType(item["claim_type"])
        Granularity(item["granularity"])
    except ValueError as e:
        return f"bad_enum: {e}"
    if ctype == ClaimType.QUANTITATIVE_MEASUREMENT:
        q = item.get("quantity") or {}
        v = q.get("value")
        if not q.get("property") or v is None:
            return "missing_quantity: quantitative_measurement needs property and value"
        if not (isinstance(v, (int, float)) or (isinstance(v, list) and len(v) == 2)):
            return "bad_quantity_value"
        if not value_in_text(v, quote):
            return f"value_not_in_quote: {v}"
    cond_blocks = item.get("condition_blocks") or []
    if not isinstance(cond_blocks, list):
        return "bad_condition_blocks: must be a list"
    for cb in cond_blocks:
        if cb not in blocks:
            return f"unknown_condition_block: {cb}"
        if blocks[cb].in_references:
            return f"condition_block_in_references: {cb}"
    if item.get("is_citation") and not item.get("cited_reference"):
        return "citation_without_reference"
    if re.search(r"\b(our method|this paper|we propose|ours)\b", item["statement"], re.I):
        return "statement_not_self_contained"
    return None


def validate(payload: dict, blocks: dict[str, Block]) -> ValidationReport:
    rep = ValidationReport()
    if payload.get("spec_version") != SPEC_VERSION:
        rep.warnings.append(f"spec_version {payload.get('spec_version')!r} != {SPEC_VERSION}")
    seen: set[tuple[str, str]] = set()
    for item in payload.get("assertions", []):
        reason = _check_item(item, blocks)
        if reason is None:
            dup = (item["block_id"], _norm(item["statement"]).lower())
            if dup in seen:
                reason = "duplicate"
            seen.add(dup)
        if reason:
            rep.rejected.append((item, reason))
            continue
        unknown = set(item.get("conditions") or {}) - set(CONDITION_KEYS)
        if unknown:
            rep.warnings.append(f"{item['block_id']}: non-standard condition keys {sorted(unknown)}")
        rep.accepted.append(item)
    return rep


def to_assertions(key: str, items: list[dict], blocks: dict[str, Block], extractor: str, run_id: str) -> list[Assertion]:
    prov = Provenance(actor=f"model:{extractor}", method="extract", run_id=run_id, inputs=(f"data/raw/{key}/blocks.jsonl",))
    prov_repaired = prov.model_copy(update={"method": "extract+strip-gloss"})
    out = []
    for i, item in enumerate(items, 1):
        b = blocks[item["block_id"]]
        out.append(
            Assertion(
                id=f"assertion:{key}-{i:04d}",
                provenance=prov_repaired if item.get("repairs") else prov,
                source_id=f"source:{key}",
                locator=Locator(
                    page=b.page,
                    section=b.section,
                    table=b.table if b.label in ("table", "caption") else None,
                    figure=b.figure,
                    quote=_norm(item["quote"])[:400],
                ),
                text=item["statement"],
                is_citation=bool(item.get("is_citation")),
                cited_reference=item.get("cited_reference"),
            )
        )
    return out


def load_payload(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))
