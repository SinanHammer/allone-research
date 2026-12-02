"""Independent check (handoff §4 step 4): a different model judges each validated assertion
against its cited block. See docs/CHECK_SPEC.md.
"""

from __future__ import annotations

import json
from pathlib import Path

from kb.pipeline.blocks import Block
from kb.schema import Assertion, CheckResult, CheckStatus, Provenance

SPEC_VERSION = "0.1"


def _context(block: Block, ordered: list[Block]) -> list[dict]:
    idx = next(i for i, b in enumerate(ordered) if b.block_id == block.block_id)
    ctx = []
    # caption of the same table, wherever it is
    if block.table:
        ctx += [b for b in ordered if b.table == block.table and b.label == "caption" and b is not block][:1]
    for j in (idx - 1, idx + 1):
        if 0 <= j < len(ordered) and ordered[j] not in ctx and ordered[j].label not in ("table",):
            ctx.append(ordered[j])
    return [{"block_id": b.block_id, "page": b.page, "label": b.label, "text": b.text[:1500]} for b in ctx]


def build_check_input(validated: list[dict], blocks: dict[str, Block]) -> list[dict]:
    """One group per cited block: the block text and context once, then its assertions."""
    ordered = list(blocks.values())
    groups: dict[str, dict] = {}
    for v in validated:
        b = blocks[v["block_id"]]
        g = groups.get(b.block_id)
        if g is None:
            g = groups[b.block_id] = {
                "block": {"block_id": b.block_id, "page": b.page, "label": b.label, "table": b.table, "text": b.text},
                "context": _context(b, ordered),
                "condition_context": [],
                "assertions": [],
            }
        have = {c["block_id"] for c in g["context"]} | {c["block_id"] for c in g["condition_context"]} | {b.block_id}
        for cb in v.get("condition_blocks") or []:
            if cb not in have and cb in blocks:
                c = blocks[cb]
                g["condition_context"].append({"block_id": c.block_id, "page": c.page, "label": c.label,
                                               "text": c.text[:2000]})
                have.add(cb)
        g["assertions"].append({
            "assertion_id": v["assertion_id"],
            "statement": v["statement"],
            "quantity": v.get("quantity"),
            "conditions": v.get("conditions") or {},
            "quote": v["quote"],
            "condition_blocks": v.get("condition_blocks") or [],
        })
    return list(groups.values())


TEMPLATED_SHARE = 0.10  # more than this share of verdicts with one identical rationale = templated


def screen_verdicts(groups: list[dict], payload: dict) -> tuple[dict, list[str]]:
    """Mechanical screen of checker output against the check input.

    Each verdict needs `evidence`: a verbatim passage from the block, its context, or the
    assertion's own condition blocks. A `supported` verdict on a quantitative assertion must
    show the asserted value inside that evidence. Verdicts failing this are dropped (the
    assertion stays unchecked). Returns (screened payload, problems).
    """
    from kb.pipeline.extract import _norm, value_in_text

    allowed: dict[str, list[str]] = {}
    qty: dict[str, object] = {}
    for g in groups:
        ctx = {c["block_id"]: c["text"] for c in g["context"] + g.get("condition_context", [])}
        for a in g["assertions"]:
            texts = [g["block"]["text"]] + [c["text"] for c in g["context"]]
            texts += [ctx[cb] for cb in a.get("condition_blocks", []) if cb in ctx]
            allowed[a["assertion_id"]] = [_norm(t) for t in texts]
            if a.get("quantity") and a["quantity"].get("value") is not None:
                qty[a["assertion_id"]] = a["quantity"]["value"]
    problems: list[str] = []
    kept = []
    for v in payload.get("verdicts", []):
        aid, ev = v.get("assertion_id"), _norm(v.get("evidence") or "")
        if aid in allowed:
            if not ev:
                problems.append(f"no evidence for {aid}")
                continue
            if not any(ev in t or ev.removeprefix(ev.split(": ", 1)[0] + ": ") in t for t in allowed[aid]):
                problems.append(f"evidence not verbatim for {aid}")
                continue
            if v.get("status") == "supported" and aid in qty and not value_in_text(qty[aid], ev):
                problems.append(f"supported without the value in evidence for {aid}")
                continue
        kept.append(v)
    rationales = [v.get("rationale") or "" for v in payload.get("verdicts", [])]
    if rationales:
        top = max(rationales.count(r) for r in set(rationales))
        if top >= 3 and top / len(rationales) > TEMPLATED_SHARE:
            problems.append(f"templated: one rationale repeated {top}/{len(rationales)} times")
    return {**payload, "verdicts": kept}, problems


def apply_verdicts(assertions: dict[str, Assertion], payload: dict) -> tuple[list[Assertion], list[str]]:
    """Return new Assertion versions with check results, plus problems (missing/unknown ids)."""
    problems: list[str] = []
    checker = payload.get("checker") or "unknown"
    actor = checker if ":" in checker else f"model:{checker}"
    prov = Provenance(actor=actor, method="check", run_id=f"check-{payload.get('paper')}")
    seen: set[str] = set()
    out = []
    for v in payload.get("verdicts", []):
        aid = v.get("assertion_id")
        if aid not in assertions:
            problems.append(f"unknown id {aid}")
            continue
        if aid in seen:
            problems.append(f"duplicate verdict {aid}")
            continue
        seen.add(aid)
        try:
            status = CheckStatus(v.get("status"))
        except ValueError:
            problems.append(f"bad status {v.get('status')!r} for {aid}")
            continue
        a = assertions[aid]
        out.append(a.next_version(prov, check=CheckResult(status=status, checker=actor,
                                                         rationale=(v.get("rationale") or "")[:500])))
    problems += [f"no verdict for {aid}" for aid in assertions if aid not in seen]
    return out, problems


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
