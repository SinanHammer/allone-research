"""Sample the human evaluation sets (handoff §7, §8 task 9; D-021).

extraction_v1: per paper, a stratified sample of validated assertions (data points, findings,
  mechanisms) for a human to judge correct / partially correct / wrong. Model check results are
  not shown during labelling; they are kept in the set file for scoring only.
identity_v1: claim pairs for same / different / conditions-differ, drawn from
  (a) rule matching: claims merged across papers (should be `same`), `contradicts` pairs,
      and compatible pairs from the review list;
  (b) semantic matching: every model `same`/`refines`/`contradicts` pair plus a sample of
      `related`/`unrelated`;
  (c) random pairs with the same method and model (mostly `different`).
  The system's decision is stored for scoring and hidden in the labelling UI.

Sets hold short quotes and locators only; the labelling server reads block text from the local
raw layer at run time (D-005: no full text in git).

Usage: python scripts/build_eval_sets.py [--per-paper 20] [--seed 21]
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from kb.store import Store
from kb.schema import RelationType

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "sets"


def paper_of(aid: str) -> str:
    return aid.split(":", 1)[1].rsplit("-", 1)[0]


def extraction_set(per_paper: int, rng: random.Random) -> list[dict]:
    titles = {}
    for l in (ROOT / "data" / "corpus" / "manifest.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        if r.get("arxiv_id"):
            titles[f"arxiv-{r['arxiv_id']}"] = r["title"]
    quota = {"data_point": 0.6, "empirical_finding": 0.25, "mechanism": 0.15}
    items = []
    for ex in sorted((ROOT / "data" / "extract").glob("arxiv-*")):
        if not (ex / "checked.jsonl").exists():
            continue
        key = ex.name
        checked = {json.loads(l)["id"]: json.loads(l)["check"] for l in (ex / "checked.jsonl").open(encoding="utf-8")}
        by_gran = defaultdict(list)
        for l in (ex / "validated.jsonl").open(encoding="utf-8"):
            it = json.loads(l)
            by_gran[it["granularity"]].append(it)
        picked = []
        for g, share in quota.items():
            pool = by_gran.get(g, [])
            picked += rng.sample(pool, min(len(pool), round(per_paper * share)))
        rest = [it for g in by_gran for it in by_gran[g] if it not in picked]
        picked += rng.sample(rest, min(len(rest), per_paper - len(picked)))
        for it in picked:
            loc = it["assertion"]["locator"]
            items.append({
                "item_id": it["assertion_id"], "paper": key, "title": titles.get(key, key),
                "granularity": it["granularity"], "statement": it["statement"], "quote": it["quote"],
                "block_id": it["block_id"], "condition_blocks": it.get("condition_blocks") or [],
                "page": loc.get("page"), "table": loc.get("table"), "section": loc.get("section"),
                "conditions": it.get("conditions") or {}, "quantity": it.get("quantity"),
                "is_citation": bool(it.get("is_citation")),
                "_system": {"check": checked.get(it["assertion_id"], {}).get("status")},
            })
    rng.shuffle(items)
    return items


def identity_set(rng: random.Random) -> list[dict]:
    store = Store(ROOT / "data" / "kb" / "kb.sqlite")
    claims = {c.id: c for c in store.all_latest("claim")}
    assertions = {a.id: a for a in store.all_latest("assertion")}

    def side_from_assertion(aid: str) -> dict:
        a = assertions[aid]
        return {"assertion_id": aid, "paper": paper_of(aid), "statement": a.text, "quote": a.locator.quote,
                "page": a.locator.page, "table": a.locator.table, "section": a.locator.section}

    pairs = []

    def add(a_aid, b_aid, origin, system):
        pairs.append({"a": side_from_assertion(a_aid), "b": side_from_assertion(b_aid),
                      "_system": {"origin": origin, "decision": system}})

    # (a1) cross-paper members of one rule-matched claim -> system says same
    multi = [c for c in claims.values() if c.id.startswith("claim:dp-") and len({paper_of(x) for x in c.assertions}) > 1]
    for c in rng.sample(multi, min(25, len(multi))):
        by_p = defaultdict(list)
        for x in c.assertions:
            by_p[paper_of(x)].append(x)
        p1, p2 = rng.sample(sorted(by_p), 2)
        add(by_p[p1][0], by_p[p2][0], "rule-merged", "same")
    # (a2) rule contradictions
    for r in store.relations(relation_type=RelationType.CONTRADICTS):
        a, b = claims.get(r.subject), claims.get(r.object)
        if a and b and r.provenance.method == "match-data-points":
            add(a.assertions[0], b.assertions[0], "rule-contradicts", "contradicts")
    # (a3) compatible pairs from the review list (system: not merged)
    review = [json.loads(l) for l in (ROOT / "data" / "kb" / "match_review.jsonl").open(encoding="utf-8")]
    for r in rng.sample(review, min(35, len(review))):
        a, b = claims.get(r["a"]), claims.get(r["b"])
        if a and b:
            add(a.assertions[0], b.assertions[0], "rule-review",
                "conditions_differ" if not r["values_agree"] else "refines_or_same")
    # (b) semantic decisions
    sem = ROOT / "data" / "kb" / "semantic"
    spairs = {json.loads(l)["pair_id"]: json.loads(l) for l in (sem / "pairs.jsonl").open(encoding="utf-8")}
    decisions = []
    for f in sorted(sem.glob("decisions.part*.json")):
        decisions += json.loads(f.read_text("utf-8"))["decisions"]
    strong = [d for d in decisions if d["label"] in ("same", "a_refines_b", "b_refines_a", "contradicts")]
    weak = [d for d in decisions if d["label"] in ("related", "unrelated")]
    for d in strong + rng.sample(weak, min(40, len(weak))):
        p = spairs[d["pair_id"]]
        ca, cb = claims.get(p["a"]["claim_id"]), claims.get(p["b"]["claim_id"])
        # merged claims got new ids; fall back to the stored pair's first assertion
        a_aid = (ca.assertions[0] if ca else None) or _first_assertion(store, p["a"]["claim_id"])
        b_aid = (cb.assertions[0] if cb else None) or _first_assertion(store, p["b"]["claim_id"])
        if a_aid and b_aid:
            add(a_aid, b_aid, "semantic", d["label"])
    # (c) random same-method same-model pairs (mostly different)
    dp = [c for c in claims.values() if c.id.startswith("claim:dp-")]
    by_mm = defaultdict(list)
    for c in dp:
        by_mm[(c.conditions.get("method"), c.conditions.get("model"))].append(c)
    groups = [g for g in by_mm.values() if len(g) > 1]
    for g in rng.sample(groups, min(20, len(groups))):
        a, b = rng.sample(g, 2)
        add(a.assertions[0], b.assertions[0], "random-same-method-model", "different")
    rng.shuffle(pairs)
    for i, p in enumerate(pairs, 1):
        p["item_id"] = f"pair-{i:04d}"
        if rng.random() < 0.5:  # randomise sides so position carries no signal
            p["a"], p["b"] = p["b"], p["a"]
    return pairs


_SINGLE: dict[str, str] = {}


def _first_assertion(store, claim_id: str):
    """Single-assertion claims are `claim:a-<sha1(assertion_id)[:16]>` (build_kb.h); merged claims
    replaced them, so invert the id from the assertion ids."""
    c = store.get(claim_id)
    if c:
        return c.assertions[0]
    if not _SINGLE:
        import hashlib
        for a in store.all_latest("assertion"):
            _SINGLE[f"claim:a-{hashlib.sha1(a.id.encode()).hexdigest()[:16]}"] = a.id
    return _SINGLE.get(claim_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-paper", type=int, default=20)
    ap.add_argument("--seed", type=int, default=21)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, items in (("extraction_v1", extraction_set(a.per_paper, random.Random(a.seed))),
                        ("identity_v1", identity_set(random.Random(a.seed)))):
        path = OUT / f"{name}.jsonl"
        if path.exists():
            raise SystemExit(f"{path} exists; sets are frozen once built (bump the version instead)")
        with path.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"{name}: {len(items)} items -> {path}")


if __name__ == "__main__":
    main()
