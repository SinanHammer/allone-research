"""Export the knowledge base for the browser page (data/showcase/data.json).

Short quotes only (<= 220 chars) and locators; no block text (D-005). The write-back example comes
from the demo KB copy (data/kb/demo.sqlite, MOCK experiment) produced by scripts/agent_cycle.py.

Usage: python scripts/export_showcase.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_kb import arxiv_month  # noqa: E402

from kb.query import KB  # noqa: E402
from kb.schema import RelationType  # noqa: E402
from kb.store import Store  # noqa: E402
from kb.views import Views  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "showcase"
G = {"data_point": "d", "empirical_finding": "f", "mechanism": "m"}


def short(cid: str) -> str:
    return cid.split(":", 1)[1]


def main() -> None:
    store = Store(ROOT / "data" / "kb" / "kb.sqlite")
    kb = KB(store)
    views = Views(store)
    titles = {}
    for l in (ROOT / "data" / "corpus" / "manifest.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        if r.get("arxiv_id"):
            titles[f"arxiv-{r['arxiv_id']}"] = r
    claims, papers = [], Counter()
    for c in kb.claims:
        v = kb.view(c)
        ev = []
        for e in v.evidence:
            papers[e.paper] += 1
            ev.append({"p": e.paper.replace("arxiv-", ""), "loc": e.locator, "q": e.quote[:220],
                       "chk": e.check, "cit": e.is_citation})
        rec = {"id": short(c.id), "s": c.statement, "g": G[c.granularity.value], "l": v.effective_level,
               "i": v.independent_sources, "f": v.flags, "ev": ev,
               "m": str(c.conditions.get("method") or ""), "mo": str(c.conditions.get("model") or ""),
               "t": str(c.conditions.get("eval_task") or "")}
        if c.quantity is not None and isinstance(c.quantity.value, (int, float)):
            rec["v"] = c.quantity.value
        if v.contradicts:
            rec["x"] = [short(x["claim_id"]) for x in v.contradicts]
        if v.refines:
            rec["r"] = [short(x["claim_id"]) for x in v.refines]
        if v.refined_by:
            rec["rb"] = [short(x["claim_id"]) for x in v.refined_by]
        claims.append(rec)

    paper_list = []
    for key, n in sorted(papers.items()):
        m = titles.get(key, {})
        month = arxiv_month(key)
        paper_list.append({"k": key.replace("arxiv-", ""), "title": m.get("title", key), "n": n,
                           "month": month.strftime("%Y-%m") if month else "", "license": m.get("license", ""),
                           "authors": (m.get("authors") or [])[:6], "role": m.get("curation_note", "")})

    concepts = []
    for key, eid in views.by_key.items():
        concepts.append({"k": key, "name": views.name(eid), "summary": views.summary.get(eid, ""),
                         "claims": [short(x) for x in views.concept_claims.get(eid, []) if x in kb.by_id],
                         "needs": [next((k2 for k2, e2 in views.by_key.items() if e2 == r.object), None)
                                   for r in views.prereq.get(eid, [])],
                         "why": {next((k2 for k2, e2 in views.by_key.items() if e2 == r.object), ""): r.note
                                 for r in views.prereq.get(eid, [])}})

    loop = None
    demo = ROOT / "data" / "kb" / "demo.sqlite"
    if demo.exists():
        ds = Store(demo)
        hyps = list(ds.all_latest("hypothesis"))
        if hyps:
            h = hyps[0]
            hist = ds.history(h.id)
            goal = ds.get(h.goal_id) if h.goal_id else None
            dkb = KB(ds)
            targets = [dkb.view(dkb.by_id[x]) for x in h.based_on if x in dkb.by_id]
            loop = {
                "goal": {"title": goal.title, "description": goal.description, "owner": goal.owner} if goal else None,
                "hypothesis": {"statement": h.statement, "rationale": h.rationale, "novelty": h.novelty_note,
                               "priority": h.priority, "prediction": h.prediction,
                               "criteria": json.loads(h.success_criteria) if h.success_criteria else None,
                               "preregistered_at": h.preregistered_at.isoformat() if h.preregistered_at else None,
                               "status": h.status.value,
                               "history": [{"v": x.version, "status": x.status.value, "method": x.provenance.method,
                                            "at": x.provenance.at.isoformat()} for x in hist]},
                "targets": [{"id": short(t.claim_id), "s": t.statement, "l": t.effective_level, "f": t.flags,
                             "tested": t.tested_by, "papers": sorted({e.paper.replace('arxiv-', '') for e in t.evidence})}
                            for t in targets],
                "runs": [{"title": s.title, "kind": s.source_kind.value} for s in ds.all_latest("source")
                         if s.source_kind.value == "experiment_log"],
            }

    lv = Counter(c["l"] for c in claims)
    stats = {"papers": len(paper_list), "claims": len(claims), "levels": {str(k): lv[k] for k in sorted(lv)},
             "contradictions": sum(len(c.get("x", [])) for c in claims) // 2,
             "multi": sum(1 for c in claims if c["i"] >= 2), "concepts": len(concepts),
             "by_kind": dict(Counter(c["g"] for c in claims)),
             "edges": sum(len(c["needs"]) for c in concepts)}
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"stats": stats, "papers": paper_list, "claims": claims, "concepts": concepts, "loop": loop}
    (OUT / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), "utf-8")
    print(stats, f"{(OUT / 'data.json').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
