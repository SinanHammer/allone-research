"""Query interface (handoff §8 task 8, D-020): given a question, return relevant claims with their
evidence, verification level and conflicts.

Retrieval is TF-IDF over claim statements plus canonical conditions, optionally narrowed by
structured filters (model / method / task / metric, normalised the same way as matching).
Results are ranked by text score, then by verification level.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from kb.pipeline.normalize import norm_method, norm_metric, norm_model, norm_task
from kb.pipeline.semantic import _tokens, tfidf_vectors
from kb.schema import Claim, RelationType


@dataclass
class EvidenceView:
    paper: str
    title: str
    year: Optional[int]
    locator: str
    quote: str
    check: str
    is_citation: bool


@dataclass
class ClaimView:
    claim_id: str
    statement: str
    granularity: str
    value: Optional[object]
    level: int
    effective_level: int
    independent_sources: int
    flags: list[str]
    score: float
    evidence: list[EvidenceView] = field(default_factory=list)
    contradicts: list[dict] = field(default_factory=list)
    refines: list[dict] = field(default_factory=list)  # this claim refines these (more general)
    refined_by: list[dict] = field(default_factory=list)
    tested_by: list[dict] = field(default_factory=list)  # experiments that supported / refuted it


class KB:
    def __init__(self, store):
        self.store = store
        self.claims: list[Claim] = [c for c in store.all_latest("claim") if c.merged_into is None]
        self.by_id = {c.id: c for c in self.claims}
        self.evidence = {e.id: e for e in store.all_latest("evidence")}
        self.assertions = {a.id: a for a in store.all_latest("assertion")}
        self.sources = {s.id: s for s in store.all_latest("source")}
        self.relations = [r for r in store.all_latest("relation") if r.active]
        docs = [f"{c.statement} {' '.join(f'{k} {v}' for k, v in c.conditions.items())}" for c in self.claims]
        self.vecs = tfidf_vectors(docs, smooth=True)
        self.idf_vocab = {t for v in self.vecs for t in v}
        self.rel_by_claim: dict[str, list] = {}
        for r in self.relations:
            for x in (r.subject, r.object):
                self.rel_by_claim.setdefault(x, []).append(r)

    # ------------------------------------------------------------------ search

    def search(self, text: str = "", *, model=None, method=None, task=None, metric=None,
               min_level: int = 0, limit: int = 10, granularities: Optional[set[str]] = None) -> list[ClaimView]:
        q = {t: 1.0 for t in _tokens(text) if t in self.idf_vocab}
        filt = {"model": norm_model(model), "method": norm_method(method), "eval_task": norm_task(task)}
        hits = []
        for c, v in zip(self.claims, self.vecs):
            if c.verification.level < min_level:
                continue
            if granularities and c.granularity.value not in granularities:
                continue
            if any(val and _cond(c, key) != val for key, val in filt.items()):
                continue
            if metric and (c.quantity is None or norm_metric(c.quantity.property) != norm_metric(metric)):
                continue
            score = sum(v.get(t, 0.0) for t in q) if q else 0.0
            if text and score == 0.0:
                continue
            hits.append((score, c.verification.effective_level, c))
        hits.sort(key=lambda x: (-x[0], -x[1], x[2].id))
        return [self.view(c, s) for s, _, c in hits[:limit]]

    def view(self, c: Claim, score: float = 0.0) -> ClaimView:
        v = c.verification
        cv = ClaimView(claim_id=c.id, statement=c.statement, granularity=c.granularity.value,
                       value=c.quantity.value if c.quantity else None, level=v.level,
                       effective_level=v.effective_level, independent_sources=v.independent_sources,
                       flags=sorted(f.value for f in v.flags), score=round(score, 3))
        for aid in c.assertions:
            a = self.assertions.get(aid)
            if a is None:
                continue
            s = self.sources.get(a.source_id)
            loc = ", ".join(x for x in (f"p.{a.locator.page}" if a.locator.page else "", a.locator.table or "",
                                        a.locator.figure or "", a.locator.section or "") if x)
            cv.evidence.append(EvidenceView(
                paper=a.source_id.split(":", 1)[1], title=s.title if s else "",
                year=s.published.year if s and s.published else None, locator=loc, quote=a.locator.quote,
                check=a.check.status.value, is_citation=a.is_citation))
        for r in self.rel_by_claim.get(c.id, []):
            if r.relation_type in (RelationType.SUPPORTS, RelationType.REFUTES) and r.object == c.id:
                e = self.evidence.get(r.subject)
                src = self.sources.get(e.source_id) if e else None
                cv.tested_by.append({"relation": r.relation_type.value, "evidence": r.subject,
                                     "source": src.title if src else "", "note": r.note,
                                     "mock": bool(e and e.execution and e.execution.environment.get("mock") == "true")})
                continue
            other = self.by_id.get(r.object if r.subject == c.id else r.subject)
            if other is None:
                continue
            info = {"claim_id": other.id, "statement": other.statement,
                    "value": other.quantity.value if other.quantity else None,
                    "papers": sorted({x.split(":")[1].rsplit("-", 1)[0] for x in other.assertions}),
                    "note": r.note}
            if r.relation_type == RelationType.CONTRADICTS:
                cv.contradicts.append(info)
            elif r.relation_type == RelationType.REFINES:
                (cv.refines if r.subject == c.id else cv.refined_by).append(info)
        return cv


def _cond(c: Claim, key: str):
    v = c.conditions.get(key)
    if v is None:
        return None
    return {"model": norm_model, "method": norm_method, "eval_task": norm_task}[key](str(v))


def render(views: list[ClaimView]) -> str:
    out = []
    for i, v in enumerate(views, 1):
        flags = f"  [{', '.join(v.flags)}]" if v.flags else ""
        out.append(f"{i}. {v.statement}")
        out.append(f"   level {v.level} (effective {v.effective_level}), independent sources {v.independent_sources}{flags}")
        for e in v.evidence:
            cite = " (citation)" if e.is_citation else ""
            out.append(f"   - {e.paper} {e.year or ''} · {e.locator} · check: {e.check}{cite}")
            out.append(f"     \"{e.quote[:160]}\"")
        for x in v.contradicts:
            out.append(f"   ! contradicts: {x['statement'][:120]} — {', '.join(x['papers'])}")
        for x in v.refines:
            out.append(f"   > refines: {x['statement'][:120]}")
        for x in v.refined_by:
            out.append(f"   < refined by: {x['statement'][:120]}")
        for x in v.tested_by:
            out.append(f"   {'✓' if x['relation'] == 'supports' else '✗'} {x['relation']} by experiment: {x['source'][:90]} — {x['note']}")
    return "\n".join(out) if out else "(no matching claims)"
