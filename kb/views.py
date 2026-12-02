"""Views generated from the claim layer (handoff §4: overviews and learning paths are views, not
stored knowledge; D-024).

learning_path(target): concepts to learn first, in prerequisite order, each with its grounded
  summary, its best-supported claims (level, sources), contradictions and experiments.
overview(topic): claims on a topic grouped as established (>= 2 independent sources or
  reproduced), single-source, and disputed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from kb.query import KB, ClaimView
from kb.schema import Entity, RelationType

ROOT = Path(__file__).resolve().parents[1]


class Views:
    def __init__(self, store, concepts_path: Optional[Path] = None):
        self.kb = KB(store)
        self.store = store
        self.entities: dict[str, Entity] = {e.id: e for e in store.all_latest("entity")}
        self.prereq: dict[str, list] = {}
        for r in self.kb.relations:
            if r.relation_type == RelationType.PREREQUISITE:
                self.prereq.setdefault(r.subject, []).append(r)
        self.by_key: dict[str, str] = {}
        self.concept_claims: dict[str, list[str]] = {}
        self.display: dict[str, str] = {}  # entity id -> concept display name ("AWQ", not "awq")
        self.summary: dict[str, str] = {}
        path = concepts_path or ROOT / "data" / "kb" / "views" / "concepts.json"
        if path.exists():
            payload = json.loads(path.read_text("utf-8"))
            for c in payload.get("concepts", []):
                for eid, e in self.entities.items():
                    if c["key"] in e.aliases or e.name == c["key"] or (e.name.lower() == c["name"].lower()):
                        self.by_key[c["key"]] = eid
                        self.concept_claims[eid] = [f"claim:{x}" for x in c.get("claims", [])]
                        self.display[eid] = c["name"]
                        self.summary[eid] = c.get("summary", "")
                        break

    def name(self, eid: str) -> str:
        return self.display.get(eid) or self.entities[eid].name

    # ------------------------------------------------------------------ learning path

    def resolve(self, target: str) -> str:
        t = target.strip().lower()
        if t in self.by_key:
            return self.by_key[t]
        for eid, e in self.entities.items():
            if e.name.lower() == t or t in (a.lower() for a in e.aliases):
                return eid
        raise KeyError(f"unknown concept {target!r}; known: {sorted(self.by_key)[:40]}")

    def order(self, eid: str) -> list[str]:
        """Prerequisites first (post-order DFS), target last."""
        out, seen = [], set()

        def visit(x):
            if x in seen:
                return
            seen.add(x)
            for r in sorted(self.prereq.get(x, []), key=lambda r: r.object):
                visit(r.object)
            out.append(x)

        visit(eid)
        return out

    def _claims_for(self, eid: str, limit: int) -> list[ClaimView]:
        ids = [c for c in self.concept_claims.get(eid, []) if c in self.kb.by_id]
        views = [self.kb.view(self.kb.by_id[c]) for c in ids]
        if len(views) < limit:  # top up with the method's best-supported claims
            name = self.entities[eid].name
            extra = [v for v in self.kb.search(name, limit=limit * 3) if v.claim_id not in ids]
            extra.sort(key=lambda v: (-v.effective_level, v.granularity == "data_point"))
            views += extra[: limit - len(views)]
        return views[:limit]

    def learning_path(self, target: str, per_step: int = 3) -> str:
        eid = self.resolve(target)
        steps = self.order(eid)
        lines = [f"# Learning path: {self.name(eid)}", "",
                 f"{len(steps)} steps, prerequisites first. Each step: a summary written by a model from the cited "
                 "claims, then the claims themselves. `Lk` is the verification level of a result (1 = one source, "
                 "2 = independent sources agree, 3 = reproduced by code); `explanation` marks a mechanism stated by "
                 "the authors — explanations are not evidence and carry no level.", ""]
        for i, s in enumerate(steps, 1):
            needs = [self.name(r.object) for r in self.prereq.get(s, []) if r.object in self.entities]
            lines.append(f"## {i}. {self.name(s)}" + (f"  (needs: {', '.join(needs)})" if needs else ""))
            summary = self.summary.get(s) or self.entities[s].description
            if summary:
                lines.append(f"{summary}  _(model-written summary, grounded in the claims below)_")
            for r in self.prereq.get(s, []):
                if r.note:
                    lines.append(f"- why it needs **{self.name(r.object)}**: {r.note}")
            lines.append("")
            for v in self._claims_for(s, per_step):
                lines.append(_claim_md(v))
            lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------ overview

    def overview(self, topic: str, limit: int = 25, data_points: int = 8) -> str:
        """Findings and explanations first (data points mention conditions like `calibration_data`
        and would otherwise crowd them out), then the most relevant data points separately."""
        views = self.kb.search(topic, limit=limit, granularities={"empirical_finding", "mechanism"})
        findings = [v for v in views if v.granularity == "empirical_finding"]
        explain = [v for v in views if v.granularity == "mechanism"]
        est = [v for v in findings if v.effective_level >= 2 and "disputed" not in v.flags]
        disputed = [v for v in findings if "disputed" in v.flags]
        single = [v for v in findings if v not in est and v not in disputed]
        dps = self.kb.search(topic, limit=data_points, granularities={"data_point"})
        papers = sorted({e.paper.replace("arxiv-", "") for v in views + dps for e in v.evidence})
        lines = [f"# Overview: {topic}", "",
                 f"From {len(papers)} papers: {len(findings)} findings ({len(est)} established by independent sources, "
                 f"{len(single)} single-source, {len(disputed)} disputed), {len(explain)} explanations, "
                 f"{len(dps)} example data points.", ""]
        for title, group in (("Established findings", est), ("Disputed findings", disputed),
                             ("Single-source findings", single), ("Explanations offered by authors", explain),
                             ("Example data points", dps)):
            if group:
                lines.append(f"## {title}")
                lines += [_claim_md(v) for v in group]
                lines.append("")
        return "\n".join(lines)


def _claim_md(v: ClaimView) -> str:
    papers = sorted({e.paper.replace("arxiv-", "") for e in v.evidence})
    flags = f" [{', '.join(v.flags)}]" if v.flags else ""
    cited = any(e.is_citation for e in v.evidence) and all(e.is_citation for e in v.evidence)
    tag = "explanation" if v.granularity == "mechanism" else ("cited" if cited else f"L{v.effective_level}")
    out = [f"- **{tag}**{flags} {v.statement}  — {', '.join(papers) or 'no source'}"]
    for x in v.contradicts[:2]:
        out.append(f"  - ⚠ contradicted by: {x['statement'][:140]} ({', '.join(p.replace('arxiv-', '') for p in x['papers'])})")
    for x in v.tested_by[:2]:
        mark = "✓" if x["relation"] == "supports" else "✗"
        out.append(f"  - {mark} experiment: {x['source'][:100]}{' (mock)' if x['mock'] else ''}")
    return "\n".join(out)
