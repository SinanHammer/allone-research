"""Verification levels, source independence and propagation (handoff §5, D-020).

All rules, no model judgement:
  * Independence: sources are grouped into teams; two sources sharing any author are one team
    (transitively). Same team = one independent source.
  * Level of a claim from its evidence (citations are not evidence):
      0  no evidence whose assertion was checked supported/partial
      1  checked evidence from one team (or only `partial` checks)
      2  `supported` evidence from >= 2 independent teams
      3  a real (non-mock) code run reproduces it, plus at least one other independent source
      4+ independent experimental replication / proof: not assigned by these rules.
    Code-run evidence counts as its own independent, checked source; mock runs are ignored.
    Evidence whose assertion is only `partial` caps the claim at level 1 and adds PENDING_REVIEW.
  * Flags: DISPUTED (active `contradicts` relation), SOURCE_RETRACTED (a source is retracted or
    withdrawn), SUPERSEDED (claim has an active `superseded_by`).
  * Propagation: effective level <= min effective level of the claims it depends on;
    UPSTREAM_CHANGED if an upstream claim is retracted/superseded or itself upstream-changed.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from kb.schema import (
    Assertion, CheckStatus, Claim, Evidence, EvidenceKind, Flag, Relation, RelationType, RetractionStatus,
    Source, Verification,
)

REPLICATION_KINDS = {EvidenceKind.CODE_RUN}  # level 3 when reproduced by code (none yet)


def author_key(name: str) -> str:
    """'Elias Frantar' -> 'frantar e'; diacritics stripped."""
    n = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    parts = [p for p in re.split(r"[^a-z]+", n) if p]
    if not parts:
        return n
    return f"{parts[-1]} {parts[0][0]}" if len(parts) > 1 else parts[0]


def team_of(sources: list[Source]) -> dict[str, str]:
    """Map source id -> team id (the smallest source id in its connected component)."""
    parent = {s.id: s.id for s in sources}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner: dict[str, str] = {}
    for s in sources:
        for a in s.authors:
            k = author_key(a)
            if k in owner:
                ra, rb = find(owner[k]), find(s.id)
                parent[max(ra, rb)] = min(ra, rb)
            else:
                owner[k] = s.id
    return {s.id: find(s.id) for s in sources}


@dataclass
class VerifyInputs:
    claims: dict[str, Claim]
    evidence: dict[str, Evidence]
    assertions: dict[str, Assertion]  # latest (checked) versions
    sources: dict[str, Source]
    relations: list[Relation] = field(default_factory=list)


def compute(inp: VerifyInputs) -> dict[str, Verification]:
    team = team_of(list(inp.sources.values()))
    retracted = {s.id for s in inp.sources.values()
                 if s.retraction in (RetractionStatus.RETRACTED, RetractionStatus.WITHDRAWN)}
    active = [r for r in inp.relations if r.active]
    disputed = {x for r in active if r.relation_type == RelationType.CONTRADICTS for x in (r.subject, r.object)}
    superseded = {r.subject for r in active if r.relation_type == RelationType.SUPERSEDED_BY}
    depends: dict[str, list[str]] = {}
    for r in active:
        if r.relation_type == RelationType.DEPENDS_ON and r.subject in inp.claims:
            depends.setdefault(r.subject, []).append(r.object)

    base: dict[str, Verification] = {}
    for cid, c in inp.claims.items():
        sup_teams, any_checked, partial, replicated = set(), False, False, False
        src_retracted = False
        for eid in c.evidence:
            e = inp.evidence.get(eid)
            if e is None:
                continue
            if e.source_id in retracted:
                src_retracted = True
                continue
            if e.evidence_kind in REPLICATION_KINDS:
                if e.execution is None or e.execution.environment.get("mock") == "true":
                    continue  # mock runs exercise the write-back loop but are never evidence
                # an actual code run is its own checked, independent source
                sup_teams.add(team.get(e.source_id, e.source_id))
                any_checked = True
                replicated = True
                continue
            a = inp.assertions.get(e.assertion_id) if e.assertion_id else None
            status = a.check.status if a else CheckStatus.UNCHECKED
            if status == CheckStatus.SUPPORTED:
                sup_teams.add(team.get(e.source_id, e.source_id))
                any_checked = True
            elif status == CheckStatus.PARTIAL:
                any_checked = True
                partial = True
        if len(sup_teams) >= 2:
            level = 2
        elif any_checked:
            level = 1
        else:
            level = 0
        # level 3 = computationally reproduced: a real code run AND at least one other independent
        # source agreeing (a single agent run on its own is only level 1)
        if replicated and len(sup_teams) >= 2:
            level = max(level, 3)
        flags = set()
        if partial and len(sup_teams) < 2:
            level = min(level, 1)
            flags.add(Flag.PENDING_REVIEW)
        if cid in disputed:
            flags.add(Flag.DISPUTED)
        if src_retracted:
            flags.add(Flag.SOURCE_RETRACTED)
        if cid in superseded:
            flags.add(Flag.SUPERSEDED)
        base[cid] = Verification(level=level, effective_level=level, independent_sources=len(sup_teams),
                                 flags=frozenset(flags))

    # propagation along depends_on (memoised DFS; cycles are cut and flagged for review)
    done: dict[str, Verification] = {}
    visiting: set[str] = set()

    def resolve(cid: str) -> Verification:
        if cid in done:
            return done[cid]
        v = base.get(cid)
        if v is None:
            return Verification()
        if cid in visiting:  # cycle
            return v.model_copy(update={"flags": v.flags | {Flag.PENDING_REVIEW}})
        visiting.add(cid)
        eff, flags = v.effective_level, set(v.flags)
        for up in depends.get(cid, []):
            u = resolve(up)
            eff = min(eff, u.effective_level)
            if u.flags & {Flag.SOURCE_RETRACTED, Flag.SUPERSEDED, Flag.UPSTREAM_CHANGED}:
                flags.add(Flag.UPSTREAM_CHANGED)
        visiting.discard(cid)
        done[cid] = v.model_copy(update={"effective_level": eff, "flags": frozenset(flags)})
        return done[cid]

    return {cid: resolve(cid) for cid in inp.claims}


def apply_to_store(store, actor: str = "verify@0.1", batch: int = 500) -> dict:
    """Compute verification for every latest claim and write a new claim version where it
    changed. Returns counts by level and flag."""
    from collections import Counter

    from kb.schema import Provenance

    inp = VerifyInputs(
        claims={c.id: c for c in store.all_latest("claim") if c.merged_into is None},
        evidence={e.id: e for e in store.all_latest("evidence")},
        assertions={a.id: a for a in store.all_latest("assertion")},
        sources={s.id: s for s in store.all_latest("source")},
        relations=list(store.all_latest("relation")),
    )
    result = compute(inp)
    prov = Provenance(actor=actor, method="verify")
    changed = [inp.claims[cid].next_version(prov, verification=v)
               for cid, v in result.items() if inp.claims[cid].verification != v]
    for i in range(0, len(changed), batch):
        p = store.submit(changed[i:i + batch], author=actor, rationale="verification levels")
        if p.status != "merged":
            raise RuntimeError(f"verification proposal not merged: {p.risk_reasons[:3]}")
    return {
        "claims": len(result), "updated": len(changed),
        "levels": dict(sorted(Counter(v.level for v in result.values()).items())),
        "effective": dict(sorted(Counter(v.effective_level for v in result.values()).items())),
        "flags": dict(Counter(f.value for v in result.values() for f in v.flags)),
        "teams": len(set(team_of(list(inp.sources.values())).values())), "sources": len(inp.sources),
    }
