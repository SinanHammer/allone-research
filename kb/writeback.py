"""Write-back loop (handoff §6, D-022): goal -> hypothesis -> novelty check -> preregistration ->
experiment -> result written back, whether it confirms or refutes.

Every write goes through the store's change proposals (so refuting a level >= 2 claim, or touching
a preregistered prediction, lands in the review queue) and is also appended to an operation log.
The knowledge base is rebuilt from pipeline outputs (scripts/build_kb.py), which replays the log,
so write-back survives rebuilds. Mock experiments are allowed for testing the loop but are labelled
`mock` in their execution record and never raise verification levels (kb/verify.py).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Protocol

from kb.schema import (
    Claim, ClaimType, Evidence, EvidenceKind, ExecutionRecord, Goal, Granularity, Hypothesis, HypothesisStatus,
    License, Origin, Provenance, Quantity, Record, Relation, RelationType, Source, SourceKind, new_id,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _h(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ op log

class OpLog:
    """Append-only JSONL of write-back operations, replayed on rebuild."""

    def __init__(self, path: Optional[Path]):
        self.path = path

    def append(self, op: dict) -> int:
        if self.path is None:
            return -1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        n = len(self.read())
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(op, ensure_ascii=False, default=str) + "\n")
        return n

    def read(self) -> list[dict]:
        if self.path is None or not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.open(encoding="utf-8") if l.strip()]


# ------------------------------------------------------------------ experiments

@dataclass
class ExperimentResult:
    measurements: dict[str, float]
    execution: ExecutionRecord
    description: str
    mock: bool = False
    finished_at: datetime = field(default_factory=_now)


class Experiment(Protocol):
    def run(self) -> ExperimentResult: ...


@dataclass
class MockExperiment:
    """Returns preset numbers. For exercising the loop only: marked mock, never counts as evidence."""

    measurements: dict[str, float]
    description: str = "mock experiment"

    def run(self) -> ExperimentResult:
        ex = ExecutionRecord(command="(mock) no command run", code_ref="kb/writeback.py:MockExperiment",
                             environment={"mock": "true"}, hardware="none")
        return ExperimentResult(dict(self.measurements), ex, self.description, mock=True)


# ------------------------------------------------------------------ criteria

def evaluate(criteria: dict, measurements: dict[str, float]) -> tuple[bool, list[dict]]:
    """criteria = {"checks": [{"measure": name, "target": float, "rel_tol": 0.02, "claim": id?,
                              "role": "predict" | "compare"}], "mode": "all" | "any"}

    `predict` checks decide whether the hypothesis is confirmed; `compare` checks (e.g. the other
    side of a contradiction) do not, but still produce support/refute relations to their claim."""
    results = []
    for c in criteria["checks"]:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", c["measure"]):
            raise ValueError(f"measure name {c['measure']!r} must be [A-Za-z0-9._-]")
        got = measurements.get(c["measure"])
        ok = got is not None and abs(got - c["target"]) <= c.get("rel_tol", 0.0) * abs(c["target"]) + c.get("abs_tol", 0.0)
        results.append({**c, "role": c.get("role", "predict"), "measured": got, "passed": bool(ok)})
    decisive = [r["passed"] for r in results if r["role"] == "predict"]
    if not decisive:
        raise ValueError("criteria need at least one `predict` check")
    passed = all(decisive) if criteria.get("mode", "all") == "all" else any(decisive)
    return passed, results


# ------------------------------------------------------------------ the loop

class WriteBack:
    def __init__(self, store, log: Optional[OpLog] = None, actor: str = "agent:claude-opus-5-5"):
        self.store = store
        self.log = log or OpLog(None)
        self.actor = actor

    # -- plumbing
    def _submit(self, records: list[Record], rationale: str, author: Optional[str] = None):
        author = author or self.actor
        p = self.store.submit(records, author=author, rationale=rationale)
        op = self.log.append({"op": "submit", "author": author, "rationale": rationale,
                              "records": [json.loads(r.model_dump_json()) for r in records]})
        return p, op

    def _prov(self, method: str, actor: Optional[str] = None, **kw) -> Provenance:
        return Provenance(actor=actor or self.actor, method=method, **kw)

    # -- goal (created and ranked by a human)
    def create_goal(self, title: str, description: str, owner: str, priority: int = 0) -> Goal:
        g = Goal(id=new_id("goal"), provenance=self._prov("create-goal", actor=owner), title=title,
                 description=description, owner=owner, priority=priority)
        self._submit([g], f"goal: {title}", author=owner)
        return g

    # -- hypothesis with novelty check
    def propose(self, statement: str, rationale: str, based_on: list[str], goal_id: Optional[str] = None,
                priority: Optional[float] = None, novelty_query: Optional[str] = None) -> Hypothesis:
        for cid in based_on:
            if self.store.get(cid) is None:
                raise ValueError(f"based_on references missing {cid}")
        related, note = self.novelty_check(novelty_query or statement, exclude=set(based_on))
        h = Hypothesis(id=new_id("hypothesis"), provenance=self._prov("propose"), statement=statement,
                       rationale=rationale, based_on=tuple(based_on), goal_id=goal_id, priority=priority,
                       novelty_related=tuple(related), novelty_note=note)
        self._submit([h], f"propose hypothesis: {statement[:80]}")
        return h

    def novelty_check(self, text: str, exclude: set[str] = frozenset(), limit: int = 5) -> tuple[list[str], str]:
        """Earlier hypotheses on the same subject (any status, incl. refuted) and the closest claims."""
        from kb.pipeline.semantic import _tokens

        q = set(_tokens(text))
        prior = []
        for h in self.store.all_latest("hypothesis"):
            overlap = len(q & set(_tokens(h.statement))) / max(1, len(q))
            if overlap >= 0.5:
                prior.append((overlap, h))
        prior.sort(key=lambda x: -x[0])
        from kb.query import KB

        claims = [v.claim_id for v in KB(self.store).search(text, limit=limit) if v.claim_id not in exclude]
        ids = [h.id for _, h in prior[:limit]] + claims
        note = (f"{len(prior)} earlier hypotheses on this subject "
                f"({', '.join(sorted({h.status.value for _, h in prior})) or 'none'}); "
                f"{len(claims)} closely related claims")
        return ids, note

    # -- preregistration (freezes prediction and criteria)
    def preregister(self, hyp_id: str, prediction: str, criteria: dict) -> Hypothesis:
        h = self.store.get(hyp_id)
        if not isinstance(h, Hypothesis) or h.status != HypothesisStatus.PROPOSED:
            raise ValueError("only a proposed hypothesis can be preregistered")
        if h.preregistered_at is not None:
            raise ValueError("already preregistered")
        h2 = h.next_version(self._prov("preregister"), prediction=prediction,
                            success_criteria=json.dumps(criteria, sort_keys=True), preregistered_at=_now(),
                            status=HypothesisStatus.TESTING)
        self._submit([h2], f"preregister {hyp_id}")
        return h2

    # -- result write-back (always, whether confirmed or refuted)
    def record_result(self, hyp_id: str, result: ExperimentResult) -> dict:
        h = self.store.get(hyp_id)
        if not isinstance(h, Hypothesis) or h.status != HypothesisStatus.TESTING:
            raise ValueError("results can only be recorded for a hypothesis under test")
        if result.finished_at < h.preregistered_at:
            raise ValueError("result predates preregistration")
        criteria = json.loads(h.success_criteria)
        passed, checks = evaluate(criteria, result.measurements)
        run = _h(hyp_id, result.finished_at.isoformat())
        tag = "MOCK " if result.mock else ""
        src = Source(id=f"source:run-{run}", provenance=self._prov("experiment"), source_kind=SourceKind.EXPERIMENT_LOG,
                     title=f"{tag}{result.description}", url=f"run://{run}", license=License.CC0,
                     raw_path=result.execution.output_path)
        records: list[Record] = [src]
        ev_ids, rels, agent_claims, attach = [], [], [], []
        seen_measures: dict[str, str] = {}
        for c in checks:
            if c["measured"] is None:
                continue
            if c["measure"] in seen_measures:  # one measurement compared to several claims
                ev_id = seen_measures[c["measure"]]
                target = self.store.get(c["claim"]) if c.get("claim") else None
                if isinstance(target, Claim):
                    rt = RelationType.SUPPORTS if c["passed"] else RelationType.REFUTES
                    rels.append(Relation(id=f"relation:{_h(rt.value, ev_id, target.id)}", provenance=self._prov("experiment"),
                                         relation_type=rt, subject=ev_id, object=target.id,
                                         note=f"{tag}measured {c['measured']:g} vs {c['target']:g} (rel_tol {c.get('rel_tol', 0)})"))
                    if c["passed"] and not result.mock:
                        attach.append((target.id, ev_id))
                continue
            target = self.store.get(c["claim"]) if c.get("claim") else None
            ev = Evidence(id=f"evidence:run-{run}-{c['measure']}", provenance=self._prov("experiment"),
                          source_id=src.id, evidence_kind=EvidenceKind.CODE_RUN, method=result.description,
                          conditions={"measure": c["measure"], "mock": result.mock}, execution=result.execution)
            ev_ids.append(ev.id)
            seen_measures[c["measure"]] = ev.id
            records.append(ev)
            conds = dict(target.conditions) if isinstance(target, Claim) else {}
            prop = target.quantity.property if isinstance(target, Claim) and target.quantity else c["measure"]
            agent_claims.append(Claim(
                id=f"claim:run-{run}-{c['measure']}", provenance=self._prov("experiment"),
                statement=f"{tag}Measured {c['measure']} = {c['measured']:g} ({result.description})",
                claim_type=ClaimType.QUANTITATIVE_MEASUREMENT, granularity=Granularity.DATA_POINT,
                quantity=Quantity(property=prop, value=float(c["measured"])), conditions={**conds, "run": run},
                evidence=(ev.id,), origin=Origin.AGENT))
            if isinstance(target, Claim):
                rt = RelationType.SUPPORTS if c["passed"] else RelationType.REFUTES
                rels.append(Relation(id=f"relation:{_h(rt.value, ev.id, target.id)}", provenance=self._prov("experiment"),
                                     relation_type=rt, subject=ev.id, object=target.id,
                                     note=f"{tag}measured {c['measured']:g} vs {c['target']:g} (rel_tol {c.get('rel_tol', 0)})"))
                if c["passed"] and not result.mock:
                    attach.append((target.id, ev.id))
        decisive = {seen_measures[c["measure"]] for c in checks if c["role"] == "predict" and c["measure"] in seen_measures}
        for eid in ev_ids:
            if eid not in decisive:
                continue
            rt = RelationType.SUPPORTS if passed else RelationType.REFUTES
            rels.append(Relation(id=f"relation:{_h(rt.value, eid, hyp_id)}", provenance=self._prov("experiment"),
                                 relation_type=rt, subject=eid, object=hyp_id))
        p_records, op_records = self._submit(records + agent_claims, f"{tag}experiment results for {hyp_id}")
        # relations separately: refuting a level >= 2 claim must wait for review without blocking the rest
        p_rel, op_rel = self._submit(rels, f"{tag}support/refute relations from {hyp_id}")
        attached = self._attach(attach)
        status = HypothesisStatus.CONFIRMED if passed else HypothesisStatus.REFUTED
        h_now = self.store.get(hyp_id)
        h3 = h_now.next_version(self._prov("record-result"), status=status, result_evidence=tuple(ev_ids))
        p_h, _ = self._submit([h3], f"{tag}{status.value}: {hyp_id}")
        return {"passed": passed, "checks": checks, "run": run, "mock": result.mock,
                "proposals": {"records": p_records.status, "relations": p_rel.status, "hypothesis": p_h.status},
                "relations_op": op_rel, "relations_change": p_rel.change_id, "attached": attached}

    def _attach(self, pairs: list[tuple[str, str]]) -> int:
        n = 0
        for cid, eid in pairs:
            c = self.store.get(cid)
            if eid in c.evidence:
                continue
            c2 = c.next_version(self._prov("attach-evidence"), evidence=c.evidence + (eid,))
            self.store.submit([c2], author=self.actor, rationale=f"attach {eid}")
            self.log.append({"op": "attach_evidence", "claim_id": cid, "evidence_id": eid})
            n += 1
        return n

    # -- human review of a held proposal, logged so a rebuild repeats the decision
    def review(self, op_index: int, change_id: str, decision: str, reviewer: str, note: str = "") -> None:
        if decision == "merge":
            self.store.merge(change_id, actor=reviewer, note=note)
        elif decision == "reject":
            self.store.reject(change_id, actor=reviewer, note=note or "rejected")
        else:
            raise ValueError(decision)
        self.log.append({"op": "review", "target_op": op_index, "decision": decision, "reviewer": reviewer, "note": note})


def replay(store, log: OpLog) -> dict:
    """Re-apply a write-back log to a freshly built store. Returns counts."""
    from pydantic import TypeAdapter

    from kb.schema import AnyRecord

    adapter = TypeAdapter(AnyRecord)
    change_of_op: dict[int, str] = {}
    counts = {"submit": 0, "attach_evidence": 0, "review": 0, "held": 0}
    for i, op in enumerate(log.read()):
        if op["op"] == "submit":
            recs = [adapter.validate_python(r) for r in op["records"]]
            p = store.submit(recs, author=op["author"], rationale=op["rationale"])
            change_of_op[i] = p.change_id
            counts["submit"] += 1
            counts["held"] += p.status == "proposed"
        elif op["op"] == "attach_evidence":
            c = store.get(op["claim_id"])
            if c is not None and op["evidence_id"] not in c.evidence:
                c2 = c.next_version(Provenance(actor="replay", method="attach-evidence"),
                                    evidence=c.evidence + (op["evidence_id"],))
                store.submit([c2], author="replay", rationale=f"attach {op['evidence_id']}")
            counts["attach_evidence"] += 1
        elif op["op"] == "review":
            cid = change_of_op.get(op["target_op"])
            if cid and store.proposal(cid).status == "proposed":
                if op["decision"] == "merge":
                    store.merge(cid, actor=op["reviewer"], note=op.get("note"))
                else:
                    store.reject(cid, actor=op["reviewer"], note=op.get("note") or "rejected")
                counts["held"] -= 1
            counts["review"] += 1
    return counts
