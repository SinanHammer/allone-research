"""Append-only SQLite store (handoff §3 principle 2, §4 step 7).

* `records` holds every version of every object; UPDATE and DELETE are blocked by triggers.
* All writes go through a change proposal: an immutable diff (full new record versions) with
  author, rationale and a risk class. Low-risk proposals can be merged automatically; high-risk
  ones wait for a human. A proposal's outcome is one row in `change_events`.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Optional

from pydantic import TypeAdapter

from kb.schema import AnyRecord, Claim, Hypothesis, Record, Relation, RelationType, kind_of
from kb.store.policy import RiskPolicy, classify

_ADAPTER = TypeAdapter(AnyRecord)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id          TEXT NOT NULL,
    version     INTEGER NOT NULL CHECK (version >= 1),
    kind        TEXT NOT NULL,
    body        TEXT NOT NULL,
    change_id   TEXT NOT NULL REFERENCES change_proposals(change_id),
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (id, version)
);
CREATE TABLE IF NOT EXISTS change_proposals (
    change_id    TEXT PRIMARY KEY,
    author       TEXT NOT NULL,
    rationale    TEXT NOT NULL,
    ops          TEXT NOT NULL,
    risk         TEXT NOT NULL CHECK (risk IN ('low', 'high')),
    risk_reasons TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS change_events (
    seq       INTEGER PRIMARY KEY AUTOINCREMENT,
    change_id TEXT NOT NULL UNIQUE REFERENCES change_proposals(change_id),
    event     TEXT NOT NULL CHECK (event IN ('merged', 'rejected')),
    actor     TEXT NOT NULL,
    note      TEXT,
    at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS records_kind ON records(kind);
CREATE INDEX IF NOT EXISTS records_rel_object ON records(json_extract(body, '$.object')) WHERE kind = 'relation';
CREATE INDEX IF NOT EXISTS records_rel_subject ON records(json_extract(body, '$.subject')) WHERE kind = 'relation';
CREATE VIEW IF NOT EXISTS latest AS
    SELECT r.* FROM records r
    JOIN (SELECT id, MAX(version) AS v FROM records GROUP BY id) m ON r.id = m.id AND r.version = m.v;
"""

_TRIGGERS = [
    f"CREATE TRIGGER IF NOT EXISTS no_{op}_{table} BEFORE {op.upper()} ON {table} "
    f"BEGIN SELECT RAISE(ABORT, '{table} is append-only'); END;"
    for table in ("records", "change_proposals", "change_events")
    for op in ("update", "delete")
]


class StoreError(Exception):
    pass


class ConflictError(StoreError):
    """A proposal's base version is no longer the latest."""


class IntegrityError(StoreError):
    """A proposal would leave dangling references or break a graph rule."""


@dataclass(frozen=True)
class ChangeProposal:
    change_id: str
    author: str
    rationale: str
    records: tuple[Record, ...]
    risk: str
    risk_reasons: tuple[str, ...]
    created_at: str
    status: str  # 'proposed' | 'merged' | 'rejected'


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dump(rec: Record) -> str:
    return rec.model_dump_json()


def _load(body: str) -> Record:
    return _ADAPTER.validate_json(body)


class Store:
    def __init__(self, path: str | Path = ":memory:", policy: RiskPolicy = RiskPolicy()):
        self.policy = policy
        self.db = sqlite3.connect(str(path), isolation_level=None)  # explicit transactions
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(_SCHEMA)
        for t in _TRIGGERS:
            self.db.execute(t)

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------ reads

    def get(self, record_id: str, version: Optional[int] = None) -> Optional[Record]:
        if version is None:
            row = self.db.execute("SELECT body FROM latest WHERE id = ?", (record_id,)).fetchone()
        else:
            row = self.db.execute(
                "SELECT body FROM records WHERE id = ? AND version = ?", (record_id, version)
            ).fetchone()
        return _load(row[0]) if row else None

    def history(self, record_id: str) -> list[Record]:
        rows = self.db.execute("SELECT body FROM records WHERE id = ? ORDER BY version", (record_id,))
        return [_load(r[0]) for r in rows]

    def all_latest(self, kind: Optional[str] = None) -> Iterator[Record]:
        if kind is None:
            rows = self.db.execute("SELECT body FROM latest ORDER BY id")
        else:
            rows = self.db.execute("SELECT body FROM latest WHERE kind = ? ORDER BY id", (kind,))
        for (body,) in rows:
            yield _load(body)

    def relations(
        self,
        *,
        subject: Optional[str] = None,
        object: Optional[str] = None,
        relation_type: Optional[RelationType] = None,
        active_only: bool = True,
    ) -> list[Relation]:
        sql = "SELECT body FROM latest WHERE kind = 'relation'"
        args: list = []
        if subject is not None:
            sql += " AND json_extract(body, '$.subject') = ?"
            args.append(subject)
        if object is not None:
            sql += " AND json_extract(body, '$.object') = ?"
            args.append(object)
        if relation_type is not None:
            sql += " AND json_extract(body, '$.relation_type') = ?"
            args.append(relation_type.value)
        if active_only:
            sql += " AND json_extract(body, '$.active') = 1"
        return [_load(r[0]) for r in self.db.execute(sql, args)]  # type: ignore[misc]

    def dependents(self, claim_id: str) -> list[str]:
        """Ids that depend on `claim_id` directly."""
        return [r.subject for r in self.relations(object=claim_id, relation_type=RelationType.DEPENDS_ON)]

    # ------------------------------------------------------------ proposals

    def propose(self, records: Iterable[Record], *, author: str, rationale: str) -> ChangeProposal:
        recs = tuple(records)
        if not recs:
            raise StoreError("empty proposal")
        ids = [r.id for r in recs]
        if len(ids) != len(set(ids)):
            raise StoreError("a proposal may contain at most one version per id")
        self._check_versions(recs)
        risk, reasons = classify(
            list(recs), self.get, lambda cid: len(self.dependents(cid)), self.policy
        )
        change_id = f"change:{uuid.uuid4().hex[:16]}"
        created = _now()
        self.db.execute(
            "INSERT INTO change_proposals VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                change_id,
                author,
                rationale,
                json.dumps([json.loads(_dump(r)) for r in recs], ensure_ascii=False),
                risk,
                json.dumps(reasons, ensure_ascii=False),
                created,
            ),
        )
        return ChangeProposal(change_id, author, rationale, recs, risk, tuple(reasons), created, "proposed")

    def submit(
        self, records: Iterable[Record], *, author: str, rationale: str, auto_merge_low_risk: bool = True
    ) -> ChangeProposal:
        """Propose, then merge immediately if low risk."""
        p = self.propose(records, author=author, rationale=rationale)
        if auto_merge_low_risk and p.risk == "low":
            return self.merge(p.change_id, actor="policy:auto-low-risk")
        return p

    def merge(self, change_id: str, *, actor: str, note: Optional[str] = None) -> ChangeProposal:
        p = self.proposal(change_id)
        if p.status != "proposed":
            raise StoreError(f"{change_id} is already {p.status}")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self._check_versions(p.records)
            self._check_integrity(p.records)
            now = _now()
            for rec in p.records:
                self.db.execute(
                    "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?)",
                    (rec.id, rec.version, rec.KIND, _dump(rec), change_id, now),
                )
            self.db.execute(
                "INSERT INTO change_events (change_id, event, actor, note, at) VALUES (?, 'merged', ?, ?, ?)",
                (change_id, actor, note, now),
            )
            self.db.execute("COMMIT")
        except Exception:
            self.db.execute("ROLLBACK")
            raise
        return self.proposal(change_id)

    def reject(self, change_id: str, *, actor: str, note: str) -> ChangeProposal:
        p = self.proposal(change_id)
        if p.status != "proposed":
            raise StoreError(f"{change_id} is already {p.status}")
        self.db.execute(
            "INSERT INTO change_events (change_id, event, actor, note, at) VALUES (?, 'rejected', ?, ?, ?)",
            (change_id, actor, note, _now()),
        )
        return self.proposal(change_id)

    def proposal(self, change_id: str) -> ChangeProposal:
        row = self.db.execute(
            "SELECT p.change_id, p.author, p.rationale, p.ops, p.risk, p.risk_reasons, p.created_at, e.event "
            "FROM change_proposals p LEFT JOIN change_events e ON e.change_id = p.change_id "
            "WHERE p.change_id = ?",
            (change_id,),
        ).fetchone()
        if row is None:
            raise StoreError(f"no proposal {change_id}")
        recs = tuple(_ADAPTER.validate_python(o) for o in json.loads(row[3]))
        return ChangeProposal(
            row[0], row[1], row[2], recs, row[4], tuple(json.loads(row[5])), row[6], row[7] or "proposed"
        )

    def review_queue(self) -> list[ChangeProposal]:
        rows = self.db.execute(
            "SELECT p.change_id FROM change_proposals p LEFT JOIN change_events e ON e.change_id = p.change_id "
            "WHERE e.change_id IS NULL ORDER BY p.created_at"
        )
        return [self.proposal(r[0]) for r in rows]

    # ------------------------------------------------------------- checks

    def _latest_version(self, record_id: str) -> int:
        row = self.db.execute("SELECT MAX(version) FROM records WHERE id = ?", (record_id,)).fetchone()
        return row[0] or 0

    def _check_versions(self, recs: tuple[Record, ...]) -> None:
        for rec in recs:
            cur = self._latest_version(rec.id)
            if rec.version != cur + 1:
                raise ConflictError(f"{rec.id}: proposed version {rec.version}, latest is {cur}")
            if cur:
                prev_kind = self.db.execute(
                    "SELECT kind FROM records WHERE id = ? LIMIT 1", (rec.id,)
                ).fetchone()[0]
                if prev_kind != rec.KIND:
                    raise IntegrityError(f"{rec.id}: kind cannot change")

    def _check_integrity(self, recs: tuple[Record, ...]) -> None:
        pending = {r.id: r for r in recs}

        def resolve(ref: str) -> Optional[Record]:
            return pending.get(ref) or self.get(ref)

        for rec in recs:
            for ref in _references(rec):
                if resolve(ref) is None:
                    raise IntegrityError(f"{rec.id} references missing {ref}")
            if isinstance(rec, Relation) and rec.active and rec.relation_type == RelationType.DEPENDS_ON:
                target = resolve(rec.object)
                if isinstance(target, Claim) and not target.dependable:
                    raise IntegrityError(
                        f"{rec.subject} cannot depend on {rec.object}: not dependable "
                        "(agent claim without review/level>=3, merged, or rejected)"
                    )
            if isinstance(rec, Claim) and rec.merged_into:
                target = resolve(rec.merged_into)
                if isinstance(target, Claim) and target.merged_into:
                    raise IntegrityError(f"{rec.merged_into} is itself merged; merge into its target instead")


def _references(rec: Record) -> list[str]:
    refs: list[str] = []
    for field in ("source_id", "assertion_id", "goal_id", "merged_into", "subject", "object"):
        v = getattr(rec, field, None)
        if v:
            refs.append(v)
    for field in ("entities", "assertions", "evidence", "based_on", "cites"):
        refs.extend(getattr(rec, field, ()) or ())
    for r in refs:
        kind_of(r)  # validates shape
    return refs
