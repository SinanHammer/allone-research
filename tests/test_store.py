import sqlite3

import pytest

from conftest import PROV, make_assertion, make_claim, make_evidence, make_source
from kb.schema import Origin, Relation, RelationType, ReviewStatus, Verification
from kb.store import ConflictError, IntegrityError, RiskPolicy, Store, StoreError

P2 = PROV.model_copy(update={"method": "update"})


def rel(i, t, s, o, **kw):
    return Relation(id=f"relation:r{i}", provenance=PROV, relation_type=t, subject=s, object=o, **kw)


def test_submit_low_risk_auto_merges(seeded):
    c = seeded.get("claim:c1")
    assert c is not None and c.version == 1
    assert seeded.review_queue() == []


def test_records_table_is_append_only(seeded):
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        seeded.db.execute("UPDATE records SET body = '{}'")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        seeded.db.execute("DELETE FROM records")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        seeded.db.execute("DELETE FROM change_proposals")


def test_versioning_and_history(seeded):
    c1 = seeded.get("claim:c1")
    seeded.submit([c1.next_version(P2, statement="edited")], author="t", rationale="edit")
    assert seeded.get("claim:c1").statement == "edited"
    assert [c.version for c in seeded.history("claim:c1")] == [1, 2]
    assert seeded.get("claim:c1", version=1).statement == c1.statement


def test_stale_version_conflicts(seeded):
    c1 = seeded.get("claim:c1")
    seeded.submit([c1.next_version(P2, statement="a")], author="t", rationale="a")
    with pytest.raises(ConflictError):
        seeded.submit([c1.next_version(P2, statement="b")], author="t", rationale="b")
    with pytest.raises(ConflictError):
        seeded.submit([make_source()], author="t", rationale="duplicate create")


def test_conflict_detected_at_merge_time(seeded):
    c1 = seeded.get("claim:c1")
    # two proposals off the same base; the second must fail on merge
    p1 = seeded.propose([c1.next_version(P2, statement="a")], author="t", rationale="a")
    p2 = seeded.propose([c1.next_version(P2, statement="b")], author="t", rationale="b")
    seeded.merge(p1.change_id, actor="t")
    with pytest.raises(ConflictError):
        seeded.merge(p2.change_id, actor="t")
    assert seeded.proposal(p2.change_id).status == "proposed"


def test_dangling_reference_rejected(store):
    with pytest.raises(IntegrityError):
        store.submit([make_assertion()], author="t", rationale="no source")
    assert store.get("assertion:a1") is None  # transaction rolled back


def test_one_version_per_id_per_proposal(seeded):
    with pytest.raises(StoreError):
        seeded.propose([make_source(2), make_source(2)], author="t", rationale="dup")


def test_appending_evidence_is_low_risk_even_at_high_level(seeded):
    c1 = seeded.get("claim:c1")
    c2 = c1.next_version(P2, verification=Verification(level=2, effective_level=2, independent_sources=2))
    seeded.submit([c2], author="t", rationale="raise level")
    seeded.submit(
        [make_source(2), make_assertion(2, source_id="source:s2"), make_evidence(2, "source:s2", "assertion:a2")],
        author="t",
        rationale="new paper",
    )
    c = seeded.get("claim:c1")
    c3 = c.next_version(P2, assertions=c.assertions + ("assertion:a2",), evidence=c.evidence + ("evidence:e2",))
    p = seeded.submit([c3], author="t", rationale="append")
    assert p.risk == "low" and p.status == "merged"


def test_changing_a_level2_claim_is_high_risk(seeded):
    c1 = seeded.get("claim:c1")
    seeded.submit(
        [c1.next_version(P2, verification=Verification(level=2, effective_level=2))], author="t", rationale="lvl"
    )
    c = seeded.get("claim:c1")
    p = seeded.submit([c.next_version(P2, statement="rewritten")], author="t", rationale="rewrite")
    assert p.risk == "high" and p.status == "proposed"
    assert [q.change_id for q in seeded.review_queue()] == [p.change_id]
    assert seeded.get("claim:c1").statement != "rewritten"
    merged = seeded.merge(p.change_id, actor="human:reviewer", note="ok")
    assert merged.status == "merged" and seeded.get("claim:c1").statement == "rewritten"
    with pytest.raises(StoreError):
        seeded.reject(p.change_id, actor="human:reviewer", note="too late")


def test_contradicting_level2_claim_is_high_risk_and_rejectable(seeded):
    c1 = seeded.get("claim:c1")
    seeded.submit(
        [c1.next_version(P2, verification=Verification(level=2, effective_level=2))], author="t", rationale="lvl"
    )
    seeded.submit([make_claim(2)], author="t", rationale="second claim")
    p = seeded.submit([rel(1, RelationType.CONTRADICTS, "claim:c2", "claim:c1")], author="t", rationale="x")
    assert p.risk == "high"
    r = seeded.reject(p.change_id, actor="human:reviewer", note="different conditions")
    assert r.status == "rejected" and seeded.get("relation:r1") is None


def test_many_dependents_make_changes_high_risk():
    s = Store(":memory:", policy=RiskPolicy(high_dependents=2))
    s.submit([make_source(), make_assertion(), make_evidence(), make_claim(1), make_claim(2), make_claim(3)],
             author="t", rationale="seed")
    s.submit([rel(1, RelationType.DEPENDS_ON, "claim:c2", "claim:c1"),
              rel(2, RelationType.DEPENDS_ON, "claim:c3", "claim:c1")], author="t", rationale="deps")
    assert sorted(s.dependents("claim:c1")) == ["claim:c2", "claim:c3"]
    p = s.submit([s.get("claim:c1").next_version(P2, statement="x")], author="t", rationale="edit")
    assert p.risk == "high" and "2 dependents" in p.risk_reasons[0]


def test_agent_claim_not_dependable_until_reviewed(seeded):
    agent = make_claim(9, assertions=(), evidence=(), origin=Origin.AGENT)
    seeded.submit([agent], author="agent", rationale="hypothesis result")
    with pytest.raises(IntegrityError, match="not dependable"):
        seeded.submit([rel(1, RelationType.DEPENDS_ON, "claim:c1", "claim:c9")], author="t", rationale="dep")
    seeded.submit([seeded.get("claim:c9").next_version(P2, review=ReviewStatus.APPROVED)],
                  author="human:reviewer", rationale="approve")
    p = seeded.submit([rel(1, RelationType.DEPENDS_ON, "claim:c1", "claim:c9")], author="t", rationale="dep")
    assert p.status == "merged"


def test_cannot_merge_into_merged_claim(seeded):
    seeded.submit([make_claim(2), make_claim(3)], author="t", rationale="more")
    seeded.submit([seeded.get("claim:c2").next_version(P2, merged_into="claim:c1")], author="t", rationale="m")
    with pytest.raises(IntegrityError):
        seeded.submit([seeded.get("claim:c3").next_version(P2, merged_into="claim:c2")], author="t", rationale="m")


def test_merge_is_reversible_by_new_version(seeded):
    seeded.submit([make_claim(2)], author="t", rationale="more")
    seeded.submit([seeded.get("claim:c2").next_version(P2, merged_into="claim:c1")], author="t", rationale="merge")
    seeded.submit([seeded.get("claim:c2").next_version(P2, merged_into=None)], author="t", rationale="split")
    h = seeded.history("claim:c2")
    assert [c.merged_into for c in h] == [None, "claim:c1", None]


def test_relation_retraction_keeps_history(seeded):
    seeded.submit([make_claim(2)], author="t", rationale="more")
    seeded.submit([rel(1, RelationType.REFINES, "claim:c2", "claim:c1")], author="t", rationale="r")
    r = seeded.get("relation:r1")
    seeded.submit([r.next_version(P2, active=False)], author="t", rationale="retract")
    assert seeded.relations(object="claim:c1") == []
    assert len(seeded.relations(object="claim:c1", active_only=False)) == 1


def test_persistence_on_disk(tmp_path):
    path = tmp_path / "kb.sqlite"
    s = Store(path)
    s.submit([make_source()], author="t", rationale="seed")
    s.close()
    s2 = Store(path)
    assert s2.get("source:s1").title == "Paper 1"
    s2.close()
