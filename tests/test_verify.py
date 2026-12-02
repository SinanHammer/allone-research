from conftest import PROV, make_assertion, make_claim, make_source

from kb.schema import (
    CheckResult, CheckStatus, Evidence, EvidenceKind, Flag, Locator, Relation, RelationType, RetractionStatus,
)
from kb.verify import VerifyInputs, author_key, compute, team_of


def src(i, authors, **kw):
    return make_source(i, authors=tuple(authors), **kw)


def ev(i, source_id, assertion_id):
    return Evidence(id=f"evidence:e{i}", provenance=PROV, source_id=source_id, assertion_id=assertion_id,
                    evidence_kind=EvidenceKind.BENCHMARK_TABLE, locator=Locator(table="Table 1", quote="x"))


def checked(i, source_id, status):
    a = make_assertion(i, source_id=source_id)
    return a.next_version(PROV, check=CheckResult(status=status, checker="model:test"))


def test_author_key_and_teams():
    assert author_key("Elias Frantar") == author_key("E. Frantar") == "frantar e"
    s = [src(1, ["Elias Frantar", "Dan Alistarh"]), src(2, ["Dan Alistarh", "X Y"]), src(3, ["Ji Lin"]),
         src(4, ["X Y"])]
    t = team_of(s)
    assert t["source:s1"] == t["source:s2"] == t["source:s4"] != t["source:s3"]  # transitive


def inputs(sources, assertions, evidence, claims, relations=()):
    return VerifyInputs(claims={c.id: c for c in claims}, evidence={e.id: e for e in evidence},
                        assertions={a.id: a for a in assertions}, sources={s.id: s for s in sources},
                        relations=list(relations))


def test_levels_and_independence():
    S = [src(1, ["A One"]), src(2, ["B Two"]), src(3, ["A One", "C Three"])]  # s3 same team as s1
    A = [checked(1, "source:s1", CheckStatus.SUPPORTED), checked(2, "source:s2", CheckStatus.SUPPORTED),
         checked(3, "source:s3", CheckStatus.SUPPORTED), checked(4, "source:s2", CheckStatus.PARTIAL)]
    E = [ev(i, a.source_id, a.id) for i, a in enumerate(A, 1)]
    c_two = make_claim(1, assertions=("assertion:a1", "assertion:a2"), evidence=("evidence:e1", "evidence:e2"))
    c_same_team = make_claim(2, assertions=("assertion:a1", "assertion:a3"), evidence=("evidence:e1", "evidence:e3"))
    c_partial = make_claim(3, assertions=("assertion:a4",), evidence=("evidence:e4",))
    c_none = make_claim(4, assertions=("assertion:a1",), evidence=())
    v = compute(inputs(S, A, E, [c_two, c_same_team, c_partial, c_none]))
    assert (v["claim:c1"].level, v["claim:c1"].independent_sources) == (2, 2)
    assert (v["claim:c2"].level, v["claim:c2"].independent_sources) == (1, 1)
    assert v["claim:c3"].level == 1 and Flag.PENDING_REVIEW in v["claim:c3"].flags
    assert v["claim:c4"].level == 0


def test_flags_and_propagation():
    S = [src(1, ["A One"]), src(2, ["B Two"], retraction=RetractionStatus.RETRACTED)]
    A = [checked(1, "source:s1", CheckStatus.SUPPORTED), checked(2, "source:s2", CheckStatus.SUPPORTED)]
    E = [ev(1, "source:s1", "assertion:a1"), ev(2, "source:s2", "assertion:a2")]
    up = make_claim(1, assertions=("assertion:a2",), evidence=("evidence:e2",))       # retracted source
    mid = make_claim(2, assertions=("assertion:a1",), evidence=("evidence:e1",))      # depends on up
    other = make_claim(3, assertions=("assertion:a1",), evidence=("evidence:e1",))
    R = [Relation(id="relation:r1", provenance=PROV, relation_type=RelationType.DEPENDS_ON, subject="claim:c2", object="claim:c1"),
         Relation(id="relation:r2", provenance=PROV, relation_type=RelationType.CONTRADICTS, subject="claim:c3", object="claim:c2")]
    v = compute(inputs(S, A, E, [up, mid, other], R))
    assert v["claim:c1"].level == 0 and Flag.SOURCE_RETRACTED in v["claim:c1"].flags
    assert v["claim:c2"].level == 1 and v["claim:c2"].effective_level == 0
    assert Flag.UPSTREAM_CHANGED in v["claim:c2"].flags and Flag.DISPUTED in v["claim:c2"].flags
    assert Flag.DISPUTED in v["claim:c3"].flags and Flag.UPSTREAM_CHANGED not in v["claim:c3"].flags


def test_depends_cycle_is_cut_and_flagged():
    S = [src(1, ["A One"])]
    A = [checked(1, "source:s1", CheckStatus.SUPPORTED)]
    E = [ev(1, "source:s1", "assertion:a1")]
    c1 = make_claim(1, assertions=("assertion:a1",), evidence=("evidence:e1",))
    c2 = make_claim(2, assertions=("assertion:a1",), evidence=("evidence:e1",))
    R = [Relation(id="relation:r1", provenance=PROV, relation_type=RelationType.DEPENDS_ON, subject="claim:c1", object="claim:c2"),
         Relation(id="relation:r2", provenance=PROV, relation_type=RelationType.DEPENDS_ON, subject="claim:c2", object="claim:c1")]
    v = compute(inputs(S, A, E, [c1, c2], R))
    assert v["claim:c1"].effective_level == 1 and v["claim:c2"].effective_level == 1
