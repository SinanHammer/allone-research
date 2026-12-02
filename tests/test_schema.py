from datetime import datetime, timezone

import pytest
from pydantic import TypeAdapter, ValidationError

from conftest import PROV, make_assertion, make_claim, make_source
from kb.schema import (
    AnyRecord,
    ClaimType,
    Evidence,
    EvidenceKind,
    ExecutionRecord,
    Flag,
    Granularity,
    Hypothesis,
    HypothesisStatus,
    License,
    Locator,
    Origin,
    Quantity,
    Relation,
    RelationType,
    ReviewStatus,
    Verification,
    kind_of,
    new_id,
)


def test_new_id_and_kind_of():
    i = new_id("claim")
    assert kind_of(i) == "claim"
    with pytest.raises(ValueError):
        kind_of("bogus:1")
    with pytest.raises(ValueError):
        kind_of("claim:has space")


def test_id_prefix_must_match_class():
    with pytest.raises(ValidationError):
        make_claim(id="source:x")


def test_records_are_immutable():
    c = make_claim()
    with pytest.raises(ValidationError):
        c.statement = "changed"


def test_next_version_bumps_and_revalidates():
    c = make_claim()
    p2 = PROV.model_copy(update={"method": "edit"})
    c2 = c.next_version(p2, statement="new text")
    assert c2.version == 2 and c2.statement == "new text" and c.version == 1
    with pytest.raises(ValidationError):
        c.next_version(p2, quantity=None)  # quantitative claim without quantity


def test_locator_requires_anchor_and_quote():
    with pytest.raises(ValidationError):
        Locator(quote="x")
    with pytest.raises(ValidationError):
        Locator(page=1, quote="")
    with pytest.raises(ValidationError):
        Locator(page=1, quote="x", char_start=5)
    with pytest.raises(ValidationError):
        Locator(page=1, quote="x", char_start=5, char_end=5)
    assert Locator(section="4.2", quote="x").section == "4.2"


def test_assertion_needs_locator_and_citation_reference():
    with pytest.raises(ValidationError):
        make_assertion(locator=None)
    with pytest.raises(ValidationError):
        make_assertion(is_citation=True)
    a = make_assertion(is_citation=True, cited_reference="Frantar et al. 2022")
    assert a.is_citation


def test_source_identifier_and_license():
    with pytest.raises(ValidationError):
        make_source(arxiv_id=None)
    assert not make_source().fulltext_storable
    assert make_source(license=License.CC_BY).fulltext_storable


def test_claim_rules():
    with pytest.raises(ValidationError):
        make_claim(quantity=None)
    with pytest.raises(ValidationError):
        make_claim(assertions=())  # literature claim without assertion
    agent = make_claim(assertions=(), origin=Origin.AGENT)
    assert not agent.dependable
    assert agent.model_copy(update={"review": ReviewStatus.APPROVED}).dependable
    with pytest.raises(ValidationError):
        make_claim(merged_into="claim:c1")
    with pytest.raises(ValidationError):
        make_claim(entities=("claim:x",))


def test_quantity_range_order():
    assert Quantity(property="p", value=(2.0, 4.0)).value == (2.0, 4.0)
    with pytest.raises(ValidationError):
        Quantity(property="p", value=(4.0, 2.0))


def test_verification_effective_level_capped():
    with pytest.raises(ValidationError):
        Verification(level=1, effective_level=2)
    v = Verification(level=2, effective_level=1, flags=frozenset({Flag.DISPUTED}))
    assert Flag.DISPUTED in v.flags


def test_evidence_code_run_needs_execution_record():
    with pytest.raises(ValidationError):
        Evidence(id="evidence:x", provenance=PROV, source_id="source:s1", evidence_kind=EvidenceKind.CODE_RUN)
    e = Evidence(
        id="evidence:x",
        provenance=PROV,
        source_id="source:s1",
        evidence_kind=EvidenceKind.CODE_RUN,
        execution=ExecutionRecord(command="python run.py", code_ref="https://example/repo@abc", hardware="RTX 4090"),
    )
    assert e.locator is None
    with pytest.raises(ValidationError):
        Evidence(id="evidence:y", provenance=PROV, source_id="source:s1", evidence_kind=EvidenceKind.EXPERIMENT)


def test_relation_endpoint_rules():
    Relation(id="relation:r1", provenance=PROV, relation_type=RelationType.SUPPORTS, subject="evidence:e1", object="claim:c1")
    Relation(id="relation:r2", provenance=PROV, relation_type=RelationType.DEPENDS_ON, subject="hypothesis:h1", object="claim:c1")
    with pytest.raises(ValidationError):  # claims cannot depend on hypotheses
        Relation(id="relation:r3", provenance=PROV, relation_type=RelationType.DEPENDS_ON, subject="claim:c1", object="hypothesis:h1")
    with pytest.raises(ValidationError):
        Relation(id="relation:r4", provenance=PROV, relation_type=RelationType.SUPPORTS, subject="claim:c1", object="claim:c2")
    with pytest.raises(ValidationError):
        Relation(id="relation:r5", provenance=PROV, relation_type=RelationType.CONTRADICTS, subject="claim:c1", object="claim:c1")


def test_hypothesis_testing_requires_preregistration():
    base = dict(id="hypothesis:h1", provenance=PROV, statement="s", rationale="r", based_on=("claim:c1",))
    Hypothesis(**base)
    with pytest.raises(ValidationError):
        Hypothesis(**base, based_on_extra=1)  # extra fields forbidden
    with pytest.raises(ValidationError):
        Hypothesis(**{**base, "status": HypothesisStatus.TESTING})
    Hypothesis(
        **{**base, "status": HypothesisStatus.TESTING},
        prediction="p",
        success_criteria="c",
        preregistered_at=datetime.now(timezone.utc),
    )
    with pytest.raises(ValidationError):
        Hypothesis(**{**base, "based_on": ()})


def test_discriminated_roundtrip():
    adapter = TypeAdapter(AnyRecord)
    for rec in (make_source(), make_assertion(), make_claim()):
        back = adapter.validate_json(rec.model_dump_json())
        assert back == rec and type(back) is type(rec)
