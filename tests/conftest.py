import pytest

from kb.schema import (
    Assertion,
    Claim,
    ClaimType,
    Evidence,
    EvidenceKind,
    Granularity,
    License,
    Locator,
    Provenance,
    Quantity,
    Source,
    SourceKind,
)
from kb.store import Store

PROV = Provenance(actor="test", method="fixture")


@pytest.fixture
def prov():
    return PROV


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def make_source(i: int = 1, **kw) -> Source:
    data = dict(
        id=f"source:s{i}",
        provenance=PROV,
        source_kind=SourceKind.PAPER,
        title=f"Paper {i}",
        arxiv_id=f"2210.1732{i}",
        license=License.ARXIV_NONEXCLUSIVE,
    )
    data.update(kw)
    return Source(**data)


def make_assertion(i: int = 1, source_id: str = "source:s1", **kw) -> Assertion:
    data = dict(
        id=f"assertion:a{i}",
        provenance=PROV,
        source_id=source_id,
        locator=Locator(table="Table 3", page=7, quote="LLaMA-7B 4-bit g128: 5.85"),
        text="GPTQ 4-bit g128 on LLaMA-7B gives WikiText-2 perplexity 5.85",
    )
    data.update(kw)
    return Assertion(**data)


def make_evidence(i: int = 1, source_id: str = "source:s1", assertion_id: str = "assertion:a1") -> Evidence:
    return Evidence(
        id=f"evidence:e{i}",
        provenance=PROV,
        source_id=source_id,
        assertion_id=assertion_id,
        evidence_kind=EvidenceKind.BENCHMARK_TABLE,
        locator=Locator(table="Table 3", quote="5.85"),
    )


def make_claim(i: int = 1, assertions=("assertion:a1",), evidence=("evidence:e1",), **kw) -> Claim:
    data = dict(
        id=f"claim:c{i}",
        provenance=PROV,
        statement="GPTQ 4-bit (g128) LLaMA-7B WikiText-2 perplexity is about 5.85",
        claim_type=ClaimType.QUANTITATIVE_MEASUREMENT,
        granularity=Granularity.DATA_POINT,
        quantity=Quantity(property="perplexity", value=5.85),
        conditions={"model": "LLaMA-7B", "method": "GPTQ", "weight_bits": 4, "group_size": 128, "eval_task": "wikitext2"},
        assertions=assertions,
        evidence=evidence,
    )
    data.update(kw)
    return Claim(**data)


@pytest.fixture
def seeded(store):
    """Store with one source, assertion, evidence and claim."""
    store.submit(
        [make_source(), make_assertion(), make_evidence(), make_claim()],
        author="test",
        rationale="seed",
    )
    return store
