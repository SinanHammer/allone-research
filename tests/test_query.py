from conftest import PROV, make_assertion, make_claim, make_evidence, make_source

from kb.query import KB, render
from kb.schema import CheckResult, CheckStatus, Relation, RelationType
from kb.store import Store
from kb.verify import apply_to_store


def build():
    s = Store(":memory:")
    s.submit([make_source(1, authors=("A One",)), make_source(2, authors=("B Two",)),
              make_assertion(1), make_assertion(2, source_id="source:s2"),
              make_evidence(1), make_evidence(2, "source:s2", "assertion:a2")], author="t", rationale="seed")
    s.submit([s.get("assertion:a1").next_version(PROV, check=CheckResult(status=CheckStatus.SUPPORTED, checker="m")),
              s.get("assertion:a2").next_version(PROV, check=CheckResult(status=CheckStatus.SUPPORTED, checker="m"))],
             author="t", rationale="check")
    both = make_claim(1, assertions=("assertion:a1", "assertion:a2"), evidence=("evidence:e1", "evidence:e2"))
    other = make_claim(2, statement="GPTQ 4-bit LLaMA-7B WikiText-2 perplexity is about 6.22",
                       assertions=("assertion:a2",), evidence=("evidence:e2",),
                       conditions={"model": "LLaMA-7B", "method": "GPTQ", "weight_bits": 4, "eval_task": "wikitext2"})
    s.submit([both, other], author="t", rationale="claims")
    s.submit([Relation(id="relation:r1", provenance=PROV, relation_type=RelationType.CONTRADICTS,
                       subject="claim:c1", object="claim:c2")], author="t", rationale="rel")
    apply_to_store(s)
    return s


def test_search_text_filters_and_views():
    kb = KB(build())
    res = kb.search("GPTQ perplexity LLaMA-7B")
    assert {r.claim_id for r in res} == {"claim:c1", "claim:c2"}
    top = next(r for r in res if r.claim_id == "claim:c1")
    assert top.level == 2 and top.independent_sources == 2 and "disputed" in top.flags
    assert len(top.evidence) == 2 and top.evidence[0].locator.startswith("p.7")
    assert top.contradicts and top.contradicts[0]["claim_id"] == "claim:c2"
    assert kb.search("GPTQ", min_level=2)[0].claim_id == "claim:c1"
    assert [r.claim_id for r in kb.search(model="LLaMA-1-7B", method="gptq", task="WikiText-2")] == ["claim:c1", "claim:c2"]
    assert kb.search("completely unrelated words") == []
    text = render(res)
    assert "contradicts" in text and "level 2" in text
