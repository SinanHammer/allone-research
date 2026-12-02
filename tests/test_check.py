from conftest import make_assertion
from test_extract import blocks, item

from kb.pipeline.check import apply_verdicts, build_check_input
from kb.schema import CheckStatus


def test_build_check_input_groups_by_block_with_caption_context():
    v1 = {**item(), "assertion_id": "assertion:a1"}
    v2 = {**item(statement="RTN 4-bit OPT-125M WikiText-2 perplexity is 37.28"), "assertion_id": "assertion:a2"}
    groups = build_check_input([v1, v2], blocks())
    assert len(groups) == 1
    g = groups[0]
    assert g["block"]["block_id"] == "b0004" and len(g["assertions"]) == 2
    assert g["context"][0]["label"] == "caption" and g["context"][0]["text"].startswith("Table 3")
    assert g["condition_context"] == []


def test_condition_blocks_become_condition_context_once():
    v1 = {**item(condition_blocks=["b0002", "b0003"]), "assertion_id": "assertion:a1"}
    v2 = {**item(statement="s2", condition_blocks=["b0002"]), "assertion_id": "assertion:a2"}
    g = build_check_input([v1, v2], blocks())[0]
    # b0003 is the caption, already in context; b0002 is added once
    assert [c["block_id"] for c in g["condition_context"]] == ["b0002"]
    assert g["assertions"][0]["condition_blocks"] == ["b0002", "b0003"]


def test_apply_verdicts():
    a1, a2, a3 = (make_assertion(i) for i in (1, 2, 3))
    assertions = {a.id: a for a in (a1, a2, a3)}
    payload = {"paper": "p", "checker": "claude-sonnet-5-5", "verdicts": [
        {"assertion_id": a1.id, "status": "supported", "rationale": "ok"},
        {"assertion_id": a2.id, "status": "unsupported", "rationale": "wrong column"},
        {"assertion_id": a2.id, "status": "supported"},
        {"assertion_id": "assertion:zzz", "status": "supported"},
        {"assertion_id": a3.id, "status": "maybe"},
    ]}
    out, problems = apply_verdicts(assertions, payload)
    assert [(a.id, a.version, a.check.status) for a in out] == [
        (a1.id, 2, CheckStatus.SUPPORTED), (a2.id, 2, CheckStatus.UNSUPPORTED)]
    assert out[0].check.checker == "model:claude-sonnet-5-5"
    assert any("duplicate" in p for p in problems) and any("unknown id" in p for p in problems)
    assert any("bad status" in p for p in problems)
    assert not any("no verdict" in p for p in problems)  # a3 had a (bad) verdict
    _, problems2 = apply_verdicts(assertions, {"paper": "p", "checker": "c", "verdicts": []})
    assert len([p for p in problems2 if p.startswith("no verdict")]) == 3
