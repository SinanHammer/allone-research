from test_extract import blocks, item

from kb.pipeline.check import build_check_input, screen_verdicts
from kb.pipeline.extract import value_in_text


def test_value_in_text():
    assert value_in_text(31.12, "r2: RTN GPTQ | 4 4 | 37.28 31.12")
    assert not value_in_text(31.1, "37.28 31.12")  # 31.1 is a prefix of 31.12, not standalone
    assert value_in_text(1300, "| 1.3e3 |") and value_in_text(4, "4-bit") and value_in_text(0.5, "a .5 gap")
    assert value_in_text([2, 4], "2–4 mS/cm") and not value_in_text([2, 5], "2–4")
    assert not value_in_text(1.2, "x12 and 112")
    assert value_in_text(176000, "RTN | 1.76e5 |") and value_in_text(154000, "1.54E+05")
    assert value_in_text(150000, "about 150,000 outliers") and value_in_text(35000, "3.5×10^4")
    assert not value_in_text(176000, "1.75e5")


def groups():
    v1 = {**item(), "assertion_id": "assertion:a1"}
    v2 = {**item(block_id="b0002", quote="GPTQ keeps 4-bit perplexity close.", claim_type="qualitative_finding",
                 granularity="empirical_finding", quantity=None, statement="GPTQ keeps perplexity close"),
          "assertion_id": "assertion:a2"}
    return build_check_input([v1, v2], blocks())


def test_screen_verdicts_requires_verbatim_evidence_and_value():
    payload = {"verdicts": [
        {"assertion_id": "assertion:a1", "status": "supported", "evidence": "RTN GPTQ | 4 4 | 37.28 31.12", "rationale": "r1"},
        {"assertion_id": "assertion:a2", "status": "supported", "evidence": "GPTQ keeps 4-bit", "rationale": "r2"},
    ]}
    kept, problems = screen_verdicts(groups(), payload)
    assert len(kept["verdicts"]) == 2 and problems == []

    bad = {"verdicts": [
        {"assertion_id": "assertion:a1", "status": "supported", "evidence": "Table 3: OPT perplexity", "rationale": "x"},
        {"assertion_id": "assertion:a2", "status": "supported", "evidence": "made up text", "rationale": "y"},
    ]}
    kept, problems = screen_verdicts(groups(), bad)
    assert kept["verdicts"] == []
    assert "supported without the value in evidence for assertion:a1" in problems
    assert "evidence not verbatim for assertion:a2" in problems


def test_partial_verdict_may_omit_value():
    p = {"verdicts": [{"assertion_id": "assertion:a1", "status": "partial", "evidence": "Table 3: OPT perplexity", "rationale": "z"}]}
    kept, _ = screen_verdicts(groups(), p)
    assert len(kept["verdicts"]) == 1


def test_templated_detection():
    vs = [{"assertion_id": f"assertion:x{i}", "status": "supported", "evidence": "e", "rationale": "same"} for i in range(20)]
    _, problems = screen_verdicts([], {"verdicts": vs})
    assert any(p.startswith("templated") for p in problems)
