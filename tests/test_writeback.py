from datetime import datetime, timedelta, timezone

import pytest
from conftest import PROV, make_assertion, make_claim, make_evidence, make_source

from kb.schema import (
    CheckResult, CheckStatus, ExecutionRecord, HypothesisStatus, RelationType, Verification,
)
from kb.store import Store
from kb.verify import apply_to_store
from kb.writeback import ExperimentResult, MockExperiment, OpLog, WriteBack, evaluate, replay

CRIT = {"checks": [{"measure": "ppl_gptq4", "target": 5.85, "rel_tol": 0.02, "claim": "claim:c1"}], "mode": "all"}


def seed(store: Store, level2: bool = False) -> Store:
    store.submit([make_source(1, authors=("A One",)), make_assertion(1), make_evidence(1)], author="t", rationale="seed")
    store.submit([store.get("assertion:a1").next_version(PROV, check=CheckResult(status=CheckStatus.SUPPORTED, checker="m"))],
                 author="t", rationale="check")
    store.submit([make_claim(1)], author="t", rationale="claim")
    apply_to_store(store)
    if level2:  # pretend independent confirmation so refuting it is high risk
        c = store.get("claim:c1")
        store.submit([c.next_version(PROV, verification=Verification(level=2, effective_level=2, independent_sources=2))],
                     author="t", rationale="lvl2")
    return store


class RealRun:
    """Stands in for a real experiment: a non-mock execution record."""

    def __init__(self, value):
        self.value = value

    def run(self):
        ex = ExecutionRecord(command="python gptq.py --model llama-7b --wbits 4", code_ref="repo@abc123",
                             environment={"torch": "2.x"}, hardware="RTX 4090", seed=0)
        return ExperimentResult({"ppl_gptq4": self.value}, ex, "GPTQ reproduction")


def cycle(wb: WriteBack, experiment):
    g = wb.create_goal("Check GPTQ 4-bit LLaMA-7B", "reproduce", owner="human:user", priority=1)
    h = wb.propose("GPTQ 4-bit LLaMA-7B WikiText-2 perplexity reproduces at about 5.85", "paper reports 5.85",
                   ["claim:c1"], goal_id=g.id, priority=0.5)
    wb.preregister(h.id, "perplexity within 2% of 5.85", CRIT)
    return h, wb.record_result(h.id, experiment.run())


def test_evaluate():
    ok, checks = evaluate(CRIT, {"ppl_gptq4": 5.9})
    assert ok and checks[0]["passed"]
    assert not evaluate(CRIT, {"ppl_gptq4": 6.4})[0] and not evaluate(CRIT, {})[0]


def test_mock_confirms_but_never_raises_levels(tmp_path):
    s = seed(Store(":memory:"))
    wb = WriteBack(s, OpLog(tmp_path / "log.jsonl"))
    h, r = cycle(wb, MockExperiment({"ppl_gptq4": 5.86}, "mock GPTQ run"))
    assert r["passed"] and r["mock"] and r["attached"] == 0
    assert s.get(h.id).status == HypothesisStatus.CONFIRMED and s.get(h.id).result_evidence
    apply_to_store(s)
    assert s.get("claim:c1").verification.level == 1  # unchanged by a mock
    assert s.get(f"claim:run-{r['run']}-ppl_gptq4").statement.startswith("MOCK")
    assert any(x.relation_type == RelationType.SUPPORTS for x in s.relations(object="claim:c1"))


def test_real_run_reproduction_gives_level_3(tmp_path):
    s = seed(Store(":memory:"))
    wb = WriteBack(s, OpLog(tmp_path / "log.jsonl"))
    _, r = cycle(wb, RealRun(5.88))
    assert r["passed"] and r["attached"] == 1
    apply_to_store(s)
    v = s.get("claim:c1").verification
    assert v.level == 3 and v.independent_sources == 2
    agent = s.get(f"claim:run-{r['run']}-ppl_gptq4")
    assert agent.verification.level == 1  # a lone run is not itself reproduced


def test_refutation_written_back_and_held_for_level2(tmp_path):
    s = seed(Store(":memory:"), level2=True)
    wb = WriteBack(s, OpLog(tmp_path / "log.jsonl"))
    h, r = cycle(wb, RealRun(6.40))
    assert not r["passed"] and s.get(h.id).status == HypothesisStatus.REFUTED
    assert r["proposals"]["relations"] == "proposed"  # refuting a level-2 claim waits for review
    assert [p.change_id for p in s.review_queue()] == [r["relations_change"]]
    wb.review(r["relations_op"], r["relations_change"], "merge", reviewer="human:user")
    assert any(x.relation_type == RelationType.REFUTES for x in s.relations(object="claim:c1"))


def test_preregistration_is_locked_and_results_must_follow_it(tmp_path):
    s = seed(Store(":memory:"))
    wb = WriteBack(s, OpLog(None))
    h = wb.propose("GPTQ reproduces", "r", ["claim:c1"])
    h2 = wb.preregister(h.id, "within 2%", CRIT)
    edited = h2.next_version(PROV, prediction="within 10%")
    p = s.submit([edited], author="agent", rationale="move the goalposts")
    assert p.risk == "high" and p.status == "proposed"
    early = MockExperiment({"ppl_gptq4": 5.85}).run()
    early.finished_at = h2.preregistered_at - timedelta(seconds=1)
    with pytest.raises(ValueError, match="predates"):
        wb.record_result(h.id, early)
    with pytest.raises(ValueError):
        wb.preregister(h.id, "again", CRIT)


def test_novelty_check_finds_earlier_failed_attempt(tmp_path):
    s = seed(Store(":memory:"))
    wb = WriteBack(s, OpLog(None))
    h, _ = cycle(wb, RealRun(6.40))  # refuted
    h2 = wb.propose("GPTQ 4-bit LLaMA-7B WikiText-2 perplexity reproduces at about 5.85", "try again", ["claim:c1"])
    assert h.id in h2.novelty_related and "refuted" in h2.novelty_note


def test_replay_rebuilds_the_same_state(tmp_path):
    log = OpLog(tmp_path / "log.jsonl")
    s1 = seed(Store(":memory:"), level2=True)
    wb = WriteBack(s1, log)
    h, r = cycle(wb, RealRun(6.40))
    wb.review(r["relations_op"], r["relations_change"], "merge", reviewer="human:user")
    s2 = seed(Store(":memory:"), level2=True)
    counts = replay(s2, log)
    assert counts["held"] == 0 and counts["review"] == 1
    assert s2.get(h.id).status == HypothesisStatus.REFUTED
    assert {x.id for x in s2.relations(object="claim:c1")} == {x.id for x in s1.relations(object="claim:c1")}
