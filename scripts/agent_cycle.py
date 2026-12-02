"""Run one write-back cycle against the knowledge base (D-022).

--demo: works on a copy of the KB (data/kb/demo.sqlite) with its own log
(data/writeback/demo_oplog.jsonl), uses a MOCK experiment, and leaves the real KB untouched.
The scenario is a real contradiction in the base: GPTQ 3-bit (g128) LLaMA-7B WikiText-2
perplexity is 6.55 in OmniQuant (2308.13137) and 8.81 in AWQ (2306.00978).

Real experiments plug in through kb.writeback.Experiment (run() -> ExperimentResult with a
non-mock ExecutionRecord); their results go to data/writeback/oplog.jsonl and are replayed by
scripts/build_kb.py.

Usage: python scripts/agent_cycle.py --demo
"""

import argparse
import json
import shutil
from pathlib import Path

from kb.query import KB, render
from kb.store import Store
from kb.verify import apply_to_store
from kb.writeback import MockExperiment, OpLog, WriteBack

ROOT = Path(__file__).resolve().parents[1]


def find(kb: KB, paper: str, value: float):
    for v in kb.search(method="gptq", model="llama1-7b", task="wikitext2", limit=50):
        if v.value == value and any(e.paper == paper for e in v.evidence):
            return v.claim_id
    raise SystemExit(f"claim {value} from {paper} not found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", required=True)
    a = ap.parse_args()
    db = ROOT / "data" / "kb" / "demo.sqlite"
    shutil.copy(ROOT / "data" / "kb" / "kb.sqlite", db)
    log_path = ROOT / "data" / "writeback" / "demo_oplog.jsonl"
    log_path.unlink(missing_ok=True)
    store = Store(db)
    wb = WriteBack(store, OpLog(log_path))
    kb = KB(store)
    omni = find(kb, "arxiv-2308.13137", 6.55)
    awq = find(kb, "arxiv-2306.00978", 8.81)

    print("1. goal (created by a human)")
    g = wb.create_goal("Resolve the GPTQ 3-bit LLaMA-7B discrepancy",
                       "OmniQuant and AWQ report 6.55 vs 8.81 WikiText-2 perplexity under the same stated "
                       "conditions (W3A16, group size 128).", owner="human:user", priority=1)
    print("   ", g.id, g.title)

    print("2. hypothesis + novelty check")
    h = wb.propose(
        "GPTQ 3-bit group-size-128 LLaMA-7B WikiText-2 perplexity is about 6.55, not 8.81",
        "The 8.81 baseline in AWQ may come from a GPTQ setup without act-order or with different calibration; "
        "OmniQuant's 6.55 agrees with GPTQ's usual 3-bit gap at 7B.",
        [omni, awq], goal_id=g.id, priority=0.8,
        novelty_query="GPTQ 3-bit LLaMA-7B WikiText-2 perplexity group size 128")
    print("   ", h.id, "|", h.novelty_note)

    print("3. preregistration (prediction and criteria frozen from here on)")
    criteria = {"mode": "all", "checks": [
        {"measure": "ppl_gptq_w3g128", "target": 6.55, "rel_tol": 0.03, "claim": omni, "role": "predict"},
        {"measure": "ppl_gptq_w3g128", "target": 8.81, "rel_tol": 0.03, "claim": awq, "role": "compare"}]}
    wb.preregister(h.id, "Re-running GPTQ (W3A16, g128, 128 C4 calibration samples, seq 2048) gives "
                         "WikiText-2 perplexity within 3% of 6.55.", criteria)
    print("    preregistered:", json.dumps(criteria["checks"][0]))

    print("4. experiment (MOCK: preset number, labelled mock, never counts as evidence)")
    result = wb.record_result(h.id, MockExperiment({"ppl_gptq_w3g128": 6.61},
                                                   "GPTQ W3A16 g128 LLaMA-7B WikiText-2 re-run").run())
    print("    passed:", result["passed"], "| proposals:", result["proposals"], "| attached to claims:", result["attached"])
    for c in result["checks"]:
        print(f"    {c['role']:8s} target {c['target']} measured {c['measured']} -> {'pass' if c['passed'] else 'fail'}")

    apply_to_store(store)
    print("\n5. the two claims after write-back (levels unchanged: the run was a mock)")
    kb = KB(store)
    print(render([kb.view(kb.by_id[omni]), kb.view(kb.by_id[awq])]))
    print(f"\nhypothesis status: {store.get(h.id).status.value}; review queue: {len(store.review_queue())}; "
          f"log: {log_path.relative_to(ROOT)} ({len(OpLog(log_path).read())} ops)")
    store.close()


if __name__ == "__main__":
    main()
