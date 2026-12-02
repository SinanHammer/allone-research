"""Compare the deterministic cell checker with the model checker's verdicts on pilot papers.

Usage: python scripts/eval_cellcheck.py <key> [<key> ...]
"""

import json
import sys
from collections import Counter
from pathlib import Path

from kb.pipeline.blocks import read_blocks
from kb.pipeline.cellcheck import allowed_texts_for as allowed_texts
from kb.pipeline.cellcheck import check_cell

ROOT = Path(__file__).resolve().parents[1]


def main(keys):
    for key in keys:
        ex = ROOT / "data" / "extract" / key
        blocks = read_blocks(ROOT / "data" / "raw" / key)
        items = [json.loads(l) for l in (ex / "validated.jsonl").open(encoding="utf-8")]
        llm = {v["assertion_id"]: v for v in json.loads((ex / "check.json").read_text("utf-8"))["verdicts"]}
        reasons, agree = Counter(), Counter()
        examples = []
        for it in items:
            b = blocks[it["block_id"]]
            if b.label != "table" or it["claim_type"] != "quantitative_measurement":
                continue
            r = check_cell(it, b, allowed_texts(it, blocks))
            m = llm[it["assertion_id"]]["status"]
            if r.verdict:
                agree[f"code=supported, model={m}"] += 1
                if m != "supported" and len(examples) < 6:
                    examples.append((it["assertion_id"], m, llm[it["assertion_id"]]["rationale"][:140]))
            else:
                reasons[r.reason.split(":")[0].split(" (")[0]] += 1
                agree[f"code=defer, model={m}"] += 1
        n = sum(agree.values())
        print(f"\n{key}: {n} table data points")
        for k, v in agree.most_common():
            print(f"  {v:4d}  {k}")
        print("  defer reasons:", dict(reasons.most_common()))
        for e in examples:
            print("  disagreement:", e)


if __name__ == "__main__":
    main(sys.argv[1:])
