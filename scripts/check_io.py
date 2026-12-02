"""Check step: code checks table cells first; the model checks the rest.

Usage:
  python scripts/check_io.py prepare <key> [<key> ...]
      -> data/extract/<key>/check_code.json   (code verdicts, checker code:cellcheck)
      -> data/extract/<key>/check_input.jsonl (only assertions the code did not confirm)
  python scripts/check_io.py apply <key> [<key> ...]
      merges check_code.json + check.json (model) -> data/extract/<key>/checked.jsonl
"""

import json
import sys
from collections import Counter
from pathlib import Path

from kb.pipeline.blocks import read_blocks
from kb.pipeline.cellcheck import CHECKER_ID, run_cellcheck
from kb.pipeline.check import apply_verdicts, build_check_input, screen_verdicts, write_jsonl
from kb.schema import Assertion

ROOT = Path(__file__).resolve().parents[1]


def prepare(key: str) -> None:
    ex = ROOT / "data" / "extract" / key
    validated = [json.loads(l) for l in (ex / "validated.jsonl").open(encoding="utf-8")]
    blocks = read_blocks(ROOT / "data" / "raw" / key)
    code, deferred = run_cellcheck(validated, blocks)
    (ex / "check_code.json").write_text(json.dumps(
        {"paper": key, "checker": CHECKER_ID, "verdicts": code, "deferred": deferred},
        ensure_ascii=False, indent=1), "utf-8")
    done = {v["assertion_id"] for v in code}
    rest = [v for v in validated if v["assertion_id"] not in done]
    groups = build_check_input(rest, blocks)
    write_jsonl(ex / "check_input.jsonl", groups)
    print(f"{key}: {len(validated)} assertions; code confirmed {len(code)}; "
          f"{len(rest)} to the model in {len(groups)} blocks")


def apply(key: str) -> None:
    ex = ROOT / "data" / "extract" / key
    validated = [json.loads(l) for l in (ex / "validated.jsonl").open(encoding="utf-8")]
    assertions = {v["assertion_id"]: Assertion.model_validate(v["assertion"]) for v in validated}
    code = json.loads((ex / "check_code.json").read_text("utf-8"))
    model = json.loads((ex / "check.json").read_text("utf-8"))
    groups = [json.loads(l) for l in (ex / "check_input.jsonl").open(encoding="utf-8")]
    model, screen_problems = screen_verdicts(groups, model)
    if any(p.startswith("templated") for p in screen_problems):
        raise SystemExit(f"{key}: model verdicts look templated, not applied: {screen_problems[-1]}")
    code_ids = {v["assertion_id"] for v in code["verdicts"]}
    model["verdicts"] = [v for v in model["verdicts"] if v["assertion_id"] not in code_ids]
    checked_code, p1 = apply_verdicts({k: a for k, a in assertions.items() if k in code_ids},
                                      {**code, "checker": CHECKER_ID})
    checked_model, p2 = apply_verdicts({k: a for k, a in assertions.items() if k not in code_ids}, model)
    checked = checked_code + checked_model
    write_jsonl(ex / "checked.jsonl", [json.loads(a.model_dump_json()) for a in checked])
    problems = screen_problems + p1 + p2
    print(key, "code:", dict(Counter(a.check.status.value for a in checked_code)),
          "model:", dict(Counter(a.check.status.value for a in checked_model)),
          f"{len(problems)} problems", problems[:5])


if __name__ == "__main__":
    cmd, keys = sys.argv[1], sys.argv[2:]
    if cmd not in ("prepare", "apply"):
        raise SystemExit(__doc__)
    for k in keys:
        (prepare if cmd == "prepare" else apply)(k)
