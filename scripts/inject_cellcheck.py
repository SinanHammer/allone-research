"""Injection test for the cell checker (handoff §7): corrupt assertions it currently confirms
and count how many corrupted versions it still confirms (false accepts).

Mutations, each applied to every currently-confirmed table data point:
  wrong_cell   value := another number from a different cell of the same row
  wrong_pos    value := the other number in the same merged cell (e.g. RTN's instead of GPTQ's)
  wrong_model  model condition and statement := the model named in another column header

Usage: python scripts/inject_cellcheck.py <key> [<key> ...]
"""

import copy
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_cellcheck import allowed_texts  # noqa: E402

from kb.pipeline.blocks import read_blocks  # noqa: E402
from kb.pipeline.cellcheck import check_cell, header_rows, numbers_in, _is_numeric_cell  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def fmt(x: float) -> str:
    return f"{x:g}"


def mutants(item, block, detail):
    cell = detail["cell"]
    row = block.grid[detail["row"]]
    value = item["quantity"]["value"]
    out = []
    # wrong_cell: first different number in another numeric cell
    for ci, c in enumerate(row):
        if ci == cell["col"] or not _is_numeric_cell(c):
            continue
        for n in numbers_in(c):
            if abs(n - value) > 1e-9:
                out.append(("wrong_cell", n, None))
                break
        if out:
            break
    nums = numbers_in(row[cell["col"]])
    if len(nums) > 1:
        other = [n for i, n in enumerate(nums) if i != cell["pos"] and abs(n - value) > 1e-9]
        if other:
            out.append(("wrong_pos", other[0], None))
    model = (item.get("conditions") or {}).get("model")
    nh = header_rows(block.grid)
    if model and nh:
        for ci, c in enumerate(block.grid[0]):
            h = c.strip()
            if ci != cell["col"] and re.fullmatch(r"\d+(\.\d+)?[BM]", h) and h.lower() not in model.lower():
                new_model = re.sub(r"\d+(\.\d+)?[BM]", h, model, count=1)
                if new_model != model:
                    out.append(("wrong_model", None, (model, new_model)))
                break
    for kind, new_value, model_swap in out:
        m = copy.deepcopy(item)
        if new_value is not None:
            m["quantity"]["value"] = new_value
            m["statement"] = m["statement"].replace(str(value), fmt(new_value)).replace(fmt(value), fmt(new_value))
        if model_swap:
            old, new = model_swap
            m["conditions"]["model"] = new
            m["statement"] = m["statement"].replace(old, new)
        yield kind, m


def main(keys):
    total, accepted = Counter(), Counter()
    leaks = []
    for key in keys:
        ex = ROOT / "data" / "extract" / key
        blocks = read_blocks(ROOT / "data" / "raw" / key)
        for line in (ex / "validated.jsonl").open(encoding="utf-8"):
            it = json.loads(line)
            b = blocks[it["block_id"]]
            if b.label != "table" or it["claim_type"] != "quantitative_measurement":
                continue
            r = check_cell(it, b, allowed_texts(it, blocks))
            if not r.verdict:
                continue
            for kind, m in mutants(it, b, r.detail):
                total[kind] += 1
                mr = check_cell(m, b, allowed_texts(m, blocks))
                if mr.verdict:
                    accepted[kind] += 1
                    if len(leaks) < 8:
                        leaks.append((kind, m["assertion_id"], m["statement"][:110]))
    for k in total:
        print(f"{k:12s} injected {total[k]:4d}  wrongly confirmed {accepted[k]:3d}")
    for l in leaks:
        print("  leak:", l)


if __name__ == "__main__":
    main(sys.argv[1:])
