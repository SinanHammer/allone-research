"""Build a model re-check set: assertions whose current model verdict is `partial` and that the
code checker does not now confirm. Splits into N balanced parts under <out_dir>.

Usage: python scripts/build_recheck.py <out_dir> <n_parts> <key> [<key> ...]
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(out_dir: str, n_parts: int, keys: list[str]) -> None:
    out, total = [], 0
    for k in keys:
        p = ROOT / "data" / "extract" / k
        old = {v["assertion_id"]: v["status"] for v in json.loads((p / "check.json").read_text("utf-8"))["verdicts"]}
        code = {v["assertion_id"] for v in json.loads((p / "check_code.json").read_text("utf-8"))["verdicts"]}
        items = json.loads((p / "assertions.json").read_text("utf-8"))["assertions"]
        repaired = sum(1 for it in items if it.get("repairs"))
        partial = {a for a, s in old.items() if s == "partial"}
        want = partial - code
        n = 0
        for line in (p / "check_input.jsonl").open(encoding="utf-8"):
            g = json.loads(line)
            a = [x for x in g["assertions"] if x["assertion_id"] in want]
            if a:
                out.append({**g, "assertions": a})
                n += len(a)
        print(f"{k}: partial {len(partial)}, repaired {repaired}, now code-confirmed {len(partial & code)}, to model {n}")
        total += n
    d = ROOT / out_dir
    d.mkdir(parents=True, exist_ok=True)
    parts, sizes = [[] for _ in range(n_parts)], [0] * n_parts
    for g in sorted(out, key=lambda g: -len(g["assertions"])):
        i = sizes.index(min(sizes))
        parts[i].append(g)
        sizes[i] += len(g["assertions"])
    for i, pt in enumerate(parts, 1):
        with (d / f"check_input.part{i}.jsonl").open("w", encoding="utf-8") as f:
            for g in pt:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print("total to model", total, "parts", sizes)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
