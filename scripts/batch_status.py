"""One-line status per paper across the extraction/check pipeline.

Usage: python scripts/batch_status.py <key> [<key> ...]
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def status(key: str) -> str:
    ex = ROOT / "data" / "extract" / key
    if not (ex / "assertions.json").exists():
        return f"{key:20s} not extracted"
    parts = [f"{key:20s}"]
    n = len(json.loads((ex / "assertions.json").read_text("utf-8")).get("assertions", []))
    parts.append(f"extracted {n:4d}")
    if (ex / "report.json").exists():
        r = json.loads((ex / "report.json").read_text("utf-8"))
        parts.append(f"valid {r['accepted']:4d} rej {r['rejected']:3d}")
    if (ex / "check_code.json").exists():
        c = json.loads((ex / "check_code.json").read_text("utf-8"))
        parts.append(f"code ok {len(c['verdicts']):4d}")
    if (ex / "checked.jsonl").exists():
        st = Counter(json.loads(l)["check"]["status"] for l in (ex / "checked.jsonl").open(encoding="utf-8"))
        parts.append("final " + " ".join(f"{k}={v}" for k, v in sorted(st.items())))
    elif (ex / "check_input.jsonl").exists():
        parts.append("awaiting model check")
    return " | ".join(parts)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        print(status(k))
