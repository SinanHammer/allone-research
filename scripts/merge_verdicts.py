"""Merge model verdict files into each paper's data/extract/<key>/check.json.

Verdicts are routed by assertion id (assertion:<key>-NNNN). A verdict replaces any earlier
verdict for the same id; the earlier file is kept as check.before-merge.json.

Usage: python scripts/merge_verdicts.py <verdict_file> [<verdict_file> ...]
"""

import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_ID = re.compile(r"^assertion:(.+)-\d{4}$")


def main(files: list[str]) -> None:
    by_paper: dict[str, list[dict]] = defaultdict(list)
    meta = {}
    for f in files:
        payload = json.loads(Path(f).read_text("utf-8"))
        meta = {k: payload[k] for k in ("checker", "spec_version") if k in payload}
        for v in payload["verdicts"]:
            m = _ID.match(v["assertion_id"])
            if not m:
                raise SystemExit(f"cannot route {v['assertion_id']}")
            by_paper[m.group(1)].append(v)
    for key, new in sorted(by_paper.items()):
        path = ROOT / "data" / "extract" / key / "check.json"
        old = json.loads(path.read_text("utf-8")) if path.exists() else {"paper": key, "verdicts": []}
        if path.exists():
            shutil.copy(path, path.with_name("check.before-merge.json"))
        merged = {v["assertion_id"]: v for v in old["verdicts"]}
        replaced = sum(1 for v in new if v["assertion_id"] in merged)
        merged.update({v["assertion_id"]: v for v in new})
        out = {"paper": key, **meta, "verdicts": list(merged.values())}
        path.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
        print(f"{key}: +{len(new) - replaced} new, {replaced} replaced, {len(merged)} total")


if __name__ == "__main__":
    main(sys.argv[1:])
