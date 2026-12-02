"""Strip checker-flagged glosses from statements marked `partial` (D-017).

Edits data/extract/<key>/assertions.json in place (backup: assertions.pre-repair.json). Each
repaired item keeps its original statement and the removed text under "repairs". Re-run
scripts/validate_extraction.py and scripts/check_io.py prepare afterwards.

Usage: python scripts/repair_glosses.py <key> [<key> ...]
"""

import json
import shutil
import sys
from pathlib import Path

from kb.pipeline.blocks import read_blocks
from kb.pipeline.cellcheck import allowed_texts_for
from kb.pipeline.repair import strip_flagged_glosses

ROOT = Path(__file__).resolve().parents[1]


def main(keys: list[str]) -> None:
    for key in keys:
        ex = ROOT / "data" / "extract" / key
        blocks = read_blocks(ROOT / "data" / "raw" / key)
        payload = json.loads((ex / "assertions.json").read_text("utf-8"))
        items = payload["assertions"]
        validated = {json.loads(l)["assertion_id"]: json.loads(l) for l in (ex / "validated.jsonl").open(encoding="utf-8")}
        if len(validated) != len(items):
            raise SystemExit(f"{key}: validated count differs from assertions.json; ids are not positional")
        verdicts = {v["assertion_id"]: v for v in json.loads((ex / "check.json").read_text("utf-8"))["verdicts"]}
        n = 0
        for aid, v in verdicts.items():
            if v.get("status") != "partial" or aid not in validated:
                continue
            idx = int(aid.rsplit("-", 1)[1]) - 1
            item = items[idx]
            if item["statement"] != validated[aid]["statement"]:
                raise SystemExit(f"{key}: {aid} does not match assertions.json position {idx}")
            new, removed = strip_flagged_glosses(item["statement"], v.get("rationale", ""), allowed_texts_for(validated[aid], blocks))
            if removed:
                item.setdefault("repairs", []).append(
                    {"op": "strip-gloss", "before": item["statement"], "removed": removed, "flagged_by": aid})
                item["statement"] = new
                n += 1
        if n:
            backup = ex / "assertions.pre-repair.json"
            if not backup.exists():
                shutil.copy(ex / "assertions.json", backup)
            (ex / "assertions.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), "utf-8")
        print(f"{key}: repaired {n} statements")


if __name__ == "__main__":
    main(sys.argv[1:])
