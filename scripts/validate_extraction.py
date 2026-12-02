"""Validate data/extract/<key>/assertions.json against data/raw/<key>/blocks.jsonl.

Writes data/extract/<key>/validated.jsonl (accepted items, each with its assertion_id) and
report.json (counts, rejection reasons, rejected items, warnings).

Usage: python scripts/validate_extraction.py <key> [<key> ...]
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

from kb.pipeline.blocks import read_blocks
from kb.pipeline.extract import load_payload, to_assertions, validate

ROOT = Path(__file__).resolve().parents[1]


def main(keys: list[str]) -> None:
    for key in keys:
        out = ROOT / "data" / "extract" / key
        blocks = read_blocks(ROOT / "data" / "raw" / key)
        payload = load_payload(out / "assertions.json")
        rep = validate(payload, blocks)
        recs = to_assertions(key, rep.accepted, blocks, payload.get("extractor", "unknown"), run_id=f"extract-{key}")
        with (out / "validated.jsonl").open("w", encoding="utf-8") as f:
            for item, rec in zip(rep.accepted, recs):
                f.write(json.dumps({"assertion_id": rec.id, **item, "assertion": json.loads(rec.model_dump_json())},
                                   ensure_ascii=False) + "\n")
        report = {**rep.summary(), "warnings": rep.warnings[:50],
                  "rejected_items": [{"reason": r, **i} for i, r in rep.rejected]}
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
        gran: dict[str, int] = {}
        for i in rep.accepted:
            gran[i["granularity"]] = gran.get(i["granularity"], 0) + 1
        print(key, rep.summary(), gran, f"{len(rep.warnings)} warnings")


if __name__ == "__main__":
    main(sys.argv[1:])
