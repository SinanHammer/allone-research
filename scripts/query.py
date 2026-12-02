"""Ask the knowledge base a question.

Usage examples:
  python scripts/query.py "does calibration data matter for GPTQ"
  python scripts/query.py --method GPTQ --model Llama-2-7B --task wikitext2
  python scripts/query.py "activation outliers" --min-level 1 --limit 5 --json
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from kb.query import KB, render
from kb.store import Store

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", default="")
    ap.add_argument("--model")
    ap.add_argument("--method")
    ap.add_argument("--task")
    ap.add_argument("--metric")
    ap.add_argument("--min-level", type=int, default=0)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--db", default=str(ROOT / "data" / "kb" / "kb.sqlite"))
    a = ap.parse_args()
    kb = KB(Store(a.db))
    views = kb.search(a.text, model=a.model, method=a.method, task=a.task, metric=a.metric,
                      min_level=a.min_level, limit=a.limit)
    if a.json:
        json.dump([asdict(v) for v in views], sys.stdout, ensure_ascii=False, indent=1, default=str)
    else:
        print(render(views))


if __name__ == "__main__":
    main()
