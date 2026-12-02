"""Generate a view from the knowledge base.

Usage:
  python scripts/view.py path quarot          # learning path to a concept / method
  python scripts/view.py overview "calibration data"
  python scripts/view.py path awq --out docs/views/awq.md
"""

import argparse
from pathlib import Path

from kb.store import Store
from kb.views import Views

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["path", "overview"])
    ap.add_argument("target")
    ap.add_argument("--out")
    ap.add_argument("--db", default=str(ROOT / "data" / "kb" / "kb.sqlite"))
    a = ap.parse_args()
    v = Views(Store(a.db))
    text = v.learning_path(a.target) if a.kind == "path" else v.overview(a.target)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, "utf-8")
        print(f"wrote {a.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
