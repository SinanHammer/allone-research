"""Download and parse every paper in data/corpus/manifest.jsonl into data/raw/ (idempotent).

Usage: python scripts/build_raw.py [--download-only] [--limit N]
Writes a summary to data/corpus/raw_status.jsonl.
"""

import argparse
import json
import time
import traceback
from dataclasses import fields
from pathlib import Path

from kb.pipeline.collect import Candidate
from kb.pipeline.raw import build_raw, download_pdf, make_converter, paper_key

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"
RAW = ROOT / "data" / "raw"
_CAND_FIELDS = {f.name for f in fields(Candidate)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    rows = [json.loads(l) for l in (CORPUS / "manifest.jsonl").open(encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    converter = None
    if not args.download_only:
        converter = make_converter()
    status = []
    for i, row in enumerate(rows, 1):
        c = Candidate(**{k: v for k, v in row.items() if k in _CAND_FIELDS})
        t0 = time.time()
        try:
            if args.download_only:
                download_pdf(c, RAW / paper_key(c))
                rec = {"key": paper_key(c), "ok": True}
            else:
                meta = build_raw(c, RAW, converter)
                rec = {"key": paper_key(c), "ok": True, "pages": meta["pages"], "tables": meta["tables"]}
        except Exception as e:
            rec = {"key": paper_key(c), "ok": False, "error": f"{type(e).__name__}: {e}"}
            traceback.print_exc()
        rec["seconds"] = round(time.time() - t0, 1)
        status.append(rec)
        print(f"[{i}/{len(rows)}] {rec}", flush=True)
    name = "download_status.jsonl" if args.download_only else "raw_status.jsonl"
    with (CORPUS / name).open("w", encoding="utf-8") as f:
        for r in status:
            f.write(json.dumps(r) + "\n")
    ok = sum(r["ok"] for r in status)
    print(f"done: {ok}/{len(status)} ok")


if __name__ == "__main__":
    main()
