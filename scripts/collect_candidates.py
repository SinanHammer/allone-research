"""Collect candidate papers for the quantization pilot into data/corpus/candidates.jsonl.

Usage: python scripts/collect_candidates.py
"""

from pathlib import Path

from kb.pipeline.collect import fetch_openalex, merge, read_jsonl, resolve_licenses, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "corpus"

QUERIES = [
    '"post-training quantization" "language model"',
    '"weight-only quantization"',
    'quantization LLM low-bit',
    'quantization "large language models" 4-bit',
]


def main() -> None:
    raw = OUT / "openalex_raw.jsonl"
    if raw.exists():  # OpenAlex's keyless budget is small; reuse earlier results
        found = read_jsonl(raw)
    else:
        found = []
        for q in QUERIES:
            got = fetch_openalex(q, since="2022-01-01", per_page=200, pages=1)
            print(f"{len(got):4d}  {q}")
            found.extend(got)
        write_jsonl(raw, found)
    cands = merge(found)
    print("unique:", len(cands))
    # keep papers that are about quantization by title and have a fetchable open PDF
    cands = {k: c for k, c in cands.items() if "quant" in c.title.lower() and c.pdf_url}
    print("quantization-titled with open PDF:", len(cands))
    resolve_licenses(cands, OUT / "arxiv_license_cache.json")
    ordered = sorted(cands.values(), key=lambda c: -c.cited_by)
    write_jsonl(OUT / "candidates.jsonl", ordered)
    print("wrote", OUT / "candidates.jsonl")


if __name__ == "__main__":
    main()
