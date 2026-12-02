"""Build candidate pairs of text claims for model adjudication (D-019).

Reads the knowledge base (data/kb/kb.sqlite) and validated items, writes
data/kb/semantic/pairs.partN.jsonl (balanced parts) and pairs.jsonl (all).

Usage: python scripts/semantic_pairs.py [n_parts]
"""

import json
import sys
from pathlib import Path

from kb.pipeline.semantic import candidate_pairs
from kb.store import Store

ROOT = Path(__file__).resolve().parents[1]
CROSS_THRESHOLD = 0.10
SAME_PAPER_THRESHOLD = 0.30


def main(n_parts: int = 2) -> None:
    store = Store(ROOT / "data" / "kb" / "kb.sqlite")
    claims = [c for c in store.all_latest("claim")
              if c.id.startswith("claim:a-") and c.granularity.value != "data_point"]
    quotes = {}
    for p in (ROOT / "data" / "extract").glob("arxiv-*/validated.jsonl"):
        for l in p.open(encoding="utf-8"):
            it = json.loads(l)
            quotes[it["assertion_id"]] = it["quote"]
    paper = [c.assertions[0].split(":")[1].rsplit("-", 1)[0] for c in claims]
    raw = candidate_pairs([c.statement for c in claims], top_k=5, threshold=CROSS_THRESHOLD,
                          groups=paper, top_k_same=2)
    pairs = []
    for i, j, score in raw:
        cross = paper[i] != paper[j]
        if not cross and score < SAME_PAPER_THRESHOLD:
            continue

        def side(k):
            c = claims[k]
            return {"claim_id": c.id, "paper": paper[k], "granularity": c.granularity.value,
                    "statement": c.statement, "quote": quotes.get(c.assertions[0], ""),
                    "conditions": c.conditions}

        pairs.append({"pair_id": f"p{len(pairs) + 1:04d}", "similarity": round(score, 3),
                      "cross_paper": cross, "a": side(i), "b": side(j)})
    out = ROOT / "data" / "kb" / "semantic"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "pairs.jsonl").open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    for k in range(n_parts):
        with (out / f"pairs.part{k + 1}.jsonl").open("w", encoding="utf-8") as f:
            for p in pairs[k::n_parts]:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"text claims {len(claims)}; pairs {len(pairs)} "
          f"(cross-paper {sum(p['cross_paper'] for p in pairs)}, same-paper {sum(not p['cross_paper'] for p in pairs)})")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
