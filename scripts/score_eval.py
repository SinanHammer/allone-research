"""Score the system against human labels (handoff §7; D-021).

Usage: python scripts/score_eval.py [--json]
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# system identity decisions -> human label space
SYS_TO_HUMAN = {
    "same": "same", "a_refines_b": "refines", "b_refines_a": "refines", "refines_or_same": "refines",
    "contradicts": "contradicts", "conditions_differ": "conditions_differ",
    "related": "different", "unrelated": "different", "different": "different",
}


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()] if path.exists() else []


def latest(labels: list[dict]) -> dict[str, dict]:
    out = {}
    for r in labels:
        out[r["item_id"]] = r
    return out


def score_extraction(items: list[dict], labels: dict[str, dict], missing: list[dict]) -> dict:
    rows = [(it, labels[it["item_id"]]["label"], labels[it["item_id"]].get("reasons", []))
            for it in items if it["item_id"] in labels and labels[it["item_id"]]["label"] != "skip"]
    res = {"labelled": len(rows), "of": len(items)}
    if not rows:
        return res
    c = Counter(l for _, l, _ in rows)
    res["human"] = dict(c)
    res["precision_strict"] = round(c["correct"] / len(rows), 3)
    res["precision_lenient"] = round((c["correct"] + c["partial"]) / len(rows), 3)
    by = defaultdict(Counter)
    for it, l, _ in rows:
        by[it["granularity"]][l] += 1
    res["by_granularity"] = {g: {**dict(v), "strict": round(v["correct"] / sum(v.values()), 3)} for g, v in by.items()}
    byp = defaultdict(Counter)
    for it, l, _ in rows:
        byp[it["paper"]][l] += 1
    res["by_paper"] = {p: round(v["correct"] / sum(v.values()), 3) for p, v in sorted(byp.items())}
    res["reasons"] = dict(Counter(r for _, l, rs in rows if l != "correct" for r in rs))
    # how far the model checker can be trusted: its verdict vs the human label
    conf = Counter((it["_system"]["check"], l) for it, l, _ in rows)
    res["checker_vs_human"] = {f"{s}->{h}": n for (s, h), n in sorted(conf.items())}
    sup = [l for it, l, _ in rows if it["_system"]["check"] == "supported"]
    if sup:
        res["checker_supported_precision"] = round(sup.count("correct") / len(sup), 3)
        res["checker_supported_but_wrong"] = sup.count("wrong")
    res["missing_reported"] = dict(Counter(m["paper"] for m in missing))
    return res


def score_identity(items: list[dict], labels: dict[str, dict]) -> dict:
    rows = [(SYS_TO_HUMAN[it["_system"]["decision"]], labels[it["item_id"]]["label"], it["_system"]["origin"])
            for it in items if it["item_id"] in labels and labels[it["item_id"]]["label"] != "skip"]
    res = {"labelled": len(rows), "of": len(items)}
    if not rows:
        return res
    res["accuracy"] = round(sum(s == h for s, h, _ in rows) / len(rows), 3)
    res["confusion"] = {f"{s}->{h}": n for (s, h), n in sorted(Counter((s, h) for s, h, _ in rows).items())}
    for cls in ("same", "contradicts"):
        tp = sum(1 for s, h, _ in rows if s == cls and h == cls)
        sp = sum(1 for s, _, _ in rows if s == cls)
        hp = sum(1 for _, h, _ in rows if h == cls)
        res[f"{cls}_precision"] = round(tp / sp, 3) if sp else None
        res[f"{cls}_recall_in_sample"] = round(tp / hp, 3) if hp else None
    by = defaultdict(lambda: [0, 0])
    for s, h, o in rows:
        by[o][0] += s == h
        by[o][1] += 1
    res["accuracy_by_origin"] = {o: round(a / n, 3) for o, (a, n) in sorted(by.items())}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    sets, labels = ROOT / "eval" / "sets", ROOT / "eval" / "labels"
    out = {}
    for p in sorted(sets.glob("*.jsonl")):
        items = load(p)
        lab = latest(load(labels / p.name))
        if p.stem.startswith("extraction"):
            out[p.stem] = score_extraction(items, lab, load(labels / "extraction_missing.jsonl"))
        else:
            out[p.stem] = score_identity(items, lab)
    if a.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        for name, r in out.items():
            print(f"== {name}: {r['labelled']}/{r['of']} labelled")
            for k, v in r.items():
                if k not in ("labelled", "of"):
                    print(f"   {k}: {v}")


if __name__ == "__main__":
    main()
