"""Historical backtest of discovery (handoff §7, D-023).

digest   write the pre-cutoff knowledge base as a compact text digest (for hypothesis generation)
         and the post-cutoff claims as a digest (for the blind judge)
pack     merge the two generators' hypotheses, screen them, shuffle and hide the arm
score    screen the judge's verdicts and report per arm

Usage:
  python scripts/backtest.py digest --cutoff 2023-07-01
  python scripts/backtest.py pack --cutoff 2023-07-01
  python scripts/backtest.py score --cutoff 2023-07-01
"""

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_kb import LATER_ENTITIES, arxiv_month  # noqa: E402

from kb.pipeline.semantic import tfidf_vectors  # noqa: E402
from kb.store import Store  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "data" / "backtest"
STRATEGIES = {"chain", "induction", "abduction", "analogy", "gap", "stress_test"}
VERDICTS = {"confirmed", "partially_confirmed", "contradicted", "not_addressed"}


def short(cid: str) -> str:
    return cid.split(":", 1)[1]


def claim_line(c) -> str:
    v = c.verification
    flags = f" [{','.join(sorted(f.value for f in v.flags))}]" if v.flags else ""
    papers = sorted({a.split(":")[1].rsplit("-", 1)[0].replace("arxiv-", "") for a in c.assertions})
    return f"{short(c.id)} | L{v.level}{flags} | {','.join(papers)} | {c.statement}"


def write_digest(store: Store, path: Path, title: str, keep) -> int:
    claims = [c for c in store.all_latest("claim") if c.merged_into is None and keep(c)]
    text = [c for c in claims if c.granularity.value != "data_point"]
    dps = [c for c in claims if c.granularity.value == "data_point"]
    rels = [r for r in store.all_latest("relation") if r.active and r.relation_type.value in ("contradicts", "refines")]
    ids = {c.id for c in claims}
    with path.open("w", encoding="utf-8") as f:
        f.write(f"# {title}\n\nEach line: claim id | verification level [flags] | papers (arXiv ids) | statement\n\n")
        f.write(f"## Findings and mechanisms ({len(text)})\n")
        for c in sorted(text, key=lambda c: c.id):
            f.write(claim_line(c) + "\n")
        f.write(f"\n## Data points ({len(dps)})\n")
        for c in sorted(dps, key=lambda c: (str(c.conditions.get("method")), str(c.conditions.get("model")), c.id)):
            f.write(claim_line(c) + "\n")
        rel = [r for r in rels if r.subject in ids and r.object in ids]
        f.write(f"\n## Relations ({len(rel)})\n")
        for r in rel:
            f.write(f"{short(r.subject)} {r.relation_type.value} {short(r.object)}\n")
    return len(claims)


def cmd_digest(cutoff: str) -> None:
    from datetime import date
    cut = date.fromisoformat(cutoff)
    pre = Store(BT / f"pre-{cutoff[:7]}.sqlite")
    n_pre = write_digest(pre, BT / f"pre-{cutoff[:7]}.digest.md",
                         f"Knowledge base built only from papers first submitted before {cutoff}", lambda c: True)
    full = Store(ROOT / "data" / "kb" / "kb.sqlite")

    def is_post(c):
        papers = {a.split(":")[1].rsplit("-", 1)[0] for a in c.assertions}
        return bool(papers) and all(arxiv_month(p) and arxiv_month(p) >= cut for p in papers)

    n_post = write_digest(full, BT / f"post-{cutoff[:7]}.digest.md",
                          f"Claims from papers first submitted on/after {cutoff} (judge reference)", is_post)
    print(f"pre digest: {n_pre} claims; post digest: {n_post} claims")


def _load(path: Path) -> list[dict]:
    return json.loads(path.read_text("utf-8"))["hypotheses"] if path.exists() else []


def leak_terms(text: str, cutoff) -> list[str]:
    return [pat for pat, first in LATER_ENTITIES if first >= cutoff and re.search(pat, text.lower())]


def cmd_pack(cutoff: str) -> None:
    from datetime import date
    cut = date.fromisoformat(cutoff)
    pre_ids = {short(c.id) for c in Store(BT / f"pre-{cutoff[:7]}.sqlite").all_latest("claim")}
    items, problems = [], []
    for arm in ("with_kb", "no_kb"):
        hs = _load(BT / f"hypotheses.{arm}.json")
        for i, h in enumerate(hs, 1):
            if not h.get("statement") or h.get("strategy") not in STRATEGIES:
                problems.append(f"{arm} #{i}: missing statement or bad strategy {h.get('strategy')!r}")
                continue
            cited = h.get("based_on") or []
            bad = [x for x in cited if x not in pre_ids]
            if arm == "with_kb" and (not cited or bad):
                problems.append(f"{arm} #{i}: based_on must cite pre-cutoff claim ids; unknown {bad[:3]}")
                continue
            items.append({"arm": arm, "n": i, **h, "leaks": leak_terms(h["statement"] + " " + h.get("rationale", ""), cut)})
    rng = random.Random(7)
    rng.shuffle(items)
    blind = []
    key = {}
    for j, it in enumerate(items, 1):
        hid = f"h{j:03d}"
        key[hid] = {"arm": it["arm"], "n": it["n"], "strategy": it["strategy"], "leaks": it["leaks"],
                    "based_on": it.get("based_on", [])}
        blind.append({"hypothesis_id": hid, "statement": it["statement"], "prediction": it.get("prediction", "")})
    (BT / "judge_input.json").write_text(json.dumps({"cutoff": cutoff, "hypotheses": blind}, ensure_ascii=False, indent=1), "utf-8")
    (BT / "judge_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), "utf-8")
    print(f"packed {len(blind)} hypotheses ({Counter(k['arm'] for k in key.values())}); problems: {problems[:6]}")


def cmd_score(cutoff: str) -> None:
    key = json.loads((BT / "judge_key.json").read_text("utf-8"))
    hyps = {h["hypothesis_id"]: h for h in json.loads((BT / "judge_input.json").read_text("utf-8"))["hypotheses"]}
    verdicts = json.loads((BT / "judge_verdicts.json").read_text("utf-8"))["verdicts"]
    full = Store(ROOT / "data" / "kb" / "kb.sqlite")
    post_text = {}
    for line in (BT / f"post-{cutoff[:7]}.digest.md").open(encoding="utf-8"):
        if " | L" in line:
            cid, _, _, st = line.rstrip("\n").split(" | ", 3)
            post_text[cid] = st
    problems, ok = [], {}
    for v in verdicts:
        hid = v.get("hypothesis_id")
        if hid not in hyps or v.get("verdict") not in VERDICTS:
            problems.append(f"bad verdict for {hid}")
            continue
        if v["verdict"] != "not_addressed":
            ev = v.get("evidence") or []
            if not ev or any(e.get("claim") not in post_text or
                             re.sub(r"\s+", " ", e.get("span", "")).strip() not in re.sub(r"\s+", " ", post_text[e["claim"]])
                             for e in ev):
                problems.append(f"{hid}: evidence must cite post-cutoff claims with verbatim spans")
                continue
        ok[hid] = v
    missing = [h for h in hyps if h not in ok]
    # novelty: closest pre-cutoff claim (tf-idf cosine) — a hypothesis that restates a known claim is not a discovery
    pre = [c.statement for c in Store(BT / f"pre-{cutoff[:7]}.sqlite").all_latest("claim")]
    hs = list(hyps)
    vecs = tfidf_vectors(pre + [hyps[h]["statement"] for h in hs])
    pv, hv = vecs[:len(pre)], vecs[len(pre):]
    novelty = {h: 1 - max(sum(w * p.get(t, 0) for t, w in v.items()) for p in pv) for h, v in zip(hs, hv)}
    table = defaultdict(Counter)
    for hid, k in key.items():
        if hid in ok:
            table[k["arm"]][ok[hid]["verdict"]] += 1
            table[k["arm"]]["leaked" if k["leaks"] else "clean"] += 1
    print(f"screening problems: {len(problems)} {problems[:4]}; unjudged: {len(missing)}")
    for arm in ("with_kb", "no_kb"):
        c = table[arm]
        n = sum(c[v] for v in VERDICTS)
        hit = c["confirmed"] + c["partially_confirmed"]
        print(f"{arm:8s} n={n}  confirmed {c['confirmed']}  partial {c['partially_confirmed']}  "
              f"contradicted {c['contradicted']}  not addressed {c['not_addressed']}  "
              f"| hit rate {hit / n:.0%}  | leaked {c['leaked']}" if n else f"{arm}: nothing judged")
        nov = [novelty[h] for h, k in key.items() if k["arm"] == arm]
        if nov:
            print(f"          mean novelty vs pre-cutoff claims {sum(nov) / len(nov):.2f}")
    out = {"cutoff": cutoff, "per_arm": {a: dict(c) for a, c in table.items()},
           "verdicts": {h: {**ok[h], **key[h], "novelty": round(novelty[h], 3), "statement": hyps[h]["statement"]}
                        for h in ok}}
    (BT / "backtest_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["digest", "pack", "score"])
    ap.add_argument("--cutoff", default="2023-07-01")
    a = ap.parse_args()
    {"digest": cmd_digest, "pack": cmd_pack, "score": cmd_score}[a.cmd](a.cutoff)
