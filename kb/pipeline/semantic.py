"""Candidate pairs for semantic matching of text claims (handoff §4 step 6, D-019).

Text claims (empirical findings, mechanism explanations, and data points without a full
canonical key) cannot be matched by rules. This module only proposes candidate pairs; a model
adjudicates them (docs/MATCH_SPEC.md) and its decisions are screened before they are used.

Candidates: TF-IDF cosine similarity of statements (word unigrams + bigrams, stop words
removed), keeping each item's top-k neighbours above a threshold. Pure Python, deterministic.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

_STOP = set("""a an the of on in for to and or with by from at as is are was were be been being this that these those
it its their his her our we they them than then which who whom whose what when where while can could may might will
would should shall do does did not no yes also only more most less least very such into over under between across
both either neither each every all any some other another same using use used based via per vs""".split())


def _tokens(text: str) -> list[str]:
    toks = [t for t in re.findall(r"[a-z0-9][a-z0-9.+#-]*", text.lower()) if t not in _STOP and len(t) > 1]
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]


LABELS = ("same", "a_refines_b", "b_refines_a", "contradicts", "related", "unrelated")
TEMPLATED_SHARE = 0.10


def screen_decisions(pairs: list[dict], payload: dict) -> tuple[list[dict], list[str]]:
    """Mechanical screen of the model's pair decisions (docs/MATCH_SPEC.md).
    Returns (kept decisions, problems). Kept decisions have a valid label and verbatim spans."""
    norm = lambda s: re.sub(r"\s+", " ", s or "").strip()  # noqa: E731
    by_id = {p["pair_id"]: p for p in pairs}
    kept, problems, seen = [], [], set()
    for d in payload.get("decisions", []):
        pid = d.get("pair_id")
        if pid not in by_id:
            problems.append(f"unknown pair {pid}")
            continue
        if pid in seen:
            problems.append(f"duplicate decision {pid}")
            continue
        seen.add(pid)
        if d.get("label") not in LABELS:
            problems.append(f"bad label {d.get('label')!r} for {pid}")
            continue
        if d["label"] != "unrelated":
            ok = True
            for side in ("a", "b"):
                span = norm(d.get(f"{side}_span"))
                src = by_id[pid][side]
                if not span or not (span in norm(src["statement"]) or span in norm(src.get("quote", ""))):
                    problems.append(f"{side}_span not verbatim for {pid}")
                    ok = False
            if not ok:
                continue
        kept.append(d)
    problems += [f"no decision for {pid}" for pid in by_id if pid not in seen]
    rats = [d.get("rationale") or "" for d in payload.get("decisions", [])]
    if rats:
        top = max(rats.count(r) for r in set(rats))
        if top >= 3 and top / len(rats) > TEMPLATED_SHARE:
            problems.append(f"templated: one rationale repeated {top}/{len(rats)} times")
    return kept, problems


def tfidf_vectors(texts: list[str], smooth: bool = False) -> list[dict[str, float]]:
    """`smooth=True` adds 1 to every idf so terms present in all documents still count (used by
    the query interface); matching keeps the unsmoothed idf its thresholds were set with."""
    docs = [Counter(_tokens(t)) for t in texts]
    df = Counter(t for d in docs for t in d)
    n = len(docs)
    vecs = []
    for d in docs:
        v = {t: (1 + math.log(c)) * (math.log((1 + n) / (1 + df[t])) + (1.0 if smooth else 0.0)) for t, c in d.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({t: x / norm for t, x in v.items()})
    return vecs


def candidate_pairs(texts: list[str], top_k: int = 5, threshold: float = 0.3,
                    groups: list[str] | None = None, top_k_same: int = 2) -> list[tuple[int, int, float]]:
    """Return (i, j, cosine) with i < j: each item's top-k neighbours above threshold.

    With `groups` (e.g. the paper of each text), neighbours are ranked separately: `top_k` from
    other groups and `top_k_same` from the same group, so near-duplicate rows of one paper cannot
    crowd out cross-paper candidates."""
    vecs = tfidf_vectors(texts)
    index: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for i, v in enumerate(vecs):
        for t, x in v.items():
            index[t].append((i, x))
    best: dict[tuple[int, int], float] = {}
    for i, v in enumerate(vecs):
        scores: dict[int, float] = defaultdict(float)
        for t, x in v.items():
            for j, y in index[t]:
                if j != i:
                    scores[j] += x * y
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        if groups is None:
            chosen = ranked[:top_k]
        else:
            chosen = [kv for kv in ranked if groups[kv[0]] != groups[i]][:top_k]
            chosen += [kv for kv in ranked if groups[kv[0]] == groups[i]][:top_k_same]
        for j, s in chosen:
            if s >= threshold:
                a, b = min(i, j), max(i, j)
                best[(a, b)] = max(best.get((a, b), 0.0), s)
    return sorted(((a, b, s) for (a, b), s in best.items()), key=lambda x: -x[2])
