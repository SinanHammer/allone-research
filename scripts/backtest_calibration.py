"""Credibility-calibration backtest (handoff §7, D-023).

Find pre-cutoff claims that post-cutoff papers later contradicted (cross-cutoff `contradicts`
relations in the full KB), then look up what verification level and flags those claims had in
the KB built only from pre-cutoff papers. A calibrated base gives later-contradicted claims lower
levels (or a `disputed` flag) than the rest.

Usage: python scripts/backtest_calibration.py --cutoff 2023-07-01
"""

import argparse
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_kb import arxiv_month  # noqa: E402

from kb.store import Store  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def papers_of(claim) -> set[str]:
    return {a.split(":")[1].rsplit("-", 1)[0] for a in claim.assertions}


def main(cutoff: str) -> None:
    cut = date.fromisoformat(cutoff)
    full = Store(ROOT / "data" / "kb" / "kb.sqlite")
    pre = Store(ROOT / "data" / "backtest" / f"pre-{cutoff[:7]}.sqlite")
    pre_by_assertion = {}
    for c in pre.all_latest("claim"):
        for a in c.assertions:
            pre_by_assertion[a] = c

    def side(c):
        ps = papers_of(c)
        if ps and all(arxiv_month(p) < cut for p in ps):
            return "pre"
        if ps and all(arxiv_month(p) >= cut for p in ps):
            return "post"
        return "mixed"

    later_contradicted = {}
    for r in full.all_latest("relation"):
        if not r.active or r.relation_type.value != "contradicts":
            continue
        a, b = full.get(r.subject), full.get(r.object)
        if a is None or b is None:
            continue
        for old, new in ((a, b), (b, a)):
            if side(old) == "pre" and side(new) == "post":
                pc = next((pre_by_assertion[x] for x in old.assertions if x in pre_by_assertion), None)
                if pc is not None:
                    later_contradicted[pc.id] = (pc, old, new)
    all_pre = [c for c in pre.all_latest("claim") if c.merged_into is None]
    base = Counter(c.verification.level for c in all_pre)
    hit = Counter(pc.verification.level for pc, _, _ in later_contradicted.values())
    flagged = sum(1 for pc, _, _ in later_contradicted.values() if pc.verification.flags)
    print(f"pre-cutoff claims: {len(all_pre)}; later contradicted by post-cutoff papers: {len(later_contradicted)}")
    print(f"level distribution, all pre-cutoff claims:   {dict(sorted(base.items()))}")
    print(f"level distribution, later-contradicted ones: {dict(sorted(hit.items()))}; flagged at the time: {flagged}")
    for pc, old, new in list(later_contradicted.values())[:20]:
        print(f"  L{pc.verification.level} {sorted(f.value for f in pc.verification.flags)} | {old.statement[:90]} "
              f"| later: {new.quantity.value if new.quantity else ''} {sorted(papers_of(new))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2023-07-01")
    main(ap.parse_args().cutoff)
