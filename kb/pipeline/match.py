"""Matching of data-point assertions into claims (handoff §4 step 6, D-018).

1. Assertions with the same full canonical key (core + secondary conditions) are candidates for
   one claim. Their values are clustered: values within tolerance form one claim; separate
   clusters become separate claims linked by `contradicts` (same stated conditions, different
   numbers). The system records the conflict; it does not decide which is right.
2. Claims whose core keys match and whose secondary conditions are compatible (equal, or
   unstated on one side) are never merged automatically:
     - if one key states strictly more conditions and the values agree -> `refines`
       (specific refines general);
     - every other compatible pair (values differ, or neither is more specific) is written to
       a review list as a candidate, not as a contradiction, because an unstated condition may
       explain the difference.
Everything is decided by rules; nothing here is a model judgement.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional

from kb.pipeline.normalize import DataPointKey

REL_TOL = 0.005  # 0.5 %
ABS_TOL = 0.011  # covers rounding of values printed with two decimals


def agree(a: float, b: float) -> bool:
    return abs(a - b) <= max(ABS_TOL, REL_TOL * max(abs(a), abs(b)))


@dataclass
class Member:
    assertion_id: str
    paper: str
    value: float
    is_citation: bool


@dataclass
class ClaimGroup:
    key: DataPointKey
    members: list[Member] = field(default_factory=list)

    @property
    def values(self) -> list[float]:
        return [m.value for m in self.members]

    @property
    def papers(self) -> set[str]:
        return {m.paper for m in self.members}

    def claim_id(self) -> str:
        h = hashlib.sha1(repr((self.key, sorted(m.assertion_id for m in self.members))).encode()).hexdigest()[:16]
        return f"claim:dp-{h}"


def cluster_values(members: list[Member]) -> list[list[Member]]:
    """Single-linkage clusters of values under `agree` (sorted, so chains break at gaps)."""
    ms = sorted(members, key=lambda m: m.value)
    clusters: list[list[Member]] = []
    for m in ms:
        if clusters and agree(clusters[-1][-1].value, m.value):
            clusters[-1].append(m)
        else:
            clusters.append([m])
    return clusters


def _secondary_relation(a: DataPointKey, b: DataPointKey) -> Optional[str]:
    """'equal', 'a_more_specific', 'b_more_specific', 'incomparable', or None if incompatible."""
    a_more = b_more = False
    da, db = dict(a.secondary), dict(b.secondary)
    for name in set(da) | set(db):
        va, vb = da.get(name), db.get(name)
        if va is not None and vb is not None and va != vb:
            return None
        if va is not None and vb is None:
            a_more = True
        if vb is not None and va is None:
            b_more = True
    if a_more and b_more:
        return "incomparable"
    if a_more:
        return "a_more_specific"
    if b_more:
        return "b_more_specific"
    return "equal"


@dataclass
class MatchResult:
    groups: list[ClaimGroup]
    contradicts: list[tuple[int, int]]  # indices into groups, same full key
    refines: list[tuple[int, int]]  # (specific, general)
    review: list[dict]  # candidate pairs for a human


def match_data_points(items: list[tuple[DataPointKey, Member]]) -> MatchResult:
    by_full: dict[DataPointKey, list[Member]] = {}
    for key, m in items:
        by_full.setdefault(key, []).append(m)
    groups: list[ClaimGroup] = []
    contradicts: list[tuple[int, int]] = []
    for key, members in by_full.items():
        idx = []
        for cl in cluster_values(members):
            groups.append(ClaimGroup(key, cl))
            idx.append(len(groups) - 1)
        contradicts += list(combinations(idx, 2))
    by_core: dict[tuple, list[int]] = {}
    for i, g in enumerate(groups):
        by_core.setdefault(g.key.core, []).append(i)
    refines: list[tuple[int, int]] = []
    review: list[dict] = []
    for idxs in by_core.values():
        for i, j in combinations(idxs, 2):
            gi, gj = groups[i], groups[j]
            if gi.key == gj.key:
                continue  # handled as same-key clusters above
            rel = _secondary_relation(gi.key, gj.key)
            if rel is None:
                continue  # stated conditions differ: different claims, no relation
            vi, vj = sum(gi.values) / len(gi.values), sum(gj.values) / len(gj.values)
            same_value = agree(vi, vj)
            if same_value and rel == "a_more_specific":
                refines.append((i, j))
            elif same_value and rel == "b_more_specific":
                refines.append((j, i))
            else:
                review.append({"a": i, "b": j, "relation": rel, "a_value": vi, "b_value": vj,
                               "values_agree": same_value})
    return MatchResult(groups, contradicts, refines, review)
