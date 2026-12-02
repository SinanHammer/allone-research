"""Risk classification for change proposals (handoff §4 step 7).

Low risk (auto-merged): new records, and claim updates that only append assertions/evidence.
High risk (review queue): refuting/contradicting a claim at verification level >= 2, or a
substantive change to a claim that is at level >= 2 or has many dependents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from kb.schema import Claim, Hypothesis, Record, Relation, RelationType

# fields a claim update may touch and still count as "appending consistent evidence"
_APPEND_ONLY_FIELDS = {"assertions", "evidence"}
_BOOKKEEPING_FIELDS = {"version", "provenance", "verification"}


@dataclass(frozen=True)
class RiskPolicy:
    contested_level: int = 2
    high_dependents: int = 5


def classify(
    records: list[Record],
    get_latest: Callable[[str], Optional[Record]],
    count_dependents: Callable[[str], int],
    policy: RiskPolicy = RiskPolicy(),
) -> tuple[str, list[str]]:
    """Return ('low' | 'high', reasons)."""
    reasons: list[str] = []
    for rec in records:
        if isinstance(rec, Relation) and rec.active and rec.relation_type in (
            RelationType.REFUTES,
            RelationType.CONTRADICTS,
        ):
            for end in (rec.object, rec.subject):
                target = get_latest(end)
                if isinstance(target, Claim) and target.verification.level >= policy.contested_level:
                    reasons.append(f"{rec.relation_type.value} targets {end} at level {target.verification.level}")
        elif isinstance(rec, Claim) and rec.version > 1:
            prev = get_latest(rec.id)
            if not isinstance(prev, Claim):
                continue
            changed = _changed_fields(prev, rec)
            if _append_only(prev, rec, changed):
                continue
            substantive = changed - _BOOKKEEPING_FIELDS
            if not substantive:
                continue
            if prev.verification.level >= policy.contested_level:
                reasons.append(f"changes {sorted(substantive)} of {rec.id} at level {prev.verification.level}")
            n = count_dependents(rec.id)
            if n >= policy.high_dependents:
                reasons.append(f"changes {sorted(substantive)} of {rec.id} with {n} dependents")
        elif isinstance(rec, Hypothesis) and rec.version > 1:
            prev = get_latest(rec.id)
            if isinstance(prev, Hypothesis) and prev.preregistered_at is not None:
                locked = [f for f in _PREREG_FIELDS if getattr(prev, f) != getattr(rec, f)]
                if locked:
                    reasons.append(f"changes preregistered {locked} of {rec.id}")
    return ("high" if reasons else "low"), reasons


# once preregistered, the prediction and its success criteria are frozen (handoff §6)
_PREREG_FIELDS = ("statement", "prediction", "success_criteria", "preregistered_at", "based_on")


def _changed_fields(a: Claim, b: Claim) -> set[str]:
    da, db = a.model_dump(), b.model_dump()
    return {k for k in db if da.get(k) != db.get(k)}


def _append_only(prev: Claim, new: Claim, changed: set[str]) -> bool:
    if not changed - _BOOKKEEPING_FIELDS <= _APPEND_ONLY_FIELDS:
        return False
    if not (set(prev.assertions) <= set(new.assertions) and set(prev.evidence) <= set(new.evidence)):
        return False
    # appending evidence must not be used to raise or clear flags silently
    return new.verification.flags == prev.verification.flags
