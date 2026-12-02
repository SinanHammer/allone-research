"""Repair of statements a checker marked `partial` for added glosses (D-017).

Only deletion, never rewriting: a parenthetical "( ... )" is removed from a statement when
  1. some of its words appear in none of the allowed blocks (block, caption/context, the
     assertion's condition blocks) — the same test the cell checker uses, and
  2. the checker's rationale for this assertion names at least one of those words, i.e. the
     checker flagged this parenthetical.
Deleting a parenthetical cannot add a claim; the repaired statement still goes back through
the validator, the cell checker and (if needed) the model checker before it counts.
"""

from __future__ import annotations

import re

from kb.pipeline.cellcheck import _rewrite, squash, tokens

_PAREN = re.compile(r"\s*\(([^()]*)\)")


def unknown_words(text: str, allowed_texts: list[str]) -> list[str]:
    allowed_raw = " ".join(allowed_texts)
    allowed_toks = set(tokens(_rewrite(allowed_raw)))
    allowed_sq = squash(allowed_raw)
    words = [t for t in tokens(_rewrite(text)) if not re.fullmatch(r"[\d.]+%?", t)]
    return [t for t in words if t not in allowed_toks and t not in allowed_sq]


def strip_flagged_glosses(statement: str, rationale: str, allowed_texts: list[str]) -> tuple[str, list[str]]:
    """Return (repaired statement, removed parentheticals)."""
    rat = squash(_rewrite(rationale))
    removed: list[str] = []

    def drop(m: re.Match) -> str:
        inner = m.group(1)
        unknown = unknown_words(inner, allowed_texts)
        if unknown and any(u in rat for u in unknown):
            removed.append(inner)
            return ""
        return m.group(0)

    new = _PAREN.sub(drop, statement)
    new = re.sub(r"\s{2,}", " ", new).replace(" ,", ",").replace(" .", ".").strip()
    return new, removed
