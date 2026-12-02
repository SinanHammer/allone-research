"""Concept layer for learning paths (D-024): concept entities and grounded prerequisite edges.

A model proposes concepts and direct prerequisite edges (docs/CONCEPT_SPEC.md); this module screens
them mechanically (unique keys, cited claims exist, endpoints exist, acyclic) and turns them into
Entity and Relation records. Method concepts reuse the existing method entities, so a learning path
links to every claim about that method.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from kb.pipeline.normalize import norm_method
from kb.schema import Entity, EntityType, Provenance, Relation, RelationType

_KEY = re.compile(r"^[a-z0-9][a-z0-9.#()+-]*$")


def _h(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


def method_entity_id(canon: str) -> str:
    """Same id scheme as scripts/build_kb.py entity(): entity:<type>-<sha1(canon)[:16]>."""
    return f"entity:method-{_h(canon)}"


def screen(payload: dict, claim_ids: set[str]) -> tuple[list[dict], list[dict], list[str]]:
    """Return (concepts, edges, problems). `claim_ids` are short ids as in digests (no 'claim:')."""
    problems, concepts, keys = [], [], set()
    for c in payload.get("concepts", []):
        k = c.get("key", "")
        if not _KEY.match(k) or k in keys:
            problems.append(f"bad or duplicate key {k!r}")
            continue
        cl = [x for x in c.get("claims", []) if x in claim_ids]
        if not cl or not c.get("summary"):
            problems.append(f"{k}: needs a summary and at least one existing claim")
            continue
        if len(cl) < len(c.get("claims", [])):
            problems.append(f"{k}: dropped unknown claim ids")
        keys.add(k)
        concepts.append({**c, "claims": cl})
    edges, adj = [], {k: set() for k in keys}

    def reaches(a: str, b: str) -> bool:  # is b reachable from a?
        stack, seen = [a], set()
        while stack:
            x = stack.pop()
            if x == b:
                return True
            if x not in seen:
                seen.add(x)
                stack.extend(adj[x])
        return False

    for e in payload.get("edges", []):
        f, t = e.get("from"), e.get("to")
        cl = [x for x in e.get("claims", []) if x in claim_ids]
        if f not in keys or t not in keys or f == t:
            problems.append(f"edge {f}->{t}: unknown endpoint")
            continue
        if not cl:
            problems.append(f"edge {f}->{t}: no existing claim cited")
            continue
        if reaches(t, f):
            problems.append(f"edge {f}->{t}: would create a cycle")
            continue
        adj[f].add(t)
        edges.append({**e, "claims": cl})
    return concepts, edges, problems


def to_records(concepts: list[dict], edges: list[dict], existing_entities: set[str],
               actor: str = "model:claude-opus-5-5") -> tuple[list[Entity], list[Relation], dict[str, str]]:
    """Entities for new concepts (method concepts reuse existing method entities when present),
    prerequisite relations, and the key -> entity id map."""
    prov = Provenance(actor=actor, method="concept-graph")
    ids, ents = {}, []
    for c in concepts:
        mid = method_entity_id(norm_method(c["key"]) or c["key"])
        if c.get("kind") == "method" and mid in existing_entities:
            ids[c["key"]] = mid
            continue
        eid = f"entity:concept-{_h(c['key'])}"
        ids[c["key"]] = eid
        ents.append(Entity(id=eid, provenance=prov,
                           entity_type=EntityType.METHOD if c.get("kind") == "method" else EntityType.CONCEPT,
                           name=c["name"], aliases=(c["key"],), description=c["summary"]))
    rels = [Relation(id=f"relation:{_h('prerequisite', ids[e['from']], ids[e['to']])}", provenance=prov,
                     relation_type=RelationType.PREREQUISITE, subject=ids[e["from"]], object=ids[e["to"]],
                     note=e.get("why", "")[:300], cites=tuple(f"claim:{x}" for x in e["claims"]))
            for e in edges]
    return ents, rels, ids


def load(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))
