"""Build the SQLite knowledge base from pipeline outputs (handoff §3 principle 5: rebuildable).

Reads data/corpus/manifest.jsonl, data/extract/<key>/{validated,checked}.jsonl and data/raw/<key>,
then writes through the append-only store: Sources, Assertions (extraction version, then the
checked version), Evidence, Entities, Claims and Relations. Writes the matcher's review list to
data/kb/match_review.jsonl. The database file is derived and is recreated on every run.

Usage: python scripts/build_kb.py [--db data/kb/kb.sqlite]
"""

import argparse
import hashlib
import json
import statistics
from collections import Counter
from datetime import date
from pathlib import Path

from kb.pipeline.match import Member, match_data_points
from kb.pipeline.normalize import data_point_key, norm_method, norm_model, norm_task
from kb.schema import (
    Assertion, Claim, ClaimType, Entity, EntityType, Evidence, EvidenceKind, Granularity, License,
    Provenance, Quantity, Relation, RelationType, Source, SourceKind,
)
from kb.store import Store

ROOT = Path(__file__).resolve().parents[1]
ACTOR = "pipeline.build_kb@0.1"


def h(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


def prov(method: str, **kw) -> Provenance:
    return Provenance(actor=ACTOR, method=method, **kw)


def source_from_manifest(row: dict, key: str) -> Source:
    raw_meta = ROOT / "data" / "raw" / key / "meta.json"
    meta = json.loads(raw_meta.read_text("utf-8")) if raw_meta.exists() else {}
    try:
        lic = License(row.get("license", "unknown"))
    except ValueError:
        lic = License.UNKNOWN
    return Source(
        id=f"source:{key}", provenance=prov("collect", inputs=(row.get("openalex_id") or "",)),
        source_kind=SourceKind.PAPER, title=row["title"], authors=tuple(row.get("authors") or ()),
        published=date.fromisoformat(row["published"]) if row.get("published") else None,
        doi=row.get("doi"), arxiv_id=row.get("arxiv_id"), url=row.get("pdf_url"), license=lic,
        raw_path=f"data/raw/{key}", raw_sha256=meta.get("pdf_sha256"),
    )


def entity(kind: EntityType, canon: str, label: str) -> Entity:
    return Entity(id=f"entity:{kind.value}-{h(canon)}", provenance=prov("normalize"), entity_type=kind,
                  name=canon, aliases=(label,) if label and label != canon else ())


def apply_semantic_decisions(claims: list[Claim]) -> tuple[list[Relation], int]:
    """Fold screened pair decisions into `claims` in place: `same` merges claims (union-find),
    refines/contradicts become relations. The decision files are the record: edit them and
    rebuild to undo a merge."""
    from kb.pipeline.semantic import screen_decisions

    sem = ROOT / "data" / "kb" / "semantic"
    if not (sem / "pairs.jsonl").exists():
        return [], 0
    pairs = [json.loads(l) for l in (sem / "pairs.jsonl").open(encoding="utf-8")]
    decisions = []
    for f in sorted(sem.glob("decisions.part*.json")):
        decisions += json.loads(f.read_text("utf-8"))["decisions"]
    kept, problems = screen_decisions(pairs, {"decisions": decisions})
    if problems:
        print(f"semantic: {len(problems)} screening problems, e.g. {problems[:3]}")
    by_pair = {p["pair_id"]: p for p in pairs}
    by_id = {c.id: c for c in claims}
    parent = {c.id: c.id for c in claims}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    links = []
    for d in kept:
        p = by_pair[d["pair_id"]]
        a, b = p["a"]["claim_id"], p["b"]["claim_id"]
        if a not in by_id or b not in by_id:
            continue
        if d["label"] == "same":
            parent[find(a)] = find(b)
        elif d["label"] in ("a_refines_b", "b_refines_a", "contradicts"):
            links.append((d, a, b))
    groups: dict[str, list[Claim]] = {}
    for c in claims:
        groups.setdefault(find(c.id), []).append(c)
    new_id: dict[str, str] = {}
    merged_claims, n_merged = [], 0
    for root, members in groups.items():
        if len(members) == 1:
            new_id[members[0].id] = members[0].id
            continue
        n_merged += len(members) - 1
        first = members[0]
        assertions = tuple(dict.fromkeys(a for m in members for a in m.assertions))
        mid = f"claim:t-{h(*sorted(assertions))}"
        for m in members:
            new_id[m.id] = mid
        merged_claims.append(first.model_copy(update={
            "id": mid,
            "provenance": prov("semantic-merge", inputs=tuple(m.id for m in members)),
            "assertions": assertions,
            "evidence": tuple(dict.fromkeys(e for m in members for e in m.evidence)),
            "entities": tuple(dict.fromkeys(e for m in members for e in m.entities)),
        }))
    remaining = [c for c in claims if new_id.get(c.id, c.id) == c.id]
    claims[:] = remaining + merged_claims
    rels, seen = [], set()
    for d, a, b in links:
        a2, b2 = new_id.get(a, a), new_id.get(b, b)
        if a2 == b2:
            continue
        if d["label"] == "contradicts":
            rt, s_, o_ = RelationType.CONTRADICTS, a2, b2
        elif d["label"] == "a_refines_b":
            rt, s_, o_ = RelationType.REFINES, a2, b2
        else:
            rt, s_, o_ = RelationType.REFINES, b2, a2
        rid = f"relation:{h(rt.value, s_, o_)}"
        if rid in seen:
            continue
        seen.add(rid)
        rels.append(Relation(id=rid, provenance=prov("semantic-match", inputs=(d["pair_id"],)),
                             relation_type=rt, subject=s_, object=o_, note=d.get("rationale", "")[:300]))
    return rels, n_merged


def arxiv_month(key: str):
    """First-submission month from the arXiv id ('arxiv-2306.00978' -> 2023-06-01). The OAI
    `created` date and OpenAlex dates describe the latest version, not first availability."""
    import re
    m = re.match(r"arxiv-(\d{2})(\d{2})\.", key)
    return date(2000 + int(m.group(1)), int(m.group(2)), 1) if m else None


# entities that did not exist before a cutoff: (term regex, first public month)
LATER_ENTITIES = [
    (r"llama[\s-]*2|llama2", date(2023, 7, 1)), (r"llama[\s-]*3|llama3", date(2024, 4, 1)),
    (r"mistral", date(2023, 9, 1)), (r"mixtral", date(2023, 12, 1)), (r"\bvila\b", date(2023, 12, 1)),
    (r"qwen", date(2023, 8, 1)), (r"command[\s-]*r", date(2024, 3, 1)), (r"codellama|code llama", date(2023, 8, 1)),
    (r"omniquant|quarot|quip#|spinquant|aqlm|squeezellm", date(2023, 6, 1)),
]


def leaks_after(item: dict, cutoff) -> bool:
    """True if an assertion mentions something that only appeared on/after the cutoff (later paper
    versions add such results; they must not enter a pre-cutoff knowledge base)."""
    import re
    text = (item["statement"] + " " + json.dumps(item.get("conditions") or {})).lower()
    return any(first >= cutoff and re.search(pat, text) for pat, first in LATER_ENTITIES)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "kb" / "kb.sqlite"))
    ap.add_argument("--before", help="only papers first submitted before this date (YYYY-MM-DD), for backtests")
    ap.add_argument("--no-writeback", action="store_true", help="do not replay the write-back log")
    args = ap.parse_args()
    cutoff = date.fromisoformat(args.before) if args.before else None
    db = Path(args.db)
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()  # derived artefact: rebuilt from the pipeline every time
    store = Store(db)

    manifest = {f"arxiv-{r['arxiv_id']}" if r.get("arxiv_id") else r["openalex_id"]: r
                for r in (json.loads(l) for l in (ROOT / "data" / "corpus" / "manifest.jsonl").open(encoding="utf-8"))}
    keys = sorted(p.name for p in (ROOT / "data" / "extract").iterdir()
                  if p.name.startswith("arxiv-") and (p / "checked.jsonl").exists())
    if cutoff:
        keys = [k for k in keys if arxiv_month(k) and arxiv_month(k) < cutoff]
    leaked = 0

    items: list[dict] = []  # validated items with paper key and check status
    for key in keys:
        ex = ROOT / "data" / "extract" / key
        validated = [json.loads(l) for l in (ex / "validated.jsonl").open(encoding="utf-8")]
        if cutoff:
            n0 = len(validated)
            validated = [v for v in validated if not leaks_after(v, cutoff)]
            leaked += n0 - len(validated)
        checked = {json.loads(l)["id"]: json.loads(l) for l in (ex / "checked.jsonl").open(encoding="utf-8")}
        src = source_from_manifest(manifest[key], key)
        v1 = [Assertion.model_validate(v["assertion"]) for v in validated]
        v2 = [Assertion.model_validate(checked[a.id]) for a in v1 if a.id in checked]
        evidence = []
        for v, a in zip(validated, v1):
            if a.is_citation or v["granularity"] == "mechanism":
                continue  # citations are not new evidence; explanations are not evidence
            kind = EvidenceKind.BENCHMARK_TABLE if a.locator.table else EvidenceKind.EXPERIMENT
            evidence.append(Evidence(
                id=f"evidence:{a.id.split(':', 1)[1]}", provenance=prov("evidence-from-assertion", inputs=(a.id,)),
                source_id=src.id, locator=a.locator, evidence_kind=kind, assertion_id=a.id,
                conditions={k: v for k, v in (v.get("conditions") or {}).items() if isinstance(v, (str, int, float, bool))},
            ))
        store.submit([src] + v1, author=ACTOR, rationale=f"ingest {key}: source + extracted assertions")
        store.submit(v2, author=ACTOR, rationale=f"ingest {key}: check results")
        store.submit(evidence, author=ACTOR, rationale=f"ingest {key}: evidence")
        for v in validated:
            items.append({**v, "paper": key, "check": checked.get(v["assertion_id"], {}).get("check", {})})

    # ---- entities from canonical names
    ents: dict[tuple, Entity] = {}

    def ent(kind: EntityType, canon, label) -> str:
        if canon is None:
            return ""
        k = (kind, canon)
        if k not in ents:
            ents[k] = entity(kind, canon, label)
        return ents[k].id

    # ---- data points: match by canonical key
    keyed, unkeyed = [], []
    for it in items:
        k = data_point_key(it) if it["granularity"] == "data_point" else None
        q = (it.get("quantity") or {}).get("value")
        if k is not None and isinstance(q, (int, float)):
            keyed.append((k, Member(it["assertion_id"], it["paper"], float(q), bool(it.get("is_citation")))))
        else:
            unkeyed.append(it)
    by_id = {it["assertion_id"]: it for it in items}
    result = match_data_points(keyed)

    claims: list[Claim] = []
    for g in result.groups:
        model, method, wbits, task, metric = g.key.core
        first = by_id[g.members[0].assertion_id]
        c = first.get("conditions") or {}
        vals = g.values
        value = vals[0] if len(set(vals)) == 1 else (min(vals), max(vals))
        sec = {k: v for k, v in g.key.secondary if v is not None}
        statement = (f"{method} with {wbits}-bit weights on {model}: {metric} on {task} is "
                     f"{value if not isinstance(value, tuple) else f'{value[0]:g}-{value[1]:g}'}"
                     + (f" ({', '.join(f'{k}={v}' for k, v in sec.items())})" if sec else ""))
        claims.append(Claim(
            id=g.claim_id(), provenance=prov("match-data-points", inputs=tuple(m.assertion_id for m in g.members)),
            statement=statement, claim_type=ClaimType.QUANTITATIVE_MEASUREMENT, granularity=Granularity.DATA_POINT,
            entities=tuple(e for e in (ent(EntityType.MODEL, model, c.get("model")),
                                       ent(EntityType.METHOD, method, c.get("method")),
                                       ent(EntityType.DATASET, task, c.get("eval_task"))) if e),
            quantity=Quantity(property=metric, value=value, unit=(first.get("quantity") or {}).get("unit") or ""),
            conditions={"model": model, "method": method, "weight_bits": wbits, "eval_task": task, **sec},
            assertions=tuple(m.assertion_id for m in g.members),
            evidence=tuple(f"evidence:{m.assertion_id.split(':', 1)[1]}" for m in g.members if not m.is_citation),
        ))

    # ---- everything else: one claim per assertion for now (semantic matching is a later step)
    gran = {"data_point": Granularity.DATA_POINT, "empirical_finding": Granularity.EMPIRICAL_FINDING,
            "mechanism": Granularity.MECHANISM}
    for it in unkeyed:
        q = it.get("quantity")
        ctype = ClaimType(it["claim_type"])
        quantity = None
        if q and q.get("value") is not None and q.get("property"):
            v = q["value"]
            quantity = Quantity(property=q["property"], value=tuple(v) if isinstance(v, list) else v,
                                unit=q.get("unit") or "", comparator=q.get("comparator") or "=")
        if ctype == ClaimType.QUANTITATIVE_MEASUREMENT and quantity is None:
            ctype = ClaimType.QUALITATIVE_FINDING
        c = it.get("conditions") or {}
        has_evidence = not it.get("is_citation") and it["granularity"] != "mechanism"
        claims.append(Claim(
            id=f"claim:a-{h(it['assertion_id'])}", provenance=prov("single-assertion-claim", inputs=(it["assertion_id"],)),
            statement=it["statement"], claim_type=ctype, granularity=gran[it["granularity"]],
            entities=tuple(e for e in (ent(EntityType.MODEL, norm_model(c.get("model")), c.get("model")),
                                       ent(EntityType.METHOD, norm_method(c.get("method")), c.get("method")),
                                       ent(EntityType.DATASET, norm_task(c.get("eval_task")), c.get("eval_task"))) if e),
            quantity=quantity,
            conditions={k: v for k, v in c.items() if isinstance(v, (str, int, float, bool))},
            assertions=(it["assertion_id"],),
            evidence=(f"evidence:{it['assertion_id'].split(':', 1)[1]}",) if has_evidence else (),
        ))

    # ---- semantic matching of text claims: screened model decisions (docs/MATCH_SPEC.md)
    sem_rels, n_merged = apply_semantic_decisions(claims)

    store.submit(list(ents.values()), author=ACTOR, rationale="entities from normalisation")
    for i in range(0, len(claims), 500):
        store.submit(claims[i:i + 500], author=ACTOR, rationale="claims from matching")

    rels = []
    gid = [g.claim_id() for g in result.groups]
    for i, j in result.contradicts:
        rels.append(Relation(id=f"relation:{h('contradicts', gid[i], gid[j])}", provenance=prov("match-data-points"),
                             relation_type=RelationType.CONTRADICTS, subject=gid[i], object=gid[j],
                             note="same stated conditions, values outside tolerance"))
    for s, g in result.refines:
        rels.append(Relation(id=f"relation:{h('refines', gid[s], gid[g])}", provenance=prov("match-data-points"),
                             relation_type=RelationType.REFINES, subject=gid[s], object=gid[g],
                             note="more specific stated conditions, value agrees"))
    rels += sem_rels
    for i in range(0, len(rels), 500):
        store.submit(rels[i:i + 500], author=ACTOR, rationale="relations from matching")

    # ---- concept layer (learning paths): screened model-proposed concepts and prerequisite edges
    from kb.concepts import load as load_concepts, screen as screen_concepts, to_records as concept_records

    cpath = ROOT / "data" / "kb" / "views" / "concepts.json"
    if cpath.exists():
        short_ids = {c.id.split(":", 1)[1] for c in store.all_latest("claim")}
        cons, edges, cproblems = screen_concepts(load_concepts(cpath), short_ids)
        c_ents, c_rels, _ = concept_records(cons, edges, {e.id for e in store.all_latest("entity")})
        store.submit(c_ents, author=ACTOR, rationale="concept entities") if c_ents else None
        store.submit(c_rels, author=ACTOR, rationale="prerequisite edges") if c_rels else None
        print(f"concepts: {len(cons)} ({len(c_ents)} new entities), prerequisite edges {len(c_rels)}; "
              f"screening problems {len(cproblems)} {cproblems[:3]}")

    review_path = db.parent / ("match_review.jsonl" if not cutoff else f"match_review.before-{cutoff}.jsonl")
    with review_path.open("w", encoding="utf-8") as f:
        for r in result.review:
            a, b = result.groups[r["a"]], result.groups[r["b"]]
            f.write(json.dumps({
                "a": gid[r["a"]], "a_key": a.key.as_text(), "a_values": a.values, "a_papers": sorted(a.papers),
                "b": gid[r["b"]], "b_key": b.key.as_text(), "b_values": b.values, "b_papers": sorted(b.papers),
                "secondary": r["relation"], "values_agree": r["values_agree"]}, ensure_ascii=False) + "\n")

    multi = [g for g in result.groups if len(g.papers) > 1]
    print(f"papers {len(keys)}; assertions {len(items)}; data points keyed {len(keyed)}, unkeyed/other {len(unkeyed)}")
    print(f"claims {len(claims)} (data-point groups {len(result.groups)}, single-assertion {len(unkeyed)}); "
          f"entities {len(ents)}")
    print(f"claims backed by >1 paper: {len(multi)}; by >1 assertion: {sum(1 for g in result.groups if len(g.members) > 1)}")
    print(f"contradicts {len(result.contradicts)}; refines {len(result.refines)}; review candidates {len(result.review)} "
          f"({sum(1 for r in result.review if not r['values_agree'])} with differing values)")
    print(f"semantic: {n_merged} text claims merged into others; relations "
          f"{dict(Counter(r.relation_type.value for r in sem_rels))}")
    from kb.verify import apply_to_store
    from kb.writeback import OpLog, replay

    if cutoff:
        print(f"backtest build: {len(keys)} papers before {cutoff}; {leaked} assertions dropped for mentioning later entities")
    log = OpLog(ROOT / "data" / "writeback" / "oplog.jsonl")
    if log.read() and not args.no_writeback:
        # levels first, so replayed refutations of level >= 2 claims are held for review exactly as
        # they were when first written; then levels again with the write-back evidence included
        apply_to_store(store)
        print("write-back replay:", replay(store, log))
    print("verification:", apply_to_store(store))
    print("review queue (high-risk proposals):", len(store.review_queue()))
    store.close()


if __name__ == "__main__":
    main()
