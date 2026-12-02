import json

from conftest import PROV, make_assertion, make_claim, make_evidence, make_source

from kb.concepts import method_entity_id, screen, to_records
from kb.schema import CheckResult, CheckStatus, Entity, EntityType
from kb.store import Store
from kb.verify import apply_to_store
from kb.views import Views


def test_screen_drops_bad_items_and_cycles():
    payload = {"concepts": [
        {"key": "gptq", "name": "GPTQ", "kind": "method", "summary": "s", "claims": ["c1"]},
        {"key": "hessian", "name": "Hessian", "kind": "concept", "summary": "s", "claims": ["c1", "nope"]},
        {"key": "rtn", "name": "RTN", "kind": "method", "summary": "s", "claims": ["c1"]},
        {"key": "gptq", "name": "dup", "kind": "method", "summary": "s", "claims": ["c1"]},
        {"key": "Bad Key", "name": "x", "kind": "concept", "summary": "s", "claims": ["c1"]},
        {"key": "empty", "name": "x", "kind": "concept", "summary": "s", "claims": ["nope"]}],
        "edges": [{"from": "gptq", "to": "hessian", "claims": ["c1"]},
                  {"from": "hessian", "to": "rtn", "claims": ["c1"]},
                  {"from": "rtn", "to": "gptq", "claims": ["c1"]},       # cycle
                  {"from": "gptq", "to": "missing", "claims": ["c1"]},
                  {"from": "gptq", "to": "rtn", "claims": ["nope"]}]}
    concepts, edges, problems = screen(payload, {"c1"})
    assert [c["key"] for c in concepts] == ["gptq", "hessian", "rtn"]
    assert [(e["from"], e["to"]) for e in edges] == [("gptq", "hessian"), ("hessian", "rtn")]
    assert any("cycle" in p for p in problems) and any("duplicate" in p for p in problems)


def build(tmp_path):
    s = Store(":memory:")
    s.submit([make_source(1, authors=("A One",)), make_assertion(1), make_evidence(1)], author="t", rationale="seed")
    s.submit([s.get("assertion:a1").next_version(PROV, check=CheckResult(status=CheckStatus.SUPPORTED, checker="m"))],
             author="t", rationale="check")
    gptq = Entity(id=method_entity_id("gptq"), provenance=PROV, entity_type=EntityType.METHOD, name="gptq")
    s.submit([gptq, make_claim(1, statement="GPTQ uses second-order (Hessian) information to compensate rounding error")],
             author="t", rationale="claims")
    payload = {"concepts": [
        {"key": "gptq", "name": "GPTQ", "kind": "method", "summary": "GPTQ quantizes column by column.", "claims": ["c1"]},
        {"key": "hessian-compensation", "name": "Hessian-based error compensation", "kind": "concept",
         "summary": "Uses second-order information.", "claims": ["c1"]},
        {"key": "rtn", "name": "Round-to-nearest", "kind": "method", "summary": "Rounds each weight.", "claims": ["c1"]}],
        "edges": [{"from": "gptq", "to": "hessian-compensation", "why": "GPTQ builds on it", "claims": ["c1"]},
                  {"from": "hessian-compensation", "to": "rtn", "why": "compensates RTN error", "claims": ["c1"]}]}
    concepts, edges, _ = screen(payload, {"c1"})
    ents, rels, ids = to_records(concepts, edges, {e.id for e in s.all_latest("entity")})
    assert ids["gptq"] == method_entity_id("gptq") and len(ents) == 2  # reuses the method entity
    s.submit(ents, author="t", rationale="concepts")
    s.submit(rels, author="t", rationale="edges")
    apply_to_store(s)
    p = tmp_path / "concepts.json"
    p.write_text(json.dumps(payload))
    return s, p, ids


def test_learning_path_orders_prerequisites_first(tmp_path):
    s, p, ids = build(tmp_path)
    v = Views(s, concepts_path=p)
    order = v.order(v.resolve("gptq"))
    names = [v.entities[x].name for x in order]
    assert names == ["Round-to-nearest", "Hessian-based error compensation", "gptq"]
    assert v.name(order[-1]) == "GPTQ"  # display name from the concept layer
    md = v.learning_path("gptq")
    assert md.index("Round-to-nearest") < md.index("Hessian-based") < md.rindex("GPTQ")
    assert "L1" in md and "why it needs" in md


def test_overview_groups(tmp_path):
    s, p, _ = build(tmp_path)
    md = Views(s, concepts_path=p).overview("GPTQ Hessian")
    assert "Example data points" in md and "GPTQ" in md  # the only claim here is a data point
