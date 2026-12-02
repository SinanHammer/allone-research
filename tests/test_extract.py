from kb.pipeline.blocks import Block, blocks_from_docling, render_markdown
from kb.pipeline.extract import to_assertions, validate

DOC = {
    "body": {"children": [{"$ref": "#/texts/0"}, {"$ref": "#/texts/1"}, {"$ref": "#/tables/0"},
                          {"$ref": "#/texts/3"}, {"$ref": "#/texts/4"}, {"$ref": "#/texts/5"}]},
    "texts": [
        {"self_ref": "#/texts/0", "label": "section_header", "text": "5 Experiments", "prov": [{"page_no": 6}]},
        {"self_ref": "#/texts/1", "label": "text", "text": "GPTQ   keeps 4-bit\nperplexity close.", "prov": [{"page_no": 6}]},
        {"self_ref": "#/texts/2", "label": "caption", "text": "Table 3: OPT perplexity on WikiText2.", "prov": [{"page_no": 7}]},
        {"self_ref": "#/texts/3", "label": "page_header", "text": "Under review", "prov": [{"page_no": 7}]},
        {"self_ref": "#/texts/4", "label": "section_header", "text": "References", "prov": [{"page_no": 9}]},
        {"self_ref": "#/texts/5", "label": "list_item", "text": "Dettmers et al. 2022.", "prov": [{"page_no": 9}]},
    ],
    "tables": [
        {"self_ref": "#/tables/0", "label": "table", "prov": [{"page_no": 7}], "captions": [{"$ref": "#/texts/2"}],
         "data": {"grid": [[{"text": "OPT"}, {"text": "Bits"}, {"text": "125M"}],
                           [{"text": "RTN GPTQ"}, {"text": "4 4"}, {"text": "37.28 31.12"}]]}},
    ],
    "pictures": [], "groups": [],
}


def blocks():
    return {b.block_id: b for b in blocks_from_docling(DOC)}


def test_blocks_from_docling():
    bl = list(blocks().values())
    labels = [(b.label, b.table) for b in bl]
    assert labels == [("section_header", None), ("text", None), ("caption", "Table 3"),
                      ("table", "Table 3"), ("section_header", None), ("list_item", None)]
    assert bl[1].text == "GPTQ keeps 4-bit perplexity close." and bl[1].section == "5 Experiments"
    assert bl[3].text.splitlines()[1] == "r1: RTN GPTQ | 4 4 | 37.28 31.12"
    assert bl[5].in_references and not bl[3].in_references
    md = render_markdown(bl)
    assert "[b0004 p7 Table 3] TABLE" in md and "Dettmers" not in md


def item(**kw):
    base = {"block_id": "b0004", "quote": "r1: RTN GPTQ | 4 4 | 37.28 31.12",
            "statement": "GPTQ 4-bit OPT-125M WikiText-2 perplexity is 31.12",
            "claim_type": "quantitative_measurement", "granularity": "data_point",
            "quantity": {"property": "perplexity", "value": 31.12, "unit": ""},
            "conditions": {"model": "OPT-125M", "method": "GPTQ", "weight_bits": 4}}
    base.update(kw)
    return base


def test_validate_accepts_and_rejects():
    payload = {"spec_version": "0.1", "assertions": [
        item(),
        item(quote="r1: RTN GPTQ | 4 4 | 37.28 31.13"),  # not verbatim
        item(block_id="b0099"),
        item(block_id="b0006", quote="Dettmers et al. 2022."),  # references
        item(quantity=None),
        item(statement="Our method gets 31.12 perplexity"),
        item(claim_type="vibes"),
        item(is_citation=True),
        item(),  # duplicate
        item(block_id="b0002", quote="GPTQ keeps 4-bit perplexity close.", claim_type="qualitative_finding",
             granularity="empirical_finding", quantity=None, statement="GPTQ keeps 4-bit perplexity close to FP16",
             conditions={"odd_key": 1}),
    ]}
    rep = validate(payload, blocks())
    reasons = [r.split(":")[0] for _, r in rep.rejected]
    assert reasons == ["quote_not_verbatim", "unknown_block", "in_references", "missing_quantity",
                       "statement_not_self_contained", "bad_enum", "citation_without_reference", "duplicate"]
    assert len(rep.accepted) == 2 and any("odd_key" in w for w in rep.warnings)


def test_condition_blocks_validated():
    ok = item(condition_blocks=["b0002"])
    bad = item(condition_blocks=["b0999"], statement="x GPTQ 1")
    refs = item(condition_blocks=["b0006"], statement="x GPTQ 2")
    notlist = item(condition_blocks="b0002", statement="x GPTQ 3")
    rep = validate({"spec_version": "0.2", "assertions": [ok, bad, refs, notlist]}, blocks())
    assert len(rep.accepted) == 1
    assert [r.split(":")[0] for _, r in rep.rejected] == [
        "unknown_condition_block", "condition_block_in_references", "bad_condition_blocks"]


def test_quote_without_row_prefix_and_whitespace_is_ok():
    rep = validate({"spec_version": "0.1", "assertions": [item(quote="RTN  GPTQ | 4 4 | 37.28\n31.12")]}, blocks())
    assert len(rep.accepted) == 1


def test_to_assertions():
    bl = blocks()
    a = to_assertions("arxiv-x", [item()], bl, extractor="claude-opus-5-5", run_id="run1")[0]
    assert a.id == "assertion:arxiv-x-0001" and a.source_id == "source:arxiv-x"
    assert a.locator.page == 7 and a.locator.table == "Table 3" and a.locator.section == "5 Experiments"
    assert a.provenance.actor == "model:claude-opus-5-5"
