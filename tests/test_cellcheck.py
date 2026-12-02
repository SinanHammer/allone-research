import pytest

from kb.pipeline.blocks import Block
from kb.pipeline.cellcheck import check_cell, header_rows, numbers_in, tokens

GRID = [
    ["OPT", "Bits", "125M", "350M", "6.7B"],
    ["full", "16", "27.65", "22.00", "10.86"],
    ["RTN GPTQ", "4 4", "37.28 31.12", "25.94 24.24", "12.10 11.39"],
]
TEXT = "\n".join(f"r{i}: " + " | ".join(r) for i, r in enumerate(GRID))
BLOCK = Block(block_id="b0010", page=7, section="5", label="table", text=TEXT, table="Table 3", grid=GRID)
ALLOWED = [TEXT, "Table 3: OPT perplexity results on WikiText2.",
           "We quantize weights only, per-row, using 128 random C4 segments for calibration."]


def item(value, statement, **cond):
    conditions = {"model": "OPT-125M", "method": "GPTQ", "weight_bits": 4, "eval_task": "wikitext2"}
    conditions.update(cond)
    conditions = {k: v for k, v in conditions.items() if v is not None}
    return {"assertion_id": "assertion:x-0001", "block_id": "b0010", "quote": "r2: RTN GPTQ | 4 4 | 37.28 31.12",
            "statement": statement, "claim_type": "quantitative_measurement",
            "quantity": {"property": "perplexity", "value": value, "unit": ""}, "conditions": conditions}


def test_tokens_and_numbers():
    assert tokens("Llama-2 13B") == ["llama2", "llama", "13b"]
    assert tokens("Wiki2") == ["wikitext2"] and "0shot" in tokens("0-shot")
    assert numbers_in("37.28 31.12") == [37.28, 31.12] and numbers_in("1.3e3") == [1300.0]
    assert numbers_in("6.7B") == [6.7]  # number extraction is lenient; cell classification is not
    assert header_rows(GRID) == 1


def test_merged_cell_confirmed():
    r = check_cell(item(31.12, "GPTQ 4-bit OPT-125M WikiText2 perplexity is 31.12"), BLOCK, ALLOWED)
    assert r.verdict and r.verdict["status"] == "supported"
    assert r.detail["cell"]["col"] == 2 and r.detail["cell"]["pos"] == 1
    assert r.verdict["evidence"] == TEXT.splitlines()[2]


@pytest.mark.parametrize("value,statement,cond,reason", [
    (37.28, "GPTQ 4-bit OPT-125M WikiText2 perplexity is 37.28", {}, "cell the statement points at holds 31.12"),  # RTN's value
    (25.94, "GPTQ 4-bit OPT-125M WikiText2 perplexity is 25.94", {}, "cell the statement points at holds 31.12"),  # wrong column
    (31.12, "GPTQ 4-bit OPT-350M WikiText2 perplexity is 31.12", {"model": "OPT-350M"}, "cell the statement points at holds 24.24"),
    (31.12, "GPTQ and RTN 4-bit OPT-125M WikiText2 perplexity is 31.12", {}, "merged row: 2 names"),
    (31.12, "GPTQ 4-bit OPT WikiText2 perplexity is 31.12", {"model": "OPT"}, "column not identified"),
    (31.12, "GPTQ 4-bit OPT-125M WikiText2 perplexity is 31.12", {"seq_len": 4096}, "conditions not found"),
])
def test_defers_instead_of_confirming(value, statement, cond, reason):
    r = check_cell(item(value, statement, **cond), BLOCK, ALLOWED)
    assert r.verdict is None and r.reason.startswith(reason), r.reason


def test_gloss_in_statement_defers():
    ok = item(31.12, "GPTQ 4-bit OPT-125M (per-row) WikiText2 perplexity is 31.12")
    assert check_cell(ok, BLOCK, ALLOWED).verdict  # "per-row" is in the setup paragraph
    gloss = item(31.12, "GPTQ (second-order token-wise reconstruction) 4-bit OPT-125M WikiText2 perplexity is 31.12")
    r = check_cell(gloss, BLOCK, ALLOWED)
    assert r.verdict is None and r.reason.startswith("statement gloss")


def test_condition_rules():
    ok = item(31.12, "GPTQ 4-bit OPT-125M WikiText2 perplexity is 31.12",
              activation_bits=16, group_size=-1, calibration_data="C4", calibration_samples=128)
    assert check_cell(ok, BLOCK, ALLOWED).verdict  # weight-only => 16-bit activations; per-row => -1
    assert check_cell(ok, BLOCK, ALLOWED[:2]).verdict is None  # without the setup paragraph


def test_role_axes_and_header_rows_defer():
    grid = [["Eval", "Calib", "PubMed", "Enron"], ["PubMed", "", "32.48", "50.41"]]
    b = Block(block_id="b0010", page=1, section=None, label="table",
              text="r0: Eval | Calib | PubMed | Enron\nr1: PubMed | | 32.48 | 50.41", table=None, grid=grid)
    it = {**item(50.41, "AWQ calibrated on PubMed, Enron perplexity 50.41"), "quote": "r1: PubMed | | 32.48 | 50.41"}
    assert check_cell(it, b, [b.text]).reason.startswith("table axes carry roles")
    hdr = {**item(16, "x"), "quote": "r0: OPT | Bits | 125M | 350M | 6.7B"}
    assert check_cell(hdr, BLOCK, ALLOWED).reason == "value is in a header row"


def test_non_table_and_ranges_skipped():
    text_block = Block(block_id="b0001", page=1, section=None, label="text", text="x")
    assert check_cell(item(1.0, "x"), text_block, []).reason == "not a table block"
    assert check_cell(item([1, 2], "x"), BLOCK, ALLOWED).reason == "no single numeric value"
