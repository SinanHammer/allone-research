import json

import pytest

from kb.pipeline.collect import Candidate
from kb.pipeline.raw import build_raw, paper_key, source_record
from kb.pipeline.select import screen
from kb.schema import License


def cand(**kw):
    base = dict(openalex_id="https://openalex.org/W1", title="GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers",
                published="2022-10-31", cited_by=10, arxiv_id="2210.17323", pdf_url="https://arxiv.org/pdf/2210.17323",
                license="arxiv-nonexclusive", license_source="arxiv-oai")
    base.update(kw)
    return Candidate(**base)


class FakeDoc:
    def export_to_dict(self):
        return {"pages": {"1": {}, "2": {}}, "tables": [{"prov": [{"page_no": 2}]}], "texts": []}

    def export_to_markdown(self):
        return "# GPTQ"


class FakeConverter:
    calls = 0

    def convert(self, path):
        FakeConverter.calls += 1
        return type("R", (), {"document": FakeDoc()})()


def test_paper_key():
    assert paper_key(cand()) == "arxiv-2210.17323"
    assert paper_key(cand(arxiv_id=None, doi="10.18653/v1/2024.acl-long.1")) == "doi-10.18653_v1_2024.acl-long.1"
    assert paper_key(cand(arxiv_id=None, doi=None)) == "oa-W1"


def test_build_raw_is_idempotent(tmp_path):
    c = cand()
    folder = tmp_path / paper_key(c)
    folder.mkdir()
    (folder / "paper.pdf").write_bytes(b"%PDF-1.5 fake")  # pre-placed: no network
    FakeConverter.calls = 0
    meta = build_raw(c, tmp_path, converter=FakeConverter())
    assert meta["pages"] == 2 and meta["tables"] == 1 and meta["license"] == "arxiv-nonexclusive"
    assert json.loads((folder / "docling.json").read_text("utf-8"))["tables"]
    build_raw(c, tmp_path, converter=FakeConverter())
    assert FakeConverter.calls == 1  # unchanged PDF is not re-parsed


def test_source_record():
    s = source_record(cand(), {"pdf_sha256": "ab"})
    assert s.id == "source:arxiv-2210.17323" and s.license == License.ARXIV_NONEXCLUSIVE
    assert s.raw_path == "data/raw/arxiv-2210.17323" and not s.fulltext_storable
    assert source_record(cand(license="weird"), None).license == License.UNKNOWN


@pytest.mark.parametrize(
    "title,decision",
    [
        ("GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", "include"),
        ("Evaluating Quantized Large Language Models", "include"),
        ("Q-Diffusion: Quantizing Diffusion Models", "exclude"),
        ("KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization", "review"),
        ("QLoRA: Efficient Finetuning of Quantized LLMs", "review"),
    ],
)
def test_screen(title, decision):
    assert screen(cand(title=title)).decision == decision


def test_screen_date_window():
    assert screen(cand(published="2021-05-01")).decision == "exclude"
