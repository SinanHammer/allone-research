import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from label_server import App  # noqa: E402
from score_eval import score_extraction, score_identity  # noqa: E402


@pytest.fixture
def root(tmp_path):
    (tmp_path / "eval" / "sets").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "arxiv-1").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "arxiv-1" / "paper.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "data" / "raw" / "arxiv-1" / "blocks.jsonl").write_text(json.dumps(
        {"block_id": "b0001", "page": 1, "section": "S", "label": "text", "text": "GPTQ gets 5.85 on LLaMA-7B."}) + "\n")
    ext = [{"item_id": "assertion:arxiv-1-0001", "paper": "arxiv-1", "granularity": "data_point", "statement": "s",
            "quote": "5.85", "block_id": "b0001", "condition_blocks": [], "_system": {"check": "supported"}}]
    ide = [{"item_id": "pair-0001", "a": {}, "b": {}, "_system": {"origin": "semantic", "decision": "same"}}]
    (tmp_path / "eval" / "sets" / "extraction_v1.jsonl").write_text("\n".join(json.dumps(x) for x in ext) + "\n")
    (tmp_path / "eval" / "sets" / "identity_v1.jsonl").write_text("\n".join(json.dumps(x) for x in ide) + "\n")
    return tmp_path


def test_public_set_hides_system_and_adds_block_text(root):
    app = App(root)
    s = app.public_set("extraction_v1")
    it = s["items"][0]
    assert "_system" not in it and it["block_text"].startswith("GPTQ gets 5.85")
    assert "_system" not in app.public_set("identity_v1")["items"][0]


def test_labels_append_only_latest_wins_and_validation(root):
    app = App(root)
    app.add_label({"set": "extraction_v1", "item_id": "assertion:arxiv-1-0001", "label": "partial", "reasons": ["number", "bogus"]})
    app.add_label({"set": "extraction_v1", "item_id": "assertion:arxiv-1-0001", "label": "correct"})
    lines = (root / "eval" / "labels" / "extraction_v1.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["reasons"] == ["number"]
    assert app.latest_labels("extraction_v1")["assertion:arxiv-1-0001"]["label"] == "correct"
    with pytest.raises(ValueError):
        app.add_label({"set": "extraction_v1", "item_id": "assertion:arxiv-1-0001", "label": "same"})
    with pytest.raises(ValueError):
        app.add_label({"set": "extraction_v1", "item_id": "nope", "label": "correct"})
    with pytest.raises(KeyError):
        app.load_set("../secrets")


def test_pdf_and_missing_guard_paths(root):
    app = App(root)
    assert app.pdf_path("arxiv-1").name == "paper.pdf"
    with pytest.raises(KeyError):
        app.pdf_path("..")
    app.add_missing({"paper": "arxiv-1", "text": "missed GPTQ 3-bit result", "page": 7})
    with pytest.raises(ValueError):
        app.add_missing({"paper": "../x", "text": "t"})


def test_scoring():
    items = [{"item_id": f"a{i}", "paper": "p", "granularity": "data_point", "_system": {"check": "supported"}} for i in range(4)]
    labels = {"a0": {"label": "correct"}, "a1": {"label": "wrong", "reasons": ["number"]},
              "a2": {"label": "partial", "reasons": ["condition"]}, "a3": {"label": "skip"}}
    r = score_extraction(items, labels, [])
    assert r["labelled"] == 3 and r["precision_strict"] == 0.333 and r["checker_supported_but_wrong"] == 1
    pairs = [{"item_id": "x", "_system": {"decision": "same", "origin": "semantic"}},
             {"item_id": "y", "_system": {"decision": "related", "origin": "semantic"}}]
    r = score_identity(pairs, {"x": {"label": "same"}, "y": {"label": "contradicts"}})
    assert r["accuracy"] == 0.5 and r["same_precision"] == 1.0 and r["contradicts_recall_in_sample"] == 0.0
