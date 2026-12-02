import pytest

from kb.pipeline.collect import Candidate, arxiv_id_from, candidate_from_openalex, merge, parse_oai_arxiv

OAI_XML = """<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
  <GetRecord><record><header><identifier>oai:arXiv.org:2210.17323</identifier></header>
  <metadata><arXiv xmlns="http://arxiv.org/OAI/arXiv/">
    <id>2210.17323</id><created>2022-10-31</created>
    <authors><author><keyname>Frantar</keyname><forenames>Elias</forenames></author>
    <author><keyname>Alistarh</keyname><forenames>Dan</forenames></author></authors>
    <title>GPTQ:
      Accurate</title><categories>cs.LG cs.CL</categories>
    <license>{lic}</license>
  </arXiv></metadata></record></GetRecord>
</OAI-PMH>"""

OAI_ERR = """<?xml version="1.0"?><OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
<error code="idDoesNotExist">nope</error></OAI-PMH>"""


def test_arxiv_id_from():
    assert arxiv_id_from("https://arxiv.org/abs/2210.17323") == "2210.17323"
    assert arxiv_id_from("http://arxiv.org/abs/2402.04396v2") == "2402.04396"
    assert arxiv_id_from("https://example.org/x") is None
    assert arxiv_id_from(None) is None


@pytest.mark.parametrize(
    "lic,expected",
    [
        ("http://creativecommons.org/licenses/by/4.0/", "cc-by"),
        ("https://creativecommons.org/licenses/by-nc-sa/4.0/", "cc-by-nc-sa"),
        ("http://arxiv.org/licenses/nonexclusive-distrib/1.0/", "arxiv-nonexclusive"),
        ("", "arxiv-nonexclusive"),  # old papers without a license element default to arXiv's license
        ("http://example.org/weird", "unknown"),
    ],
)
def test_parse_oai_license(lic, expected):
    info = parse_oai_arxiv(OAI_XML.format(lic=lic))
    assert info["license"] == expected
    assert info["categories"] == ["cs.LG", "cs.CL"]
    assert info["title"] == "GPTQ: Accurate"
    assert info["authors"] == ["Elias Frantar", "Dan Alistarh"]


def test_parse_oai_error():
    with pytest.raises(LookupError):
        parse_oai_arxiv(OAI_ERR)


def test_candidate_from_openalex_arxiv_doi():
    w = {
        "id": "https://openalex.org/W1",
        "title": "SmoothQuant ",
        "publication_date": "2023-07-03",
        "cited_by_count": 10,
        "ids": {"openalex": "https://openalex.org/W1", "doi": "https://doi.org/10.48550/arxiv.2211.10438"},
        "locations": [{"source": {"display_name": "International Conference on Machine Learning"}, "license": "other-oa"}],
    }
    c = candidate_from_openalex(w, "q")
    assert c.arxiv_id == "2211.10438" and c.doi is None
    assert c.pdf_url == "https://arxiv.org/pdf/2211.10438"
    assert c.venue == "International Conference on Machine Learning"
    assert c.title == "SmoothQuant" and c.license == "unknown"


def test_candidate_from_openalex_acl_cc_by():
    w = {
        "id": "https://openalex.org/W2",
        "title": "Some ACL paper",
        "cited_by_count": 3,
        "ids": {"openalex": "https://openalex.org/W2", "doi": "https://doi.org/10.18653/v1/2024.acl-long.1"},
        "locations": [
            {
                "source": {"display_name": "ACL"},
                "license": "cc-by",
                "pdf_url": "https://aclanthology.org/2024.acl-long.1.pdf",
            }
        ],
    }
    c = candidate_from_openalex(w, "q")
    assert c.license == "cc-by" and c.license_source == "openalex"
    assert c.pdf_url.endswith(".pdf") and c.arxiv_id is None


def test_acl_license_not_applied_without_acl_pdf():
    w = {
        "id": "W3", "title": "t", "cited_by_count": 0,
        "ids": {"openalex": "W3", "doi": "https://doi.org/10.18653/v1/x", "arxiv": "https://arxiv.org/abs/2505.20276"},
        "locations": [{"source": {"display_name": "EMNLP"}, "license": "cc-by"}],
    }
    c = candidate_from_openalex(w, "q")
    assert c.pdf_url == "https://arxiv.org/pdf/2505.20276" and c.license == "unknown"


def test_merge_dedupes_and_unions_queries():
    a = Candidate("W1", "t", None, 5, arxiv_id="1", queries=["a"])
    b = Candidate("W1", "t", None, 7, arxiv_id="1", queries=["b"])
    out = merge([a, b])
    assert list(out) == ["1"] and out["1"].queries == ["a", "b"] and out["1"].cited_by == 7
