"""Corpus collection (handoff §4 step 1): find candidate open-access papers and their licenses.

Sources (checked 2026-12-02 from this network):
* OpenAlex works search (CC0 metadata). Without an API key requests share a small free daily
  budget per IP (~$0.10, ~$0.001/request), so we use few, large pages.
* arXiv OAI-PMH GetRecord (CC0 metadata) for each arXiv paper's own license.
  arXiv's query API (export.arxiv.org/api) returns 403 from this network, so it is not used.

Network calls are isolated in `fetch_*`; parsing is pure and unit-tested.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

USER_AGENT = "kb-corpus-builder/0.1 (research prototype)"
OPENALEX = "https://api.openalex.org/works"
OAI = "https://oaipmh.arxiv.org/oai"
ARXIV_MIN_INTERVAL_S = 3.0

# arXiv license URLs -> kb.schema.License values
_ARXIV_LICENSES = {
    "http://arxiv.org/licenses/nonexclusive-distrib/1.0/": "arxiv-nonexclusive",
    "http://creativecommons.org/licenses/by/4.0/": "cc-by",
    "http://creativecommons.org/licenses/by/3.0/": "cc-by",
    "http://creativecommons.org/licenses/by-sa/4.0/": "cc-by-sa",
    "http://creativecommons.org/licenses/by-nc-sa/4.0/": "cc-by-nc-sa",
    "http://creativecommons.org/licenses/by-nc-sa/3.0/": "cc-by-nc-sa",
    "http://creativecommons.org/licenses/by-nc-nd/4.0/": "cc-by-nc-nd",
    "http://creativecommons.org/publicdomain/zero/1.0/": "cc0",
    "http://creativecommons.org/licenses/publicdomain/": "cc0",
}

_ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?$")


@dataclass
class Candidate:
    openalex_id: str
    title: str
    published: Optional[str]
    cited_by: int
    arxiv_id: Optional[str] = None
    doi: Optional[str] = None
    venue: Optional[str] = None
    pdf_url: Optional[str] = None
    license: str = "unknown"
    license_source: Optional[str] = None
    queries: list[str] = field(default_factory=list)

    def key(self) -> str:
        return self.arxiv_id or self.doi or self.openalex_id


# ---------------------------------------------------------------- parsing


def arxiv_id_from(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    m = _ARXIV_ID.search(url.rstrip("/"))
    return m.group(1) if m else None


def candidate_from_openalex(work: dict, query: str) -> Candidate:
    ids = work.get("ids") or {}
    arxiv = arxiv_id_from(ids.get("arxiv"))
    doi = ids.get("doi")
    if doi and "10.48550/arxiv." in doi.lower():
        arxiv = arxiv or doi.lower().rsplit("arxiv.", 1)[1]
        doi = None  # arXiv DataCite DOI is not a publisher DOI
    if doi:
        doi = doi.replace("https://doi.org/", "")
    venue, pdf_url, lic = None, None, "unknown"
    for loc in work.get("locations") or []:
        src = (loc.get("source") or {}).get("display_name")
        if src and src != "arXiv" and venue is None:
            venue = src
        # ACL Anthology is CC BY 4.0 (2016+): take its PDF and license when present
        # (only when we actually take the ACL PDF: the license must describe the file we fetch)
        if doi and doi.startswith("10.18653/") and loc.get("license") == "cc-by" and loc.get("pdf_url"):
            lic = "cc-by"
            pdf_url = loc["pdf_url"]
    if arxiv and not pdf_url:
        pdf_url = f"https://arxiv.org/pdf/{arxiv}"
    return Candidate(
        openalex_id=ids.get("openalex") or work.get("id"),
        title=(work.get("title") or "").strip(),
        published=work.get("publication_date"),
        cited_by=int(work.get("cited_by_count") or 0),
        arxiv_id=arxiv,
        doi=doi,
        venue=venue,
        pdf_url=pdf_url,
        license=lic,
        license_source="openalex" if lic != "unknown" else None,
        queries=[query],
    )


_NS = {"oai": "http://www.openarchives.org/OAI/2.0/", "ax": "http://arxiv.org/OAI/arXiv/"}


def parse_oai_arxiv(xml_text: str) -> dict:
    """Return {'license': kb license value, 'license_url', 'categories', 'created'} from GetRecord XML."""
    root = ET.fromstring(xml_text)
    err = root.find("oai:error", _NS)
    if err is not None:
        raise LookupError(err.get("code", "oai-error"))
    meta = root.find(".//ax:arXiv", _NS)
    if meta is None:
        raise LookupError("no arXiv metadata")
    lic_url = (meta.findtext("ax:license", default="", namespaces=_NS) or "").strip()
    lic_url_norm = lic_url.replace("https://", "http://")
    authors = []
    for a in meta.findall("ax:authors/ax:author", _NS):
        name = " ".join(
            x for x in (a.findtext("ax:forenames", "", _NS), a.findtext("ax:keyname", "", _NS)) if x
        ).strip()
        if name:
            authors.append(name)
    return {
        "title": " ".join((meta.findtext("ax:title", default="", namespaces=_NS) or "").split()),
        "authors": authors,
        "license": _ARXIV_LICENSES.get(lic_url_norm, "arxiv-nonexclusive" if not lic_url else "unknown"),
        "license_url": lic_url or None,
        "categories": (meta.findtext("ax:categories", default="", namespaces=_NS) or "").split(),
        "created": meta.findtext("ax:created", default=None, namespaces=_NS),
    }


def merge(cands: Iterable[Candidate]) -> dict[str, Candidate]:
    out: dict[str, Candidate] = {}
    by_oa: dict[str, str] = {}
    for c in cands:
        k = by_oa.get(c.openalex_id) or c.key()
        if k in out:
            prev = out[k]
            prev.queries = sorted(set(prev.queries) | set(c.queries))
            prev.cited_by = max(prev.cited_by, c.cited_by)
        else:
            out[k] = c
        by_oa[c.openalex_id] = k
    return out


# ---------------------------------------------------------------- network


def _get(url: str, timeout: int = 60) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8")


def fetch_openalex(search: str, *, since: str, per_page: int = 200, pages: int = 1) -> list[Candidate]:
    out: list[Candidate] = []
    for page in range(1, pages + 1):
        params = {
            "filter": f"title_and_abstract.search:{search},from_publication_date:{since}",
            "per-page": str(per_page),
            "page": str(page),
            "sort": "cited_by_count:desc",
            "select": "id,title,publication_date,ids,locations,cited_by_count",
        }
        data = json.loads(_get(f"{OPENALEX}?{urllib.parse.urlencode(params)}"))
        out.extend(candidate_from_openalex(w, search) for w in data["results"])
        if len(data["results"]) < per_page:
            break
    return out


def fetch_arxiv_license(arxiv_id: str) -> dict:
    params = {"verb": "GetRecord", "identifier": f"oai:arXiv.org:{arxiv_id}", "metadataPrefix": "arXiv"}
    return parse_oai_arxiv(_get(f"{OAI}?{urllib.parse.urlencode(params)}"))


def resolve_licenses(cands: dict[str, Candidate], cache_path: Path) -> None:
    """Fill arXiv licenses via OAI-PMH, caching results; respects arXiv's 1 request / 3 s."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = json.loads(cache_path.read_text("utf-8")) if cache_path.exists() else {}
    last = 0.0
    for c in cands.values():
        if not c.arxiv_id or c.license_source == "openalex":
            continue
        if c.arxiv_id not in cache:
            wait = ARXIV_MIN_INTERVAL_S - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
            try:
                cache[c.arxiv_id] = fetch_arxiv_license(c.arxiv_id)
            except Exception as e:  # keep going; record the failure
                cache[c.arxiv_id] = {"error": str(e)}
            last = time.monotonic()
            cache_path.write_text(json.dumps(cache, indent=1), "utf-8")
        info = cache[c.arxiv_id]
        if "license" in info:
            c.license, c.license_source = info["license"], "arxiv-oai"


def write_jsonl(path: Path, cands: Iterable[Candidate]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[Candidate]:
    with path.open(encoding="utf-8") as f:
        return [Candidate(**json.loads(line)) for line in f if line.strip()]
