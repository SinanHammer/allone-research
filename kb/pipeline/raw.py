"""Raw layer (handoff §3 principle 5, §4 steps 1-2): fetch PDFs and keep parser output permanently.

Layout, one folder per paper under data/raw/ (git-ignored; see D-005):
    data/raw/<key>/paper.pdf
    data/raw/<key>/docling.json   full DoclingDocument (texts/tables with page, bbox, charspan)
    data/raw/<key>/paper.md       Markdown export, for reading
    data/raw/<key>/meta.json      url, sha256, license, fetch time, parser + version
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

from kb.pipeline.collect import USER_AGENT, Candidate
from kb.schema import License, Provenance, Source, SourceKind

DOWNLOAD_MIN_INTERVAL_S = 3.0
_last_download = 0.0


def paper_key(c: Candidate) -> str:
    if c.arxiv_id:
        return f"arxiv-{c.arxiv_id}"
    if c.doi:
        return "doi-" + re.sub(r"[^A-Za-z0-9._-]+", "_", c.doi)
    return "oa-" + c.openalex_id.rsplit("/", 1)[-1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_pdf(c: Candidate, folder: Path) -> Path:
    """Download once (idempotent), rate-limited, and check it really is a PDF."""
    global _last_download
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "paper.pdf"
    if out.exists() and out.stat().st_size > 0:
        return out
    if not c.pdf_url:
        raise ValueError(f"{c.key()} has no pdf_url")
    wait = DOWNLOAD_MIN_INTERVAL_S - (time.monotonic() - _last_download)
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(c.pdf_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    _last_download = time.monotonic()
    if not data.startswith(b"%PDF"):
        raise ValueError(f"{c.pdf_url} did not return a PDF")
    tmp = out.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(out)
    return out


DOCLING_ARTIFACTS = Path.home() / ".cache" / "docling" / "models"


def make_converter():
    """Docling converter: local pre-downloaded models (docling-tools models download), no OCR
    (born-digital PDFs), table structure on."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    if DOCLING_ARTIFACTS.exists():
        opts.artifacts_path = DOCLING_ARTIFACTS
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def parse_pdf(pdf: Path, converter=None) -> tuple[dict, str, str]:
    """Return (docling json dict, markdown, parser id). `converter` is injectable for tests."""
    if converter is None:
        converter = make_converter()
    result = converter.convert(str(pdf))
    doc = result.document
    try:
        from importlib.metadata import version

        parser = f"docling=={version('docling')}"
    except Exception:
        parser = "docling"
    return doc.export_to_dict(), doc.export_to_markdown(), parser


def build_raw(c: Candidate, raw_root: Path, converter=None) -> dict:
    """Download + parse one paper into its raw folder. Skips work already done."""
    folder = raw_root / paper_key(c)
    pdf = download_pdf(c, folder)
    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
    pdf_hash = sha256(pdf)
    if meta.get("pdf_sha256") != pdf_hash or not (folder / "docling.json").exists():
        doc_json, md, parser = parse_pdf(pdf, converter)
        (folder / "docling.json").write_text(json.dumps(doc_json, ensure_ascii=False), "utf-8")
        (folder / "paper.md").write_text(md, "utf-8")
        meta = {
            "key": paper_key(c),
            "pdf_url": c.pdf_url,
            "pdf_sha256": pdf_hash,
            "license": c.license,
            "license_source": c.license_source,
            "fetched_at": datetime.fromtimestamp(pdf.stat().st_mtime, timezone.utc).isoformat(),
            "parser": parser,
            "parsed_at": datetime.now(timezone.utc).isoformat(),
            "pages": len(doc_json.get("pages", {}) or {}),
            "tables": len(doc_json.get("tables", []) or []),
        }
        meta_path.write_text(json.dumps(meta, indent=1), "utf-8")
    return meta


def source_record(c: Candidate, meta: Optional[dict], actor: str = "pipeline.collect@0.1") -> Source:
    """Map a curated candidate (and its raw meta) to a Source record."""
    try:
        lic = License(c.license)
    except ValueError:
        lic = License.UNKNOWN
    published = date.fromisoformat(c.published) if c.published else None
    return Source(
        id=f"source:{paper_key(c)}",
        provenance=Provenance(actor=actor, method="collect", inputs=(c.openalex_id,)),
        source_kind=SourceKind.PAPER,
        title=c.title,
        published=published,
        doi=c.doi,
        arxiv_id=c.arxiv_id,
        url=c.pdf_url,
        license=lic,
        raw_path=f"data/raw/{paper_key(c)}" if meta else None,
        raw_sha256=(meta or {}).get("pdf_sha256"),
    )
