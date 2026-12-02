"""Turn a DoclingDocument (raw layer) into numbered blocks: the unit extraction cites.

Each block has a stable id (b0001...), page, current section, label and text. Tables are
rendered one row per line as `r<i>: cell | cell | ...` so a quote can be an exact row.
References are kept but flagged, so extraction input can skip them.

Output per paper: data/raw/<key>/blocks.jsonl and blocks.md (the extraction input).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Optional

_TABLE_LABEL = re.compile(r"^\s*(Table|Tab\.)\s*([A-Z]?\d+[a-z]?)", re.I)
_FIGURE_LABEL = re.compile(r"^\s*(Figure|Fig\.)\s*([A-Z]?\d+[a-z]?)", re.I)
_REF_HEADER = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography)\s*$", re.I)
_SKIP_LABELS = {"page_header", "page_footer"}


@dataclass
class Block:
    block_id: str
    page: Optional[int]
    section: Optional[str]
    label: str  # text, section_header, list_item, caption, table, formula, footnote, ...
    text: str
    table: Optional[str] = None  # e.g. "Table 3" for table blocks and their captions
    figure: Optional[str] = None
    in_references: bool = False
    grid: Optional[list[list[str]]] = None  # raw table cells (not deduplicated), for cell checks


def _resolve(doc: dict, ref: str) -> dict:
    _, kind, idx = ref.split("/")
    return doc[kind][int(idx)]


def _page(item: dict) -> Optional[int]:
    prov = item.get("prov") or []
    return prov[0].get("page_no") if prov else None


def _walk(doc: dict, node: dict) -> Iterator[dict]:
    for child in node.get("children", []):
        item = _resolve(doc, child["$ref"])
        yield item
        if item.get("children") and item.get("label") not in ("table",):
            yield from _walk(doc, item)


def _table_grid(table: dict) -> list[list[str]]:
    grid = (table.get("data") or {}).get("grid") or []
    return [[" ".join((c.get("text") or "").split()) for c in row] for row in grid]


def _table_text(table: dict) -> str:
    lines = []
    for i, cells in enumerate(_table_grid(table)):
        # merged header cells repeat; collapse consecutive duplicates for readability
        dedup = [c for j, c in enumerate(cells) if j == 0 or c != cells[j - 1]]
        lines.append(f"r{i}: " + " | ".join(dedup))
    return "\n".join(lines)


def blocks_from_docling(doc: dict) -> list[Block]:
    out: list[Block] = []
    section: Optional[str] = None
    in_refs = False
    seen_captions: set[str] = set()

    def add(**kw) -> None:
        out.append(Block(block_id=f"b{len(out) + 1:04d}", section=section, in_references=in_refs, **kw))

    for item in _walk(doc, doc["body"]):
        label = item.get("label", "")
        if label in _SKIP_LABELS:
            continue
        if label in ("table", "picture", "chart"):
            caption, cap_refs = None, item.get("captions") or []
            if cap_refs:
                cap = _resolve(doc, cap_refs[0]["$ref"])
                caption = " ".join(cap.get("text", "").split())
                seen_captions.add(cap_refs[0]["$ref"])
            if label == "table":
                m = _TABLE_LABEL.match(caption or "")
                tname = f"Table {m.group(2)}" if m else None
                if caption:
                    add(page=_page(item), label="caption", text=caption, table=tname)
                body = _table_text(item)
                if body:
                    add(page=_page(item), label="table", text=body, table=tname or "unlabelled table",
                        grid=_table_grid(item))
            elif caption:
                m = _FIGURE_LABEL.match(caption)
                add(page=_page(item), label="caption", text=caption, figure=f"Figure {m.group(2)}" if m else None)
            continue
        if item.get("self_ref") in seen_captions:
            continue
        text = " ".join((item.get("text") or "").split())
        if not text:
            continue
        if label == "section_header":
            in_refs = bool(_REF_HEADER.match(text))
            section = text
        add(page=_page(item), label=label or "text", text=text)
    return out


def render_markdown(blocks: list[Block], include_references: bool = False) -> str:
    lines = []
    for b in blocks:
        if b.in_references and not include_references:
            continue
        anchor = f"[{b.block_id} p{b.page}"
        if b.table:
            anchor += f" {b.table}"
        if b.figure:
            anchor += f" {b.figure}"
        anchor += "]"
        if b.label == "section_header":
            lines.append(f"\n{anchor} ## {b.text}")
        elif b.label == "table":
            lines.append(f"{anchor} TABLE\n{b.text}")
        else:
            lines.append(f"{anchor} {b.text}")
    return "\n".join(lines) + "\n"


def write_blocks(folder: Path) -> int:
    doc = json.loads((folder / "docling.json").read_text("utf-8"))
    blocks = blocks_from_docling(doc)
    with (folder / "blocks.jsonl").open("w", encoding="utf-8") as f:
        for b in blocks:
            f.write(json.dumps(asdict(b), ensure_ascii=False) + "\n")
    (folder / "blocks.md").write_text(render_markdown(blocks), "utf-8")
    return len(blocks)


def read_blocks(folder: Path) -> dict[str, Block]:
    with (folder / "blocks.jsonl").open(encoding="utf-8") as f:
        return {b.block_id: b for b in (Block(**json.loads(l)) for l in f if l.strip())}
