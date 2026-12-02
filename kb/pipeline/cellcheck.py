"""Deterministic check of table data points (D-014).

For a quantitative assertion quoting a table row, find the cell(s) in that row holding the
asserted value, then require that:
  1. exactly one such cell has a row label and a column header that both appear in the
     assertion's statement or conditions (merged cells like "RTN GPTQ" / "37.28 31.12" are
     paired by position), and
  2. every condition is found in the allowed texts (the block, its caption/context, the
     assertion's own condition blocks).
If both hold, the code issues a `supported` verdict with the row as evidence. Otherwise it
returns why, and the assertion goes to the model checker. The code never issues `partial` or
`unsupported`: anything it cannot confirm is left to the model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from kb.pipeline.blocks import Block
from kb.pipeline.extract import _norm, number_forms
from kb.schema.domain.quantization import HEADER_REWRITES, TEXT_REWRITES, TOKEN_ALIASES


def _rewrite(s: str, header: bool = False) -> str:
    s = s.lower()
    for pat, rep in (HEADER_REWRITES if header else []) + TEXT_REWRITES:
        s = re.sub(pat, rep, s)
    return s

CHECKER_ID = "code:cellcheck@0.1"

_NUM = re.compile(r"(?<![A-Za-z\d.])[-+−]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?![\d])", re.I)
_ROW_PREFIX = re.compile(r"^r(\d+):\s*")
_ROLE_AXES = re.compile(r"\b(calib\w*|eval\w*|train\w*|test\w*|source|target|from|to)\b|→|\bvs\.?\b", re.I)
_WEIGHT_ONLY = re.compile(r"weight[- ]only|only quantiz\w* (the )?weights|do(es)? not quantize activations", re.I)
_PER_CHANNEL = re.compile(r"per[- ]?(row|channel|output)|row[- ]?wise|channel[- ]?wise", re.I)
# header words that say nothing about which column it is
_GENERIC = {"bits", "bit", "ppl", "acc", "avg", "average", "method", "methods", "model", "models", "wbits", "w", "a"}


def squash(s: str) -> str:
    return re.sub(r"[^0-9a-z.]+", "", s.lower())


def tokens(s: str) -> list[str]:
    """Lower-case tokens split on anything but letters/digits/dots; 'WikiText-2' -> ['wikitext', '2'],
    with a joined form added for name-number pairs ('wikitext2') and aliases applied."""
    raw = [t.strip(".") for t in re.split(r"[^0-9a-z.]+", s.lower())]
    raw = [t for t in raw if t]
    out, used = [], set()
    for i, (a, b) in enumerate(zip(raw, raw[1:])):
        # 'llama'+'2' -> 'llama2', '0'+'shot' -> '0shot': a bare number glued to a word
        if (a.isalpha() and re.fullmatch(r"\d+", b)) or (re.fullmatch(r"[\d.]+", a) and b.isalpha()):
            out.append(a + b)
            used.update({i if not a.isalpha() else i + 1})
    for i, t in enumerate(raw):
        if i in used or (len(t) < 2 and not t.isdigit()):
            continue
        out.append(t)
    return [TOKEN_ALIASES.get(t, t) for t in out]


def numbers_in(cell: str) -> list[float]:
    out = []
    for m in _NUM.finditer(cell.replace("−", "-")):
        try:
            out.append(float(m.group(0)))
        except ValueError:
            pass
    return out


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


_EXP = re.compile(r"(?<=\d)e[+-]?(?=\d)", re.I)


def _is_numeric_cell(cell: str) -> bool:
    """Only digits, signs, %, ×, arrows, brackets and scientific-notation 'e': '37.28 31.12',
    '1.3e3', '4.53×'. Not '125M', '6.7B', 'OOM', 'W4A16'."""
    stripped = _EXP.sub("", re.sub(r"[\s%×↑↓±()+\-−/]", "", cell))
    return bool(stripped) and bool(numbers_in(cell)) and not any(ch.isalpha() for ch in stripped)


_DECIMAL = re.compile(r"\d\.\d|\d(?:\.\d+)?e[+-]?\d", re.I)


def header_rows(grid: list[list[str]]) -> int:
    """Number of leading header rows: the first data row has at least half its cells numeric
    and at least one decimal or scientific-notation number (so "1-7 | 1-13 | 2-70" or
    "16 | 4 | 3" bit/size rows stay headers)."""
    for i, row in enumerate(grid):
        cells = [c for c in row if c]
        if (cells and sum(_is_numeric_cell(c) for c in cells) * 2 >= len(cells)
                and any(_DECIMAL.search(c) for c in cells)):
            return i
    return len(grid)


@dataclass
class CellResult:
    verdict: Optional[dict] = None  # a `supported` verdict, when fully confirmed
    reason: str = ""  # why not, otherwise
    detail: dict = field(default_factory=dict)


def _row_index(quote: str, block: Block) -> Optional[int]:
    m = _ROW_PREFIX.match(_norm(quote))
    if m:
        return int(m.group(1))
    q = _norm(quote)
    hits = [i for i, line in enumerate(block.text.splitlines()) if q in _norm(line)]
    return hits[0] if len(hits) == 1 else None


def split_ok(label_cell: str, nums: list) -> bool:
    return len(nums) > 1 and len(label_cell.split()) == len(nums)


def _label_for(cell_names: str, pos: int, n: int) -> str:
    parts = cell_names.split()
    return parts[pos] if n > 1 and len(parts) == n else cell_names


def _tok_in(tok: str, target: str) -> bool:
    """Token present in target; a bare number must not be part of a longer number."""
    if re.fullmatch(r"[\d.]+", tok):
        return re.search(rf"(?<![\d.]){re.escape(tok)}(?![\d])", target) is not None
    return tok in target


def _matches(label: str, target: str) -> bool:
    toks = [t for t in tokens(label) if t not in _GENERIC and not re.fullmatch(r"[\d.]+", t)]
    toks_num = [t for t in tokens(label) if re.fullmatch(r"\d+(\.\d+)?[bkm]?", t)]
    if not toks and not toks_num:
        return False
    if squash(label) and squash(label) in target:
        return True
    return any(t in target for t in toks) or any(t in target for t in toks_num if len(t) >= 2)


def _condition_found(key: str, value, allowed_sq: str, allowed_raw: str) -> bool:
    if key == "group_size" and value in (-1, "-1"):
        return bool(_PER_CHANNEL.search(allowed_raw))
    if isinstance(value, bool):
        return True
    # the one inference rule: weight-only quantization means 16-bit activations
    if key == "activation_bits" and value in (16, "16") and _WEIGHT_ONLY.search(allowed_raw):
        return True
    if isinstance(value, (int, float)):
        return any(re.search(rf"(?<![\d.]){re.escape(f)}(?![\d])", allowed_raw) for f in number_forms(float(value)))
    toks = tokens(str(value))
    return bool(toks) and all(t in allowed_sq for t in toks)


def allowed_texts_for(item: dict, blocks: dict[str, Block]) -> list[str]:
    """Texts a condition may come from: the cited block, its table caption, its condition blocks."""
    b = blocks[item["block_id"]]
    texts = [b.text]
    if b.table:
        texts += [x.text for x in blocks.values() if x.table == b.table and x.label == "caption"]
    texts += [blocks[c].text for c in item.get("condition_blocks") or [] if c in blocks]
    return texts


def run_cellcheck(validated: list[dict], blocks: dict[str, Block]) -> tuple[list[dict], dict[str, str]]:
    """Return (code verdicts, {assertion_id: reason deferred}) for table data points."""
    verdicts, deferred = [], {}
    for it in validated:
        b = blocks[it["block_id"]]
        if b.label != "table" or it.get("claim_type") != "quantitative_measurement":
            continue
        r = check_cell(it, b, allowed_texts_for(it, blocks))
        if r.verdict:
            verdicts.append(r.verdict)
        else:
            deferred[it["assertion_id"]] = r.reason
    return verdicts, deferred


def check_cell(item: dict, block: Block, allowed_texts: list[str]) -> CellResult:
    q = item.get("quantity") or {}
    value = q.get("value")
    if block.label != "table" or not block.grid:
        return CellResult(reason="not a table block")
    if not isinstance(value, (int, float)):
        return CellResult(reason="no single numeric value")
    ri = _row_index(item["quote"], block)
    if ri is None or ri >= len(block.grid):
        return CellResult(reason="row not identified")
    grid, row = block.grid, block.grid[ri]
    nh = header_rows(grid)
    if ri < nh:
        return CellResult(reason="value is in a header row")
    header_text = " ".join(c for h in range(nh) for c in grid[h])
    if _ROLE_AXES.search(header_text):
        # e.g. rows = calibration set, columns = evaluation set: label matching cannot tell roles apart
        return CellResult(reason="table axes carry roles (calib/eval/...), left to the model")
    target = squash(item["statement"] + " " + json.dumps(item.get("conditions") or {}, ensure_ascii=False))
    detail: dict = {"row": ri}

    # 1. which column does the statement mean? Score columns by their *distinguishing* header
    #    tokens (tokens not shared by every numeric column) found in the statement/conditions.
    num_cols = [ci for ci, c in enumerate(row) if _is_numeric_cell(c)]
    headers = {ci: " ".join(grid[h][ci] for h in range(nh) if ci < len(grid[h]) and grid[h][ci]) for ci in num_cols}
    htoks = {ci: {t for t in tokens(_rewrite(h, header=True)) if t not in _GENERIC} for ci, h in headers.items()}
    common = set.intersection(*htoks.values()) if htoks else set()
    # calibration conditions name datasets that may also be evaluation columns (C4): leave them out
    col_conds = {k: v for k, v in (item.get("conditions") or {}).items() if not k.startswith("calibration")}
    target_toks = set(tokens(_rewrite(item["statement"] + " " + " ".join(f"{k} {v}" for k, v in col_conds.items()))))
    scores = {ci: len((htoks[ci] - common) & target_toks) for ci in num_cols}
    detail["col_scores"] = {ci: (headers[ci], s) for ci, s in scores.items()}
    best = max(scores.values(), default=0)
    best_cols = [ci for ci, s in scores.items() if s == best]
    if best == 0 or len(best_cols) != 1:
        return CellResult(reason=f"column not identified from statement ({len(best_cols)} tied at score {best})", detail=detail)
    col = best_cols[0]
    nums = numbers_in(row[col])

    # 2. the row label must be in the statement; for merged rows ("RTN GPTQ" / "37.28 31.12")
    #    exactly one of the names must be, and it picks the position.
    label_cells = [c for c in row if c and not _is_numeric_cell(c)]
    pos = 0
    if len(nums) > 1:
        split = [c.split() for c in label_cells if len(c.split()) == len(nums)]
        if split:
            hits = {i for names in split for i, n in enumerate(names) if _matches(n, target)}
            if len(hits) != 1:
                return CellResult(reason=f"merged row: {len(hits)} names match the statement", detail=detail)
            pos = hits.pop()
        else:
            # one cell, several numbers, one label (e.g. mean and std "52.1 0.3"): the asserted value
            # must be exactly one of them, and every other number must be stated in the statement too
            at = [i for i, n in enumerate(nums) if _same(n, float(value))]
            others = [n for i, n in enumerate(nums) if i not in at]
            stmt = item["statement"]
            if len(at) != 1 or not all(
                any(re.search(rf"(?<![\d.]){re.escape(f)}(?![\d])", stmt) for f in number_forms(o)) for o in others
            ):
                return CellResult(reason="multi-number cell: value or companion numbers not all in statement", detail=detail)
            pos = at[0]
    row_label = " ".join(_label_for(c, pos, len(nums)) if split_ok(c, nums) else c for c in label_cells)
    if not _matches(row_label, target):
        return CellResult(reason=f"row label {row_label!r} not in statement", detail=detail)

    # 3. the cell the statement points at must hold the asserted value
    c = {"col": col, "pos": pos, "col_header": headers[col], "row_label": row_label, "cell_value": nums[pos] if pos < len(nums) else None}
    detail["cell"] = c
    if c["cell_value"] is None or not _same(c["cell_value"], float(value)):
        return CellResult(reason=f"cell the statement points at holds {c['cell_value']}, not {value}", detail=detail)
    allowed_raw = " ".join(allowed_texts)
    allowed_sq = squash(allowed_raw)
    missing = [k for k, v in (item.get("conditions") or {}).items() if not _condition_found(k, v, allowed_sq, allowed_raw)]
    detail["missing_conditions"] = missing
    if missing:
        return CellResult(reason=f"conditions not found in allowed blocks: {missing}", detail=detail)
    # 4. no glosses: every parenthetical in the statement must be made of words the allowed
    #    blocks contain (e.g. "(group-wise weight and token-wise activation quantization)" is not)
    allowed_toks = set(tokens(_rewrite(allowed_raw)))
    for paren in re.findall(r"\(([^()]*)\)", item["statement"]):
        words = [t for t in tokens(_rewrite(paren)) if not re.fullmatch(r"[\d.]+%?", t)]
        unknown = [t for t in words if t not in allowed_toks and t not in allowed_sq]
        if unknown:
            detail["gloss"] = paren
            return CellResult(reason=f"statement gloss not in allowed blocks: ({paren[:60]})", detail=detail)
    line = block.text.splitlines()[ri]
    return CellResult(
        verdict={
            "assertion_id": item["assertion_id"],
            "status": "supported",
            "evidence": line,
            "rationale": (f"code: row r{ri} ('{c['row_label']}'), column {c['col']} ('{c['col_header']}')"
                          f"{', position ' + str(c['pos']) if c['pos'] else ''} holds {value}; "
                          f"conditions {sorted((item.get('conditions') or {}).keys())} found in cited blocks."),
        },
        detail=detail,
    )
