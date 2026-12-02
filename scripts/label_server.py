"""Local labelling server for the evaluation sets (D-021). Standard library only.

Serves eval/ui/index.html, the sets (with system decisions stripped), the local PDFs, and
appends labels to eval/labels/<set>.jsonl (append-only; the latest label per item wins).
Binds to 127.0.0.1 only.

Usage: python scripts/label_server.py [--port 8765]   then open http://127.0.0.1:8765/
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kb.pipeline.blocks import read_blocks  # noqa: E402

LABELS = {
    "extraction": {"correct", "partial", "wrong", "skip"},
    "identity": {"same", "refines", "conditions_differ", "contradicts", "different", "skip"},
}
REASONS = {"number", "condition", "scope_or_hedge", "citation_flag", "not_a_claim", "locator", "other"}
_SAFE = re.compile(r"^[A-Za-z0-9._-]+$")


def set_kind(name: str) -> str:
    return "extraction" if name.startswith("extraction") else "identity"


class App:
    def __init__(self, root: Path = ROOT):
        self.root = root
        self.sets_dir = root / "eval" / "sets"
        self.labels_dir = root / "eval" / "labels"
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self._blocks: dict[str, dict] = {}

    # -------------------------------------------------------------- data

    def set_names(self) -> list[str]:
        return sorted(p.stem for p in self.sets_dir.glob("*.jsonl"))

    def load_set(self, name: str) -> list[dict]:
        if not _SAFE.match(name) or name not in self.set_names():
            raise KeyError(name)
        return [json.loads(l) for l in (self.sets_dir / f"{name}.jsonl").open(encoding="utf-8")]

    def latest_labels(self, name: str) -> dict[str, dict]:
        path = self.labels_dir / f"{name}.jsonl"
        out: dict[str, dict] = {}
        if path.exists():
            for l in path.open(encoding="utf-8"):
                if l.strip():
                    rec = json.loads(l)
                    out[rec["item_id"]] = rec
        return out

    def blocks(self, paper: str) -> dict:
        if paper not in self._blocks:
            folder = self.root / "data" / "raw" / paper
            self._blocks[paper] = read_blocks(folder) if (folder / "blocks.jsonl").exists() else {}
        return self._blocks[paper]

    def public_set(self, name: str) -> dict:
        items = []
        for it in self.load_set(name):
            it = {k: v for k, v in it.items() if not k.startswith("_")}  # hide system decisions
            if set_kind(name) == "extraction":
                b = self.blocks(it["paper"])
                blk = b.get(it["block_id"])
                it["block_text"] = blk.text[:4000] if blk else ""
                it["condition_texts"] = [b[c].text[:1500] for c in it.get("condition_blocks", []) if c in b]
            items.append(it)
        return {"name": name, "kind": set_kind(name), "items": items, "labels": self.latest_labels(name),
                "allowed": sorted(LABELS[set_kind(name)]), "reasons": sorted(REASONS)}

    def add_label(self, body: dict) -> dict:
        name = body.get("set", "")
        items = {it["item_id"] for it in self.load_set(name)}
        if body.get("item_id") not in items:
            raise ValueError("unknown item")
        if body.get("label") not in LABELS[set_kind(name)]:
            raise ValueError("bad label")
        reasons = [r for r in body.get("reasons", []) if r in REASONS]
        rec = {"item_id": body["item_id"], "label": body["label"], "reasons": reasons,
               "note": str(body.get("note", ""))[:2000], "labeler": str(body.get("labeler", "user"))[:50],
               "at": datetime.now(timezone.utc).isoformat()}
        with (self.labels_dir / f"{name}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def add_missing(self, body: dict) -> dict:
        paper = body.get("paper", "")
        if not _SAFE.match(paper) or not (self.root / "data" / "raw" / paper).is_dir():
            raise ValueError("unknown paper")
        text = str(body.get("text", "")).strip()
        if not text:
            raise ValueError("empty")
        rec = {"paper": paper, "text": text[:2000], "page": body.get("page"), "labeler": "user",
               "at": datetime.now(timezone.utc).isoformat()}
        with (self.labels_dir / "extraction_missing.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def pdf_path(self, paper: str) -> Path:
        if not _SAFE.match(paper):
            raise KeyError(paper)
        p = self.root / "data" / "raw" / paper / "paper.pdf"
        if not p.exists():
            raise KeyError(paper)
        return p


def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            try:
                if path in ("/", "/index.html"):
                    self._send(200, (app.root / "eval" / "ui" / "index.html").read_bytes(), "text/html; charset=utf-8")
                elif path == "/api/sets":
                    self._json(200, [{"name": n, "kind": set_kind(n), "total": len(app.load_set(n)),
                                      "labelled": len(app.latest_labels(n))} for n in app.set_names()])
                elif path.startswith("/api/set/"):
                    self._json(200, app.public_set(path.rsplit("/", 1)[1]))
                elif path.startswith("/pdf/"):
                    self._send(200, app.pdf_path(path.rsplit("/", 1)[1]).read_bytes(), "application/pdf")
                else:
                    self._json(404, {"error": "not found"})
            except KeyError:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n > 100_000:
                return self._json(413, {"error": "too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/label":
                    self._json(200, app.add_label(body))
                elif self.path == "/api/missing":
                    self._json(200, app.add_missing(body))
                else:
                    self._json(404, {"error": "not found"})
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                self._json(400, {"error": str(e)})

    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(App()))
    print(f"labelling server on http://127.0.0.1:{a.port}/  (Ctrl+C to stop)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
