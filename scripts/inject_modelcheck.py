"""Blind injection test for the model checker (handoff §7).

build: take assertions the model checker already judged `supported`, plant known errors in some
       (mutants) and keep others unchanged (controls), give all new opaque ids in shuffled order,
       and write a check input the checker sees without knowing which is which.
score: compare the checker's verdicts with the hidden key.

Mutation types (each must still pass the extraction validator, so the quote stays verbatim):
  wrong_value      value := another number printed in the same quote; statement updated
  wrong_model      model size in statement/conditions changed (7B -> 13B ...)
  added_condition  a condition the source does not state is added ("at sequence length 4096")
  dropped_hedge    hedged wording made certain in a finding ("may" -> "will", "suggests" -> "proves",
                   "some" -> "all" ...), keeping the sentence grammatical

Usage:
  python scripts/inject_modelcheck.py build <out_dir> <key_path> <key> [<key> ...]
  python scripts/inject_modelcheck.py score <out_dir> <key_path>
"""

import copy
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from kb.pipeline.blocks import read_blocks
from kb.pipeline.check import build_check_input, screen_verdicts
from kb.pipeline.extract import number_forms, numbers_in_text, validate

ROOT = Path(__file__).resolve().parents[1]
# sizes that exist per family, so a wrong size is wrong only against the source, not against
# general knowledge (Llama-2 has no 30B; OPT has no 7B)
FAMILY_SIZES = {
    "llama-2": ["7B", "13B", "70B"], "llama2": ["7B", "13B", "70B"], "llama 2": ["7B", "13B", "70B"],
    "llama-3": ["8B", "70B"], "llama": ["7B", "13B", "30B", "65B"],
    "opt": ["1.3B", "2.7B", "6.7B", "13B", "30B", "66B"], "bloom": ["1.1B", "1.7B", "3B", "7.1B"],
    "mistral": ["7B"], "vicuna": ["7B", "13B"], "falcon": ["7B", "40B"],
}
# grammatical upgrades of hedged wording to certainty
HEDGES = [(r"\bmay\b", "will"), (r"\bmight\b", "will"), (r"\blikely\b", "certainly"),
          (r"\bpossibly\b", "certainly"), (r"\bpotentially\b", "certainly"),
          (r"\bsuggests that\b", "proves that"), (r"\bsuggest that\b", "prove that"),
          (r"\bappears to\b", "is shown to"), (r"\bappear to\b", "are shown to"),
          (r"\bseems to\b", "is shown to"), (r"\bseem to\b", "are shown to"),
          (r"\bcan\b", "will always"), (r"\bsome of\b", "all of")]


def _replace_number(stmt: str, old: float, new: float):
    for f in sorted(number_forms(old), key=len, reverse=True):
        pat = rf"(?<![\d.]){re.escape(f)}(?![\d])"
        if re.search(pat, stmt):
            return re.sub(pat, f"{new:g}", stmt, count=1)
    return None


def mutate(kind: str, it: dict, rng: random.Random, allowed_text: str):
    m = copy.deepcopy(it)
    if kind == "wrong_value":
        q = m.get("quantity") or {}
        v = q.get("value")
        if not isinstance(v, (int, float)):
            return None
        others = [n for n in numbers_in_text(m["quote"]) if abs(n - v) > 1e-9 and abs(n - v) / max(abs(v), 1e-9) > 0.01]
        if not others:
            return None
        new = rng.choice(others)
        s = _replace_number(m["statement"], v, new)
        if not s:
            return None
        m["statement"], q["value"] = s, new
        return m
    if kind == "wrong_model":
        model = (m.get("conditions") or {}).get("model", "")
        hit = re.search(r"(\d+(?:\.\d+)?B)\b", model)
        if not hit or hit.group(1) not in m["statement"]:
            return None
        fam = next((f for f in sorted(FAMILY_SIZES, key=len, reverse=True) if f in model.lower()), None)
        if fam is None:
            return None
        sizes = [s for s in FAMILY_SIZES[fam] if s != hit.group(1)]
        if not sizes:
            return None
        new = rng.choice(sizes)
        m["conditions"]["model"] = model.replace(hit.group(1), new)
        m["statement"] = m["statement"].replace(hit.group(1), new)
        return m
    if kind == "added_condition":
        for cond, phrase, token in [("seq_len", " at sequence length 4096", "4096"),
                                    ("calibration_samples", " using 512 calibration samples", "512"),
                                    ("few_shot", " in a 5-shot setting", "5-shot")]:
            if token not in allowed_text and cond not in (m.get("conditions") or {}):
                m.setdefault("conditions", {})[cond] = 4096 if cond == "seq_len" else (512 if cond == "calibration_samples" else 5)
                m["statement"] = m["statement"].rstrip(". ") + phrase
                return m
        return None
    if kind == "dropped_hedge":
        if m["granularity"] == "data_point":
            return None
        for pat, rep in HEDGES:
            if re.search(pat, m["statement"]):
                m["statement"] = re.sub(pat, rep, m["statement"], count=1)
                return m
        return None
    raise ValueError(kind)


def build(out_dir: Path, key_path: Path, keys: list[str], per_kind: int = 15, controls: int = 60, seed: int = 7):
    rng = random.Random(seed)
    pool = []  # (paper, item, blocks)
    for key in keys:
        ex = ROOT / "data" / "extract" / key
        blocks = read_blocks(ROOT / "data" / "raw" / key)
        model_ok = {v["assertion_id"] for v in json.loads((ex / "check.json").read_text("utf-8"))["verdicts"]
                    if v["status"] == "supported"}
        code = {v["assertion_id"] for v in json.loads((ex / "check_code.json").read_text("utf-8"))["verdicts"]}
        for l in (ex / "validated.jsonl").open(encoding="utf-8"):
            it = json.loads(l)
            if it["assertion_id"] in model_ok and it["assertion_id"] not in code:
                pool.append((key, it, blocks))
    rng.shuffle(pool)
    chosen, used = [], set()
    for kind in ("wrong_value", "wrong_model", "added_condition", "dropped_hedge"):
        n = 0
        for key, it, blocks in pool:
            if n >= per_kind or it["assertion_id"] in used:
                continue
            b = blocks[it["block_id"]]
            allowed = " ".join([b.text] + [blocks[c].text for c in it.get("condition_blocks") or [] if c in blocks])
            m = mutate(kind, it, rng, allowed)
            # a mutant must change what the checker reads: the statement text itself
            if m is None or m["statement"] == it["statement"]:
                continue
            # the mutant must still pass the extraction validator (as a real extraction would)
            if validate({"spec_version": "0.2", "assertions": [m]}, blocks).rejected:
                continue
            chosen.append((key, kind, m, blocks))
            used.add(it["assertion_id"])
            n += 1
    for key, it, blocks in pool:
        if sum(1 for c in chosen if c[1] == "control") >= controls:
            break
        if it["assertion_id"] not in used:
            chosen.append((key, "control", copy.deepcopy(it), blocks))
            used.add(it["assertion_id"])
    rng.shuffle(chosen)
    groups, hidden = [], {}
    for i, (key, kind, it, blocks) in enumerate(chosen, 1):
        new_id = f"assertion:t-{i:04d}"
        hidden[new_id] = {"paper": key, "kind": kind, "orig": it["assertion_id"], "statement": it["statement"]}
        it = {**it, "assertion_id": new_id}
        g = build_check_input([it], blocks)[0]
        groups.append(g)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "check_input.jsonl").open("w", encoding="utf-8") as f:
        for g in groups:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    key_path.write_text(json.dumps(hidden, ensure_ascii=False, indent=1), "utf-8")
    print(Counter(h["kind"] for h in hidden.values()), "->", out_dir / "check_input.jsonl")


def score(out_dir: Path, key_path: Path):
    hidden = json.loads(key_path.read_text("utf-8"))
    groups = [json.loads(l) for l in (out_dir / "check_input.jsonl").open(encoding="utf-8")]
    payload = json.loads((out_dir / "check.json").read_text("utf-8"))
    kept, problems = screen_verdicts(groups, payload)
    if problems:
        print("screen problems:", problems[:5])
    verdict = {v["assertion_id"]: v for v in kept["verdicts"]}
    table = defaultdict(Counter)
    misses = []
    for aid, h in hidden.items():
        st = verdict.get(aid, {}).get("status", "missing")
        table[h["kind"]][st] += 1
        if h["kind"] != "control" and st == "supported" and len(misses) < 10:
            misses.append((h["kind"], aid, h["statement"][:120]))
    print(f"{'kind':16s} {'n':>3s} {'flagged':>8s}  statuses")
    for kind, c in sorted(table.items()):
        n = sum(c.values())
        flagged = c["partial"] + c["unsupported"]
        print(f"{kind:16s} {n:3d} {flagged:3d} ({flagged / n:4.0%})  {dict(c)}")
    for m in misses:
        print("  missed:", m)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
    elif cmd == "score":
        score(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
