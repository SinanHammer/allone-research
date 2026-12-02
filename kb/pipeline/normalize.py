"""Normalisation of data-point conditions into a canonical key (handoff §4 step 5, D-018).

Only rules, no model: model names, methods, tasks, metrics and numeric settings are mapped to
canonical strings. Anything a rule does not recognise is kept as a lower-cased literal, so two
papers only match when they really say the same thing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# ----------------------------------------------------------------- models

_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*([bm])\b", re.I)


def norm_model(name: Optional[str]) -> Optional[str]:
    """'LLaMA-2-7B', 'LLAMA2-7B', 'Llama 2 7B' -> 'llama2-7b'; 'LLaMA-7B', 'LLaMA-1-7B' -> 'llama1-7b';
    'OPT-6.7B' -> 'opt-6.7b'; '-chat' kept as a suffix."""
    if not name:
        return None
    s = name.strip().lower().replace("_", "-")
    # several models or a range ("OPT-175B, BLOOM-176B", "7B to 70B", "A vs B"): keep as a literal
    if re.search(r",|/|\band\b|\bto\b|\bvs\.?\b|\(", s):
        return re.sub(r"\s+", " ", s)
    chat = "-chat" if re.search(r"\bchat\b|-chat", s) else ""
    moe = re.search(r"(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*b\b", s)  # Mixtral-8x7B
    size = _SIZE.search(s)
    sz = f"{moe.group(1)}x{moe.group(2)}b" if moe else (f"{size.group(1)}{size.group(2).lower()}" if size else None)
    if moe:
        s = s.replace(moe.group(0), " ")
    fam = None
    # the version digit must not start a size ("LLaMA-30B" is Llama 1 30B, not Llama 3)
    if "codellama" in s or "code-llama" in s or "code llama" in s:
        fam = "codellama"
    elif re.search(r"llama[\s-]*3(?![\d.])", s):
        fam = "llama3"
    elif re.search(r"llama[\s-]*2(?![\d.])", s):
        fam = "llama2"
    elif "llama" in s:
        fam = "llama1"
    else:
        for f in ("opt", "bloom", "mistral", "mixtral", "falcon", "vicuna", "bert-large", "bert-base",
                  "gpt-3", "gpt-j", "gpt-neox", "mpt", "qwen", "phi", "command-r", "openflamingo", "vila",
                  "codellama", "glm", "mt-nlg"):
            if f in s:
                fam = f
                break
    if fam is None:
        return re.sub(r"\s+", " ", s)
    # keep variant qualifiers ("OPT-IML-30B" is not "OPT-30B"; "-instruct", "-code", "-it" ...):
    # any alphabetic token that is not part of the family name or a generic word
    fam_words = set(re.split(r"[^a-z]+", fam)) | {"llama", "code", "b", "m", "chat", "model", "base", "hf", "v", "x"}
    rest = _SIZE.sub(" ", s)
    quals = [t for t in re.split(r"[^a-z]+", rest) if t and t not in fam_words and not t.isdigit()]
    qual = "".join(f"-{q}" for q in quals)
    return f"{fam}{qual}-{sz}{chat}" if sz else f"{fam}{qual}{chat}"


# ----------------------------------------------------------------- methods

_METHOD_ALIASES = {
    "fp16": "fp16", "fp16 baseline": "fp16", "bf16": "fp16", "w16a16": "fp16", "full": "fp16",
    "full precision": "fp16", "full-precision": "fp16", "uncompressed baseline": "fp16",
    "unquantized": "fp16", "baseline": "fp16", "float16": "fp16", "16-bit": "fp16",
    "fp32": "fp32", "32-bit float": "fp32",
    "rtn": "rtn", "round-to-nearest": "rtn", "round-to-nearest (rtn)": "rtn",
    "gptq": "gptq", "awq": "awq", "omniquant": "omniquant", "omniq": "omniquant", "spqr": "spqr",
    "quip#": "quip#", "quip": "quip", "aqlm": "aqlm", "quarot": "quarot", "smoothquant": "smoothquant",
    "sq": "smoothquant", "os+": "os+", "outlier suppression+": "os+", "outlier suppression": "outlier-suppression",
    "llm.int8()": "llm.int8()", "zeroquant": "zeroquant", "zeroquant-lkd": "zeroquant-lkd",
    "llm-qat": "llm-qat", "gptq-r": "gptq-r", "squeezellm": "squeezellm",
}


def norm_method(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    s = re.sub(r"\s+", " ", name.strip().lower())
    return _METHOD_ALIASES.get(s, s)


# ----------------------------------------------------------------- tasks / metrics

_TASK_RULES = [
    (r"^(wiki(text)?[-\s]?2?|wt2)(\s*\(.*\))?$|^wikitext[-\s]?2\b", "wikitext2"),
    (r"^c4(\s+validation)?$", "c4"),
    (r"^ptb$|^penn treebank$", "ptb"),
    (r"^piqa$", "piqa"), (r"^boolq$", "boolq"), (r"^hellaswag$", "hellaswag"),
    (r"^wino(grande)?$", "winogrande"), (r"^lambada(\s*\(.*\))?$", "lambada"),
    (r"^arc[-\s]?(e|easy)$", "arc-e"), (r"^arc[-\s]?(c|challenge)$", "arc-c"),
    (r"^openbook\s?qa$|^obqa$", "openbookqa"), (r"^rte$", "rte"), (r"^mmlu$", "mmlu"),
]


def norm_task(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    s = re.sub(r"\s+", " ", str(name).strip().lower())
    for pat, canon in _TASK_RULES:
        if re.search(pat, s):
            return canon
    return s


_METRIC_RULES = [
    (r"^(perplexity|ppl)$", "ppl"),
    (r"^(zero-shot )?acc(uracy)?$", "acc"),
]


def norm_metric(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    s = re.sub(r"\s+", " ", name.strip().lower())
    for pat, canon in _METRIC_RULES:
        if re.fullmatch(pat, s):
            return canon
    return s


def norm_number(v) -> Optional[str]:
    if v is None:
        return None
    try:
        f = float(v)
        return f"{f:g}"
    except (TypeError, ValueError):
        return re.sub(r"\s+", "", str(v).lower())


def norm_text(v) -> Optional[str]:
    if v is None:
        return None
    return re.sub(r"[\s_-]+", "", str(v).lower())


# ----------------------------------------------------------------- key

CORE = ("model", "method", "weight_bits", "eval_task", "metric")
SECONDARY = ("activation_bits", "group_size", "seq_len", "calibration_data", "few_shot", "kv_cache_bits")


@dataclass(frozen=True)
class DataPointKey:
    core: tuple  # (model, method, weight_bits, eval_task, metric) — all present
    secondary: tuple  # ((name, value-or-None), ...)

    def as_text(self) -> str:
        c = dict(zip(CORE, self.core))
        s = ", ".join(f"{k}={v}" for k, v in self.secondary if v is not None)
        return f"{c['method']} | {c['model']} | w{c['weight_bits']} | {c['eval_task']} | {c['metric']}" + (f" | {s}" if s else "")


def data_point_key(item: dict) -> Optional[DataPointKey]:
    """Canonical key, or None when a core field is missing (such data points stay unmatched)."""
    c = item.get("conditions") or {}
    q = item.get("quantity") or {}
    method = norm_method(c.get("method"))
    wbits = norm_number(c.get("weight_bits"))
    if method in ("fp16", "fp32"):
        wbits = wbits or ("16" if method == "fp16" else "32")
    core = (norm_model(c.get("model")), method, wbits, norm_task(c.get("eval_task")), norm_metric(q.get("property")))
    if any(v is None for v in core):
        return None
    # every stated condition beyond the core distinguishes claims, including non-standard keys
    # (e.g. ZeroQuant's `lkd_data`, AWQ's `salient_selection`): two results only share a key when
    # nothing they state differs. The standard secondary keys are always present (None if unstated)
    # so that "unstated" can be told apart from "stated differently".
    core_names = {"model", "method", "weight_bits", "eval_task"}
    extra = sorted(k for k in c if k not in core_names and k not in SECONDARY)
    sec = []
    for k in list(SECONDARY) + extra:
        v = c.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            sec.append((k, norm_number(v)))
        else:
            sec.append((k, norm_text(v)))
    return DataPointKey(core, tuple(sec))
