"""Condition keys for the pilot domain: LLM weight-only post-training quantization (D-006).

Conditions are part of a claim's identity (handoff §3 principle 1). Keys are not enforced by
the core schema so other domains can add their own; the pipeline normalizes to these names.
"""

# token aliases used when matching table headers to statements (lower-case, alnum tokens)
TOKEN_ALIASES: dict[str, str] = {
    "wiki2": "wikitext2",
    "wikitext": "wikitext2",
    "wiki": "wikitext2",
    "wt2": "wikitext2",
    "lamb": "lambada",
    "lamb.": "lambada",
    "fp": "fp16",
    "bf16": "bf16",
}

# text rewrites applied (lower-cased) to both table headers and statements before tokenizing
TEXT_REWRITES: list[tuple[str, str]] = [
    (r"\barc[- ]?(easy|e)\b", "arce"),
    (r"\barc[- ]?(challenge|c)\b", "arcc"),
    (r"\bwino(grande)?\b", "winogrande"),
    (r"\bhella[- ]?swag\b", "hellaswag"),
    (r"\bopenbook ?qa\b|\bobqa\b", "openbookqa"),
]
# rewrites applied to table headers only: LLaMA shorthand "1-7", "2-70B" -> "llama1 7b"
HEADER_REWRITES: list[tuple[str, str]] = [
    (r"(?<![\w.])([12])-(\d+)b?(?![\w.])", r"llama\1 \2b"),
]

CONDITION_KEYS: dict[str, str] = {
    "model": "entity id or HF id of the base model, incl. size/version (e.g. Llama-2-7B)",
    "method": "quantization method (e.g. GPTQ, AWQ, RTN)",
    "weight_bits": "bit-width of weights (int)",
    "activation_bits": "bit-width of activations; 16 if weight-only",
    "kv_cache_bits": "bit-width of KV cache; 16 if not quantized",
    "group_size": "quantization group size (int; -1 for per-channel)",
    "calibration_data": "calibration dataset name",
    "calibration_samples": "number of calibration samples (int)",
    "eval_task": "evaluation task/dataset (e.g. wikitext2, mmlu)",
    "eval_framework": "harness and version (e.g. lm-eval 0.4.2)",
    "seq_len": "evaluation sequence length (int)",
    "few_shot": "number of few-shot examples (int)",
    "hardware": "GPU used, for throughput/latency claims",
}
