"""Hand-curated pilot corpus (D-010): LLM post-training quantization, methods + evaluations.

Picks from data/corpus/candidates.jsonl by arXiv id; papers the OpenAlex search missed are
looked up through arXiv OAI-PMH. Writes data/corpus/manifest.jsonl.

Usage: python scripts/curate_manifest.py
"""

import json
import time
from dataclasses import asdict
from pathlib import Path

from kb.pipeline.collect import ARXIV_MIN_INTERVAL_S, Candidate, fetch_arxiv_license, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"

# role: method = proposes a PTQ method; evaluation = benchmark / empirical study / analysis
METHODS = """
2208.07339 LLM.int8()
2206.01861 ZeroQuant
2210.17323 GPTQ
2211.10438 SmoothQuant
2306.00978 AWQ
2306.03078 SpQR
2306.07629 SqueezeLLM
2306.02272 OWQ
2307.13304 QuIP
2402.04396 QuIP#
2308.13137 OmniQuant
2304.09145 Outlier Suppression+
2304.01089 RPTQ
2310.08041 QLLM
2310.16836 LLM-FP4
2309.05516 SignRound
2309.02784 Norm Tweaking
2309.01885 QuantEase
2309.15531 AdaDim (channel dimensions)
2308.09723 FineQuant
2312.03788 SmoothQuant+
2310.19102 Atom
2312.07950 CBQ
2401.06118 AQLM
2402.15319 GPTVQ
2402.04291 BiLLM
2402.02446 LQER
2403.12544 AffineQuant
2403.02775 EasyQuant
2404.00456 QuaRot
2405.04532 QServe
2405.16406 SpinQuant
2405.14917 SliM-LLM
2405.13358 AdpQ
2406.01721 DuQuant
2406.17542 CDQuant
2407.10032 LeanQuant
2407.11534 LRQ
2409.17066 VPTQ
2410.09426 FlatQuant
2410.19103 TesseraQ
2412.14363 ResQ
2501.13987 OstQuant
2502.13179 PTQ1.61
2507.11017 First-order error compensation
2507.18553 Geometry of GPTQ (Babai)
"""

EVALUATIONS = """
2303.08302 ZeroQuant-V2 comprehensive study
2305.12356 Integer or floating point
2307.08072 Emergent abilities in quantized LLMs
2309.05210 Understanding impact of PTQ
2311.09755 Impact of calibration data
2402.16775 Comprehensive evaluation of quantization strategies
2402.18158 Evaluating quantized LLMs
2403.06408 What makes quantization hard
2404.02837 Cherry on top: parameter heterogeneity
2404.03605 Outlier channels and activation regularization
2404.14047 LLaMA3 quantization study
2405.07135 PTQ with microscaling formats
2405.14428 Activation spikes in GLU LLMs
2405.20835 Outliers and calibration sets have diminishing effect
2406.12928 Generalization ability of quantized LLMs
2409.11055 Trade-offs: method, task difficulty, model size
2410.12119 Scaling laws for PTQ LLMs
2411.02355 Give me BF16 or give me death
2411.17691 Low-bit quantization favors undertrained LLMs
2501.03035 Quantization meets reasoning
2502.13178 Benchmarking PTQ: taxonomy and unified evaluation
2505.02214 Empirical study of Qwen3 quantization
2505.20276 Quantization and long-context tasks
2506.12044 Why do some inputs break low-bit quantization
2507.17417 Comprehensive evaluation of quantization techniques
2601.09555 Benchmarking PTQ under MXFP
2604.19884 Two failure modes of LLM quantization
2607.08734 Illusion of equivalency
"""


def parse(block: str, role: str) -> list[tuple[str, str, str]]:
    out = []
    for line in block.strip().splitlines():
        aid, note = line.split(" ", 1)
        out.append((aid, role, note))
    return out


def main() -> None:
    picks = parse(METHODS, "method") + parse(EVALUATIONS, "evaluation")
    ids = [p[0] for p in picks]
    assert len(ids) == len(set(ids)), "duplicate ids"
    by_arxiv = {c.arxiv_id: c for c in read_jsonl(CORPUS / "candidates.jsonl") if c.arxiv_id}
    cache_path = CORPUS / "arxiv_license_cache.json"
    cache = json.loads(cache_path.read_text("utf-8"))
    rows = []
    for aid, role, note in picks:
        info = cache.get(aid)
        if info is None or "authors" not in info:  # fetch title/authors/license once
            time.sleep(ARXIV_MIN_INTERVAL_S)
            info = fetch_arxiv_license(aid)
            cache[aid] = info
            cache_path.write_text(json.dumps(cache, indent=1), "utf-8")
        c = by_arxiv.get(aid)
        if c is None:
            c = Candidate(
                openalex_id="", title=info["title"], published=info.get("created"), cited_by=0,
                arxiv_id=aid, pdf_url=f"https://arxiv.org/pdf/{aid}",
                license=info["license"], license_source="arxiv-oai", queries=["manual"],
            )
        if c.pdf_url and "arxiv.org/" in c.pdf_url:
            # the license must describe the file we fetch: the arXiv version's own license
            c.license, c.license_source = info["license"], "arxiv-oai"
        row = asdict(c)
        row.update(role=role, curation_note=note, authors=info.get("authors", []),
                   categories=info.get("categories", []), arxiv_created=info.get("created"))
        rows.append(row)
    with (CORPUS / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "papers;", sum(r["role"] == "method" for r in rows), "methods")


if __name__ == "__main__":
    main()
