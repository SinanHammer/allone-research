from kb.pipeline.semantic import candidate_pairs, screen_decisions

TEXTS = [
    "Calibration data choice substantially changes downstream accuracy of quantized LLMs",
    "Modern LLMs are robust to the choice of calibration data for quantization",
    "Calibration data choice changes downstream accuracy of quantized models substantially",
    "Activation outliers make per-tensor activation quantization hard",
]


def test_candidate_pairs_ranks_paraphrase_first():
    pairs = candidate_pairs(TEXTS, top_k=2, threshold=0.05)
    assert pairs[0][:2] == (0, 2)


def test_candidate_pairs_groups_keep_cross_group_neighbours():
    groups = ["p1", "p2", "p1", "p3"]
    pairs = candidate_pairs(TEXTS, top_k=1, threshold=0.0, groups=groups, top_k_same=0)
    assert all(groups[i] != groups[j] for i, j, _ in pairs)


def pair(pid="p0001"):
    return {"pair_id": pid, "a": {"statement": TEXTS[0], "quote": "q a"}, "b": {"statement": TEXTS[1], "quote": "q b"}}


def test_screen_decisions():
    pairs = [pair("p0001"), pair("p0002"), pair("p0003"), pair("p0004")]
    payload = {"decisions": [
        {"pair_id": "p0001", "label": "contradicts", "a_span": "substantially changes downstream accuracy",
         "b_span": "robust to the choice of calibration data", "rationale": "r1"},
        {"pair_id": "p0002", "label": "same", "a_span": "invented words", "b_span": "robust", "rationale": "r2"},
        {"pair_id": "p0003", "label": "maybe", "rationale": "r3"},
        {"pair_id": "p0003", "label": "unrelated", "rationale": "r4"},
        {"pair_id": "p9999", "label": "unrelated", "rationale": "r5"},
    ]}
    kept, problems = screen_decisions(pairs, payload)
    assert [d["pair_id"] for d in kept] == ["p0001"]
    assert "a_span not verbatim for p0002" in problems
    assert "bad label 'maybe' for p0003" in problems and "duplicate decision p0003" in problems
    assert "unknown pair p9999" in problems and "no decision for p0004" in problems
