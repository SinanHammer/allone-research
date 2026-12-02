from kb.pipeline.repair import strip_flagged_glosses

ALLOWED = ["r9: W4/8A8 (ZeroQuant) | 62.34 | 84.62", "Table 2: BERT-base results with PTQ, ZeroQuant and ZeroQuant-LKD."]


def test_flagged_gloss_removed():
    s = "ZeroQuant (group-wise weight and token-wise activation quantization, no distillation) of BERT-base gives 62.34"
    why = "Value correct, but 'group-wise weight and token-wise activation quantization' is an added gloss."
    new, removed = strip_flagged_glosses(s, why, ALLOWED)
    assert new == "ZeroQuant of BERT-base gives 62.34"
    assert removed == ["group-wise weight and token-wise activation quantization, no distillation"]


def test_unflagged_or_grounded_parentheticals_kept():
    s = "ZeroQuant (W4/8A8) of BERT-base (fine-tuned) gives 62.34"
    # (W4/8A8) is in the block; (fine-tuned) has unknown words but the rationale doesn't flag it
    new, removed = strip_flagged_glosses(s, "Statement drops the hedge 'basically'.", ALLOWED)
    assert new == s and removed == []


def test_punctuation_tidied():
    s = "PTQ (static calibrated activation ranges), on BERT-base, gives 62.34 (accuracy)."
    why = "'static calibrated activation ranges' not stated."
    new, _ = strip_flagged_glosses(s, why, ALLOWED)
    assert new == "PTQ, on BERT-base, gives 62.34 (accuracy)."
