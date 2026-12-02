from kb.pipeline.match import Member, agree, cluster_values, match_data_points
from kb.pipeline.normalize import data_point_key, norm_model, norm_task


def test_norm_model():
    assert norm_model("LLaMA-2-7B") == norm_model("LLAMA2-7B") == norm_model("Llama 2 7B") == "llama2-7b"
    assert norm_model("LLaMA-7B") == norm_model("LLaMA-1-7B") == "llama1-7b"
    assert norm_model("LLaMA-30B") == "llama1-30b"  # not Llama 3
    assert norm_model("OPT-6.7B") == "opt-6.7b" and norm_model("LLaMA2-13B-chat") == "llama2-13b-chat"
    assert norm_model("OPT-IML-30B") == "opt-iml-30b" != norm_model("OPT-30B")
    assert norm_model("Mistral-7B-Instruct") == "mistral-instruct-7b"
    assert norm_model("CodeLlama-7b-Instruct-hf") == "codellama-instruct-7b"
    assert norm_model("Mixtral-8x7B") == "mixtral-8x7b"
    assert norm_model("OPT-175B, BLOOM-176B") == "opt-175b, bloom-176b"  # lists stay literal
    assert norm_model("LLaMA-2-7B to LLaMA-2-70B") == "llama-2-7b to llama-2-70b"


def test_norm_task():
    assert norm_task("WikiText-2") == norm_task("wikitext") == norm_task("Wiki2") == "wikitext2"
    assert norm_task("C4 validation") == "c4" and norm_task("ARC-Challenge") == "arc-c"


def item(model="Llama-2-7B", method="GPTQ", bits=4, task="wikitext2", prop="perplexity", **sec):
    return {"conditions": {"model": model, "method": method, "weight_bits": bits, "eval_task": task, **sec},
            "quantity": {"property": prop}}


def test_key_requires_core_and_fp16_defaults_bits():
    assert data_point_key(item(task=None)) is None
    k = data_point_key(item(method="FP16 baseline", bits=None))
    assert k.core == ("llama2-7b", "fp16", "16", "wikitext2", "ppl")


def test_agree_and_cluster():
    assert agree(6.13, 6.14) and agree(100.0, 100.4) and not agree(6.13, 6.20)
    ms = [Member(f"a{i}", "p", v, False) for i, v in enumerate([6.13, 6.14, 6.40, 6.41])]
    assert [[m.value for m in c] for c in cluster_values(ms)] == [[6.13, 6.14], [6.40, 6.41]]


def test_match_same_key_agree_contradict_and_refine():
    k = data_point_key(item(seq_len=2048))
    k_general = data_point_key(item())
    k_other = data_point_key(item(seq_len=4096))
    items = [
        (k, Member("a1", "p1", 5.68, False)),
        (k, Member("a2", "p2", 5.68, False)),   # agrees -> same claim
        (k, Member("a3", "p3", 5.90, False)),   # same conditions, different value -> contradicts
        (k_general, Member("a4", "p4", 5.68, False)),  # less specific, same value -> refines
        (k_other, Member("a5", "p5", 5.12, False)),    # stated seq_len differs -> no relation
    ]
    r = match_data_points(items)
    sizes = sorted(len(g.members) for g in r.groups)
    assert sizes == [1, 1, 1, 2]
    assert len(r.contradicts) == 1
    spec, gen = r.refines[0]
    assert r.groups[gen].key == k_general and r.groups[spec].key == k and r.groups[spec].values == [5.68, 5.68]
    # the 5.90 claim vs the general one: compatible but values differ -> review, not contradiction
    assert any(not x["values_agree"] for x in r.review)
    # seq_len 4096 vs 2048: both stated and different -> no relation, not even a review pair
    pairs = {frozenset((r.groups[x["a"]].key, r.groups[x["b"]].key)) for x in r.review}
    assert frozenset((k, k_other)) not in pairs
    # seq_len 4096 vs unstated: compatible -> review candidate (the unstated one might be 4096)
    assert frozenset((k_general, k_other)) in pairs
