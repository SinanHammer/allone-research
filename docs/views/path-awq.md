# Learning path: AWQ (activation-aware weight quantization)

12 steps, prerequisites first. Each step: a summary written by a model from the cited claims, then the claims themselves. `Lk` is the verification level of a result (1 = one source, 2 = independent sources agree, 3 = reproduced by code); `explanation` marks a mechanism stated by the authors — explanations are not evidence and carry no level.

## 1. Absmax / zeropoint (MinMax) quantization
Uniform quantizers scale values into an integer range set by the value range (absmax, or MinMax with a zeropoint for asymmetric data); if a few large values make the range too large, most bins stay empty and small values are quantized to zero. Zeropoint quantization helps for one-sided outlier distributions.  _(model-written summary, grounded in the claims below)_

- **explanation** Int8 quantization methods fail starting at the 6.7B transformer scale because the large, asymmetric outlier magnitudes make the quantization range too large, leaving most bins empty and quantizing small values to zero, essentially extinguishing information.  — 2208.07339
- **explanation** Because outlier features are almost always solely positive or solely negative, asymmetric zeropoint quantization is particularly effective for them, scaling them into the full [-127, 127] Int8 range.  — 2208.07339
- **L1** [pending_review] On C4 validation perplexity, Int8 zeropoint quantization shows an advantage over absmax due to asymmetric quantization, but the advantage disappears when combined with mixed-precision decomposition.  — 2208.07339

## 2. Quantization granularity (per-tensor, per-token, per-channel, vector-wise)  (needs: Absmax / zeropoint (MinMax) quantization)
A quantization scale can be shared by a whole tensor or by finer units such as rows, columns or vectors; with one constant per tensor a single outlier reduces the precision of all other values, finer constants confine an outlier's effect, but per-channel activation scaling does not map well to hardware-accelerated GEMM kernels.  _(model-written summary, grounded in the claims below)_
- why it needs **Absmax / zeropoint (MinMax) quantization**: Granularity choices decide how many normalization constants a quantizer uses, which only makes sense once a single scaling constant is understood.

- **explanation** With a single quantization scaling constant per tensor, a single outlier can reduce the quantization precision of all other values in the tensor.  — 2208.07339
- **explanation** Using multiple quantization scaling constants per tensor (e.g. block-wise constants) confines the effect of an outlier to its block.  — 2208.07339
- **explanation** Vector-wise quantization improves Int8 matrix multiplication precision by treating it as independent inner products of row and column vectors, each with its own normalization constant.  — 2208.07339

## 3. Group-wise quantization  (needs: Quantization granularity (per-tensor, per-token, per-channel, vector-wise))
Group-wise quantization gives each small group of weights its own scale, improving the performance/model-size trade-off; it suits weights and KV cache because dequantizing a fine-grained group-wise tensor costs about the same as a coarse one, though smaller groups need more bits for scales.  _(model-written summary, grounded in the claims below)_
- why it needs **Quantization granularity (per-tensor, per-token, per-channel, vector-wise)**: Group-wise quantization is a fine-grained granularity that uses block-wise scaling constants to confine outliers.

- **cited** Grouped weight quantization improves the performance/model-size trade-off for LLMs  — 2306.00978
- **explanation** Because low-bit weights and KV cache are de-quantized to FP16 for computation and de-quantizing a fine-grained group-wise tensor costs about the same as a coarse-grained one, a group-wise format is appropriate for weight and KV cache quantization  — 2402.18158
- **L1** For 4-bit QuaRot on LLAMA-2 models, smaller weight/activation group sizes give better WikiText-2 perplexity but require more bits to store scales and more complex matmul kernels  — 2404.00456

## 4. Activation outliers  (needs: Quantization granularity (per-tensor, per-token, per-channel, vector-wise))
LLM activations contain large outliers in a small fraction of channels that persist across all tokens; under per-tensor quantization they dominate the maximum and leave few effective levels for other channels, which makes activations much harder to quantize than the flat, uniform weights.  _(model-written summary, grounded in the claims below)_
- why it needs **Quantization granularity (per-tensor, per-token, per-channel, vector-wise)**: Outliers hurt because under per-tensor scaling they dominate the maximum, and their fixed-channel structure explains why per-channel would help and per-token does not.

- **explanation** LLM activation outliers appear in a small fraction of channels and, if one channel has an outlier, it persistently appears in all tokens.  — 2211.10438
- **explanation** In LLM activations, the variance among channels for a given token is large, while the variance of a given channel's magnitude across tokens is small (outlier channels are consistently large).  — 2211.10438
- **explanation** Under per-tensor activation quantization of LLMs, large activation outliers dominate the maximum-magnitude measurement, leaving low effective quantization bits/levels for non-outlier channels.  — 2211.10438

## 5. Activation-salient weight channels  (needs: Activation outliers)
Only 0.1%-1% of LLM weight channels are salient, and saliency is determined by activation magnitude rather than weight norm: keeping activation-selected channels in FP16 greatly improves INT3 perplexity, while selection by weight norm is no better than random.  _(model-written summary, grounded in the claims below)_
- why it needs **Activation outliers**: Salient weight channels are identified by the activation distribution, i.e. by channels with large activation magnitudes.

- **L1** In LLMs a small fraction (0.1%-1%) of weights are salient, and skipping their quantization significantly reduces quantization loss  — 2306.00978
- **explanation** Salient weight channels in LLMs are identified by the activation distribution rather than by the weight distribution  — 2306.00978
- **explanation** The saliency of LLM weight channels is determined by the activation scale  — 2306.00978

## 6. Post-training quantization (PTQ)
Post-training quantization compresses an already trained model at far lower cost than quantization-aware training: GPTQ quantizes LLaMA-13B in about an hour with 128 samples, whereas LLM-QAT needs 100k samples and hundreds of GPU hours. Gradient-based PTQ methods such as AdaRound and BRECQ are hard to apply to models with billions of parameters.  _(model-written summary, grounded in the claims below)_

- **cited** GPTQ quantizes LLaMA-13B in about an hour with 128 samples on a single A100 GPU, whereas the quantization-aware training method LLM-QAT requires 100k samples and hundreds of GPU hours.  — 2308.13137
- **explanation** Gradient-based post-training quantization methods such as AdaRound and BRECQ cannot be applied to models with billions of parameters because the huge solution space makes them hard to optimize.  — 2308.13137
- **L1** On BERT-base GLUE, ZeroQuant INT8 quantization reaches accuracy comparable to QAT methods while cutting retraining cost from 2900 s (QAT) to 0 s.  — 2206.01861

## 7. Round-to-nearest (RTN)  (needs: Absmax / zeropoint (MinMax) quantization, Post-training quantization (PTQ))
Round-to-nearest is a one-shot quantization baseline that needs no calibration set or hyper-parameters; it works for 8-bit weights and is strong with small groups such as 128, but collapses at 3 bits on OPT and BLOOM models.  _(model-written summary, grounded in the claims below)_
- why it needs **Absmax / zeropoint (MinMax) quantization**: RTN maps values onto the quantized range set by min/max scaling, so range skew by outliers directly damages it.
- why it needs **Post-training quantization (PTQ)**: RTN is the baseline one-shot post-training quantization method that data-aware PTQ methods are compared against.

- **L1** Round-to-nearest (RTN) weight quantization in QuaRot does not need any calibration set or hyper-parameter  — 2404.00456
- **L1** [pending_review] GPTQ more than doubles the compression achieved by previous one-shot quantization methods (such as round-to-nearest) at similar accuracy, enabling a 175-billion-parameter model to run generative inference on a single GPU.  — 2210.17323
- **L1** Round-to-nearest weight quantization of GPT-175B-scale models works well at 8-bit weights but fails to preserve accuracy at higher compression rates.  — 2210.17323

## 8. Salient-channel scaling  (needs: Activation-salient weight channels, Round-to-nearest (RTN), Group-wise quantization)
Multiplying a salient weight channel by s > 1 (and inversely scaling its input) cuts its relative quantization error by about 1/s, because rounding error stays about 0.25 and the group scaler barely changes; too large an s inflates the group scaler and hurts other channels, so s = 2 was best on OPT-6.7B.  _(model-written summary, grounded in the claims below)_
- why it needs **Activation-salient weight channels**: Scaling is applied specifically to the salient weight channels to protect them.
- why it needs **Round-to-nearest (RTN)**: The analysis rests on the rounding error of round-to-nearest being roughly uniform and scale-invariant, and is measured against RTN.
- why it needs **Group-wise quantization**: The error-reduction argument depends on the group quantization scaler staying unchanged, and too large a scale inflates it.

- **explanation** Multiplying a salient weight by s > 1 (and inversely scaling its input) reduces its relative quantization error by roughly a factor 1/s when the group scaler is unchanged  — 2306.00978
- **explanation** In weight quantization the rounding error is roughly uniform in [0, 0.5], giving an average rounding error of about 0.25 that does not change when a weight is scaled  — 2306.00978
- **explanation** Scaling up a single weight element usually does not change the group maximum, so the group quantization scaler stays approximately unchanged  — 2306.00978

## 9. Calibration data  (needs: Post-training quantization (PTQ))
PTQ methods use a small calibration set, with performance plateauing after a few examples; the choice of calibration data can shift downstream accuracy of compressed LLMs (more for pruning than for 4-bit quantization), while modern LLMs are much more robust to it than OPT 6.7B.  _(model-written summary, grounded in the claims below)_
- why it needs **Post-training quantization (PTQ)**: Calibration data is the small dataset post-training compression methods use, and it affects their performance.

- **L1** For LLaMA-7B calibrated on C4, GPTQ, SpQR and Wanda reach a consistent mean zero-shot accuracy with only a few calibration examples, with performance plateauing after a small number of examples.  — 2311.09755
- **L1** Results on LLaMA, Vicuna and OPT models compressed with GPTQ, SpQR, SparseGPT and Wanda suggest that calibration data can substantially influence the performance of compressed LLMs.  — 2311.09755
- **L1** Across post-training quantization (GPTQ, SpQR) and pruning (SparseGPT, Wanda) of LLMs, the choice of calibration data produces substantial variations in downstream task performance, contrasting prior work suggesting robustness to calibration data.  — 2311.09755

## 10. Memory-bound decoding
Token-by-token LLM generation is dominated by matrix-vector products limited by memory bandwidth rather than compute, while the prefill stage is primarily compute-bound; with long texts or large batches the KV cache can exceed weight memory.  _(model-written summary, grounded in the claims below)_

- **explanation** Token-by-token generation in large language models is dominated by matrix-vector products, which are primarily limited by memory bandwidth rather than compute.  — 2210.17323
- **explanation** In LLM inference the prefill stage is primarily compute-bound and the small-batch decoding stage memory-bound, and with long texts or large batches KV Cache memory exceeds weight memory  — 2402.18158
- **explanation** In FP16, the generation stage of on-device LLM inference has arithmetic intensity of about 1 FLOP/byte and is therefore memory-bound  — 2306.00978

## 11. Weight-only quantization  (needs: Post-training quantization (PTQ), Memory-bound decoding)
Weight-only quantization (e.g. W4A16) quantizes the weights only; it accelerates the memory-bound GEMV operators of the decoding stage, and since weight access dominates memory traffic in on-device inference it is especially effective there.  _(model-written summary, grounded in the claims below)_
- why it needs **Post-training quantization (PTQ)**: Weight-only quantization (e.g. GPTQ or AWQ W4A16) is one of the main post-training quantization settings.
- why it needs **Memory-bound decoding**: Weight-only quantization speeds up inference because decoding GEMVs are memory-bound and dominated by weight access.

- **explanation** Weight-only quantization accelerates LLM inference by speeding up the memory-bound GEMV operators of the decoding stage  — 2402.18158
- **explanation** Weight access dominates memory traffic in on-device LLM inference, so weight-only quantization is more effective for on-device LLMs  — 2306.00978
- **L1** Under both weight-only (GPTQ W4A16, AWQ W4A16) and weight-and-activation (SmoothQuant W8A8) post-training quantization, Llama-2 7B, Llama-3 8B, Mistral 7B and Command R 35B are significantly more robust to the choice of calibration set than OPT 6.7B.  — 2405.20835

## 12. AWQ (activation-aware weight quantization)  (needs: Weight-only quantization, Salient-channel scaling, Calibration data)
AWQ protects salient weight channels, found from average activation magnitude, by scaling them up instead of keeping them in FP16; using no backpropagation or reconstruction it needs a small calibration set, generalizes across domains and modalities, and beats RTN and GPTQ at INT3/INT4 with group size 128.  _(model-written summary, grounded in the claims below)_
- why it needs **Weight-only quantization**: AWQ is a weight-only (W4A16) method motivated by weight access dominating on-device inference.
- why it needs **Salient-channel scaling**: AWQ's core mechanism is scaling up salient weight channels before quantization.
- why it needs **Calibration data**: AWQ's robustness claims are about calibration sets: it only measures average activation scale and so needs a small, distribution-insensitive calibration set.

- **explanation** Scaling up salient weight channels before quantization reduces their quantization error, as derived mathematically for AWQ  — 2306.00978
- **explanation** AWQ relies minimally on the calibration set because it only measures average per-channel activation magnitude, which prevents overfitting  — 2306.00978
- **L1** On OPT models under INT3-g128 quantization, AWQ consistently outperforms RTN and achieves comparable performance to mixed-precision (1% FP16) while being more hardware-friendly  — 2306.00978
