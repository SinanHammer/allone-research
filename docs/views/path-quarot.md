# Learning path: QuaRot

21 steps, prerequisites first. Each step: a summary written by a model from the cited claims, then the claims themselves. `Lk` is the verification level of a result (1 = one source, 2 = independent sources agree, 3 = reproduced by code); `explanation` marks a mechanism stated by the authors — explanations are not evidence and carry no level.

## 1. Memory-bound decoding
Token-by-token LLM generation is dominated by matrix-vector products limited by memory bandwidth rather than compute, while the prefill stage is primarily compute-bound; with long texts or large batches the KV cache can exceed weight memory.  _(model-written summary, grounded in the claims below)_

- **explanation** Token-by-token generation in large language models is dominated by matrix-vector products, which are primarily limited by memory bandwidth rather than compute.  — 2210.17323
- **explanation** In LLM inference the prefill stage is primarily compute-bound and the small-batch decoding stage memory-bound, and with long texts or large batches KV Cache memory exceeds weight memory  — 2402.18158
- **explanation** In FP16, the generation stage of on-device LLM inference has arithmetic intensity of about 1 FLOP/byte and is therefore memory-bound  — 2306.00978

## 2. KV cache quantization  (needs: Memory-bound decoding)
KV cache quantization stores cached keys and values in low precision, reducing IO for attention, which is memory bound for long sequences and large batches; on long-context tasks most LLMs are more sensitive to KV cache quantization than to weight-only or weight-activation quantization.  _(model-written summary, grounded in the claims below)_
- why it needs **Memory-bound decoding**: KV cache quantization pays off because attention is memory bound and the KV cache can exceed weight memory for long texts or large batches.

- **explanation** Attention is significantly memory bound for longer sequences and larger batch sizes, so quantizing the rotated KV cache to low bit-width reduces IO operations  — 2404.00456
- **explanation** In LLM inference the prefill stage is primarily compute-bound and the small-batch decoding stage memory-bound, and with long texts or large batches KV Cache memory exceeds weight memory  — 2402.18158
- **L1** For long-context tasks, most LLMs are more sensitive to KV Cache quantization than to weight-only and weight-activation quantization  — 2402.18158

## 3. Post-training quantization (PTQ)
Post-training quantization compresses an already trained model at far lower cost than quantization-aware training: GPTQ quantizes LLaMA-13B in about an hour with 128 samples, whereas LLM-QAT needs 100k samples and hundreds of GPU hours. Gradient-based PTQ methods such as AdaRound and BRECQ are hard to apply to models with billions of parameters.  _(model-written summary, grounded in the claims below)_

- **cited** GPTQ quantizes LLaMA-13B in about an hour with 128 samples on a single A100 GPU, whereas the quantization-aware training method LLM-QAT requires 100k samples and hundreds of GPU hours.  — 2308.13137
- **explanation** Gradient-based post-training quantization methods such as AdaRound and BRECQ cannot be applied to models with billions of parameters because the huge solution space makes them hard to optimize.  — 2308.13137
- **L1** On BERT-base GLUE, ZeroQuant INT8 quantization reaches accuracy comparable to QAT methods while cutting retraining cost from 2900 s (QAT) to 0 s.  — 2206.01861

## 4. Absmax / zeropoint (MinMax) quantization
Uniform quantizers scale values into an integer range set by the value range (absmax, or MinMax with a zeropoint for asymmetric data); if a few large values make the range too large, most bins stay empty and small values are quantized to zero. Zeropoint quantization helps for one-sided outlier distributions.  _(model-written summary, grounded in the claims below)_

- **explanation** Int8 quantization methods fail starting at the 6.7B transformer scale because the large, asymmetric outlier magnitudes make the quantization range too large, leaving most bins empty and quantizing small values to zero, essentially extinguishing information.  — 2208.07339
- **explanation** Because outlier features are almost always solely positive or solely negative, asymmetric zeropoint quantization is particularly effective for them, scaling them into the full [-127, 127] Int8 range.  — 2208.07339
- **L1** [pending_review] On C4 validation perplexity, Int8 zeropoint quantization shows an advantage over absmax due to asymmetric quantization, but the advantage disappears when combined with mixed-precision decomposition.  — 2208.07339

## 5. Quantization granularity (per-tensor, per-token, per-channel, vector-wise)  (needs: Absmax / zeropoint (MinMax) quantization)
A quantization scale can be shared by a whole tensor or by finer units such as rows, columns or vectors; with one constant per tensor a single outlier reduces the precision of all other values, finer constants confine an outlier's effect, but per-channel activation scaling does not map well to hardware-accelerated GEMM kernels.  _(model-written summary, grounded in the claims below)_
- why it needs **Absmax / zeropoint (MinMax) quantization**: Granularity choices decide how many normalization constants a quantizer uses, which only makes sense once a single scaling constant is understood.

- **explanation** With a single quantization scaling constant per tensor, a single outlier can reduce the quantization precision of all other values in the tensor.  — 2208.07339
- **explanation** Using multiple quantization scaling constants per tensor (e.g. block-wise constants) confines the effect of an outlier to its block.  — 2208.07339
- **explanation** Vector-wise quantization improves Int8 matrix multiplication precision by treating it as independent inner products of row and column vectors, each with its own normalization constant.  — 2208.07339

## 6. Activation outliers  (needs: Quantization granularity (per-tensor, per-token, per-channel, vector-wise))
LLM activations contain large outliers in a small fraction of channels that persist across all tokens; under per-tensor quantization they dominate the maximum and leave few effective levels for other channels, which makes activations much harder to quantize than the flat, uniform weights.  _(model-written summary, grounded in the claims below)_
- why it needs **Quantization granularity (per-tensor, per-token, per-channel, vector-wise)**: Outliers hurt because under per-tensor scaling they dominate the maximum, and their fixed-channel structure explains why per-channel would help and per-token does not.

- **explanation** LLM activation outliers appear in a small fraction of channels and, if one channel has an outlier, it persistently appears in all tokens.  — 2211.10438
- **explanation** In LLM activations, the variance among channels for a given token is large, while the variance of a given channel's magnitude across tokens is small (outlier channels are consistently large).  — 2211.10438
- **explanation** Under per-tensor activation quantization of LLMs, large activation outliers dominate the maximum-magnitude measurement, leaving low effective quantization bits/levels for non-outlier channels.  — 2211.10438

## 7. Weight-activation quantization  (needs: Memory-bound decoding, Post-training quantization (PTQ), Activation outliers)
Weight-activation quantization (e.g. W8A8, W4A4) quantizes both GEMM operands so low-precision Tensor Cores can speed up the compute-bound prefill stage; activations are harder to quantize than weights because of outliers, and while W4A8 keeps decent performance, W4A4 makes most LLMs lose performance completely.  _(model-written summary, grounded in the claims below)_
- why it needs **Memory-bound decoding**: Its benefit is understood via the compute-bound prefill versus memory-bound decoding split: it speeds up prefill GEMMs but not small-batch decoding.
- why it needs **Post-training quantization (PTQ)**: Weight-and-activation quantization (e.g. SmoothQuant W8A8) is the other main post-training quantization setting.
- why it needs **Activation outliers**: Activation outliers are why weight-activation quantization is harder than weight-only quantization, especially at 4 bits.

- **explanation** Weight-activation quantization enables low-precision GPU Tensor Cores to speed up the compute-bound GEMM operators of the LLM prefill stage  — 2402.18158
- **L1** INT8 quantization of both weights and activations can halve GPU memory usage and nearly double matrix-multiplication throughput compared to FP16.  — 2211.10438
- **explanation** LLM activations contain large outlier elements, making activation quantization more difficult than weight quantization, especially at 4 bits  — 2404.00456

## 8. Rotation invariance of transformers
Transformer weights and between-block activations can be rotated by an orthogonal matrix without changing the output despite RMSNorm, because RMSNorm divides by the norm and a rotation preserves it; such rotations can remove outliers from the hidden state.  _(model-written summary, grounded in the claims below)_

- **explanation** Transformer weights and between-block activations can be rotated by an orthogonal matrix without changing the output despite RMSNorm, because RMSNorm divides activations by their norm and a rotation does not change the norm  — 2404.00456
- **explanation** QuaRot's rotations remove outliers from the LLM hidden state without changing the model output, making quantization easier  — 2404.00456
- **L1** LLM.int8() recovers full-precision C4 validation perplexity for transformers from 125M to 13B parameters.  — 2208.07339

## 9. Round-to-nearest (RTN)  (needs: Absmax / zeropoint (MinMax) quantization, Post-training quantization (PTQ))
Round-to-nearest is a one-shot quantization baseline that needs no calibration set or hyper-parameters; it works for 8-bit weights and is strong with small groups such as 128, but collapses at 3 bits on OPT and BLOOM models.  _(model-written summary, grounded in the claims below)_
- why it needs **Absmax / zeropoint (MinMax) quantization**: RTN maps values onto the quantized range set by min/max scaling, so range skew by outliers directly damages it.
- why it needs **Post-training quantization (PTQ)**: RTN is the baseline one-shot post-training quantization method that data-aware PTQ methods are compared against.

- **L1** Round-to-nearest (RTN) weight quantization in QuaRot does not need any calibration set or hyper-parameter  — 2404.00456
- **L1** [pending_review] GPTQ more than doubles the compression achieved by previous one-shot quantization methods (such as round-to-nearest) at similar accuracy, enabling a 175-billion-parameter model to run generative inference on a single GPU.  — 2210.17323
- **L1** Round-to-nearest weight quantization of GPT-175B-scale models works well at 8-bit weights but fails to preserve accuracy at higher compression rates.  — 2210.17323

## 10. Hessian-based error compensation  (needs: Round-to-nearest (RTN))
Because LLM weights are correlated, the rounding error of one weight can be compensated by rounding other weights the opposite way, giving major improvements over vanilla rounding at low bit-widths; the layer Hessian used for this depends only on the layer inputs, not on the weights.  _(model-written summary, grounded in the claims below)_
- why it needs **Round-to-nearest (RTN)**: Error compensation is defined as an improvement over vanilla rounding of each weight independently.

- **explanation** In LLMs a weight with a large rounding error may be strongly correlated with another weight, so its rounding error can be well compensated by rounding the other weight in the opposite direction.  — 2306.03078
- **L1** Exploiting correlations between weights to compensate rounding error can lead to major improvements over vanilla rounding in quantization, especially at low bit-widths.  — 2306.03078
- **explanation** When all rows of a layer are quantized in the same order, the inverse Hessian is shared across rows because the layer Hessian depends only on the layer inputs, not on the weights.  — 2210.17323

## 11. Emergent large-magnitude outlier features  (needs: Activation outliers)
Large-magnitude outlier features emerge systematically in all transformer layers at around 6.7B parameters, concentrated in about 6 feature dimensions, exactly where standard Int8 methods start to fail; removing them sharply hurts performance, and their emergence tracks decreasing perplexity rather than model size alone.  _(model-written summary, grounded in the claims below)_
- why it needs **Activation outliers**: Emergent outlier features are the systematic large-magnitude activation outliers that appear in all layers beyond 6.7B parameters.

- **L1** The sudden emergence of large-magnitude outlier features across all transformer layers between 6B and 6.7B parameters co-occurs with the point where Int8 quantization methods begin to fail.  — 2208.07339
- **L1** At around 6.7B parameters a phase shift occurs in which all transformer layers and 75% of all sequence dimensions are affected by extreme-magnitude features.  — 2208.07339
- **L1** In a 6.7B-parameter transformer, about 150,000 large-magnitude outliers occur per sequence, yet they are highly systematic, concentrated in only 6 feature dimensions across the entire transformer.  — 2208.07339

## 12. Weight outliers and quantization sensitivity  (needs: Hessian-based error compensation, Emergent large-magnitude outlier features)
A small set of LLM weights causes a disproportionate share of quantization error (in some cases 1% of weights cause over 75%); these outliers are only partially structured and correlate with outlier features, and a matrix whose largest element is far above the average element is hard to quantize.  _(model-written summary, grounded in the claims below)_
- why it needs **Hessian-based error compensation**: Weight sensitivity is measured as the quantization error left after GPTQ-style compensation with yet-uncompressed weights.
- why it needs **Emergent large-magnitude outlier features**: Sensitive weight column outliers are correlated with the outlier-feature phenomenon in the layer inputs.

- **L1** In some cases in LLM weight quantization, 1% of the weights account for over 75% of the total quantization error.  — 2306.03078
- **explanation** Outlier weights in LLMs cause particularly large quantization errors, which motivates SpQR to store them in higher precision.  — 2306.03078
- **explanation** Because LLM weight outlier patterns are only partially structured, a fine-grained hybrid compression format is needed beyond algorithms exploiting the column structure of outlier features.  — 2306.03078

## 13. Incoherence processing  (needs: Weight outliers and quantization sensitivity)
Incoherence processing multiplies weight matrices by orthogonal matrices so neither the weights nor the important rounding directions are too large in any coordinate, enabling quantization with provably bounded error; unlike group-wise scales it has minimal inference overhead.  _(model-written summary, grounded in the claims below)_
- why it needs **Weight outliers and quantization sensitivity**: Incoherence processing targets matrices whose largest element is an outlier relative to the average element.

- **explanation** In LLM quantization (per QuIP), incoherent weight and proxy-Hessian matrices keep both the weights being rounded and the important rounding directions from being too large in any coordinate, which enables quantization with provably bounded error.  — 2402.04396
- **explanation** Multiplying a weight matrix on the left and right by an orthogonal matrix can reduce its incoherence, making it easier to quantize  — 2404.00456
- **explanation** A weight matrix with high incoherence is hard to quantize because its largest element is an outlier relative to the magnitude of the average element  — 2404.00456

## 14. Randomized Hadamard Transform (RHT)  (needs: Incoherence processing)
The Randomized Hadamard Transform performs incoherence processing with a better bound (log rather than log-squared dependence on matrix size) and Θ(n log n) cost compared with QuIP's Kronecker product, makes weights roughly ball-shaped Gaussian, and by itself improves quantized perplexity.  _(model-written summary, grounded in the claims below)_
- why it needs **Incoherence processing**: The RHT is a way of performing incoherence processing with a better bound and lower cost.

- **explanation** Replacing QuIP's 2-factor Kronecker product with a Randomized Hadamard Transform for incoherence processing improves the theoretical incoherence bound and reduces the asymptotic multiply cost from Θ(n√n) to Θ(n log n).  — 2402.04396
- **explanation** The Randomized Hadamard Transform in QuIP# achieves a better incoherence bound than QuIP's Kronecker method, with log rather than log-squared dependence on matrix size.  — 2402.04396
- **explanation** By the central limit theorem, weights transformed by the Randomized Hadamard Transform follow a roughly ball-shaped Gaussian distribution.  — 2402.04396

## 15. Optimal Brain Quantization (OBQ)  (needs: Hessian-based error compensation)
OBQ quantizes each row's weights in a greedy order and updates the remaining weights to compensate; its greedy order gains little over arbitrary order on large layers, and its runtime and column-wise updates (low compute-to-memory ratio) make it slow for LLMs.  _(model-written summary, grounded in the claims below)_
- why it needs **Hessian-based error compensation**: OBQ quantizes weights one by one and updates the remaining weights using the inverse Hessian to compensate the error.

- **L1** Quantizing the weights of all rows of a layer in the same order (as in GPTQ) typically yields a final squared layer-output error similar to OBQ's per-row greedy order.  — 2210.17323
- **L1** The greedy weight-quantization order used by OBQ improves only slightly over quantizing weights in arbitrary order, especially on large, heavily-parametrized layers.  — 2210.17323
- **explanation** Greedy-order quantization (OBQ) gains little over arbitrary order because its fewer high-error weights are quantized late, when few unquantized weights remain to compensate.  — 2210.17323

## 16. Cholesky inverse-Hessian reformulation  (needs: Optimal Brain Quantization (OBQ))
OBQ's sequential row removal from the inverse Hessian corresponds to a Cholesky decomposition, so GPTQ precomputes the needed rows with stable Cholesky kernels and mild dampening (1% of the average diagonal); without it the inverse Hessian becomes indefinite in multi-billion-parameter models and weights get updated in wrong directions.  _(model-written summary, grounded in the claims below)_
- why it needs **Optimal Brain Quantization (OBQ)**: The Cholesky reformulation reinterprets OBQ's sequential inverse-Hessian row-removal update.

- **explanation** The sequential row-removal update of the symmetric inverse Hessian in OBQ essentially corresponds to a Cholesky decomposition, so GPTQ can precompute the needed inverse-Hessian rows with stable Cholesky kernels.  — 2210.17323
- **L1** For smaller models, adding dampening of 1% of the average Hessian diagonal to the diagonal is sufficient to avoid numerical issues in GPTQ-style quantization.  — 2210.17323
- **L1** Without the Cholesky reformulation, the inverse Hessian in GPTQ/OBQ-style quantization becomes indefinite for at least a few layers almost certainly in models larger than a few billion parameters, with probability increasing with model size.  — 2210.17323

## 17. Calibration data  (needs: Post-training quantization (PTQ))
PTQ methods use a small calibration set, with performance plateauing after a few examples; the choice of calibration data can shift downstream accuracy of compressed LLMs (more for pruning than for 4-bit quantization), while modern LLMs are much more robust to it than OPT 6.7B.  _(model-written summary, grounded in the claims below)_
- why it needs **Post-training quantization (PTQ)**: Calibration data is the small dataset post-training compression methods use, and it affects their performance.

- **L1** For LLaMA-7B calibrated on C4, GPTQ, SpQR and Wanda reach a consistent mean zero-shot accuracy with only a few calibration examples, with performance plateauing after a small number of examples.  — 2311.09755
- **L1** Results on LLaMA, Vicuna and OPT models compressed with GPTQ, SpQR, SparseGPT and Wanda suggest that calibration data can substantially influence the performance of compressed LLMs.  — 2311.09755
- **L1** Across post-training quantization (GPTQ, SpQR) and pruning (SparseGPT, Wanda) of LLMs, the choice of calibration data produces substantial variations in downstream task performance, contrasting prior work suggesting robustness to calibration data.  — 2311.09755

## 18. Weight-only quantization  (needs: Post-training quantization (PTQ), Memory-bound decoding)
Weight-only quantization (e.g. W4A16) quantizes the weights only; it accelerates the memory-bound GEMV operators of the decoding stage, and since weight access dominates memory traffic in on-device inference it is especially effective there.  _(model-written summary, grounded in the claims below)_
- why it needs **Post-training quantization (PTQ)**: Weight-only quantization (e.g. GPTQ or AWQ W4A16) is one of the main post-training quantization settings.
- why it needs **Memory-bound decoding**: Weight-only quantization speeds up inference because decoding GEMVs are memory-bound and dominated by weight access.

- **explanation** Weight-only quantization accelerates LLM inference by speeding up the memory-bound GEMV operators of the decoding stage  — 2402.18158
- **explanation** Weight access dominates memory traffic in on-device LLM inference, so weight-only quantization is more effective for on-device LLMs  — 2306.00978
- **L1** Under both weight-only (GPTQ W4A16, AWQ W4A16) and weight-and-activation (SmoothQuant W8A8) post-training quantization, Llama-2 7B, Llama-3 8B, Mistral 7B and Command R 35B are significantly more robust to the choice of calibration set than OPT 6.7B.  — 2405.20835

## 19. Quantized-weight (dequantization) kernels  (needs: Weight-only quantization)
Quantized-weight kernels speed up generation because they access much less memory, even though dequantization costs extra compute; they do not speed up the multiplications themselves because mainstream hardware lacks FP16 x INT4 support, and W4A16 dequantization must sit inside the main computation loop.  _(model-written summary, grounded in the claims below)_
- why it needs **Weight-only quantization**: These kernels implement W4A16 weight-only quantization, dequantizing low-bit weights inside the main computation loop.

- **explanation** GPTQ's quantized-matrix full-precision-vector kernel speeds up generation because, although dequantization costs extra compute, it accesses much less memory.  — 2210.17323
- **explanation** GPTQ does not speed up the actual multiplications because mainstream hardware lacks support for mixed-precision operands such as FP16 x INT4.  — 2210.17323
- **explanation** W4A16 quantization uses different data types for memory access and computation, so its dequantization must be incorporated into the primary computation loop, unlike W8A8 methods such as SmoothQuant whose dequantization fits in the kernel epilogue, which poses implementation challenges  — 2306.00978

## 20. GPTQ  (needs: Quantized-weight (dequantization) kernels, Cholesky inverse-Hessian reformulation, Calibration data)
GPTQ quantizes all rows of a layer in the same column order, compensating each column's error with the yet-unquantized weights and batching updates lazily, which compresses 175B-parameter models to 3-4 bits in about four GPU hours with little accuracy loss; its reconstruction can overfit the calibration set.  _(model-written summary, grounded in the claims below)_
- why it needs **Quantized-weight (dequantization) kernels**: GPTQ's end-to-end speedups come from its quantized-matrix full-precision-vector kernels reducing memory movement.
- why it needs **Cholesky inverse-Hessian reformulation**: GPTQ uses the Cholesky-based inverse Hessian with mild dampening to run robustly on huge models.
- why it needs **Calibration data**: GPTQ reconstructs layer outputs on a calibration set and can overfit it.

- **explanation** Quantizing all rows in the same order reduces the runtime of OBQ-style layer quantization from O(drow * dcol^3) to O(max{drow * dcol^2, dcol^3}), a factor of min{drow, dcol}.  — 2210.17323
- **explanation** The higher frequency of unstructured sensitivity outliers in the largest-index columns is probably an artefact of GPTQ, which compresses columns one by one using yet-uncompressed weights to compensate error, so the rightmost weights accumulate the most error.  — 2306.03078
- **L1** GPTQ's lazy batch-updates (processing B = 128 columns at a time) provide an order of magnitude speedup in quantization time for very large models.  — 2210.17323

## 21. QuaRot  (needs: Rotation invariance of transformers, Weight-activation quantization, Randomized Hadamard Transform (RHT), KV cache quantization, GPTQ)
QuaRot applies randomized Hadamard rotations to weights and hidden states, plus online Hadamard transforms of keys and values, removing outliers without changing the output so that all matrix multiplications run in 4 bits with no higher-precision channels and the KV cache can be quantized; with RTN it is lossless at 6 and 8 bits, and GPTQ weights help most for smaller models at 4 bits.  _(model-written summary, grounded in the claims below)_
- why it needs **Rotation invariance of transformers**: QuaRot relies on rotations leaving the model output unchanged despite RMSNorm.
- why it needs **Weight-activation quantization**: QuaRot performs 4-bit weight-activation quantization of all matrix multiplications.
- why it needs **Randomized Hadamard Transform (RHT)**: QuaRot applies randomized Hadamard transformations to weights and activations to remove outliers.
- why it needs **KV cache quantization**: QuaRot uses online Hadamard transforms to remove key/value outliers and enable KV cache quantization.
- why it needs **GPTQ**: QuaRot quantizes its rotated weights with either GPTQ or RTN, and the choice matters for smaller models.

- **explanation** Applying randomized Hadamard transformations to LLM weight matrices (QuaRot) completely eliminates outlier features and makes activations easy to quantize without changing the model output  — 2404.00456
- **L1** QuaRot yields LLMs in which all matrix multiplications are performed in 4 bits without retaining any channels in higher precision  — 2404.00456
- **explanation** In QuaRot, online Hadamard transformations in the attention module remove outlier features in keys and values, enabling KV cache quantization  — 2404.00456
