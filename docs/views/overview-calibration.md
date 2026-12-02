# Overview: calibration data effect on quantized LLM accuracy

From 8 papers: 22 findings (0 established by independent sources, 22 single-source, 0 disputed), 3 explanations, 8 example data points.

## Single-source findings
- **L1** Content-specific calibration sets (ARC-Challenge or PiQa test data) do not give statistically significant improvements in GPTQ 4-bit quantized LLM accuracy on the matching downstream task compared to the content-generic RedPajama calibration set.  — 2405.20835
- **L1** With C4 calibration data and 2:4 sparsity, SparseGPT achieves higher mean zero-shot accuracy than Wanda on all models: 2.2-2.6% higher for OPT, 0.3-2.0% for LLaMA and 0.9-2.6% for Vicuna.  — 2311.09755
- **L1** For SparseGPT 2:4 pruning, RefinedWeb calibration data gives the highest mean zero-shot accuracy for eight of nine LLaMA/Vicuna/OPT models, while Wikipedia calibration data gives the lowest for eight of nine.  — 2311.09755
- **L1** OPT 6.7B quantized with GPTQ W4A16 (group size 128) shows markedly worse WikiText2 perplexity and worse average ARC-Challenge/PIQA downstream accuracy when calibrated on a nonsensical random-ASCII-punctuation calibration set than when calibrated on RedPajama.  — 2405.20835
- **L1** In post-training LLM quantization and pruning, the exact distribution of calibration data may impact model performance, but the compression method itself may be a more influential factor.  — 2311.09755
- **L1** In LLaMA-65B attention layers quantized with 3-bit GPTQ, some partial row (output unit) sensitivity outliers correspond to a subset of attention heads.  — 2306.03078
- **cited** Williams and Aletras (2023) reported that the downstream task performance of quantized Llama-1 7B varies with the calibration data used.  — 2405.20835
- **L1** With GPTQ 4-bit quantization and content-specific versus RedPajama calibration sets, modern LLMs' downstream accuracies stay within two standard errors, but ARC-Challenge mean accuracy fluctuates more across calibration sets than PIQA mean accuracy.  — 2405.20835
- **L1** Zero-shot accuracy of compressed LLaMA models (GPTQ, SpQR, SparseGPT, Wanda) shows a substantial level of dispersion across ten calibration sets sampled from the same source dataset (C4) on several tasks.  — 2311.09755
- **L1** For LLaMA-65B quantized with 3-bit GPTQ without grouping (C4 calibration), weight quantization error patterns vary by layer type (attention vs MLP) and layer depth, with more sensitive outliers present in deeper layers.  — 2306.03078
- **L1** For LLaMA-7B calibrated on C4, GPTQ, SpQR and Wanda reach a consistent mean zero-shot accuracy with only a few calibration examples, with performance plateauing after a small number of examples.  — 2311.09755
- **L1** For LLaMA-7B pruned with SparseGPT (2:4 sparsity), zero-shot accuracy across ten random calibration sets sampled from C4 ranges from 52.7% to 61.7% on RTE and from 66.4% to 73.0% on BoolQ.  — 2311.09755
- **L1** For LLaMA-7B compressed with GPTQ, SpQR, SparseGPT or Wanda using C4 calibration data, additional calibration examples offer diminishing gains in WikiText perplexity, with only a small number of examples required to maximize language modeling performance.  — 2311.09755
- **L1** Llama-1 7B, Llama-2 7B, Llama-3 8B, Mistral 7B and Command-R 35B quantized with GPTQ W4A16 (group size 128) show WikiText2 perplexity and average ARC-Challenge/PIQA accuracy not impacted when using a nonsensical random-ASCII-punctuation calibration set instead of RedPajama.  — 2405.20835
- **L1** In LLaMA-65B weights quantized with 3-bit GPTQ, column outliers show high sensitivity in select input dimensions across all rows and are correlated to the outlier feature phenomenon reported by Dettmers et al.  — 2306.03078
- **L1** For LLaMA-7B calibrated on C4, SparseGPT mean zero-shot accuracy continues to improve beyond 128 calibration examples, with 512 examples giving a 0.4% increase, suggesting SparseGPT is best used with an expanded calibration set.  — 2311.09755
- **L1** With GPTQ 4-bit quantization, using ARC-Challenge or PiQa test data as content-specific calibration sets yields no statistically significant difference in ARC-Challenge or PIQA downstream accuracy compared to RedPajama calibration for all tested models (OPT 6.7B, Llama-1 7B, Llama-2 7B, Llama-3 8B, Mistral 7B, Command-R 35B).  — 2405.20835
- **L1** Most LLM families can be quantized to W8, W8A8 and KV4 without significant loss (< 2%) of MT-bench GPT-4 score  — 2402.18158
- **L1** Assessing robustness to calibration data via WikiText perplexity differences across calibration sets can be challenging to interpret in terms of downstream task performance of compressed LLMs.  — 2311.09755
- **L1** In LLaMA-65B under 3-bit GPTQ, unstructured sensitivity outliers occur more frequently for columns with the largest input index.  — 2306.03078
- **L1** With SmoothQuant W8A8 quantization, all FLORES+ language calibration sets give FP16-normalized average ARC-Challenge/PIQA/WinoGrande accuracies within the standard error of each other for all tested models, including OPT 6.7B.  — 2405.20835
- **L1** WikiText perplexity can mask calibration-data sensitivity: Vicuna-7B pruned with SparseGPT using CNN-DM calibration sets has a seemingly robust perplexity of 12.72±0.18, yet BoolQ accuracy of 66.7%±4.7 ranging from 57.0% to 71.6%.  — 2311.09755

## Explanations offered by authors
- **explanation** Because calibration data can affect the performance of post-training compressed LLMs, releasing the calibration data improves reproducibility by removing a source of randomness.  — 2311.09755
- **explanation** Small-batch autoregressive LLM decoding is usually memory bound, so a smaller quantized model requires less data to be read and can be served faster.  — 2402.04396
- **explanation** Keeping a fraction of LLM weights in FP16 within quantized weights (mixed precision) makes system implementation difficult  — 2306.00978

## Example data points
- **L1** gptq with 4-bit weights on llama1-7b: ppl on wikitext2 is 5.9 (calibration_data=c4, calibration_samples=128)  — 2311.09755
- **L1** gptq with 4-bit weights on llama1-7b: ppl on wikitext2 is 6.13 (calibration_data=c4, calibration_samples=1)  — 2311.09755
- **L1** spqr with 4-bit weights on llama1-7b: ppl on wikitext2 is 5.74 (calibration_data=c4)  — 2311.09755
- **L1** omniquant with 4-bit weights on llama2-7b: ppl on wikitext2 is 5.74 (activation_bits=16, group_size=-1, calibration_data=wikitext2, calibration_samples=128)  — 2308.13137
- **L1** gptq with 3-bit weights on opt-175b: ppl on wikitext2 is 8.68 (group_size=-1, calibration_data=c4, calibration_samples=128)  — 2210.17323
- **L1** gptq with 4-bit weights on opt-175b: ppl on wikitext2 is 8.37 (activation_bits=16, group_size=-1, calibration_data=c4, calibration_samples=128)  — 2210.17323
- **L1** omniquant with 4-bit weights on llama2-13b: ppl on wikitext2 is 5.02 (activation_bits=16, group_size=-1, calibration_data=wikitext2, calibration_samples=128)  — 2308.13137
- **L1** omniquant with 4-bit weights on llama1-13b: ppl on wikitext2 is 5.21 (activation_bits=16, group_size=-1, calibration_data=wikitext2, calibration_samples=128)  — 2308.13137
