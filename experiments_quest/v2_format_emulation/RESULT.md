# Quest Format Emulation Validation

## 1. Purpose

- With the accelerator-in-memory (AiM) compute unit model held fixed, this validation computes the Quest sparse attention page scores in the `BF16` reference format and in eight low-precision formats (`INT8`, `MXINT8`, `MXFP8-E4M3`, `MXFP8-E5M2`, `MXFP6-E2M3`, `MXFP6-E3M2`, `MXFP4-E2M1`, `NVFP4`), and measures the relative L2 error of the attention output, the WikiText-2 perplexity (PPL), and the passkey retrieval accuracy per format.

## 2. Conditions

| Item | Condition |
|---|---|
| Compute unit model | 16-lane AiM multiply-accumulate unit with a 23 bit adder tree mantissa, two 24 bit accumulators, and round-to-nearest-even (RNE) |
| Models | Llama2-7B (context 4,096 tokens) and Llama-3.1-8B (context 4,096 and 8,192 tokens) |
| Quest setting | Tokens are grouped 16 per page, so a `4,096` token context holds 256 pages per query head and an `8,192` token context holds 512. Each query head selects only the top `Page Budget` pages (`16`, `32`, `64`) by score among the past pages, and always includes the first page of the context and the preceding tokens of the current page |
| Quantization target | Quest takes the per-dimension minimum and maximum over the 16 key vectors of each page and scores the page from a representative center vector (the mean of the minimum and the maximum) and a half-range vector ((maximum - minimum) / 2). These two representative vectors and the query vector, both as is and in absolute value, are converted to the target format and converted back to `BF16` before entering the AiM compute unit, while the attention over the selected pages runs in `BF16` |
| Context length comparison (`4,096` against `8,192`) | At a fixed `Page Budget`, doubling the context from `4,096` tokens (256 pages) to `8,192` tokens (512 pages) halves the fraction of pages consulted, from `6.25%` to `3.13%` at `Page Budget=16`, which applies stronger sparsification. Llama2-7B, whose maximum context is 4,096 tokens, is evaluated at 4,096 tokens only, while Llama-3.1-8B, which supports long contexts, is evaluated at both 4,096 and 8,192 tokens |
| Attention error | Layer 0, the first 4,096 tokens of the WikiText-2 test set, and the last 32 query tokens. The metric is the relative L2 error against the `FP32` Quest output at the same `Page Budget` |
| Perplexity | A sliding window over the whole WikiText-2 test set with the stride equal to the context: Llama2-7B (4,096 tokens, 83 windows) and Llama-3.1-8B (4,096 tokens, 71 windows; 8,192 tokens, 36 windows). The `Dense (BF16)` reference PPL is 5.15 for Llama2-7B, 5.82 for Llama-3.1-8B at 4,096 tokens, and 5.60 at 8,192 tokens |
| Passkey retrieval | 25 prompts that embed a five-digit passkey at context depths of 10%, 30%, 50%, 70%, and 90%. The input context is read first to build the key-value cache, and the generation step then produces 8 tokens under Quest sparse attention, which decides whether the hidden passkey is retrieved exactly |

## 3. Results

### 3.1. Relative L2 error of the Layer-0 attention output

<img src="results/fig_v2_quest_attn_err_L27_8bit.png" width="600">

- The figure shows the relative L2 error of the attention output per page budget for Llama2-7B in the five formats at 8 bits and above.

#### Relative L2 error of the attention output, Llama2-7B, formats at 8 bits and above (%) (source: `results/v2_quest_attn_error.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 0.90 | 0.80 | 0.48 |
| `INT8` | 1.98 | 1.36 | 0.83 |
| `MXINT8` | 1.84 | 1.34 | 0.86 |
| `MXFP8-E4M3` | 3.83 | 2.49 | 1.59 |
| `MXFP8-E5M2` | 4.76 | 3.24 | 2.02 |

<img src="results/fig_v2_quest_attn_err_L27_sub8.png" width="600">

- The figure shows the relative L2 error of the attention output per page budget for Llama2-7B in `BF16` and the four sub-8-bit formats.

#### Relative L2 error of the attention output, Llama2-7B, sub-8-bit formats (%) (source: `results/v2_quest_attn_error.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 0.90 | 0.80 | 0.48 |
| `MXFP6-E2M3` | 3.57 | 2.31 | 1.53 |
| `MXFP6-E3M2` | 4.78 | 3.24 | 2.01 |
| `MXFP4-E2M1` | 6.79 | 4.73 | 3.10 |
| `NVFP4` | 6.00 | 4.33 | 2.78 |

<img src="results/fig_v2_quest_attn_err_L31_8bit.png" width="600">

- The figure shows the relative L2 error of the attention output per page budget for Llama-3.1-8B in the five formats at 8 bits and above.

#### Relative L2 error of the attention output, Llama-3.1-8B, formats at 8 bits and above (%) (source: `results/v2_quest_attn_error.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 1.27 | 1.01 | 0.97 |
| `INT8` | 1.66 | 1.30 | 1.11 |
| `MXINT8` | 1.79 | 1.29 | 1.11 |
| `MXFP8-E4M3` | 2.77 | 1.79 | 1.40 |
| `MXFP8-E5M2` | 3.58 | 2.60 | 1.63 |

<img src="results/fig_v2_quest_attn_err_L31_sub8.png" width="600">

- The figure shows the relative L2 error of the attention output per page budget for Llama-3.1-8B in `BF16` and the four sub-8-bit formats.

#### Relative L2 error of the attention output, Llama-3.1-8B, sub-8-bit formats (%) (source: `results/v2_quest_attn_error.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 1.27 | 1.01 | 0.97 |
| `MXFP6-E2M3` | 2.52 | 1.79 | 1.33 |
| `MXFP6-E3M2` | 3.59 | 2.57 | 1.64 |
| `MXFP4-E2M1` | 5.96 | 3.99 | 2.17 |
| `NVFP4` | 4.53 | 2.84 | 2.05 |

### 3.2. WikiText-2 perplexity

<img src="results/fig_v2_quest_ppl_L27_4k_8bit.png" width="600">

- The figure shows the PPL per page budget for Llama2-7B at 4,096 tokens in the five formats at 8 bits and above, normalized to the `Dense (BF16)` PPL.

#### Normalized perplexity, Llama2-7B at 4,096 tokens, formats at 8 bits and above (source: `results/v2_quest_ppl.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 1.04 | 1.01 | 1.00 |
| `INT8` | 1.04 | 1.01 | 1.00 |
| `MXINT8` | 1.04 | 1.01 | 1.00 |
| `MXFP8-E4M3` | 1.04 | 1.01 | 1.00 |
| `MXFP8-E5M2` | 1.04 | 1.01 | 1.00 |

<img src="results/fig_v2_quest_ppl_L27_4k_sub8.png" width="600">

- The figure shows the PPL per page budget for Llama2-7B at 4,096 tokens in `BF16` and the four sub-8-bit formats, normalized to the `Dense (BF16)` PPL.

#### Normalized perplexity, Llama2-7B at 4,096 tokens, sub-8-bit formats (source: `results/v2_quest_ppl.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 1.04 | 1.01 | 1.00 |
| `MXFP6-E2M3` | 1.04 | 1.01 | 1.00 |
| `MXFP6-E3M2` | 1.04 | 1.01 | 1.00 |
| `MXFP4-E2M1` | 1.04 | 1.01 | 1.00 |
| `NVFP4` | 1.04 | 1.01 | 1.00 |

<img src="results/fig_v2_quest_ppl_L31_4k_8bit.png" width="600">

- The figure shows the PPL per page budget for Llama-3.1-8B at 4,096 tokens in the five formats at 8 bits and above, normalized to the `Dense (BF16)` PPL.

#### Normalized perplexity, Llama-3.1-8B at 4,096 tokens, formats at 8 bits and above (source: `results/v2_quest_ppl.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 1.03 | 1.01 | 1.00 |
| `INT8` | 1.03 | 1.01 | 1.00 |
| `MXINT8` | 1.03 | 1.01 | 1.00 |
| `MXFP8-E4M3` | 1.03 | 1.01 | 1.00 |
| `MXFP8-E5M2` | 1.03 | 1.01 | 1.00 |

<img src="results/fig_v2_quest_ppl_L31_4k_sub8.png" width="600">

- The figure shows the PPL per page budget for Llama-3.1-8B at 4,096 tokens in `BF16` and the four sub-8-bit formats, normalized to the `Dense (BF16)` PPL.

#### Normalized perplexity, Llama-3.1-8B at 4,096 tokens, sub-8-bit formats (source: `results/v2_quest_ppl.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 1.03 | 1.01 | 1.00 |
| `MXFP6-E2M3` | 1.03 | 1.01 | 1.00 |
| `MXFP6-E3M2` | 1.03 | 1.01 | 1.00 |
| `MXFP4-E2M1` | 1.03 | 1.01 | 1.00 |
| `NVFP4` | 1.03 | 1.01 | 1.00 |

<img src="results/fig_v2_quest_ppl_L31_8k_8bit.png" width="600">

- The figure shows the PPL per page budget for Llama-3.1-8B at 8,192 tokens in the five formats at 8 bits and above, normalized to the `Dense (BF16)` PPL.

#### Normalized perplexity, Llama-3.1-8B at 8,192 tokens, formats at 8 bits and above (source: `results/v2_quest_ppl.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 1.04 | 1.02 | 1.01 |
| `INT8` | 1.04 | 1.02 | 1.01 |
| `MXINT8` | 1.04 | 1.02 | 1.01 |
| `MXFP8-E4M3` | 1.04 | 1.02 | 1.01 |
| `MXFP8-E5M2` | 1.04 | 1.02 | 1.01 |

<img src="results/fig_v2_quest_ppl_L31_8k_sub8.png" width="600">

- The figure shows the PPL per page budget for Llama-3.1-8B at 8,192 tokens in `BF16` and the four sub-8-bit formats, normalized to the `Dense (BF16)` PPL.

#### Normalized perplexity, Llama-3.1-8B at 8,192 tokens, sub-8-bit formats (source: `results/v2_quest_ppl.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 1.04 | 1.02 | 1.01 |
| `MXFP6-E2M3` | 1.04 | 1.02 | 1.01 |
| `MXFP6-E3M2` | 1.04 | 1.02 | 1.01 |
| `MXFP4-E2M1` | 1.04 | 1.02 | 1.01 |
| `NVFP4` | 1.04 | 1.02 | 1.01 |

### 3.3. Passkey retrieval accuracy (%)

<img src="results/fig_v2_quest_passkey_L27_4k_8bit.png" width="600">

- The figure shows the passkey retrieval accuracy per page budget for Llama2-7B at 4,096 tokens in the five formats at 8 bits and above.

#### Passkey retrieval accuracy (%), Llama2-7B at 4,096 tokens, formats at 8 bits and above (source: `results/v2_quest_passkey.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 100 | 100 | 100 |
| `INT8` | 100 | 100 | 100 |
| `MXINT8` | 100 | 100 | 100 |
| `MXFP8-E4M3` | 100 | 100 | 100 |
| `MXFP8-E5M2` | 100 | 100 | 100 |

<img src="results/fig_v2_quest_passkey_L27_4k_sub8.png" width="600">

- The figure shows the passkey retrieval accuracy per page budget for Llama2-7B at 4,096 tokens in `BF16` and the four sub-8-bit formats.

#### Passkey retrieval accuracy (%), Llama2-7B at 4,096 tokens, sub-8-bit formats (source: `results/v2_quest_passkey.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 100 | 100 | 100 |
| `MXFP6-E2M3` | 100 | 100 | 100 |
| `MXFP6-E3M2` | 100 | 100 | 100 |
| `MXFP4-E2M1` | 100 | 100 | 100 |
| `NVFP4` | 100 | 100 | 100 |

<img src="results/fig_v2_quest_passkey_L31_4k_8bit.png" width="600">

- The figure shows the passkey retrieval accuracy per page budget for Llama-3.1-8B at 4,096 tokens in the five formats at 8 bits and above.

#### Passkey retrieval accuracy (%), Llama-3.1-8B at 4,096 tokens, formats at 8 bits and above (source: `results/v2_quest_passkey.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 100 | 100 | 100 |
| `INT8` | 100 | 100 | 100 |
| `MXINT8` | 100 | 100 | 100 |
| `MXFP8-E4M3` | 100 | 100 | 100 |
| `MXFP8-E5M2` | 100 | 100 | 100 |

<img src="results/fig_v2_quest_passkey_L31_4k_sub8.png" width="600">

- The figure shows the passkey retrieval accuracy per page budget for Llama-3.1-8B at 4,096 tokens in `BF16` and the four sub-8-bit formats.

#### Passkey retrieval accuracy (%), Llama-3.1-8B at 4,096 tokens, sub-8-bit formats (source: `results/v2_quest_passkey.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 100 | 100 | 100 |
| `MXFP6-E2M3` | 100 | 100 | 100 |
| `MXFP6-E3M2` | 100 | 100 | 100 |
| `MXFP4-E2M1` | 100 | 100 | 100 |
| `NVFP4` | 100 | 100 | 100 |

<img src="results/fig_v2_quest_passkey_L31_8k_8bit.png" width="600">

- The figure shows the passkey retrieval accuracy per page budget for Llama-3.1-8B at 8,192 tokens in the five formats at 8 bits and above.

#### Passkey retrieval accuracy (%), Llama-3.1-8B at 8,192 tokens, formats at 8 bits and above (source: `results/v2_quest_passkey.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 100 | 100 | 100 |
| `INT8` | 100 | 100 | 100 |
| `MXINT8` | 100 | 100 | 100 |
| `MXFP8-E4M3` | 100 | 100 | 100 |
| `MXFP8-E5M2` | 100 | 100 | 100 |

<img src="results/fig_v2_quest_passkey_L31_8k_sub8.png" width="600">

- The figure shows the passkey retrieval accuracy per page budget for Llama-3.1-8B at 8,192 tokens in `BF16` and the four sub-8-bit formats.

#### Passkey retrieval accuracy (%), Llama-3.1-8B at 8,192 tokens, sub-8-bit formats (source: `results/v2_quest_passkey.csv`)

| Number format | Page Budget=16 | Page Budget=32 | Page Budget=64 |
|---|---:|---:|---:|
| `BF16` | 100 | 100 | 100 |
| `MXFP6-E2M3` | 100 | 100 | 100 |
| `MXFP6-E3M2` | 100 | 100 | 100 |
| `MXFP4-E2M1` | 100 | 100 | 100 |
| `NVFP4` | 100 | 100 | 100 |

## 4. Analysis

- **Format ordering of the attention output error.** In both models the error is smallest in `BF16` and grows in the order `INT8` and `MXINT8`, then `MXFP6-E2M3` and `MXFP8-E4M3`, then `MXFP8-E5M2` and `MXFP6-E3M2`, then `NVFP4`, and finally `MXFP4-E2M1`. `MXFP6-E2M3` with a 3 bit mantissa carries a smaller error than `MXFP8-E5M2` with a 2 bit mantissa, which places the precision of the page score in the mantissa width rather than the exponent width.
- **Page budget against the error.** Raising the page budget from 16 to 64 lowers the error in every format, because selecting more pages reduces the weight that a page near the score boundary carries in the attention output once quantization moves it.
- **The perplexity follows the page budget rather than the format.** Under all three conditions, the normalized PPL of the nine formats agrees to two decimal places within the same page budget, for example 1.04 for every format at `Page Budget=16` on `Llama-3.1-8B` with 8,192 tokens. Raising the page budget from 16 to 64 lowers the normalized PPL from 1.03 to 1.04 down to 1.00 to 1.01. The format conversion applies to the page score alone and rarely changes which pages rank at the top, so the PPL degradation comes from the sparse attention itself consulting fewer pages.
- **Passkey retrieval.** All 25 prompts are retrieved under every model and context condition, every one of the nine formats, and every one of the three page budgets (100%, against 100% for `Dense (BF16)`). The page that holds the passkey scores far above the others against the query, so it stays within the top 16 pages even after conversion to `MXFP4-E2M1`.
