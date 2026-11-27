# Numeric Format Emulation Validation

## 1. Purpose

- This validation checks whether the numeric format emulator produces bit-identical results to a reference model built from the format specifications and the structure of the processing-in-memory (PIM) compute unit.
- It also measures, per format, the numerical error of the general matrix-vector multiplication (GEMV) runs of Llama-3.1-8B and the resulting perplexity, in a setting where the activation stays in brain floating-point 16 (BF16) and only the weights are quantized to a low-precision format.

### 1.1. Reference model

- The reference model applies the rules of each specification over Python rationals (`Fraction`), so no floating-point rounding enters the computation.
- It computes both the rule that converts a low-precision code into BF16 and the multiplication and accumulation rules of the SK hynix accelerator-in-memory (AiM) compute unit, as listed below.
- In the table, `ExMy` denotes a floating-point format with x exponent bits and y mantissa bits, and `FP32` denotes 32-bit floating-point.

| Target | Specification | Computation rule |
|---|---|---|
| Microscaling (MX) formats (`MXINT8`, `MXFP8`, `MXFP6`, `MXFP4`) | OCP Microscaling Formats (MX) v1.0 | 32 elements form one block, and each block carries one shared power-of-two scale (`E8M0`). The scale exponent follows from the largest magnitude in the block and the largest normal value of the element format. Each element is rounded to the nearest value, with ties resolved toward the even value (round-to-nearest-even, RNE) |
| NVIDIA 4-bit floating-point (`NVFP4`) | NVIDIA NVFP4 | 16 elements form one block. Each block carries an `E4M3` scale, and the whole tensor carries one additional `FP32` scale. The elements are `E2M1` |
| 8-bit integer (`INT8`) | Symmetric per-tensor integer quantization | The whole tensor carries one `FP32` scale (the largest magnitude divided by 127), and each element is rounded to an integer in the range -128 to 127 |
| AiM compute unit | SK hynix AiM (ISSCC 2022) | 16 multipliers produce 16 BF16 products, and a four-stage adder tree aligns the 16 products to the largest exponent and adds them at a width of 23 bits. Two accumulators accumulate in turn, and each accumulation rounds to a 24 bit mantissa with RNE. The alignment width of 23 bits and the accumulation precision of 24 bits are set by this model |

- The large-scale experiments use separate implementations that apply the same rules faster: the GEMV error comes from a NumPy and OpenMP C implementation, and the perplexity comes from a graphics processing unit (GPU) kernel. This validation compares the NumPy and OpenMP C implementation against the reference model bit for bit.

## 2. Conditions

| Item | Condition |
|---|---|
| Model | Llama-3.1-8B |
| Formats | `BF16`, `INT8`, `MXINT8`, `MXFP8-E4M3`, `MXFP8-E5M2`, `MXFP6-E2M3`, `MXFP6-E3M2`, `MXFP4-E2M1`, and `NVFP4` (nine formats) |
| Quantization target | Only the projection weights are quantized to the target format, while the input activation stays in BF16 for every format |
| Computation paths | `bf16_converted` converts the low-precision weight code into BF16 and then multiplies and accumulates with the BF16 input in `FP32`, so it carries the format conversion error alone. `pim_mac` converts the weight into BF16 and then multiplies and accumulates with the BF16 input under the rules of the AiM compute unit, so it carries the format conversion error together with the alignment error and the rounding error of the compute unit |
| GEMV numerical error | The seven layer-0 projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) receive the activation of 16 WikiText-2 tokens. The relative L2 error is `norm(y - y_ref) / norm(y_ref) x 100` (%), where `y` is the GEMV result from the quantized weights and the BF16 input and `y_ref` is the result computed from the unquantized `FP32` input and weights |
| Perplexity | The whole WikiText-2 test set (2,048 token windows, 142 windows, 288,937 tokens). Across the 32 decoder layers, the format applies to the weights of the seven projections while the activations stay in BF16, and the embedding, the normalization, the attention score computation, and the output layer remain unquantized |
| Perplexity reference | A perplexity of `6.1895`, computed with BF16 weights and standard matrix multiplication |
| Perplexity increase (dPPL) | Per-format perplexity minus the reference value of `6.1895` |

## 3. Results

### 3.1. Agreement with the reference model

| Check | What it covers | Result |
|---|---|---|
| Specification checks of the reference model | Whether the output of the reference model equals the value in the specification: the largest normal value per format, the round trip of every finite code, nearest-value selection, saturation and overflow handling (`E4M3` up to 448, `E5M2` up to 57,344), the MX scale exponent formula, and the NVFP4 tensor scale | All checks pass |
| Format conversion | Six MX formats, `NVFP4`, and `INT8`. 256 random `FP32` values, including 0, -0, and large magnitudes, converted 50 times per format | 0 mismatches out of 400 |
| Multiplication and accumulation of the AiM compute unit | Seven element formats across lengths 32, 128, 256, and 1,024 (700 cases), 200 BF16 boundary cases (the 23 bit alignment boundary, cancellation between values of opposite sign, and exponent differences above 64), and 120 matrix multiplication outputs | 0 mismatches out of 1,020 |
| Real Llama tile | The 2,048 weights of layer-0 `q_proj` converted to `INT8`, the 128 BF16 activation elements, and the 16 outputs of the AiM compute unit | 0 mismatches out of 2,192 |

- A mismatch is a case in which the result of the NumPy and OpenMP C implementation differs from the reference model in any bit.

### 3.2. Relative L2 error of the GEMV runs

<table>
<tr>
<td><img src="results/fig_v4_gemv_err_8bit.png" width="400"></td>
<td><img src="results/fig_v4_gemv_err_sub8.png" width="400"></td>
</tr>
</table>

- The figures show the mean relative L2 error over the seven projections per format and per computation path. The left figure covers `BF16` and the four 8-bit formats, and the right one covers `BF16` and the four 6-bit and 4-bit formats.

| Format | Mean (%) | Minimum (%), projection | Maximum (%), projection |
|---|---:|---|---|
| `BF16` | 0.1025 | 0.0528, `q_proj` | 0.1514, `v_proj` |
| `INT8` | 0.7777 | 0.2088, `q_proj` | 1.9860, `v_proj` |
| `MXINT8` | 0.6301 | 0.1766, `q_proj` | 1.5960, `v_proj` |
| `MXFP8-E4M3` | 2.2056 | 1.4176, `q_proj` | 3.0578, `down_proj` |
| `MXFP8-E5M2` | 3.7678 | 2.1178, `q_proj` | 5.1818, `down_proj` |
| `MXFP6-E2M3` | 2.1146 | 0.9234, `q_proj` | 3.7233, `v_proj` |
| `MXFP6-E3M2` | 3.7676 | 2.1178, `q_proj` | 5.1822, `down_proj` |
| `MXFP4-E2M1` | 9.1495 | 5.7401, `q_proj` | 14.8540, `v_proj` |
| `NVFP4` | 5.5609 | 1.6668, `q_proj` | 11.9853, `v_proj` |

- The values are identical for `bf16_converted` and `pim_mac`: all 63 entries, seven projections across nine formats, agree to four decimal places (`v4_gemv_l2_error.csv`).

### 3.3. Perplexity

<table>
<tr>
<td><img src="results/fig_v4_ppl_8bit.png" width="400"></td>
<td><img src="results/fig_v4_ppl_sub8.png" width="400"></td>
</tr>
</table>

- The figures show the WikiText-2 perplexity per format and per computation path. The dashed line marks the reference value of `6.1895`. The left figure covers `BF16` and the four 8-bit formats, and the right one covers `BF16` and the four 6-bit and 4-bit formats.

| Format | `bf16_converted` | `pim_mac` | dPPL (`pim_mac`) |
|---|---:|---:|---:|
| `BF16` | 6.1896 | 6.1896 | 0.0002 |
| `INT8` | 6.1954 | 6.1955 | 0.0061 |
| `MXINT8` | 6.1945 | 6.1945 | 0.0050 |
| `MXFP8-E4M3` | 6.2416 | 6.2416 | 0.0522 |
| `MXFP8-E5M2` | 6.3071 | 6.3072 | 0.1177 |
| `MXFP6-E2M3` | 6.2306 | 6.2306 | 0.0411 |
| `MXFP6-E3M2` | 6.3076 | 6.3075 | 0.1180 |
| `MXFP4-E2M1` | 6.9560 | 6.9563 | 0.7668 |
| `NVFP4` | 6.5630 | 6.5629 | 0.3735 |

## 4. Analysis

- The NumPy and OpenMP C implementation matches the reference model bit for bit across 400 format conversion cases, 1,020 multiplication and accumulation cases of the AiM compute unit, and 2,192 cases on the real Llama tile. The reference model passes every check of the largest value, the rounding, the saturation, the overflow, and the scale rule of the format specifications.
- The relative L2 error of the GEMV runs agrees between `bf16_converted` and `pim_mac` in all 63 entries to four decimal places. The perplexity difference stays at or below `0.0003` for every format, with the largest case being `6.9560` against `6.9563` on `MXFP4-E2M1`. The alignment and the rounding of the AiM compute unit therefore move the GEMV error by less than `0.0001` percentage points and the perplexity by at most `0.0003`, which places the numerical error in the weight quantization.
- Among the 8-bit formats, `MXINT8` (GEMV `0.6301%`, dPPL `0.0050`) and `INT8` (GEMV `0.7777%`, dPPL `0.0061`) both stay below a dPPL of `0.01`. `INT8` uses one scale for the whole tensor, whereas `MXINT8` places a block scale on every 32 elements and therefore yields a smaller error.
- The MX floating-point formats split by mantissa bitwidth. With a 3 bit mantissa, `MXFP6-E2M3` and `MXFP8-E4M3` reach GEMV errors of `2.11%` and `2.21%` and dPPL values of `0.0411` and `0.0522`. With a 2 bit mantissa, `MXFP6-E3M2` and `MXFP8-E5M2` reach GEMV errors of `3.77%` and `3.77%` and dPPL values of `0.1180` and `0.1177`.
- Among the 4-bit formats, `NVFP4` lowers the GEMV error from `9.15%` to `5.56%` and the dPPL from `0.7668` to `0.3735` against `MXFP4-E2M1`. `NVFP4` uses a block size of 16, half that of `MXFP4-E2M1`, and combines a block scale (`E4M3`) with a tensor scale (`FP32`).
- With the activation kept in BF16, the ordering of the nine formats by GEMV error matches their ordering by dPPL. `MXFP6-E3M2` and `MXFP8-E5M2` sit at the same level, near a mean GEMV error of `3.77%` and a dPPL of `0.118`.
- Per projection, `q_proj` carries the smallest error in every format. `MXFP8-E4M3`, `MXFP8-E5M2`, and `MXFP6-E3M2` carry their largest error in `down_proj`, and the remaining six formats carry theirs in `v_proj`.
