# GDDR6-AiM, LPDDR5-AiM, and HBM3-AiM Validation

## 1. Purpose

- This validation checks whether the GDDR6-AiM, LPDDR5-AiM, and HBM3-AiM models of PIMPrism agree with the analytical model on the execution time and the processing-in-memory (PIM) command issue counts of general matrix-vector multiplication (GEMV).

### 1.1. Analytical model

- The analytical model computes the command issue counts and the execution cycles of one PIM unit from the GEMV shape and the per-standard timing parameters alone. It uses no measured value from the simulation.
- A PIM unit consists of 16 banks and one global buffer. In the formulas below, the output dimension is the GEMV output dimension divided by the number of units, that is, the number of outputs one unit computes.

| Command | What it does | How the issue count is computed |
|---|---|---|
| `MAC_ABK` | The 16 banks multiply the weights by the input in the global buffer and accumulate the products | Output dimension times input dimension divided by 256. One `MAC_ABK` performs 256 multiply-accumulate operations, 16 elements in each of the 16 banks |
| `COPY_BKGB` | Copies 16 input elements from a bank into the global buffer | If the input dimension exceeds 1,024, the count equals that of `MAC_ABK`, because the input is copied again for every 16 outputs. If the input dimension is 1,024 or less, the count is the input dimension divided by 16 per input vector, because one copy is reused for all outputs |
| `RD_MAC` | Reads 16 outputs | Output dimension divided by 16 |
| `REFab` | Refreshes every bank (all-bank refresh) | Total execution cycles divided by the refresh interval (`tREFI`). For HBM3-AiM, the counts of the two pseudo channels in one channel are summed |

- The execution cycles are the sum of the following times.
  - The spacing between consecutive commands within the same row: `tCCD_L`, or 2 cycles if `tCCD_L` is smaller than 2.
  - The time to switch rows: closing the current row and opening the new one (`tRTP` + `tRP` + `tRCD`). If the input dimension exceeds 1,024, the model switches to the row holding the input for every 1,024 input elements, issues 64 `COPY_BKGB` commands, switches to the row holding the weights, and issues 64 `MAC_ABK` commands. If the input dimension is 1,024 or less, the model issues the `COPY_BKGB` commands of one input vector back to back and then opens the weight rows in turn while issuing `MAC_ABK`.
  - The read time of the last `RD_MAC`. Intermediate `RD_MAC` commands are issued while the next row opens and therefore add no time.
  - The refresh time: per refresh, the time to close a row, refresh, and open a row (`tRP` + `tRFC` + `tRCD`). Adding the refresh time raises the total execution cycles, so the model recomputes the refresh count from the updated cycle count and iterates.

## 2. Conditions

| Item | Condition |
|---|---|
| Model | Llama2-7B and Llama-3.1-8B. Llama-3.1-8B shares the hidden dimension (4,096), the feed-forward network (FFN) dimension (14,336), and the head counts (32 query heads, 8 key and value heads) with Llama 3 8B, so the GEMV matrix shapes are identical |
| Workload | The nine GEMV runs that make up one decoder layer of the batch-1 decode step, at input lengths of 1,024 and 2,048 tokens |
| Additional workload | The existing GEMV test kernel (`02_GEMV`, input dimension 128, output dimension 1,024, batch 4) |
| PIM unit | 16 banks and one global buffer. One channel is one PIM unit on GDDR6-AiM and LPDDR5-AiM, and one pseudo channel is one PIM unit on HBM3-AiM |
| PIM | GDDR6-AiM (16 units, `tCK` = 0.5 ns), LPDDR5-AiM (16 units, `tCK` = 1.25 ns), HBM3-AiM (16 channels times 2 pseudo channels = 32 units, `tCK` = 0.625 ns) |
| Execution scheme | The GEMV output dimension is divided by the number of units and one unit's share is run. Every unit receives the same command at the same time, so the execution time of one unit equals the execution time of the whole GEMV |
| GEMV scheme | The input vector is copied from a bank into the global buffer (`COPY_BKGB`), the 16 banks multiply and accumulate (`MAC_ABK`), and the 16 outputs, one per bank, are read (`RD_MAC`). If the input dimension exceeds 1,024, the input vector is copied again in 1,024 element chunks for every 16 outputs; otherwise one copy is reused for all outputs |
| Refresh | Performed (all-bank refresh, `REFab`) |
| Reference | The analytical model, which computes the command issue counts and the execution cycles of one unit from the GEMV shape and the per-standard timing parameters |
| Execution time metric | Total execution cycles at the memory clock (`tCK`) of each standard |

| GEMV | Llama2-7B (output dimension x input dimension) | Llama-3.1-8B (output dimension x input dimension) |
|---|---|---|
| query projection (`q_proj`) | 4,096 x 4,096 | 4,096 x 4,096 |
| key projection (`k_proj`) | 4,096 x 4,096 | 1,024 x 4,096 |
| value projection (`v_proj`) | 4,096 x 4,096 | 1,024 x 4,096 |
| output projection (`o_proj`) | 4,096 x 4,096 | 4,096 x 4,096 |
| FFN gate projection (`gate_proj`) | 11,008 x 4,096 | 14,336 x 4,096 |
| FFN up projection (`up_proj`) | 11,008 x 4,096 | 14,336 x 4,096 |
| FFN down projection (`down_proj`) | 4,096 x 11,008 | 4,096 x 14,336 |
| attention score | input length (1,024 or 2,048) x 128, 32 query heads, 32 key heads | input length (1,024 or 2,048) x 128, 32 query heads, 8 key heads |
| attention output | 128 x input length (1,024 or 2,048), 32 query heads, 32 value heads | 128 x input length (1,024 or 2,048), 32 query heads, 8 value heads |

- The following dimensions are padded with zero weights before the run.
  - The input dimension of `down_proj` in Llama2-7B, from 11,008 to 11,264, so that an input dimension above 1,024 is processed in units of 1,024.
  - The output dimensions of `gate_proj` and `up_proj` in Llama2-7B on HBM3-AiM, from 11,008 to 11,264, so that the 32 units split the outputs in groups of 16.
  - The output dimension of the attention output, from 128 to 256 on 16 units and to 512 on 32 units, so that each unit takes 16 outputs.

## 3. Results

### 3.1. Existing GEMV test kernel

| PIM | Analytical model (cycles) | PIMPrism (cycles) | Error (%) | `COPY_BKGB` | `MAC_ABK` | `RD_MAC` | `REFab` |
|---|---:|---:|---:|---:|---:|---:|---:|
| GDDR6-AiM | 33,850 | 33,764 | 0.25 | 128 | 8,192 | 1,024 | 10 |
| LPDDR5-AiM | 43,007 | 43,021 | 0.03 | 128 | 8,192 | 1,024 | 13 |
| HBM3-AiM | 48,793 | 48,835 | 0.09 | 128 | 8,192 | 1,024 | 14 |

- The command issue counts are identical in the analytical model and in PIMPrism.

### 3.2. Execution time of the decoder layer GEMV runs

<table>
<tr>
<td><img src="results/fig_v2_norm_cycles_gddr6.png" width="400"></td>
<td><img src="results/fig_v2_norm_cycles_lpddr5.png" width="400"></td>
</tr>
<tr>
<td>GDDR6-AiM</td>
<td>LPDDR5-AiM</td>
</tr>
</table>

<img src="results/fig_v2_norm_cycles_hbm3.png" width="400">

- The figures show the sum of the PIMPrism execution cycles over the nine decoder layer GEMV runs per model and input length, normalized to the analytical model. The three figures correspond to GDDR6-AiM, LPDDR5-AiM, and HBM3-AiM in that order.

| PIM | Model | Input length | Analytical model (cycles) | PIMPrism (cycles) | Error (%) |
|---|---|---:|---:|---:|---:|
| GDDR6-AiM | Llama2-7B | 1,024 | 404,208 | 404,636 | 0.106 |
| GDDR6-AiM | Llama2-7B | 2,048 | 432,308 | 432,758 | 0.104 |
| GDDR6-AiM | Llama-3.1-8B | 1,024 | 434,140 | 434,502 | 0.083 |
| GDDR6-AiM | Llama-3.1-8B | 2,048 | 461,532 | 461,916 | 0.083 |
| LPDDR5-AiM | Llama2-7B | 1,024 | 525,227 | 525,010 | 0.041 |
| LPDDR5-AiM | Llama2-7B | 2,048 | 561,857 | 561,601 | 0.046 |
| LPDDR5-AiM | Llama-3.1-8B | 1,024 | 563,559 | 563,472 | 0.015 |
| LPDDR5-AiM | Llama-3.1-8B | 2,048 | 599,295 | 599,176 | 0.020 |
| HBM3-AiM | Llama2-7B | 1,024 | 304,759 | 304,494 | 0.087 |
| HBM3-AiM | Llama2-7B | 2,048 | 343,436 | 343,106 | 0.096 |
| HBM3-AiM | Llama-3.1-8B | 1,024 | 325,009 | 324,711 | 0.092 |
| HBM3-AiM | Llama-3.1-8B | 2,048 | 361,904 | 361,531 | 0.103 |

| GEMV | Error range (%) |
|---|---:|
| `q_proj`, `o_proj` | 0.076 to 0.184 |
| `k_proj`, `v_proj` | 0 to 0.378 |
| `gate_proj`, `up_proj` | 0.014 to 0.103 |
| `down_proj` | 0.014 to 0.101 |
| attention score | 0 to 0.942 |
| attention output | 0.052 to 0.893 |

- The per-GEMV error range covers the 12 conditions formed by three PIM standards, two models, and two input lengths.

### 3.3. PIM command issue counts

<table>
<tr>
<td><img src="results/fig_v2_cmd_counts_16u.png" width="400"></td>
<td><img src="results/fig_v2_cmd_counts_32u.png" width="400"></td>
</tr>
<tr>
<td>16 units (GDDR6-AiM, LPDDR5-AiM)</td>
<td>32 units (HBM3-AiM)</td>
</tr>
</table>

- The figures show the PIMPrism issue counts of `COPY_BKGB`, `MAC_ABK`, and `RD_MAC`, normalized to the analytical model.

| Units | Model | Input length | `COPY_BKGB` | `MAC_ABK` | `RD_MAC` | Difference from the analytical model |
|---|---|---:|---:|---:|---:|---:|
| 16 | Llama2-7B | 1,024 | 49,736 | 52,736 | 326 | 0 |
| 16 | Llama2-7B | 2,048 | 53,768 | 55,808 | 454 | 0 |
| 16 | Llama-3.1-8B | 1,024 | 53,536 | 56,320 | 328 | 0 |
| 16 | Llama-3.1-8B | 2,048 | 57,376 | 59,392 | 456 | 0 |
| 32 | Llama2-7B | 1,024 | 25,160 | 27,648 | 180 | 0 |
| 32 | Llama2-7B | 2,048 | 29,192 | 30,208 | 244 | 0 |
| 32 | Llama-3.1-8B | 1,024 | 26,912 | 29,184 | 180 | 0 |
| 32 | Llama-3.1-8B | 2,048 | 30,752 | 31,744 | 244 | 0 |

- The table reports the sum of the issue counts of one unit over the nine decoder layer GEMV runs.

## 4. Analysis

- The execution cycle error of the decoder layer GEMV runs stays below 0.11% under all 12 conditions: 0.083% to 0.106% on GDDR6-AiM, 0.015% to 0.046% on LPDDR5-AiM, and 0.087% to 0.103% on HBM3-AiM. The error of the existing GEMV test kernel ranges 0.03% to 0.25%.
- Across the 108 individual GEMV runs (nine shapes, two models, two input lengths, three PIM standards), the error ranges 0% to 0.942%. Every GEMV run above 10,000 execution cycles stays within 0.184%. All runs above 0.2% are the attention score, the attention output, and the `k_proj` and `v_proj` of Llama-3.1-8B on GDDR6-AiM, which run in fewer than 10,000 cycles, and the difference there is 10 to 78 cycles.
- The issue counts of all commands are identical. In the 108 GEMV runs and in the existing GEMV test kernel, the issue counts of `COPY_BKGB`, `MAC_ABK`, `RD_MAC`, and `REFab` match the analytical model.
- GDDR6-AiM and LPDDR5-AiM have the same number of units, so their `COPY_BKGB`, `MAC_ABK`, and `RD_MAC` counts are identical and only the execution cycles differ. Both stay within 0.11%, which shows that PIMPrism applies the per-standard timing parameters the same way the analytical model does.
- The GDDR6-AiM, LPDDR5-AiM, and HBM3-AiM models of PIMPrism therefore issue the same commands the same number of times as the analytical model on the decoder layer GEMV runs of Llama2-7B and Llama-3.1-8B, and their execution time agrees within 0.11%.
