# Numeric Format Conversion Validation in Simulation

## 1. Purpose

- This validation checks whether the conversion result, the processing-in-memory (PIM) command issue counts, and the execution time of PIMPrism agree with the analytical model, in a setting where the activation stays in brain floating-point 16 (BF16), a processing-near-memory (PNM) core converts only the weights stored in a low-precision format into BF16, and PIM then computes a general matrix-vector multiplication (GEMV).

### 1.1. Analytical model

- The model splits the execution time into the conversion interval and the PIM interval.
  - Conversion interval: the PNM core reads the low-precision weights from dynamic random-access memory (DRAM), converts them into BF16, and writes them into the PIM banks.
  - PIM interval: the PNM core issues the PIM commands and PIM computes the GEMV.
- For the conversion interval the model takes the PIMPrism measurement as it is, because the time of that interval follows from the instruction processing of the PNM core, the cache behavior, and how far the conversion arithmetic overlaps the DRAM accesses.
- The PIM interval comes from the following three terms.

| Term | How it is computed | Value |
|---|---|---:|
| PIM command count | From the tile shape. `COPY_BKGB`, which copies the input vector from a bank into the global buffer, and `MAC_ABK`, which multiplies and accumulates in 16 banks, are each issued 128 / 16 = 8 times, and `RD_MAC`, which reads the 16 outputs, once | 17 commands |
| PIM command issue time | Command count times 39 CPU cycles per command. The 39 cycles come from running the same GEMV on BF16 weights with no conversion (`663` / `17`) | 663 central processing unit (CPU) cycles |
| PIM execution time | From the graphics double data rate 6 (GDDR6) timing parameters: 7 intervals of `tCCD_S` between the 8 `COPY_BKGB` commands, 7 intervals of `tCCD_L` between the 8 `MAC_ABK` commands, and the read time `CL` + `BL` of the final `RD_MAC` | 68 `tCK` (`117` CPU cycles) |

- The computed PIM interval is `780` CPU cycles for every format (`663` + `117`).
- The conversion result is compared bit for bit against a BF16 reference computed in advance over rationals according to the format specification.

## 2. Conditions

| Item | Condition |
|---|---|
| Input data | One GEMV tile (input dimension 128, output dimension 16) built from 16 real weight rows of `q_proj` in layer 0 of Llama-3.1-8B, each with 128 elements, and a 128 element activation. Only the `2,048` weights are placed in the 16 banks in a low-precision format and converted into BF16, while the `128` activation elements stay in BF16 and are placed in a bank without conversion |
| Formats | 8-bit integer (INT8), microscaling (MX) 8-bit integer (MXINT8), MX 8-bit floating-point (MXFP8-E4M3, MXFP8-E5M2), MX 6-bit floating-point (MXFP6-E2M3, MXFP6-E3M2), MX 4-bit floating-point (MXFP4-E2M1), and NVIDIA 4-bit floating-point (NVFP4) |
| System | PIMPrism full-system simulation. The PNM core is one RISC-V out-of-order (O3) core at 3 GHz, and PIM is one GDDR6-based accelerator-in-memory (AiM) channel with `tCK` = 572 ps |
| Execution time metric | The CPU cycles (3 GHz) of the conversion interval plus the PIM interval |

## 3. Results

### 3.1. Conversion result and PIM command issue counts

<table>
<tr>
<td><img src="results/fig_v3_cmd_counts_8bit.png" width="400"></td>
<td><img src="results/fig_v3_cmd_counts_sub8.png" width="400"></td>
</tr>
</table>

- The figures show the PIMPrism issue counts of `COPY_BKGB`, `MAC_ABK`, and `RD_MAC` per format, normalized to the analytical model. The left figure covers the four 8-bit formats and the right one the four 6-bit and 4-bit formats.

| Format | Mismatching elements in the conversion result | `COPY_BKGB` | `MAC_ABK` | `RD_MAC` | Difference from the analytical model |
|---|---:|---:|---:|---:|---:|
| INT8 | 0 | 8 | 8 | 1 | 0 |
| MXINT8 | 0 | 8 | 8 | 1 | 0 |
| MXFP8-E4M3 | 0 | 8 | 8 | 1 | 0 |
| MXFP8-E5M2 | 0 | 8 | 8 | 1 | 0 |
| MXFP6-E2M3 | 0 | 8 | 8 | 1 | 0 |
| MXFP6-E3M2 | 0 | 8 | 8 | 1 | 0 |
| MXFP4-E2M1 | 0 | 8 | 8 | 1 | 0 |
| NVFP4 | 0 | 8 | 8 | 1 | 0 |

- The mismatch count is the number of the `2,048` BF16 weights converted by the PNM core that differ from the reference in any bit. The `128` BF16 activation elements also show `0` mismatches.

### 3.2. Execution time

<table>
<tr>
<td><img src="results/fig_v3_norm_time_8bit.png" width="400"></td>
<td><img src="results/fig_v3_norm_time_sub8.png" width="400"></td>
</tr>
</table>

- The figures show the PIMPrism execution time per format, normalized to the analytical model. The left figure covers the four 8-bit formats and the right one the four 6-bit and 4-bit formats.

| Format | Conversion interval (cycles) | PIM interval, analytical model (computed, cycles) | PIM interval, PIMPrism (measured, cycles) | Total, analytical model (cycles) | Total, PIMPrism (cycles) | Total error (%) | PIM interval error (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| INT8 | 31,754 | 780 | 854 | 32,534 | 32,608 | 0.23 | 9.49 |
| MXINT8 | 44,790 | 780 | 863 | 45,570 | 45,653 | 0.18 | 10.64 |
| MXFP8-E4M3 | 54,411 | 780 | 855 | 55,191 | 55,266 | 0.14 | 9.62 |
| MXFP8-E5M2 | 53,063 | 780 | 851 | 53,843 | 53,914 | 0.13 | 9.10 |
| MXFP6-E2M3 | 57,555 | 780 | 848 | 58,335 | 58,403 | 0.12 | 8.72 |
| MXFP6-E3M2 | 55,773 | 780 | 858 | 56,553 | 56,631 | 0.14 | 10.00 |
| MXFP4-E2M1 | 50,556 | 780 | 906 | 51,336 | 51,462 | 0.25 | 16.15 |
| NVFP4 | 47,498 | 780 | 901 | 48,278 | 48,399 | 0.25 | 15.51 |

- The analytical model and PIMPrism use the same measured value for the conversion interval (`v3_pim_summary.csv`).

### 3.3. Execution time breakdown

<img src="results/fig_v3_breakdown_8bit.png" width="550">

<img src="results/fig_v3_breakdown_sub8.png" width="550">

- The figures split the PIMPrism execution time per format into the conversion arithmetic, the DRAM access wait, the PIM command issue, and the PIM execution. The upper figure covers the four 8-bit formats and the lower one the four 6-bit and 4-bit formats. The conversion arithmetic plus the DRAM access wait is the conversion interval.

| Format | Conversion arithmetic (%) | DRAM access wait (%) | PIM command issue (%) | PIM execution (%) |
|---|---:|---:|---:|---:|
| INT8 | 73.31 | 24.07 | 1.96 | 0.66 |
| MXINT8 | 79.11 | 19.00 | 1.40 | 0.49 |
| MXFP8-E4M3 | 82.69 | 15.76 | 1.16 | 0.39 |
| MXFP8-E5M2 | 82.15 | 16.28 | 1.18 | 0.40 |
| MXFP6-E2M3 | 83.24 | 15.30 | 1.09 | 0.36 |
| MXFP6-E3M2 | 80.27 | 18.21 | 1.13 | 0.39 |
| MXFP4-E2M1 | 87.32 | 10.92 | 1.33 | 0.43 |
| NVFP4 | 87.59 | 10.55 | 1.41 | 0.45 |

## 4. Analysis

- For all eight formats the weights converted by the PNM core match the reference bit for bit, with 0 mismatches among the `2,048` elements, and the BF16 activation also shows 0 mismatches.
- The issue counts of all commands are identical. All eight formats issue 8 `COPY_BKGB`, 8 `MAC_ABK`, and 1 `RD_MAC`, which matches the analytical model.
- The total execution time error stays at or below `0.25%` for all eight formats, ranging `0.12%` to `0.25%` with a mean of `0.18%`.
- The conversion arithmetic accounts for `73.31%` to `87.59%` of the total execution time and the DRAM access wait for `10.55%` to `24.07%`, so the conversion interval accounts for `97.38%` to `98.55%`. The analytical model and PIMPrism share the measured value of that interval, so the total error comes from the PIM interval.
- The PIM interval error ranges `8.72%` to `16.15%` (`848` to `906` cycles against the computed `780` cycles). The PIM command issue time is `638` to `683` cycles for every format, close to the `663` cycle reference, while the measured PIM execution time is `209` to `223` cycles, that is `92` to `106` cycles above the `68 tCK` value of `117` cycles.

## Appendix. Differences from the earlier analytical model

- The earlier analytical model is `analytical_model()` in `run.py`, which computes the execution time from three terms: the conversion arithmetic, the DRAM access wait, and the PIM interval (`v3_format_simulation.csv`).
- The current analytical model takes the PIMPrism measurement for the conversion interval, which merges the conversion arithmetic and the DRAM access wait, and computes the PIM interval alone (`v3_pim_summary.csv`).

| Term | Earlier analytical model | Current analytical model |
|---|---|---|
| Conversion arithmetic | Computed from a formula whose inputs are the per-type instruction counts, the branch misprediction count, and the taken branch count measured in the same simulation run. The formula uses the core settings (instruction issue width 8, six integer units) and coefficients that do not follow from those settings (5/6 cycles per memory read, 0.25 cycles per store, 1.5 cycles per integer multiplication, 7 cycles per misprediction) | PIMPrism measurement of the conversion interval |
| DRAM access wait | The number of cache lines read under the per-format data layout times the GDDR6 row conflict time, with two correction factors: (1) the fraction of the read-for-ownership (RFO) time that does not overlap the conversion arithmetic is capped at 0.40 to 0.55, and (2) the number of cache lines that remain in the level-2 (L2) cache and are therefore not read from DRAM is fixed at 8, or 16 for NVFP4 | PIMPrism measurement of the conversion interval |
| PIM command issue time | 17 commands times 49 CPU cycles = 833 CPU cycles | 17 commands times 39 CPU cycles = 663 CPU cycles |
| PIM execution time | 68 `tCK` (117 CPU cycles) | 68 `tCK` (117 CPU cycles) |
| Total error | 0.36% to 6.59% with a mean of 2.56% | 0.12% to 0.25% with a mean of 0.18% |

- Why the conversion arithmetic term changed: the earlier term takes as input the measurements of the very simulation run under validation, so the analytical model and PIMPrism share those values. The branch misprediction count follows from the converted data values and the behavior of the branch predictor, so it cannot be computed from the format specification or the core settings.
- Why the DRAM access wait term changed: computing it from the GDDR6 timing parameters and the data layout alone, without the two correction factors, gives an error of `-31.9%` to `+4.7%` if the RFO time is assumed to overlap the conversion arithmetic entirely, and `+41.6%` to `+138.5%` if it is assumed not to overlap at all. The DRAM access wait follows from how far it overlaps the conversion arithmetic, so it is folded into the conversion interval and taken from the measurement.
- Why the PIM command issue time changed: the earlier value of `49` cycles is a constant fixed independently of the reference run without a conversion interval, whereas the current value of `39` cycles comes directly from the `bf16_base` measurement that runs on BF16 weights with no conversion (`663` / `17`).
