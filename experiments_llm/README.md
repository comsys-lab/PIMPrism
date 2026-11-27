# LLM Validation on the PIM Simulator and Emulator

## 1. Purpose

This directory holds the purpose, contents, key results, and usage of the four large language model (LLM) validations that run on the PIMPrism simulator and the numeric format emulator.

---

## 2. Contents

| Path | What it validates | Documents and scripts |
|---|---|---|
| `common/` | Shared models (`Llama2-7B`, `Llama-3.1-8B`), general matrix-vector multiplication (GEMV) shapes, the CENT trace converter, and YAML configuration | `models.py`, `gemv_shapes.py`, `plot_style.py` |
| `v1_cent_gddr6/` | 1. Cross-validation against CENT on `GDDR6-AiM` | [`RESULT.md`](v1_cent_gddr6/RESULT.md), [`run.py`](v1_cent_gddr6/run.py) |
| `v2_lpddr5_hbm3/` | 2. GEMV validation on `GDDR6-AiM`, `LPDDR5-AiM`, and `HBM3-AiM` | [`RESULT.md`](v2_lpddr5_hbm3/RESULT.md), [`run.py`](v2_lpddr5_hbm3/run.py) |
| `v3_format_simulation/` | 3. Simulation of processing-near-memory (PNM) numeric format conversion | [`RESULT.md`](v3_format_simulation/RESULT.md), [`run.py`](v3_format_simulation/run.py) |
| `v4_format_emulation/` | 4. Numeric format emulation accuracy and perplexity | [`RESULT.md`](v4_format_emulation/RESULT.md), [`run.py`](v4_format_emulation/run.py) |

---

## 3. Results

| Validation | Target and reference | Key result |
|---|---|---|
| 1. `v1_cent_gddr6` | Llama2-7B and Llama-3.1-8B (`1,024` and `2,048` tokens) on `GDDR6-AiM` with 32 channels, PIMPrism in CENT mode against CENT | The execution cycle error is **0.35% to 0.82%** with the `TMOD` latency excluded and **0.32% to 0.72%** with it included. The issue counts of `MAC_ABK`, `WR_GB`, `EWMUL`, `RD_MAC`, `WR_BIAS`, and `TMOD` all differ by **0** |
| 2. `v2_lpddr5_hbm3` | Nine GEMV shapes of Llama2-7B and Llama-3.1-8B (`1,024` and `2,048` tokens) on `GDDR6-AiM`, `LPDDR5-AiM`, and `HBM3-AiM`, PIMPrism against the analytical model | The cycle error is **0.015% to 0.106%** across the 12 decoder layer conditions and **0% to 0.942%** across the 108 individual GEMV runs. The issue counts of `COPY_BKGB`, `MAC_ABK`, `RD_MAC`, and `REFab` all differ by **0** |
| 3. `v3_format_simulation` | A 128x16 `q_proj` tile of Llama-3.1-8B (2,048 weights converted, the activation kept in BF16), eight formats (`INT8`, `MXINT8`, `MXFP8/6/4`, `NVFP4`), PIMPrism on `1 core` against the analytical model | All **2,048** converted values match bit for bit. The issue counts of `COPY_BKGB`, `MAC_ABK`, and `RD_MAC` differ by **0** (`8`, `8`, `1`). The total execution cycle error is **0.12% to 0.25%**, with a mean of **0.18%**, while the error of the PIM interval alone ranges `8.72%` to `16.15%` |
| 4. `v4_format_emulation` | The seven Layer-0 projection GEMV runs of Llama-3.1-8B and the WikiText-2 test set (`142 windows`, `288,937 tokens`, `layers 0..31`, weights quantized and activations kept in BF16), nine formats | The mean Layer-0 L2 error ranges **0.1025% to 9.1495%** (`MXINT8` 0.6301%, `INT8` 0.7777%, `NVFP4` 5.5609%). The `pim_mac` path reaches a WikiText-2 perplexity of `6.1896` (`BF16`), `6.1945` (`MXINT8`), `6.1955` (`INT8`), `6.2416` (`MXFP8-E4M3`), and `6.5629` (`NVFP4`) against `6.1895` for the `BF16` baseline. The parity check reports **0 mismatches** |

---

## 4. Running

```bash
# 1. Cross-validation against CENT on GDDR6-AiM (--plot-only rebuilds the summary and figures alone)
python3 experiments_llm/v1_cent_gddr6/run.py

# 2. GEMV validation on LPDDR5-AiM and HBM3-AiM
python3 experiments_llm/v2_lpddr5_hbm3/run.py

# 3. Numeric format conversion in simulation
python3 experiments_llm/v3_format_simulation/run.py

# 4. Numeric format emulation
PIMPRISM_PYTHON=<venv>/bin/python python3 experiments_llm/v4_format_emulation/run.py
```
