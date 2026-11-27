# Quest Sparse Attention Validation on the PIM Simulator and Emulator

## 1. Purpose

This directory holds the purpose, contents, key results, and usage of the two Quest sparse attention validations (`09_Quest`) that run on the PIMPrism simulator and the numeric format emulator.

---

## 2. Contents

| Path | What it validates | Documents and scripts |
|---|---|---|
| `common/` | Shared workload parameters (`dim 128`, page size `16`, `4,096` pages, `Top-16` passes), plot style, and YAML configuration | `workload.py`, `plot_style.py`, `configs/` |
| `v1_simulation/` | 1. Simulation of `09_Quest` on `LPDDR5-AiM`, `HBM3-AiM`, and `GDDR6-AiM` | [`README.md`](v1_simulation/README.md), [`RESULT.md`](v1_simulation/RESULT.md), [`run.py`](v1_simulation/run.py) |
| `v2_format_emulation/` | 2. Quest attention error, WikiText-2 perplexity, and passkey retrieval under numeric format emulation | [`README.md`](v2_format_emulation/README.md), [`RESULT.md`](v2_format_emulation/RESULT.md), [`run.py`](v2_format_emulation/run.py), [`quest_llm_eval.py`](v2_format_emulation/quest_llm_eval.py) |

---

## 3. Results

| Validation | Target and reference | Key result |
|---|---|---|
| 1. `v1_simulation` | `09_Quest` (`Top-16`, `dim 128`, page `16`, `65,536` KV tokens) on `LPDDR5-AiM`, `HBM3-AiM`, and `GDDR6-AiM`, PIMPrism against the analytical model | On all three DRAM standards, the issue counts of `COPY_BKGB` (`1,280`), `MAC_ABK` (`16,384`), `RD_MAC` (`1,792`), and `REFab` (`36`, `44`, `35`) differ by **0**. The total execution cycle error is **0.149%** on `LPDDR5-AiM` (`114,308` against `114,479`), **0.066%** on `HBM3-AiM` (`140,049` against `140,141`), and **0.195%** on `GDDR6-AiM` (`119,576` against `119,810`). Against dense attention (`131,072` `MAC_ABK`), the `MAC_ABK` count drops by **87.50%**, and by **93.75%** if scoring is excluded and only the attention is counted |
| 2. `v2_format_emulation` | Llama2-7B (`4,096` tokens) and Llama-3.1-8B (`4,096` and `8,192` tokens), budgets `{16, 32, 64}`, nine formats (`BF16`, `INT8`, `MXINT8`, `MXFP8/6/4`, `NVFP4`) against the `Dense (BF16)` and `Fraction` references | `Fraction` parity holds in **153 of 153** cases with 0 mismatches. The relative L2 error of the Layer-0 attention output ranges **0.48% to 6.79%** on `L27` and **0.97% to 5.96%** on `L31`. The normalized WikiText-2 perplexity ranges `1.00` to `1.04` (`L27 4K`, `L31 8K`) and `1.00` to `1.03` (`L31 4K`). Passkey retrieval reaches **100%** (`25/25`) under every condition |

---

## 4. Running

```bash
# 1. Quest simulation validation (--recompute-only or --plot-only rebuilds the CSV files or the figures alone)
python3 experiments_quest/v1_simulation/run.py

# 2. Quest numeric format emulation validation (parity checks plus the CSV files and figures from the recorded results)
PIMPRISM_PYTHON=<venv>/bin/python python3 experiments_quest/v2_format_emulation/run.py
```
