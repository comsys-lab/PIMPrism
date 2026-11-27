# HNSW Vector Search Validation on the PIM Simulator and Emulator

## 1. Purpose

This directory holds the purpose, contents, key results, and usage of the two Hierarchical Navigable Small World (HNSW) vector search validations (`08_VecSearch`) that run on the PIMPrism simulator and the numeric format emulator.

---

## 2. Contents

| Path | What it validates | Documents and scripts |
|---|---|---|
| `common/` | Shared workload parameters (a 10,000 vector subset of `SIFT1M`, `dim 128`), plot style, and YAML configuration | `workload.py`, `plot_style.py`, `configs/` |
| `v1_simulation/` | 1. Simulation of nine `08_VecSearch` variants on `LPDDR5-AiM`, `HBM3-AiM`, and `GDDR6-AiM` | [`README.md`](v1_simulation/README.md), [`RESULT.md`](v1_simulation/RESULT.md), [`run.py`](v1_simulation/run.py) |
| `v2_format_emulation/` | 2. HNSW distance error and `Recall@K` accuracy under numeric format emulation | [`README.md`](v2_format_emulation/README.md), [`RESULT.md`](v2_format_emulation/RESULT.md), [`run.py`](v2_format_emulation/run.py) |

---

## 3. Results

| Validation | Target and reference | Key result |
|---|---|---|
| 1. `v1_simulation` | Nine `08_VecSearch` variants (`l0m0/1/2`, `l1m0/1/2`, `bfull`, `bcmp0`, `bcmp1`) across three DRAM standards (`LPDDR5-AiM`, `HBM3-AiM`, `GDDR6-AiM`), PIMPrism against the analytical model | Across the `24` runnable combinations (the `GDDR6-AiM` `l1m0`, `l1m1`, and `l1m2` variants exceed the memory capacity and do not fit), every command issue count differs by **0**. The cycle error, with the compute cycles and refresh (`REFab`) included, ranges **0.000% to 1.101%**: at most `1.101%` on `LPDDR5-AiM`, `0.469%` on `HBM3-AiM`, and `0.691%` on `GDDR6-AiM` |
| 2. `v2_format_emulation` | `SIFT1M` (`100` queries, `dim 128`), an `efSearch` sweep (`10..512`), `K ∈ {1, 10}`, nine formats (`BF16`, `INT8`, `MXINT8`, `MXFP8/6/4`, `NVFP4`) against the `Exact` and `Fraction` references | `Fraction` parity holds in **18 of 18** cases with 0 mismatches. At the saturation point, the relative distance error ranges **0.0950% to 10.8651%** (`BF16` `0.0950%`, `INT8` `0.1652%`, `MXINT8` `0.2703%`). `Recall@10` is `0.986` (`BF16`), `0.981` (`MXINT8`), `0.979` (`INT8`), `0.915` (`MXFP6-E2M3`), `0.834` (`NVFP4`), and `0.699` (`MXFP4-E2M1`) against `1.000` for `Exact`, and `Recall@1` is `0.990`, `0.960`, `0.980`, `0.850`, `0.680`, and `0.570`, respectively |

---

## 4. Running

```bash
# 1. HNSW simulation validation (--recompute-only or --plot-only rebuilds the CSV files or the figures alone)
python3 experiments_hnsw/v1_simulation/run.py

# 2. HNSW numeric format emulation validation
PIMPRISM_PYTHON=<venv>/bin/python python3 experiments_hnsw/v2_format_emulation/run.py
```
