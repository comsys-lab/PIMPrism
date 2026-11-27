# HNSW Format Emulation Validation

## Contents

- `run.py` checks the nine formats for bit equality between the fast computation path (`torch_codec.py`, `torch_aim_mac.py`) and the exact rational path (`Fraction`), runs `emulation/pim_arith/hnsw_eval.py` over nine formats and seven search widths, locates the saturation point, aggregates the relative error of a single distance, and writes the summary CSV files and the figures.
- `runs/` holds the log of `run_checks.sh` and `test_torch_aim_mac.py` (`run_checks.log`) and the full HNSW search results (`hnsw_results.json`).
- `results/` holds the summary CSV files (`v2_hnsw_recall_sweep.csv`, `v2_hnsw_saturation.csv`, `v2_hnsw_dist_error.csv`) and the figures (`fig_v2_hnsw_recall_curve_k10.png`, `fig_v2_hnsw_recall_curve_k1.png`, `fig_v2_hnsw_dist_err_8bit.png`, `fig_v2_hnsw_dist_err_sub8.png`).
- `RESULT.md` records the purpose, conditions, results, analysis, and the description of the numeric format computation model.

## Inputs

- Emulator and check scripts: `emulation/pim_arith/{hnsw_eval.py,aim_mac.py,mx_codec.py,assumption_c.py,distance.py,torch_codec.py,torch_aim_mac.py,aim_mac_fast.c,run_checks.sh,test_torch_aim_mac.py}`
- Data: `bigann_base.bvecs` and `bigann_learn.bvecs` of the BIGANN dataset (`N = 10,000`, `Q = 100`, `dim = 128`). The converted subset used by the evaluation is in `emulation/pim_arith/data_hnsw/`

## Running

```bash
PIMPRISM_PYTHON=<venv>/bin/python python3 experiments_hnsw/v2_format_emulation/run.py
```
