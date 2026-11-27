# HNSW Simulation Validation

## Contents

- `run.py` builds the `08_VecSearch` kernel for the three memory standards (`LPDDR5-AiM`, `HBM3-AiM`, `GDDR6-AiM`) across six Hierarchical Navigable Small World (HNSW) index search variants (`l0m0`, `l0m1`, `l0m2`, `l1m0`, `l1m1`, `l1m2`) and three exhaustive search variants (`bfull`, `bcmp0`, `bcmp1`), generates the host trace, converts it into a packet trace, runs the simulation over a `Frontend.gap` sweep (`0, 1, 2, 4, 8`), compares the result against the analytical model, and writes the summary CSV files and the figures.
- `runs/` holds, per device, an isolated include directory (`inc_<device>/`), and per variant the compiled binary (`vecsearch_trace`), `host.trace`, `packet.trace`, `kernel.report`, and `sim_gap*.out`. The `l1m0`, `l1m1`, and `l1m2` variants on `GDDR6-AiM` carry a `layout_fits 0` record.
- `results/` holds the summary CSV files (`v1_hnsw_summary.csv`, `v1_hnsw_gap_sweep.csv`) and the figures (`fig_v1_hnsw_norm_cycles_{lpddr5,hbm3,gddr6}.png`, `fig_v1_hnsw_cmd_counts_expanded.png`, `fig_v1_hnsw_cmd_counts_diff.png`).
- `RESULT.md` records the purpose, conditions, results, and analysis of the validation.

## Inputs

- Reference implementation and configuration files: `pim_trace_sim/tools/08_VecSearch.c`, `pim_trace_sim/tools/vector_search.c`, `pim_trace_sim/tests/baseline/vs_*.08_VecSearch.*.stats`, `common/configs/{lpddr5,hbm3,gddr6}_aim_e16.yaml`, `common/configs/ndp_pim_{lpddr5,hbm3,gddr6}_aim.yaml`

## Running

```bash
python3 experiments_hnsw/v1_simulation/run.py
```
