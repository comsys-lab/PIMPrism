# Quest Simulation Validation

## Contents

- `run.py` builds the `09_Quest` kernel for the three memory standards (`LPDDR5-AiM`, `HBM3-AiM`, `GDDR6-AiM`), generates the host trace, converts it into a packet trace, runs the simulation over a `Frontend.gap` sweep (`0, 1, 2, 4, 8`), compares the result against the analytical model, and writes the summary CSV files and the figures.
- `runs/` holds, per device, an isolated include directory (`inc_<device>/`), the compiled kernel (`quest_trace`), `host.trace`, `packet.trace`, `kernel.report`, and `sim_gap*.out`.
- `results/` holds the summary CSV files (`v1_quest_summary.csv`, `v1_quest_passes.csv`, `v1_quest_gap_sweep.csv`, `v1_quest_dense_cmp.csv`) and the figures (`fig_v1_quest_norm_cycles.png`, `fig_v1_quest_cmd_counts.png`).
- `RESULT.md` records the purpose, conditions, results, and analysis of the validation.

## Inputs

- Reference implementation and configuration files: `pim_trace_sim/tools/09_Quest.c`, `pim_trace_sim/tools/vector_search.c`, `pim_trace_sim/tests/baseline/vs_*.09_Quest.base.stats`, `common/configs/{lpddr5,hbm3,gddr6}_aim_e16.yaml`, `common/configs/ndp_pim_{lpddr5,hbm3,gddr6}_aim.yaml`

## Running

```bash
python3 experiments_quest/v1_simulation/run.py
```
