# LPDDR5-AiM and HBM3-AiM Validation

## Contents

- `run.py` generates the `02_GEMV` kernel trace for the three memory standards (`GDDR6-AiM`, `LPDDR5-AiM`, `HBM3-AiM`), converts it into a packet trace, runs the trace-driven simulation (`AiMPacketTrace`, `Frontend.gap=0`), compares the result against the analytical model, and writes the summary CSV files and the figures.
- `runs/` holds, per standard, the host trace (`host.trace`), the packet trace (`packet.trace`), the simulation output (`sim.out`), and an isolated `include/` directory.
- `results/` holds the summary CSV files (`v2_baseline_02gemv.csv`, `v2_gemv_ops.csv`, `v2_decoder_summary.csv`) and the figures (`fig_v2_norm_cycles_gddr6.png`, `fig_v2_norm_cycles_lpddr5.png`, `fig_v2_norm_cycles_hbm3.png`, `fig_v2_cmd_counts_16u.png`, `fig_v2_cmd_counts_32u.png`).
- `RESULT.md` records the purpose, conditions, results, and analysis of the validation.

## Inputs

- Reference implementation and configuration files: `pim_trace_sim/tools/02_GEMV.c`, `pim_trace_sim/tests/evaluate_iceic_models.py`, `common/configs/ndp_pim_{gddr6,lpddr5,hbm3}_aim.yaml`

## Running

```bash
python3 experiments_llm/v2_lpddr5_hbm3/run.py
```
