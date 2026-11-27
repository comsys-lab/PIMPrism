# Cross-validation against CENT on GDDR6-AiM

## Contents

- `run.py` generates the CENT trace, converts it for the PIMPrism CENT mode, runs CENT and PIMPrism, and writes the result CSV files and the figures.
- `runs/` holds the CENT output (`*_cent.out`), the PIMPrism output (`*_pimprism.out`), and the converted traces (`traces/`).
- `results/` holds the summary CSV files (`v1_cycles.csv`, `v1_commands.csv`) and the figures (`fig_v1_norm_core_cycles.png`, `fig_v1_cmd_counts.png`).
- `RESULT.md` records the purpose, conditions, results, and analysis of the validation.

## Inputs

- Trace generation and conversion: `common/cent_trace/gen_and_translate.py`
- Configuration files: `common/configs/gddr6_aim_e16.yaml`, `$PIMPRISM_CENT_DIR/aim_simulator/test/example.yaml`

## Running

```bash
python3 experiments_llm/v1_cent_gddr6/run.py
```
