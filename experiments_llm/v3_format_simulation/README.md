# Numeric Format Conversion Validation in Simulation

## Contents

- `run.py` builds the real Llama-3.1-8B weight tile (the activation stays in BF16 and only the 16 weight banks are converted to a low-precision format), builds the gem5 binary, runs PIMPrism on `1`, `32`, and `128` cores, compares the result against the analytical model, and writes the summary CSV files (`v3_pim_summary.csv`, `v3_format_simulation.csv`, `v3_multicore_breakdown.csv`) and the figures.
- `runs/` holds the built binaries (`bin/`), the fixtures (`fixture/`), and the gem5 output for `1 core` (`bf16_base/`, `p0_mxint8/` through `p7_int8/`), `32 cores` (`c32/`), and `128 cores` (`c128/`).
- `results/` holds the summary CSV files (`v3_pim_summary.csv`, `v3_format_simulation.csv`, `v3_multicore_breakdown.csv`) and the figures.
- `RESULT.md` records the purpose, the analytical model, the conditions, the results, and the analysis of the `1 core` validation, along with an appendix that compares the models.

## Inputs

- Weight extraction: `emulation/pim_arith/export_model_tiles.py` reads Layer 0 `q_proj` from `$PIMPRISM_MODEL_DIR`
- Simulator and microbenchmark: `gem5_aim/build/RISCV_RAMULATOR2/gem5.opt`, `configs/example/gem5_library/riscv-pim.py`, `workload/microbench/conversion/src/conversion.c`

## Running

```bash
python3 experiments_llm/v3_format_simulation/run.py
```
