# Numeric Format Emulation Validation

## Contents

- `run.py` checks the fast computation path (`torch_codec.py`, `torch_aim_mac.py`) for bit equality, computes the relative L2 error per format for the seven Layer-0 projection GEMV runs of Llama-3.1-8B (weights quantized, activations kept in BF16), aggregates the WikiText-2 perplexity, and writes the summary CSV files and the figures.
- `runs/` holds the log of `run_checks.sh` (`run_checks.log`) and the perplexity results over all GPU windows (`final_ppl_results.json`).
- `results/` holds the summary CSV files (`v4_gemv_l2_error.csv`, `v4_gemv_summary.csv`, `v4_perplexity.csv`) and the figures (`fig_v4_gemv_err_8bit.png`, `fig_v4_gemv_err_sub8.png`, `fig_v4_ppl_8bit.png`, `fig_v4_ppl_sub8.png`).
- `RESULT.md` records the purpose, the reference model, the conditions, the results, and the analysis of the validation.

## Inputs

- Emulator and check scripts: `emulation/pim_arith/{aim_mac.py,mx_codec.py,assumption_c.py,torch_codec.py,torch_aim_mac.py,aim_mac_fast.c,export_model_tiles.py,run_checks.sh,test_torch_aim_mac.py}`
- Model and evaluation data: `$PIMPRISM_MODEL_DIR`, `$PIMPRISM_CORPUS_TEXT`
- Perplexity evaluation environment: four `NVIDIA RTX PRO 4000 Blackwell` GPUs (`142 windows`, `288,937 tokens`, `layers 0..31`, activations kept in BF16)

## Running

```bash
PIMPRISM_PYTHON=<venv>/bin/python python3 experiments_llm/v4_format_emulation/run.py
```
