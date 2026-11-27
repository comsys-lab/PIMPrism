# Quest Format Emulation Validation

## Contents

- `run.py` checks the nine formats for bit equality of the Quest page score (`q * c_p + |q| * r_p`) between the fast computation path (`torch_codec.py`, `torch_aim_mac.py`) and the exact rational path (`Fraction`) through `verify_parity`, aggregates the LLM evaluation results stored under `runs/`, and writes the CSV files and the figures.
- `quest_llm_eval.py` runs the emulator on a GPU server through `libaim_mac_cuda.so` and measures the relative L2 error of the Layer-0 attention output (`attn_error`), the sliding-window WikiText-2 perplexity (`ppl`), and the passkey retrieval accuracy (`passkey`).
- `runs/` holds `run_checks.log` and the GPU evaluation results in JSON (`attn_err_*.json`, `passkey_*.json`, `ppl/*.json`).
- `results/` holds the summary CSV files (`v2_quest_attn_error.csv`, `v2_quest_ppl.csv`, `v2_quest_passkey.csv`) and the figures (`fig_v2_quest_attn_err_*.png`, `fig_v2_quest_ppl_*.png`, `fig_v2_quest_passkey_*.png`).
- `RESULT.md` records the purpose, conditions, results, analysis, and the description of the numeric format computation model.

## Inputs

- Emulator and check scripts: `emulation/pim_arith/{quest_eval.py,workload_accuracy.py,aim_mac.py,mx_codec.py,assumption_c.py,torch_codec.py,torch_aim_mac.py,aim_mac_fast.c,run_checks.sh,test_torch_aim_mac.py}`
- Models and datasets: `NousResearch/Llama-2-7b-hf` (`L27`), `NousResearch/Meta-Llama-3.1-8B` (`L31`), the WikiText-2 test split (`test.txt`), and synthetic passkey retrieval prompts (`25 trials`)

## Running

```bash
# 1. Local Fraction parity check plus the CSV files and figures from the recorded results
PIMPRISM_PYTHON=<venv>/bin/python python3 experiments_quest/v2_format_emulation/run.py

# 2. Parity check alone
PIMPRISM_PYTHON=<venv>/bin/python python3 experiments_quest/v2_format_emulation/run.py --parity-only

# 3. Layer-0 attention error, WikiText-2 perplexity, and passkey retrieval on a GPU server
CUDA_VISIBLE_DEVICES=0 $PIMPRISM_PYTHON quest_llm_eval.py --task attn_error --model L31 --maxlen 4096 --budgets 16,32,64 --out attn_err_L31.json
CUDA_VISIBLE_DEVICES=0 $PIMPRISM_PYTHON quest_llm_eval.py --task ppl --model L31 --maxlen 4096 --stride 4096 --budget 16 --profile BF16 --out ppl_L31.json
CUDA_VISIBLE_DEVICES=0 $PIMPRISM_PYTHON quest_llm_eval.py --task passkey --model L31 --maxlen 4096 --budgets 16,32,64 --n-trials 25 --out passkey_L31_4k.json
```
