# PIM Arithmetic and Numeric Format Emulator

## 1. Purpose

This emulator models the arithmetic of the AiM multiply-accumulate (MAC) unit in the order the hardware performs it, which yields the error a low-precision format introduces into the result.

- The error is then applied to AI workloads and reported as task accuracy: perplexity for a large language model (LLM), recall for vector search, and relative error for sparse attention.
- The checks of the model itself compute over rationals, so a failing check points to a defect in the model rather than to rounding noise.

## 2. Contents

| File | What it holds |
|---|---|
| `aim_mac.py` | Arithmetic of the MAC unit: BF16 multiplication, the mantissa bitwidth of the accumulator, and the order of operations |
| `mx_codec.py` | Microscaling format codec that quantizes a real number into a block scale and elements and dequantizes it back |
| `assumption_c.py` | Independent reference for the dequantization that precedes the BF16 MAC |
| `distance.py` | Dot product and Euclidean distance of vector search, expressed as operations of the MAC unit |
| `accuracy.py` | Measures the error one format introduces into a dot product, in the operation order of the MAC unit |
| `torch_aim_mac.py`, `torch_codec.py`, `aim_mac_fast.c` | Vectorized and C/OpenMP-accelerated implementations of the same model, used for large workload evaluations |
| `replay.py` | Recomputes a kernel trace with the same decomposition order |
| `export_model_tiles.py` | Extracts weight and activation tiles of an LLM and writes them out as fixtures |
| `ppl_eval.py` | WikiText-2 perplexity evaluation |
| `hnsw_eval.py` | Recall evaluation for Hierarchical Navigable Small World (HNSW) vector search |
| `quest_eval.py` | Accuracy evaluation for Quest sparse attention |
| `workload_accuracy.py` | Evaluates trace equivalence and task accuracy for several workloads in one run |
| `unified_eval.py` | Pipeline that produces the simulator timing and the emulator accuracy in one run |
| `test_aim_mac.py`, `test_mx_codec.py`, `test_assumption_c.py`, `test_distance.py`, `test_torch_aim_mac.py` | Unit checks of the model and the codec |
| `data_hnsw/` | Input of the vector search evaluation: base codes, query codes, and biases per format, plus the include files used to build the kernels |
| `hnsw_results.json`, `ppl_results.json`, `quest_results.json`, `unified_eval_results.json`, `workload_accuracy_results.json` | Results of each evaluation |

- The supported formats are `BF16`, `INT8`, `MXINT8`, `MXFP8` (`E4M3`, `E5M2`), `MXFP6` (`E2M3`, `E3M2`), `MXFP4` (`E2M1`), and `NVFP4`.

## 3. Requirements

- Python 3.10 or later is required.
- The unit checks run on the Python standard library alone.
- The workload evaluations require `numpy`, `torch`, and `transformers`.
- The acceleration in `aim_mac_fast.c` requires a C compiler with OpenMP and produces `libaim_mac.so`.

| Variable | What it points to |
|---|---|
| `PIMPRISM_PYTHON` | Python executable that has `numpy`, `torch`, and `transformers` installed |
| `PIMPRISM_MODEL_DIR` | Directory of one model's weights |
| `PIMPRISM_CORPUS_TEXT` | Corpus text file used for perplexity evaluation |

## 4. Running

### 4.1. Unit checks

```console
$ ./run_checks.sh
```

- Runs the five checks of the arithmetic model and the format codec.
- Without `PIMPRISM_PYTHON`, the script falls back to `python3`.

### 4.2. Accuracy per format

```console
$ python3 accuracy.py
$ PIMPRISM_MODEL_DIR=<model_dir> PIMPRISM_CORPUS_TEXT=<corpus> python3 ppl_eval.py
$ python3 hnsw_eval.py --out hnsw_results.json
$ python3 quest_eval.py
```

### 4.3. Unified pipeline

```console
$ python3 unified_eval.py --devices gddr6,lpddr5,hbm3 --tensor-source synthetic
```

- The result is written to `unified_eval_results.json`.
- `--tensor-source model` reads real model tiles and therefore requires `PIMPRISM_MODEL_DIR`.

## 5. Documents

- The contents of the whole repository are in the [top-level `README.md`](../../README.md).
- The validations that use this model are in [`experiments_llm/`](../../experiments_llm/README.md), [`experiments_hnsw/`](../../experiments_hnsw/README.md), and [`experiments_quest/`](../../experiments_quest/README.md).
