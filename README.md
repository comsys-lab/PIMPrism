# PIMPrism

## 1. Overview

PIMPrism is a unified simulation and emulation framework for evaluating the performance and accuracy of AI workloads across diverse processing-in-memory (PIM) architectures and numeric formats.

PIMPrism provides the following features.

- **PIM architecture support:** Simulates GDDR6, LPDDR5, and HBM3 based PIM architectures using a common execution model and device configurations.
- **Numeric format support:** Supports various low bitwidth numeric formats, including INT8, microscaling (MX) formats, and NVFP4, and models the computation and memory access overheads of format conversion.
- **AI workload support:** Supports large language model (LLM) inference, vector database search, and sparse attention.
- **PIM emulation:** Models numerical errors from format conversion and PIM arithmetic to evaluate their impact on workload accuracy.
- **Integrated analysis:.** Evaluates execution performance and workload accuracy using a common configuration for the PIM architecture, numeric format, and workload.

The repository also provides validation scripts, experimental results, and documentation.

## 2. Repository Structure

| Path | Description | Base Simulator |
|---|---|---|
| `pim_trace_sim/` | Trace-driven PIM simulator supporting `GDDR6-AiM`, `LPDDR5-AiM`, and `HBM3-AiM`. | Ramulator 2.0 |
| `gem5_aim/` | Full-system PIM simulator with support for multicore host execution, PIM instructions, seven DRAM standards, and the `libpim` library for PIM operations and numeric format conversion. | gem5, Ramulator 2.1 |
| `emulation/pim_arith/` | PIM emulator for numeric format conversion, MAC arithmetic, and workload accuracy evaluation. | — |
| `experiments_llm/` | Four LLM experiments covering comparison with CENT, GEMV performance across three PIM architectures, numeric format conversion, and accuracy evaluation. | — |
| `experiments_hnsw/` | Performance and accuracy evaluation of hierarchical navigable small world (HNSW) vector search. | — |
| `experiments_quest/` | Performance and accuracy evaluation of Quest sparse attention. | — |

PIMPrism supports the following numeric formats.

- `BF16`
- `INT8`
- `MXINT8`
- `MXFP8` (`E4M3`, `E5M2`)
- `MXFP6` (`E2M3`, `E3M2`)
- `MXFP4` (`E2M1`)
- `NVFP4`

Each experiment uses the following directory and file structure.

- `runs/` contains execution logs and raw results.
- `results/` contains summary CSV files and figures.
- `RESULT.md` describes the objectives, experimental settings, results, and analysis.

## 3. Requirements

### 3.1. Software Dependencies

Install the required build tools and libraries.

```console
$ sudo apt-get install build-essential cmake scons python3 python3-dev
$ sudo apt-get install gcc-riscv64-linux-gnu
```

- PIMPrism requires a C++20 compiler and Python 3.10 or later.
- The full-system simulator uses `gcc-riscv64-linux-gnu` to compile guest binaries.
- Workload accuracy evaluation requires `numpy`, `torch`, `transformers`, and `matplotlib`.
- Simulator execution scripts and emulator unit tests require only the Python standard library.

### 3.2. Environment Variables

The experiment scripts use environment variables to locate external resources. Each script resolves internal repository paths from its own location.

| Variable | Description |
|---|---|
| `PIMPRISM_PYTHON` | Path to the Python executable with `numpy`, `torch`, and `transformers` installed. |
| `PIMPRISM_MODEL_DIR` | Directory containing the weights of a single model. |
| `PIMPRISM_MODEL_CACHE` | Directory containing multiple models in separate subdirectories. |
| `PIMPRISM_CORPUS_TEXT` | Path to the text file for perplexity evaluation. |
| `PIMPRISM_CENT_DIR` | Path to the CENT repository. |

### 3.3. External Data

The following experiments require external models, datasets, or repositories.

| Resource | Usage | Configuration |
|---|---|---|
| Llama2-7B and Llama-3.1-8B weights | LLM and Quest accuracy evaluation. | `PIMPRISM_MODEL_DIR` or `PIMPRISM_MODEL_CACHE` |
| WikiText-2 test text | Perplexity evaluation. | `PIMPRISM_CORPUS_TEXT` |
| CENT | Simulator validation against CENT. | `PIMPRISM_CENT_DIR` |
| SIFT1M vectors | HNSW evaluation. | `emulation/pim_arith/data_hnsw/` contains a subset of 10,000 vectors in each supported numeric format. |

Simulator measurements, emulator unit tests, and figure generation from existing results (`--plot-only`) do not require external data.

## 4. Build

### 4.1. Trace-driven Simulator

```console
$ cmake -S pim_trace_sim/src/AiMulator -B pim_trace_sim/src/AiMulator/build -DCMAKE_BUILD_TYPE=Release
$ cmake --build pim_trace_sim/src/AiMulator/build -j
```

The build generates the simulator executable at `pim_trace_sim/src/AiMulator/build/aimulator`.

The experiment scripts compile the required kernels using the host compiler.

### 4.2. Full-system Simulator

```console
$ cd gem5_aim
$ scons build/RISCV_RAMULATOR2/gem5.opt -j$(nproc)
$ scons -C libpim riscv.CROSS_COMPILE=riscv64-linux-gnu- build/riscv
```

The build generates the following components.

- `gem5_aim/build/RISCV_RAMULATOR2/gem5.opt`
- The `libpim` guest library

The repository excludes build outputs.

## 5. Running PIMPrism

### 5.1. Simulation

Run general matrix-vector multiplication (GEMV) across different element bitwidths and compare the results with the reference statistics.

```console
$ cd pim_trace_sim && ./tests/run_trace_path.sh
```

Run the PIM device simulator with a configuration file and a command trace.

```console
$ pim_trace_sim/src/AiMulator/build/aimulator \
      -f pim_trace_sim/tests/trace_path/lpddr5_aim_e16.yaml \
      -p Frontend.path=<packet trace> -p Frontend.gap=0
```

View the available options for full-system simulation.

```console
$ cd gem5_aim && build/RISCV_RAMULATOR2/gem5.opt \
      configs/example/gem5_library/riscv-pim.py --help
```

### 5.2. Emulation and Integrated Analysis

Run unit tests for numeric format conversion and PIM arithmetic.

```console
$ cd emulation/pim_arith && ./run_checks.sh
```

Run simulation and emulation together to evaluate performance and accuracy.

```console
$ cd emulation/pim_arith && python3 unified_eval.py --devices gddr6,lpddr5,hbm3
```

### 5.3. Experiments

Run the simulation and validation experiments.

```console
$ python3 experiments_llm/v1_cent_gddr6/run.py
$ python3 experiments_llm/v2_lpddr5_hbm3/run.py
$ python3 experiments_llm/v3_format_simulation/run.py
$ python3 experiments_hnsw/v1_simulation/run.py
$ python3 experiments_quest/v1_simulation/run.py
```

Run the accuracy evaluation experiments using a Python environment with the required libraries.

```console
$ PIMPRISM_PYTHON=<venv>/bin/python python3 experiments_llm/v4_format_emulation/run.py
$ PIMPRISM_PYTHON=<venv>/bin/python python3 experiments_hnsw/v2_format_emulation/run.py
$ PIMPRISM_PYTHON=<venv>/bin/python python3 experiments_quest/v2_format_emulation/run.py
```

Use the `--plot-only` option to regenerate summary files and figures from existing results without rerunning the experiments.

## 6. Documentation

| Document | Description |
|---|---|
| [`pim_trace_sim/README.md`](pim_trace_sim/README.md) | Simulator structure, build instructions, and usage. |
| [`pim_trace_sim/tools/README.md`](pim_trace_sim/tools/README.md) | PIM manager API and GEMV kernel development. |
| [`gem5_aim/README.md`](gem5_aim/README.md) | Simulator structure, PIM instruction set, supported DRAM standards, build instructions, and tests. |
| [`gem5_aim/libpim/README.md`](gem5_aim/libpim/README.md) | PIM library and numeric format conversion. |
| [`gem5_aim/workload/README.md`](gem5_aim/workload/README.md) | Microbenchmarks and supported workloads. |
| [`emulation/pim_arith/README.md`](emulation/pim_arith/README.md) | Emulator structure, supported numeric formats, and usage. |
| [`experiments_llm/README.md`](experiments_llm/README.md) | Experimental settings and results for LLM inference. |
| [`experiments_hnsw/README.md`](experiments_hnsw/README.md) | Experimental settings and results for HNSW vector search. |
| [`experiments_quest/README.md`](experiments_quest/README.md) | Experimental settings and results for Quest sparse attention. |

## 7. License

- `pim_trace_sim/` follows the MIT License (`pim_trace_sim/LICENSE.md`).
- `gem5_aim/` follows the BSD 3-Clause License of gem5 (`gem5_aim/LICENSE`).
