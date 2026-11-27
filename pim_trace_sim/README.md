# Trace-driven AiM Simulator

## 1. Purpose

This simulator models an accelerator-in-memory (AiM) DRAM device at the trace level and reports the issue count of every PIM command together with the execution cycles of the measured kernel.

- Three standards share one command set: `GDDR6-AiM`, `LPDDR5-AiM`, and `HBM3-AiM`. The clock period (tCK) and the timing constraints of each standard come from its device configuration file.
- The measured kernel is built with the host compiler and performs address computation only. Its output is converted into a packet trace, which the device model then consumes.
- The frontend of the device model issues the next request without waiting for the previous one to complete, so intervals in which requests overlap are reflected in the reported cycles.

## 2. Contents

| Path | What it holds |
|---|---|
| `src/AiMulator/` | Device model, built on Ramulator 2.0 with the AiM commands and the three standards added. `configs/` holds one device configuration file per standard |
| `tools/` | Measured kernels and their support code: `02_GEMV.c` for GEMV, `08_VecSearch.c` for exhaustive vector search, `09_Quest.c` for sparse attention, and `05_InstCheck.c` for checking command issue |
| `tools/gen_org_def.py` | Generates the address mapping (`org_def.h`) from a device configuration file, so the kernel and the device model use the same mapping |
| `tools/trace_to_packet.py` | Converts the command stream printed by a kernel into the packet trace of the device model |
| `tools/build_kernels.sh` | Builds the kernels. The `trace` build runs on the host compiler, and the `sim` build runs as a guest under full-system simulation |
| `tests/trace_path/` | Device configuration files used for measurement: three standards across four element bitwidths (`e16`, `e8`, `e6`, `e4`) plus the native lane configurations |
| `tests/baseline/` | Recorded statistics used as the comparison reference, namely `trace_02_GEMV.<standard>.<bitwidth>.stats` and `vs_*.stats` |
| `tests/run_trace_path.sh` | GEMV measurement. Runs one pass per element bitwidth and compares the result against the recorded statistics |
| `tests/run_vector_search.sh` | Vector search and sparse attention measurement across distance measures, storage layouts, and command spacings |
| `tests/run_distance_order.sh` | Checks that the dot product order of `tools/vector_search.c` yields the same value as the arithmetic model |
| `tests/evaluate_iceic_models.py` | Compares the measured results against the analytical models and reports the error |
| `tests/check_command_tables.py`, `tests/check_colwise_convert.c`, `tests/check_fast_decode.c`, `tests/check_distance_order.c` | Individual checks of the command tables, the column-wise conversion, the decode path, and the distance order |
| `tests/c_full_gddr6/`, `tests/c_full_lpddr5/`, `tests/c_full_hbm3/`, `tests/fullsystem_lpddr5/` | Recorded format conversion measurements, which `evaluate_iceic_models.py` reads as input |

## 3. Requirements

```console
$ sudo apt-get install build-essential cmake python3
```

- Building the device model requires a C++20 compiler.
- The `trace` build of a kernel uses standard C only, so no RISC-V toolchain is required.
- Python 3.10 or later is required.

## 4. Build

```console
$ cmake -S src/AiMulator -B src/AiMulator/build -DCMAKE_BUILD_TYPE=Release
$ cmake --build src/AiMulator/build -j
```

- The build produces `src/AiMulator/build/aimulator`, which the measurement scripts call at that path.
- The measurement scripts build the kernels themselves with the host compiler.

## 5. Running

### 5.1. Device model alone

```console
$ src/AiMulator/build/aimulator -f tests/trace_path/lpddr5_aim_e16.yaml \
      -p Frontend.path=<packet trace> -p Frontend.gap=0
```

- `-f` names the device configuration file, `Frontend.path` the packet trace, and `Frontend.gap` the spacing inserted between commands.

### 5.2. GEMV measurement

```console
$ ./tests/run_trace_path.sh
$ WIDTHS="8" ./tests/run_trace_path.sh
$ ./tests/run_trace_path.sh --record
```

- The procedure generates the address mapping, builds and runs the kernel, converts the output into a packet trace, runs the device model once per command spacing, and compares the result against `tests/baseline/trace_*.stats`.
- `WIDTHS` selects the element bitwidths to measure.
- `--record` overwrites the recorded statistics instead of comparing against them. The statistics in `tests/baseline/` were recorded before the `TMOD` command counter entered the device model, so they should be recorded once more before the comparison is used.

### 5.3. Vector search and sparse attention measurement

```console
$ ./tests/run_vector_search.sh
$ DEVICES="lpddr5" KERNELS="08_VecSearch" ./tests/run_vector_search.sh
```

- These two kernels decide their next operation from values they compute, so the procedure includes a step that checks whether the device model received the same number of commands the kernel intended to issue.

### 5.4. Comparison against the analytical models

```console
$ python3 tests/evaluate_iceic_models.py --output tests/iceic_evaluation_results.json
```

## 6. Conditions

- `run_trace_path.sh` and `run_vector_search.sh` leave `tools/org_def.h` holding the values of the configuration that ran last. Measuring another configuration requires regenerating that header with `tools/gen_org_def.py`.
- The device configuration files under `tests/trace_path/` are copies of the ones under `src/AiMulator/configs/`. On every run, the measurement script compares the two files outside the format block.

## 7. Documents

- [`tools/README.md`](tools/README.md): PIM manager API and how to write a GEMV kernel.

## 8. License

- MIT License ([`LICENSE.md`](LICENSE.md)).
