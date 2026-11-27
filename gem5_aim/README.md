# gem5 PIM: a Multi-Core RISC-V Processing-in-Memory Simulation Framework

This repository is a fork of [gem5](https://www.gem5.org) integrated with [Ramulator 2.1](https://github.com/CMU-SAFARI/ramulator2) for studying Processing-in-Memory (PIM) and Processing-Near-Memory (PNM) architectures. It models RISC-V multi-core host systems coupled with DRAM devices whose internal banks and bank groups contain vector processing units executing near-data arithmetic operations.

## Architecture Overview and Comparison

Unlike single-core trace-driven or functional emulation platforms, which access memory through direct function calls without modeling hardware pipeline delays, `gem5_aim` provides full cycle-level hardware modeling:

1. **Multi-Core Processor Pipeline**:
   - Supports 1 to 17+ RISC-V cores using gem5's `AtomicSimpleCPU`, `TimingSimpleCPU`, `MinorCPU` (in-order 4-stage pipeline), and `DerivO3CPU` (out-of-order superscalar pipeline).
   - Features the standard RV64GV ISA (RV64IMAFD, Zicsr, Zifencei, and Vector Extension V 1.0).
   - Supports configurable vector register length (`--vlen`: 128, 256, 512 bits) with vector execution units.

2. **Cache Hierarchy and Multi-Core Coherence**:
   - Full hardware cache hierarchy (`PrivateL1PrivateL2CacheHierarchy`) with private L1 instruction/data caches (32 KiB each) and shared/private L2 caches (256 KiB).
   - Coherence snooping protocols and explicit cache maintenance operations (`cbo.flush`, `cbo.clean`, `cbo.inval`, `pim_fence`) that prevent data staleness and peer-cache dirty read assertion faults during host-PIM data sharing.

3. **Memory Controller Queuing and Interconnect Arbitration**:
   - Dedicated PIM command queues and scheduling pipelines inside Ramulator 2.1.
   - Configurable channel arbitration policies (`--arb-policy`: `frfcfs`, `chopim`, `asyncdimm`) arbitrating between host memory requests and PIM operations.
   - Configurable all-bank row activation modes (`--ab-mode`: `baseline`, `ideal`, `aim`, `aespa`).

4. **Integration with `libpim` Guest Library and Low-Bit Format Codec**:
   - Direct custom instruction decoding (`custom-0`, `custom-1`, `custom-2`) in the CPU pipeline.
   - Built-in software codec in `libpim` for on-the-fly dequantization of 8 low-bit weight formats (`MXINT8`, `MXFP8-E4M3`, `MXFP8-E5M2`, `MXFP6-E2M3`, `MXFP6-E3M2`, `MXFP4-E2M1`, `NVFP4`, `INT8`) to bfloat16, accelerated by RVV 1.0 vector instructions and multi-core bank-partitioned parallel processing.

---

## Contents

| Path | What |
|---|---|
| `src/arch/riscv/` | RISC-V ISA, including custom PIM instructions (decoder, micro-ops), Sv48 paging (opt-in), and PMP fixes |
| `src/mem/ramulator2/` | gem5 wrapper of Ramulator 2.1: `Ramulator2VectorPorts` (plain DRAM memory) and `PimRamulator2` (PIM request queues, ordering, functional execution model) |
| `ext/ramulator2/` | Ramulator 2.1 core with PIM device standards and PIM command sequencer (`src/ramulator/pim/`); per-device descriptors in `ext/ramulator2/python/ramulator/dram/pim.py` |
| `src/python/gem5/components/memory/` | Standard-library components: `Ramulator2Memory`, `PimMemory`, and `PimSystemMemory` |
| `include/gem5/pim/` | PIM instruction headers (`pim_isa.h`), layout headers (`pim_layout_<std>.h`, `pim_layout.h`), and low-bit format codec definitions (`pim_codec.h`) |
| `libpim/` | The PIM guest library and runtime ([`libpim/README.md`](libpim/README.md)), including C and RVV 1.0 dequantization codecs (`src/codec.c`, `src/codec_rvv.c`) |
| `workload/` | PIM workloads and microbenchmarks ([`workload/README.md`](workload/README.md)), including `conversion`, `instcheck`, `gemv`, `eltwise`, and `llm` decode |
| `configs/example/gem5_library/riscv-pim.py` | Main execution script for RISC-V multi-core PIM systems in SE or FS mode |
| `tests/gem5/pim/`, `tests/test-progs/pim-*` | PIM unit tests, TestLib suites, golden verification scripts, and acceptance tests |
| `util/pim-kernel/` | Linux kernel build and disk image generation for full-system (FS) PIM evaluation |

---

## Supported PIM Memory Standards

The memory system combines ordinary OS memory (`Ramulator2Memory`) and PIM-enabled DRAM (`PimMemory`) via `PimSystemMemory`. Seven DRAM standards are supported through Ramulator 2.1 descriptors:

| Standard | Device Preset | Timing Preset | Parallelism Unit | Channels | Capacity | Row Size | Column Bits |
|---|---|---|---|---:|---:|---:|---:|
| `GDDR6` | `GDDR6_8Gb_x16` | `GDDR6_14000_1250mV_double` | Channel | 16 | 8 GiB | 2 KB | 6 bit |
| `LPDDR5` | `LPDDR5_8Gb_x16` | `LPDDR5_6400` | Rank (2-phase ACT) | 16 | 16 GiB | 2 KB | 6 bit |
| `HBM3` | `HBM3_32Gb_8hi` | `HBM3_6400Mbps` | PseudoChannel | 16 | 32 GiB | 1 KB | 5 bit |
| `LPDDR6` (default) | `LPDDR6_16Gb_x12` | Default preset | Channel | 16 | 32 GiB | 2 KB | 6 bit |
| `DDR5` | `DDR5_16Gb_x8` | Default preset | Channel | 4 | 32 GiB | 2 KB | 6 bit |
| `GDDR7` | `GDDR7_32Gb_x8` | Default preset | Channel | 32 | 32 GiB | 2 KB | 6 bit |
| `HBM4` | `HBM4_32Gb_8Hi` | Default preset | PseudoChannel | 32 | 32 GiB | 2 KB | 6 bit |

- **Physical Access**: All standards use 32-byte column access granularity (`BL=16` for 16-bit devices, `BL=2` for 16-byte devices).
- **Address Mapping Policies**: Configurable via `--policy` (`RoRaBaChCo` default, `RoRaBaCoCh`, `RoCoRaBaCh`, `RoBaRaCoCh`, `ChRaBaRoCo`, `MOP4CLXOR`).
- **Memory Addressing Modes**:
  - **Way 1** (SE and FS): PIM memory is linearly mapped via `/dev/mem` or physical base offset (`0x800000000` in SE, `0x1000000000` in FS).
  - **Way 2** (FS): PIM memory is treated as an independent Linux NUMA node with hugepage allocation.

---

## PIM Instruction Set Architecture (ISA)

The custom opcode space supports 25 PIM operations (`NumPimOps = 25`), encompassing standard PIM commands and full SK hynix AiM (Accelerator-in-Memory) functional commands:

### 1. Base PIM Instructions (18 operations)
- **Scalar Memory Instructions (`custom-1`, `0x2b`)**:
  - `pim.sb.ewadd`, `pim.sb.ewmul`, `pim.sb.ewadd.gbuf`, `pim.sb.ewmul.gbuf`, `pim.sb.mac` (`funct3` 0..4).
- **Vector All-Bank / Buffer Instructions (`custom-2`, `0x5b`)**:
  - `pim.sb.mov.bkgbuf`, `pim.sb.mov.gbufbk`, `pim.ab.ewadd`, `pim.ab.ewmul`, `pim.ab.ewadd.gbuf`, `pim.ab.ewmul.gbuf`, `pim.ab.mac`, `pim.ab.mov.regbk`, `pim.ab.mov.bkreg`, `pim.wr.gb`, `pim.wr.reg` (`sumop` 0..10).
- **Vector Read Instructions (`custom-0`, `0x0b`)**:
  - `pim.rd.gb`, `pim.rd.reg` (`lumop` 0..1).

### 2. AiM Functional Instructions (7 operations)
- **Activation Function and Multi-Bank Operations (`custom-2`, `0x5b`)**:
  - `pim.sb.af` (`sumop=0x0b`, PimOp 19): Single-bank activation function interpolation.
  - `pim.ab.af` (`sumop=0x0c`, PimOp 20): All-bank activation function execution.
  - `pim.bg4.af` (`sumop=0x0d`, PimOp 21): 4-bank intra-bank-group activation function.
  - `pim.ab.wr.aflut` (`sumop=0x0e`, PimOp 22): Write LUT coefficients for nonlinear activation functions.
  - `pim.bg4.mac` (`sumop=0x0f`, PimOp 25): 4-bank intra-bank-group multiply-accumulate.
  - `pim.wr.bias` (`sumop=0x10`, PimOp 23): Write bias register.
- **Result Read Operation (`custom-0`, `0x0b`)**:
  - `pim.rd.af` (`lumop=0x02`, PimOp 24): Read activation function output register into host vector register.

Auto-precharge command variants (`PIM_SB_AFA`, `PIM_4B_MACA`, `PIM_4B_AFA`) automatically close and precharge banks upon computation completion.

---

## Low-Bit Format Codec and Multi-Core Dequantization

The guest library (`libpim`) includes an on-the-fly dequantization engine for 8 low-bitweight numerical formats:
- **8-bit Formats**: `MXINT8`, `MXFP8-E4M3`, `MXFP8-E5M2`, `INT8`.
- **6-bit Formats**: `MXFP6-E2M3`, `MXFP6-E3M2` (with 8-byte padding structure).
- **4-bit Formats**: `MXFP4-E2M1`, `NVFP4` (two-level scaling: block scale + global scale).

### Three Execution Codec Modes (`lut_mode`)
1. **Mode 0 (`arith`)**: Fast scalar integer decoding using bit-shift (`epc_shift`) and masking (`epc_mask`) with 32-byte stride pointers, completely eliminating hardware integer division (`div*`/`rem*`).
2. **Mode 1 (`lut`)**: Lookup table decoding with dynamic table construction.
3. **Mode 2 (`rvv`)**: RVV 1.0 vector intrinsic accelerated decoding (`pim_c_convert_range_rvv`) using precomputed unscaled static tables (`s_unscaled[8][256]`) and vector multiply (`__riscv_vfmul_vv_f32m1`), hiding conversion compute latency behind DRAM read access.

### Multi-Core Bank Partitioning
Workload conversion uses static bank partition tables (`partition.h`, generated by `gen_partition.py`) to divide 17 DRAM banks (16 weight banks + 1 input bank) across 1 to 17 host CPU cores. After local dequantization, each worker core issues `pim_flush_range` (`cbo.flush`) to guarantee memory coherence before PIM operations execute.

---

## Building

Prerequisites: standard gem5 dependencies (SCons, C++17 compiler, Python 3.10+) and RISC-V GCC toolchain with vector extensions (`riscv64-linux-gnu-gcc` 13.0+).

```sh
# 1. Build gem5 with Ramulator 2.1 and PIM support
scons build/RISCV_RAMULATOR2/gem5.opt -j$(nproc)

# 2. Build gem5 unit tests
scons build/RISCV_RAMULATOR2/unittests.opt -j$(nproc)

# 3. Build libpim cross-compiled for RISC-V (all 7 standards)
scons -C libpim riscv.CROSS_COMPILE=riscv64-linux-gnu- build/riscv

# 4. Build native host unit tests for libpim reference model
scons -C libpim build/native/test
```

---

## Running Workloads

### Command-Line Interface (`riscv-pim.py`)

```sh
build/RISCV_RAMULATOR2/gem5.opt configs/example/gem5_library/riscv-pim.py \
    --memory gddr6 \
    --cpu o3 \
    --cores 16 \
    --vlen 256 \
    --ab-mode aim \
    --binary workload/microbench/conversion/bin/gddr6/conversion \
    --args "0 128 1 0 16 2"
```

### Key Options

- `--memory`: PIM DRAM standard (`gddr6`, `lpddr5`, `hbm3`, `lpddr6`, `ddr5`, `gddr7`, `hbm4`).
- `--cpu`: Processor model (`atomic`, `timing`, `minor`, `o3`).
- `--cores`: Number of CPU cores (e.g., `1`, `2`, `4`, `8`, `16`, `17`).
- `--vlen`: RISC-V vector register length in bits (`128`, `256`, `512`).
- `--ab-mode`: All-bank scheduling mode (`baseline`, `ideal`, `aim`, `aespa`).
- `--arb-policy`: Interconnect arbitration (`frfcfs`, `chopim`, `asyncdimm`).
- `--binary`: Target RISC-V guest executable.
- `--args`: Arguments passed to the guest program.
- `--num-fmt` / `--acc-fmt`: PIM number representation (`bf16`, `fp16`, `fp32`, etc.).

### Workload Suites

1. **`workload/microbench/conversion/`**:
   - Evaluates low-bitweight format conversion and PIM GEMV execution across 8 formats, configurable dimensions ($K=128, 1024$), reuse counts ($r=1..8$), and cores (1..17).
   - Generates four-interval performance breakdown: conversion compute ($T_{\text{conv\_comp}}$), DRAM read wait ($T_{\text{dram\_wait}}$), PIM command issue wait ($T_{\text{pim\_issue}}$), and PIM device compute ($T_{\text{pim\_dev}}$).
2. **`workload/microbench/instcheck/`**:
   - Comprehensive test suite issuing all 25 PIM operations with hardware verification against golden outputs.
3. **`workload/microbench/gemv/` & `workload/microbench/eltwise/`**:
   - Core GEMV and element-wise addition/multiplication kernels.
4. **`workload/llm/`**:
   - Transformer decoder layer execution models (GQA, MHA, SwiGLU FFN).

---

## Testing and Verification

| Test Suite | Command | Scope |
|---|---|---|
| C++ Unit Tests | `scons build/RISCV_RAMULATOR2/unittests.opt` | 1,041 unit tests covering PIM memory controllers, commands, and scopes |
| Host Reference Tests | `scons -C libpim build/native/test` | 155 tests verifying C codec and reference model bit equality |
| ISA Encoding Tests | `tests/gem5/pim/test_encoding.sh` | 91 checks verifying custom RISC-V machine instruction encodings |
| Microbench Instcheck | `python3 tests/gem5/pim/run_p4r.py --groups instcheck` | Functional verification of all 25 PIM operations |
| Regression Suites | `tests/gem5/pim/run_p4r.py --groups r2suites,xcheck,decode` | Timing regression, cross-check against reference models |
| Full Acceptance | `tests/gem5/pim/accept.sh quick\|full <outdir>` | Automated build and multi-standard regression pipeline |

---

## License

gem5 is licensed under the BSD license (`LICENSE`, `COPYING`); Ramulator 2.1 is licensed under the MIT license (`ext/ramulator2/LICENSE`).
