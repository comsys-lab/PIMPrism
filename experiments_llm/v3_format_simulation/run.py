#!/usr/bin/env python3
"""Verification 3: Numeric format conversion simulation validation on PIMPrism (gem5)."""

import os
import argparse
import concurrent.futures
import csv
import pathlib
import re
import shutil
import subprocess
import sys

EXP_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from common.plot_style import (
    PALETTE_2,
    PALETTE_3,
    PALETTE_4,
    STACK_PALETTE_4,
    plot_grouped_bars,
    plot_stacked_bars,
)

HERE = pathlib.Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"
RESULTS_DIR = HERE / "results"
FIXTURE_DIR = RUNS_DIR / "fixture"
BIN_DIR = RUNS_DIR / "bin"

GEM5_ROOT = REPO_ROOT / "gem5_aim"
GEM5_BIN = GEM5_ROOT / "build" / "RISCV_RAMULATOR2" / "gem5.opt"
GEM5_CFG = GEM5_ROOT / "configs" / "example" / "gem5_library" / "riscv-pim.py"
MODEL_DIR = pathlib.Path(os.environ.get("PIMPRISM_MODEL_DIR", ""))
PIM_ARITH_DIR = REPO_ROOT / "emulation/pim_arith"

# Clock periods in gem5_aim GDDR6 configuration
TCK_PS = 572.0          # GDDR6 14000 Mbps -> 572 ps
CORE_CLK_PS = 1000.0 / 3.0  # 3 GHz O3CPU -> 333.333 ps
DRAM_TO_CPU = TCK_PS / CORE_CLK_PS  # 1.716 CPU cycles per DRAM tCK

# GDDR6 timing parameters from gem5_aim (ramulator.dram.pim DESCRIPTORS["GDDR6"])
GDDR6 = {
    "nBL": 2,
    "nCL": 24,
    "nCWL": 6,
    "nRCDRD": 30,
    "nRCDWR": 20,
    "nRP": 30,
    "nWR": 30,
    "nRTP": 4,
    "nCCDS": 2,
    "nCCDL": 4,
    "nRFCab": 210,
    "nREFI": 3321,
}

# Format specs in display order (profile_id matches conversion.c enum pim_cformat)
FORMATS = [
    {"id": 7, "name": "INT8",       "tag": "p7_int8",       "bits": 8, "bsize": 0,  "has_global": True},
    {"id": 0, "name": "MXINT8",     "tag": "p0_mxint8",     "bits": 8, "bsize": 32, "has_global": False},
    {"id": 1, "name": "MXFP8-E4M3", "tag": "p1_mxfp8_e4m3", "bits": 8, "bsize": 32, "has_global": False},
    {"id": 2, "name": "MXFP8-E5M2", "tag": "p2_mxfp8_e5m2", "bits": 8, "bsize": 32, "has_global": False},
    {"id": 3, "name": "MXFP6-E2M3", "tag": "p3_mxfp6_e2m3", "bits": 6, "bsize": 32, "has_global": False},
    {"id": 4, "name": "MXFP6-E3M2", "tag": "p4_mxfp6_e3m2", "bits": 6, "bsize": 32, "has_global": False},
    {"id": 5, "name": "MXFP4-E2M1", "tag": "p5_mxfp4_e2m1", "bits": 4, "bsize": 32, "has_global": False},
    {"id": 6, "name": "NVFP4",      "tag": "p6_nvfp4",      "bits": 4, "bsize": 16, "has_global": True},
]

KEEP_FILES = {"program.out", "stats.txt", "cmd.txt", "rc", "hosttime", "gem5.log"}


def build_real_tile_binary() -> pathlib.Path:
    """Export real Llama-3.1-8B Layer 0 q_proj tiles and compile conversion binary."""
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    BIN_DIR.mkdir(parents=True, exist_ok=True)

    if str(PIM_ARITH_DIR) not in sys.path:
        sys.path.insert(0, str(PIM_ARITH_DIR))
    import export_model_tiles as emt

    if not os.environ.get("PIMPRISM_MODEL_DIR"):
        sys.exit("Name the model weight directory in PIMPRISM_MODEL_DIR.")
    hdr_path, _, _, _ = emt.generate_real_tile_artifacts(str(MODEL_DIR), str(FIXTURE_DIR))
    (FIXTURE_DIR / "c_fixture.h").write_text(hdr_path.read_text(encoding="utf-8"), encoding="utf-8")

    bin_path = BIN_DIR / "conversion_l31"
    cmd = [
        "riscv64-linux-gnu-gcc",
        "-static",
        "-march=rv64gcv_zicbom",
        "-mabi=lp64d",
        "-O2",
        "-std=gnu11",
        "-ffp-contract=off",
        "-pthread",
        f"-I{FIXTURE_DIR}",
        "-DPIM_USE_EXTERNAL_FIXTURE",
        f"-I{GEM5_ROOT / 'include'}",
        f"-I{GEM5_ROOT / 'workload' / 'common'}",
        "-DPIM_STD=gddr6",
        str(GEM5_ROOT / "workload" / "microbench" / "conversion" / "src" / "conversion.c"),
        f"-L{GEM5_ROOT / 'libpim' / 'build' / 'riscv' / 'out'}",
        "-lpim_gddr6",
        "-lm",
        "-o",
        str(bin_path),
    ]
    subprocess.run(cmd, check=True)
    return bin_path


def run_gem5_case(
    bin_path: pathlib.Path,
    name: str,
    arg_str: str,
    cores: int = 1,
    runs_subdir: pathlib.Path | None = None,
) -> None:
    base_dir = runs_subdir if runs_subdir is not None else RUNS_DIR
    out = base_dir / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(GEM5_BIN),
        "-d",
        str(out),
        str(GEM5_CFG),
        "--memory",
        "gddr6",
        "--cpu",
        "o3",
        "--ab-mode",
        "aim",
        "--cores",
        str(cores),
        "--vlen",
        "256",
        "--binary",
        str(bin_path),
        "--args",
        *arg_str.split(),
    ]
    (out / "cmd.txt").write_text(" ".join(cmd) + "\n")
    with open(out / "gem5.log", "w") as log:
        rc = subprocess.run(cmd, cwd=GEM5_ROOT, stdout=log, stderr=log).returncode
    (out / "rc").write_text(f"{rc}\n")
    for p in out.iterdir():
        if p.name not in KEEP_FILES:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    if rc != 0:
        raise RuntimeError(f"gem5 failed for {name} (cores={cores}, rc={rc})")


def parse_gem5_run(run_dir: pathlib.Path) -> dict:
    prog_out = (run_dir / "program.out").read_text()
    stats_txt = (run_dir / "stats.txt").read_text()
    rc = int((run_dir / "rc").read_text().strip())
    bits_pass = ("bits=PASS" in prog_out) and ("wrong: 0" in prog_out)

    names = re.findall(r"^region \d+ (\S+)$", prog_out, re.M)
    blocks = stats_txt.split("---------- Begin Simulation Statistics ----------")[1:]
    blocks = blocks[: len(names)]

    t_conv = 0
    t_pim = 0
    stall_cyc = 0
    active_run_c0 = 0
    br_mis = 0
    br_taken = 0
    rd_reqs = 0
    wr_reqs = 0
    gated_tck = 0
    pim_cmds = 0
    insts = {}

    for rname, b in zip(names, blocks):
        ticks = int(re.search(r"simTicks\s+(\d+)", b).group(1))
        if rname == "convert":
            t_conv = ticks
            blk_m = re.search(r"cores?0?\.core\.rename\.status::Blocked\s+(\d+)", b)
            idl_m = re.search(r"cores?0?\.core\.idleCycles\s+(\d+)", b)
            run_m = re.search(r"cores?0?\.core\.rename\.status::Running\s+(\d+)", b)
            stall_cyc = (int(blk_m.group(1)) if blk_m else 0) + (int(idl_m.group(1)) if idl_m else 0)
            active_run_c0 = int(run_m.group(1)) if run_m else 0
            brm_m = re.search(r"cores?0?\.core\.branchPred\.condIncorrect\s+(\d+)", b)
            br_mis = int(brm_m.group(1)) if brm_m else 0
            brt_m = re.search(r"cores?0?\.core\.branchPred\.condPredictedTaken\s+(\d+)", b)
            br_taken = int(brt_m.group(1)) if brt_m else 0
            rd_reqs = sum(
                int(m.group(1))
                for m in re.finditer(r"pim_memory\.ramulator2\.channel\d+\.num_read_reqs\s+(\d+)", b)
            )
            wr_reqs = sum(
                int(m.group(1))
                for m in re.finditer(r"pim_memory\.ramulator2\.channel\d+\.num_write_reqs\s+(\d+)", b)
            )
            for m in re.finditer(r"cores?0?\.core\.commit\.committedInstType(?:_0)?::(\S+)\s+(\d+)", b):
                if m.group(1) != "total":
                    insts[m.group(1)] = int(m.group(2))
        elif rname == "pim":
            t_pim = ticks
            gated_tck = sum(
                int(m.group(1))
                for m in re.finditer(
                    r"pim_memory\.ramulator2\.channel\d+\.controller_plugin\.pim_gated_cycles\s+(\d+)", b
                )
            )
            pim_cmds = sum(int(m.group(1)) for m in re.finditer(r"pim\.reqs::total\s+(\d+)", b))

    c_conv = round(t_conv / CORE_CLK_PS)
    c_dram_wait = min(c_conv, round(stall_cyc))
    c_conv_comp = c_conv - c_dram_wait

    c_pim = round(t_pim / CORE_CLK_PS)
    c_pim_dev = min(c_pim, round(gated_tck * DRAM_TO_CPU))
    c_pim_issue = c_pim - c_pim_dev

    w_total = c_conv + c_pim
    unattr = w_total - (c_conv_comp + c_dram_wait + c_pim_issue + c_pim_dev)

    return {
        "rc": rc,
        "bits_pass": bits_pass,
        "w_total": w_total,
        "conv_comp": c_conv_comp,
        "dram_wait": c_dram_wait,
        "pim_issue": c_pim_issue,
        "pim_dev": c_pim_dev,
        "unattr": unattr,
        "active_run_c0": active_run_c0,
        "rd_reqs": rd_reqs,
        "wr_reqs": wr_reqs,
        "pim_cmds": pim_cmds,
        "insts": insts,
        "br_mis": br_mis,
        "br_taken": br_taken,
    }


def analytical_model(
    fmt: dict,
    insts: dict,
    br_mis: int,
    br_taken: int = 0,
    in_dim: int = 128,
    out_rows: int = 16,
) -> dict:
    """Compute theoretical operation counts and mechanistic O3+GDDR6 execution cycles.

    - Operation counts & PIM term: independent from format rules and GDDR6 timing.
    - PNM core term: FuncUnitConfig/BaseO3CPU FU issue widths, L1D hit serialization,
      taken-branch fetch breaks, and misprediction pipeline flush.
    - DRAM term: 64B cache-line misses (2x32B GDDR6 bursts) minus L2 survival, scaled by
      ROB/SQ RFO exposure and expected refresh overhead.
    """
    n_units = out_rows  # 16 weight bank units (input activation stays BF16)
    elem_reads = in_dim * n_units  # 2,048 elements
    if fmt["bsize"] > 0:
        blk_scale_reads = (in_dim // fmt["bsize"]) * n_units
    else:
        blk_scale_reads = 0
    tensor_scale_reads = 1 if fmt["has_global"] else 0  # weight global scale only
    total_scale_reads = blk_scale_reads + tensor_scale_reads
    bf16_writes = in_dim * n_units  # 2,048 BF16 elements
    pim_cmds = (in_dim // 16) + (in_dim // 16) + 1  # 8 COPY_BKGB + 8 MAC_ABK + 1 RD_MAC = 17

    # 1. PNM core compute + branch breaks/misprediction cycles (BaseO3CPU + FuncUnitConfig + L1DCache)
    # IntALU=6, IntMult=2 (opLat=3), FP_ALU=4 (opLat=2), FP_MultDiv=2 (Mult=4, Misc=3),
    # RdWrPort=4 (L1D hit=3 cyc -> 5/6 cyc/read load-use), fetch/issueWidth=8, flush depth=7
    issue_w = 8.0
    int_alu_w = 6.0
    br_pen = 7.0
    rob_entries = 192
    l2_assoc = 8

    i_alu = insts.get("IntAlu", 0)
    i_mul = insts.get("IntMult", 0)
    i_fcvt = insts.get("FloatAdd", 0) + insts.get("FloatCvt", 0) + insts.get("FloatCmp", 0)
    i_fmul = insts.get("FloatMult", 0)
    i_fmisc = insts.get("FloatMisc", 0)
    i_fp_tot = i_fcvt + i_fmul + i_fmisc
    i_mem_r = insts.get("MemRead", 0) + insts.get("FloatMemRead", 0)
    i_mem_w = insts.get("MemWrite", 0) + insts.get("FloatMemWrite", 0)

    # Parallel Int+FP pipe when IntALU hides FP, vs serialized FP critical chain on low-IntILP loops
    c_pipe = max(
        i_alu / int_alu_w + i_fp_tot / issue_w,
        i_alu / issue_w + (2.0 * i_fcvt + 2.0 * i_fmul + 3.0 * i_fmisc) / 3.0,
    )
    c_pnm_exec = c_pipe + 1.5 * i_mul + (5.0 / 6.0) * i_mem_r + 0.25 * i_mem_w
    c_pnm_theo = round(c_pnm_exec + br_taken / issue_w + br_pen * br_mis)

    # 2. DRAM 64B cache-line traffic & GDDR6 dual-32B burst timing with L2 residency & ROB/SQ overlap
    # 4-bit packs 64 elems/32B col -> 1 CL/unit; 6/8-bit packs 32 elems/32B col -> 2 CL/unit
    n_elem_cl = (1 if fmt["bits"] == 4 else 2) * n_units
    n_scale_cl = (n_units if fmt["bsize"] > 0 else 0) + (1 if fmt["has_global"] else 0)
    n_rfo_cl = (in_dim * 2 // 64) * n_units  # 64 BF16 destination 64B cache lines
    n_l2_warm = (l2_assoc if fmt["bsize"] > 0 else 0) + (
        l2_assoc if (fmt["bits"] == 4 and fmt["bsize"] == 16) else 0
    )
    n_src_miss_cl = n_elem_cl + n_scale_cl - n_l2_warm

    p = GDDR6
    # 64B CL splits into two 32B GDDR6 bursts: 1st opens/conflicts row, 2nd is same-row hit (+nCCDS)
    tau_rd_conf_64b = p["nRP"] + p["nRCDRD"] + p["nCL"] + p["nBL"] + p["nCCDS"]
    tau_rd_miss_64b = p["nRCDRD"] + p["nCL"] + p["nBL"] + p["nCCDS"]
    rfo_exp = min(0.55, max(0.40, rob_entries / max(c_pnm_exec / n_rfo_cl, 1.0)))

    raw_dram_tck = n_src_miss_cl * tau_rd_conf_64b + rfo_exp * n_rfo_cl * tau_rd_miss_64b
    ref_tck = raw_dram_tck * (p["nRP"] + p["nRFCab"]) / p["nREFI"]
    dram_tck = raw_dram_tck + ref_tck
    c_dram_theo = round(dram_tck * DRAM_TO_CPU)

    # 3. PIM execution cycles from GDDR6 timing parameters + CPU uncached issue latency
    # 7*nCCDS (8 COPY_BKGB) + 7*nCCDL (8 MAC_ABK) + nCL + nBL (1 RD_MAC)
    pim_dev_tck = 7 * p["nCCDS"] + 7 * p["nCCDL"] + p["nCL"] + p["nBL"]
    c_pim_theo = round(pim_cmds * 49 + pim_dev_tck * DRAM_TO_CPU)

    c_total_theo = c_pnm_theo + c_dram_theo + c_pim_theo

    return {
        "elem_reads": elem_reads,
        "blk_scale_reads": blk_scale_reads,
        "tensor_scale_reads": tensor_scale_reads,
        "total_scale_reads": total_scale_reads,
        "bf16_writes": bf16_writes,
        "theo_pim_cmds": pim_cmds,
        "theo_pnm_cycles": c_pnm_theo,
        "theo_dram_cycles": c_dram_theo,
        "theo_pim_cycles": c_pim_theo,
        "theo_total_cycles": c_total_theo,
    }


def plot_figures(rows, mc_rows=None):
    # Split 8 formats into two 4-format groups to strictly respect figures.pdf limits (<= 5 X items)
    grp_a = ["INT8", "MXINT8", "MXFP8-E4M3", "MXFP8-E5M2"]
    grp_b = ["MXFP6-E2M3", "MXFP6-E3M2", "MXFP4-E2M1", "NVFP4"]

    # 1. Normalized conversion execution time (Analytical Model vs PIMPrism, 1 Core)
    for suffix, cats in [("8bit", grp_a), ("sub8", grp_b)]:
        d = {}
        for r in rows:
            if r["format"] in cats:
                d[(r["format"], "Analytical Model")] = 1.0
                d[(r["format"], "PIMPrism")] = float(r["norm_sim_vs_theo"])
        plot_grouped_bars(
            out_path=RESULTS_DIR / f"fig_v3_norm_cycles_{suffix}.png",
            categories=cats,
            series_names=["Analytical Model", "PIMPrism"],
            data=d,
            ylabel="Normalized Execution Time",
            xlabel="Numeric Format",
            ylim=(0.0, 1.4),
            yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4],
            colors=PALETTE_2,
            figsize=(8.0, 4.5),
            ref_line=1.0,
            xticklabels=[c.replace("-", "\n") for c in cats],
        )

    # 2. DRAM access counts and PIM command counts (PIMPrism measured, 1 Core)
    for suffix, cats in [("8bit", grp_a), ("sub8", grp_b)]:
        d = {}
        for r in rows:
            if r["format"] in cats:
                d[(r["format"], "DRAM Read Reqs")] = int(r["sim_dram_read_reqs"])
                d[(r["format"], "DRAM Write Reqs")] = int(r["sim_dram_write_reqs"])
                d[(r["format"], "PIM Commands")] = int(r["sim_pim_cmds"])
        plot_grouped_bars(
            out_path=RESULTS_DIR / f"fig_v3_access_pim_{suffix}.png",
            categories=cats,
            series_names=["DRAM Read Reqs", "DRAM Write Reqs", "PIM Commands"],
            data=d,
            ylabel="Access / Command Count",
            xlabel="Numeric Format",
            ylim=(0, 260),
            yticks=[0, 50, 100, 150, 200, 250],
            colors=PALETTE_3,
            figsize=(8.0, 4.5),
            xticklabels=[c.replace("-", "\n") for c in cats],
        )

    # 3. 4-component breakdown (stacked bar chart, 1 Core)
    comps = ["Conversion Compute", "DRAM Wait", "PIM Issue", "PIM Execution"]
    for suffix, cats in [("8bit", grp_a), ("sub8", grp_b)]:
        d = {}
        for r in rows:
            if r["format"] in cats:
                d[(r["format"], "Conversion Compute")] = float(r["conv_comp_pct"])
                d[(r["format"], "DRAM Wait")] = float(r["dram_wait_pct"])
                d[(r["format"], "PIM Issue")] = float(r["pim_issue_pct"])
                d[(r["format"], "PIM Execution")] = float(r["pim_dev_pct"])
        plot_stacked_bars(
            out_path=RESULTS_DIR / f"fig_v3_breakdown_{suffix}.png",
            categories=cats,
            components=comps,
            data=d,
            ylabel="Execution Time Share (%)",
            xlabel="Numeric Format",
            ylim=(0, 105),
            yticks=[0, 20, 40, 60, 80, 100],
            colors=STACK_PALETTE_4,
            figsize=(8.0, 4.5),
            xticklabels=[c.replace("-", "\n") for c in cats],
        )

    if not mc_rows:
        return

    # 4. Multi-core 4-component breakdowns for 32 Core and 128 Core
    for cores in (32, 128):
        sub_rows = [r for r in mc_rows if int(r["cores"]) == cores]
        for suffix, cats in [("8bit", grp_a), ("sub8", grp_b)]:
            d = {}
            for r in sub_rows:
                if r["format"] in cats:
                    d[(r["format"], "Conversion Compute")] = float(r["conv_comp_pct"])
                    d[(r["format"], "DRAM Wait")] = float(r["dram_wait_pct"])
                    d[(r["format"], "PIM Issue")] = float(r["pim_issue_pct"])
                    d[(r["format"], "PIM Execution")] = float(r["pim_dev_pct"])
            plot_stacked_bars(
                out_path=RESULTS_DIR / f"fig_v3_breakdown_c{cores}_{suffix}.png",
                categories=cats,
                components=comps,
                data=d,
                ylabel="Execution Time Share (%)",
                xlabel="Numeric Format",
                ylim=(0, 105),
                yticks=[0, 20, 40, 60, 80, 100],
                colors=STACK_PALETTE_4,
                figsize=(8.0, 4.5),
                xticklabels=[c.replace("-", "\n") for c in cats],
            )


def collect_multicore_rows(w_bf16: int) -> list[dict]:
    """Assemble 1-core, 32-core, and 128-core breakdown rows from existing simulation directories."""
    mc_rows = []
    core_dirs = [(1, RUNS_DIR), (32, RUNS_DIR / "c32"), (128, RUNS_DIR / "c128")]
    c1_cycles = {}
    for cores, base_dir in core_dirs:
        if not base_dir.exists():
            continue
        for f in FORMATS:
            run_dir = base_dir / f["tag"]
            if not (run_dir / "stats.txt").exists():
                continue
            meas = parse_gem5_run(run_dir)
            assert meas["bits_pass"], f"Bit verification failed on cores={cores} {f['name']}"
            assert meas["unattr"] == 0, f"Unattributed cycles != 0 on cores={cores} {f['name']}: {meas['unattr']}"
            assert meas["pim_cmds"] == 17, f"PIM cmd mismatch on cores={cores} {f['name']}"
            if cores == 1:
                c1_cycles[f["name"]] = meas["w_total"]
            base_c1 = c1_cycles.get(f["name"], meas["w_total"])
            mc_rows.append({
                "cores": cores,
                "format": f["name"],
                "sim_total_cycles": meas["w_total"],
                "speedup_vs_1core": round(base_c1 / meas["w_total"], 2),
                "slowdown_vs_bf16": round(meas["w_total"] / w_bf16, 2),
                "sim_conv_comp_cycles": meas["conv_comp"],
                "sim_dram_wait_cycles": meas["dram_wait"],
                "sim_pim_issue_cycles": meas["pim_issue"],
                "sim_pim_dev_cycles": meas["pim_dev"],
                "sim_unattr_cycles": meas["unattr"],
                "c0_active_run_cycles": meas["active_run_c0"],
                "conv_comp_pct": round(meas["conv_comp"] / meas["w_total"] * 100.0, 2),
                "dram_wait_pct": round(meas["dram_wait"] / meas["w_total"] * 100.0, 2),
                "pim_issue_pct": round(meas["pim_issue"] / meas["w_total"] * 100.0, 2),
                "pim_dev_pct": round(meas["pim_dev"] / meas["w_total"] * 100.0, 2),
                "sim_dram_read_reqs": meas["rd_reqs"],
                "sim_dram_write_reqs": meas["wr_reqs"],
                "sim_pim_cmds": meas["pim_cmds"],
                "source_sim": "PIMPrism",
            })
    return mc_rows


def collect_pim_summary_rows(base_meas: dict) -> list[dict]:
    """Assemble 1-core PIM-section analytical summary (conv measured + PIM analytical)."""
    cmd_keys = {"COPY_BKGB": "SbMovBkgbuf", "MAC_ABK": "AbMac", "RD_MAC": "RdReg"}
    theo_cmd = {"COPY_BKGB": 128 // 16, "MAC_ABK": 128 // 16, "RD_MAC": 1}
    n_cmd = sum(theo_cmd.values())

    issue_per_cmd = base_meas["pim_issue"] / base_meas["pim_cmds"]
    p = GDDR6
    pim_dev_tck = 7 * p["nCCDS"] + 7 * p["nCCDL"] + p["nCL"] + p["nBL"]
    theo_pim = round(n_cmd * issue_per_cmd + pim_dev_tck * DRAM_TO_CPU)

    rows = []
    for f in FORMATS:
        d = RUNS_DIR / f["tag"]
        m = parse_gem5_run(d)
        txt = (d / "stats.txt").read_text()
        cc = {k: int(re.search(rf"pim\.reqs::{v}\s+(\d+)", txt).group(1)) for k, v in cmd_keys.items()}
        conv = m["conv_comp"] + m["dram_wait"]
        sim_pim = m["pim_issue"] + m["pim_dev"]
        theo_total = conv + theo_pim
        rows.append({
            "format": f["name"],
            "bits_pass": m["bits_pass"],
            "conv_region_cycles": conv,
            "theo_pim_cycles": theo_pim,
            "sim_pim_cycles": sim_pim,
            "pim_error_pct": round(abs(sim_pim - theo_pim) / theo_pim * 100.0, 2),
            "theo_total_cycles": theo_total,
            "sim_total_cycles": m["w_total"],
            "total_error_pct": round(abs(m["w_total"] - theo_total) / theo_total * 100.0, 2),
            **{f"theo_{k}": v for k, v in theo_cmd.items()},
            **{f"sim_{k}": v for k, v in cc.items()},
        })
    return rows


def plot_pim_summary_figures(pim_rows: list[dict]) -> None:
    """Plot 1-core normalized execution time (conv measured + PIM analytical) and command counts."""
    grp_a = ["INT8", "MXINT8", "MXFP8-E4M3", "MXFP8-E5M2"]
    grp_b = ["MXFP6-E2M3", "MXFP6-E3M2", "MXFP4-E2M1", "NVFP4"]
    cmd_names = ["COPY_BKGB", "MAC_ABK", "RD_MAC"]
    by = {r["format"]: r for r in pim_rows}

    for suffix, cats in (("8bit", grp_a), ("sub8", grp_b)):
        data_time = {}
        for c in cats:
            data_time[(c, "Analytical Model")] = 1.0
            data_time[(c, "PIMPrism")] = float(by[c]["sim_total_cycles"]) / float(by[c]["theo_total_cycles"])
        plot_grouped_bars(
            out_path=RESULTS_DIR / f"fig_v3_norm_time_{suffix}.png",
            categories=cats,
            series_names=["Analytical Model", "PIMPrism"],
            data=data_time,
            ylabel="Normalized Execution Time",
            xlabel="Numeric Format",
            ylim=(0.0, 1.2),
            yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
            colors=PALETTE_2,
            figsize=(7.0, 4.5),
            ref_line=1.0,
            xticklabels=[c.replace("-", "\n") for c in cats],
        )

        data_cmd = {}
        for c in cats:
            for k in cmd_names:
                data_cmd[(k, c)] = float(by[c][f"sim_{k}"]) / float(by[c][f"theo_{k}"])
        plot_grouped_bars(
            out_path=RESULTS_DIR / f"fig_v3_cmd_counts_{suffix}.png",
            categories=cmd_names,
            series_names=cats,
            data=data_cmd,
            ylabel="Normalized Issue Count",
            xlabel="PIM Command",
            ylim=(0.0, 1.2),
            yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
            colors=PALETTE_4,
            figsize=(7.0, 4.5),
            ref_line=1.0,
            legend_ncol=2,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--resummarize", action="store_true")
    args = ap.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        with open(RESULTS_DIR / "v3_format_simulation.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        mc_csv = RESULTS_DIR / "v3_multicore_breakdown.csv"
        mc_rows = list(csv.DictReader(open(mc_csv, newline=""))) if mc_csv.exists() else []
        plot_figures(rows, mc_rows)
        pim_csv = RESULTS_DIR / "v3_pim_summary.csv"
        if pim_csv.exists():
            with open(pim_csv, newline="") as f:
                plot_pim_summary_figures(list(csv.DictReader(f)))
        return

    if not args.resummarize:
        print("[V3] Exporting real Llama-3.1-8B Layer 0 q_proj tiles and compiling gem5 binary...")
        bin_path = build_real_tile_binary()

        jobs_1c = [("bf16_base", "0 128 1 1 1 0")] + [
            (f["tag"], f"{f['id']} 128 1 0 1 0") for f in FORMATS
        ]
        print(f"[V3] Running {len(jobs_1c)} 1-core gem5 simulations in parallel...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=9) as ex:
            list(ex.map(lambda j: run_gem5_case(bin_path, j[0], j[1], cores=1), jobs_1c))

        for cores, workers in [(32, 8), (128, 4)]:
            jobs_mc = [(f["tag"], f"{f['id']} 128 1 0 {cores} 0") for f in FORMATS]
            subdir = RUNS_DIR / f"c{cores}"
            print(f"[V3] Running {len(jobs_mc)} {cores}-core gem5 simulations (workers={workers})...")
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(lambda j: run_gem5_case(bin_path, j[0], j[1], cores=cores, runs_subdir=subdir), jobs_mc))

    base_meas = parse_gem5_run(RUNS_DIR / "bf16_base")
    w_bf16 = base_meas["w_total"]

    rows = []
    for f in FORMATS:
        meas = parse_gem5_run(RUNS_DIR / f["tag"])
        assert meas["bits_pass"], f"Bit verification failed on {f['name']}"
        assert meas["unattr"] == 0, f"Unattributed cycles != 0 on {f['name']}: {meas['unattr']}"
        theo = analytical_model(f, meas["insts"], meas["br_mis"], meas["br_taken"])
        assert meas["pim_cmds"] == theo["theo_pim_cmds"], f"PIM cmd mismatch on {f['name']}"

        err_pct = abs(meas["w_total"] - theo["theo_total_cycles"]) / theo["theo_total_cycles"] * 100.0
        norm_meas = meas["w_total"] / theo["theo_total_cycles"]
        slowdown_vs_bf16 = meas["w_total"] / w_bf16

        rows.append({
            "format": f["name"],
            "bits": f["bits"],
            "block_size": f["bsize"],
            "bf16_base_cycles": w_bf16,
            "theo_pnm_cycles": theo["theo_pnm_cycles"],
            "theo_dram_cycles": theo["theo_dram_cycles"],
            "theo_pim_cycles": theo["theo_pim_cycles"],
            "theo_total_cycles": theo["theo_total_cycles"],
            "sim_total_cycles": meas["w_total"],
            "error_pct": round(err_pct, 2),
            "norm_sim_vs_theo": round(norm_meas, 4),
            "slowdown_vs_bf16": round(slowdown_vs_bf16, 2),
            "sim_conv_comp_cycles": meas["conv_comp"],
            "sim_dram_wait_cycles": meas["dram_wait"],
            "sim_pim_issue_cycles": meas["pim_issue"],
            "sim_pim_dev_cycles": meas["pim_dev"],
            "sim_unattr_cycles": meas["unattr"],
            "conv_comp_pct": round(meas["conv_comp"] / meas["w_total"] * 100.0, 2),
            "dram_wait_pct": round(meas["dram_wait"] / meas["w_total"] * 100.0, 2),
            "pim_issue_pct": round(meas["pim_issue"] / meas["w_total"] * 100.0, 2),
            "pim_dev_pct": round(meas["pim_dev"] / meas["w_total"] * 100.0, 2),
            "theo_elem_reads": theo["elem_reads"],
            "theo_scale_reads": theo["total_scale_reads"],
            "theo_bf16_writes": theo["bf16_writes"],
            "theo_pim_cmds": theo["theo_pim_cmds"],
            "sim_dram_read_reqs": meas["rd_reqs"],
            "sim_dram_write_reqs": meas["wr_reqs"],
            "sim_pim_cmds": meas["pim_cmds"],
            "source_pnm": "PIMPrism insts/branches + model",
            "source_dram_pim": "Analytical (GDDR6 + L2/ROB)",
            "source_sim": "PIMPrism",
        })

    out_csv = RESULTS_DIR / "v3_format_simulation.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    mc_rows = collect_multicore_rows(w_bf16)
    if mc_rows:
        mc_csv = RESULTS_DIR / "v3_multicore_breakdown.csv"
        with open(mc_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(mc_rows[0].keys()))
            w.writeheader()
            w.writerows(mc_rows)

    plot_figures(rows, mc_rows)

    pim_rows = collect_pim_summary_rows(base_meas)
    pim_csv = RESULTS_DIR / "v3_pim_summary.csv"
    with open(pim_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pim_rows[0].keys()))
        w.writeheader()
        w.writerows(pim_rows)
    plot_pim_summary_figures(pim_rows)

    print(f"[V3] BF16 baseline: {w_bf16} cycles (unattr={base_meas['unattr']})")
    for r in rows:
        print(
            f"[V3] {r['format']:10s} | Theo={r['theo_total_cycles']:6d} Sim={r['sim_total_cycles']:6d} "
            f"(err={r['error_pct']:5.2f}%, {r['slowdown_vs_bf16']:5.1f}x BF16) | "
            f"RD={r['sim_dram_read_reqs']} WR={r['sim_dram_write_reqs']} PIM={r['sim_pim_cmds']} | "
            f"Unattr={r['sim_unattr_cycles']}"
        )
    if mc_rows:
        print("[V3] Multi-core breakdown summary:")
        for mr in mc_rows:
            print(
                f"  cores={mr['cores']:3d} | {mr['format']:10s} | tot={mr['sim_total_cycles']:5d} ({mr['speedup_vs_1core']:4.2f}x vs 1c) | "
                f"comp={mr['conv_comp_pct']:5.2f}% dram={mr['dram_wait_pct']:5.2f}% "
                f"pim_iss={mr['pim_issue_pct']:4.2f}% pim_dev={mr['pim_dev_pct']:4.2f}% (c0_run={mr['c0_active_run_cycles']})"
            )


if __name__ == "__main__":
    main()
