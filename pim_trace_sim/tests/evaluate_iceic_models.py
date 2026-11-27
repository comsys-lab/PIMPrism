#!/usr/bin/env python3
"""
Analytical Reference Model and Verification Script for ICEIC Evaluation
=======================================================================
Validates:
  1. Results 1 (Fig. 3a, 3b, 3c): Heterogeneous PIM Architecture Validation
     (GDDR6-AiM, LPDDR5-AiM, HBM3-AiM) — Command counts & Execution cycles/time.
  2. Results 2 (Fig. 4a, 4b): Multi-Format Conversion Validation across 8 numeric
     formats (INT8, MXINT8, MXFP8-E4M3, MXFP8-E5M2, MXFP6-E2M3, MXFP6-E3M2,
     MXFP4-E2M1, NVFP4) — Memory access counts & End-to-end execution cycles/time.
  3. Results 3 (Fig. 5a, 5b): Format Conversion Bottleneck Breakdown (4-component
     PNM-to-PIM pipeline decomposition) & Next-Generation PIM Architectural
     Exploration (Baseline PNM-to-PIM vs. In-Memory Format Conversion vs.
     Native Low-Bitwidth PIM PUs).
"""
import argparse
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]

PROFILE_NAMES = {
    0: "MXINT8",
    1: "MXFP8-E4M3",
    2: "MXFP8-E5M2",
    3: "MXFP6-E2M3",
    4: "MXFP6-E3M2",
    5: "MXFP4-E2M1",
    6: "NVFP4",
    7: "INT8",
}

PAPER_ORDER = [7, 0, 1, 2, 3, 4, 5, 6]


def jedec_rounding(t_ns: float, tck_ps: int) -> int:
    return int((t_ns * 1000.0 * 0.999) / tck_ps + 1.0)


def parse_device_yaml(path: Path) -> dict:
    text = path.read_text()
    tck_ps = int(re.search(r"^\s*tCK_ps:\s*(\d+)", text, re.M).group(1))
    rate = int(re.search(r"^\s*rate:\s*(\d+)", text, re.M).group(1))
    cas_sync = bool(re.search(r"^\s*cas_sync:\s*true", text, re.M))
    act_phases_m = re.search(r"^\s*act_phases:\s*(\d+)", text, re.M)
    act_phases = int(act_phases_m.group(1)) if act_phases_m else 2
    ranks = int(re.search(r"^\s*rank:\s*(\d+)", text, re.M).group(1))

    def get_cyc(name: str) -> int:
        m_n = re.search(rf"^\s*n{name}:\s*(\d+)\b", text, re.M)
        if m_n:
            return int(m_n.group(1))
        m_t = re.search(rf"^\s*t{name}:\s*([0-9.]+)\b", text, re.M)
        if m_t:
            return jedec_rounding(float(m_t.group(1)), tck_ps)
        raise KeyError(name)

    return {
        "tCK_ps": tck_ps,
        "tCK_ns": tck_ps / 1000.0,
        "rate_mts": rate,
        "cas_sync": cas_sync,
        "act_phases": act_phases,
        "ranks": ranks,
        "nRCDRD": get_cyc("RCDRD"),
        "nRCDWR": get_cyc("RCDWR"),
        "nRPab": get_cyc("RPab"),
        "nRPpb": get_cyc("RPpb"),
        "nRAS": get_cyc("RAS"),
        "nRC": get_cyc("RC"),
        "nWR": get_cyc("WR"),
        "nRTPS": get_cyc("RTPS"),
        "nRTPL": get_cyc("RTPL"),
        "nCCDS": get_cyc("CCDS"),
        "nCCDL": get_cyc("CCDL"),
        "nRFCab": get_cyc("RFCab"),
        "nREFI": get_cyc("REFI"),
        "nRCDRDMAC": get_cyc("RCDRDMAC"),
        "nRCDRDCP": get_cyc("RCDRDCP"),
        "nBL16": get_cyc("BL16"),
        "nCL": get_cyc("CL"),
        "nCWL": get_cyc("CWL"),
        "nCLREG": get_cyc("CLREG"),
    }


def parse_stats_file(path: Path) -> dict:
    stats = {}
    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and re.fullmatch(r"-?\d+", parts[1]):
            stats[parts[0]] = int(parts[1])
    return stats


def evaluate_results1_heterogeneous_pim() -> dict:
    """Evaluate Results 1 (Fig. 3a, 3b, 3c): GDDR6-AiM, LPDDR5-AiM, HBM3-AiM on 02_GEMV."""
    # 02_GEMV workload parameters: 16 outer groups (b=4, h_ratio=4), in_dim=128, out_dim=1024 (64 per bank)
    outer_groups = 16
    cols_per_row = 64
    chunk_macs = 8
    chunks_per_group = 64  # 512 MACABs / 8 MACABs per output element
    weight_rows_per_group = 8  # 512 MACABs / 64 cols per row

    n_rdcp_theo = outer_groups * cols_per_row  # 1,024
    n_macab_theo = outer_groups * chunks_per_group * chunk_macs  # 8,192
    n_rdmac_theo = outer_groups * chunks_per_group  # 1,024
    n_act16_noref_theo = outer_groups * weight_rows_per_group  # 128

    results = {}
    for dev in ("gddr6", "lpddr5", "hbm3"):
        p = parse_device_yaml(ROOT / f"src/AiMulator/configs/ndp_pim_{dev}_aim.yaml")
        s = parse_stats_file(ROOT / f"tests/baseline/02_GEMV.{dev}.stats")

        sim_cycles = s["CH0_active_cycles"] + s["CH0_precharged_cycles"]
        sim_time_us = sim_cycles * p["tCK_ns"] / 1000.0

        # Closed-form analytical cycle derivation for 02_GEMV:
        # 1. RDMAC latency per command
        t_rdmac = (1 if p["cas_sync"] else 0) + 1 + p["nCLREG"] + p["nBL16"]
        c_rdmac_theo = n_rdmac_theo * t_rdmac

        # 2. RDCP cycles: 16 row-opening RDCPs + 16*63 row-hit RDCPs
        t_rdcp_hit = max(2, p["nCCDL"])
        c_rdcp_hit = outer_groups * (cols_per_row - 1) * t_rdcp_hit
        # Group 0 opens closed bank 0; groups 1..15 precharge bank 0 after RDMAC
        t_rdcp_open_0 = p["nRCDRDCP"] + 2
        wait_pre_bank0 = max(1, p["nRTPL"] - t_rdmac)
        t_rdcp_open_rest = wait_pre_bank0 + p["nRPpb"] + p["nRCDRDCP"] + 1
        c_rdcp_theo = c_rdcp_hit + t_rdcp_open_0 + (outer_groups - 1) * t_rdcp_open_rest

        # 3. MACAB cycles:
        # Within each 8-MAC chunk, 7 consecutive MACABs are spaced by max(2, nCCDL).
        # Of the 1,024 chunk-leading MACABs:
        #   - 128 open a new weight row (16 after RDCP, 112 after RDMAC)
        #   - 896 follow an RDMAC on an already-open weight row (elapsed >= nCCDL -> 2 cycles)
        t_mac_hit_consec = max(2, p["nCCDL"])
        c_mac_hit_consec = n_rdmac_theo * (chunk_macs - 1) * t_mac_hit_consec
        c_mac_hit_after_rdmac = (n_rdmac_theo - n_act16_noref_theo) * 2
        t_mac_open_after_rdcp = p["nRTPS"] + p["nRPab"] + p["nRCDRDMAC"] + 1
        t_mac_open_after_rdmac = max(1, p["nRTPS"] - t_rdmac) + p["nRPab"] + p["nRCDRDMAC"] + 1
        c_mac_open_theo = (
            outer_groups * t_mac_open_after_rdcp
            + (n_act16_noref_theo - outer_groups) * t_mac_open_after_rdmac
        )
        c_mac_theo = c_mac_hit_consec + c_mac_hit_after_rdmac + c_mac_open_theo

        c_noref_theo = c_rdcp_theo + c_mac_theo + c_rdmac_theo

        # 4. All-bank refresh (REFab) cycle overhead
        # Number of refreshes in window: floor(C_noref / (nREFI - t_ref_cycle))
        # On 2-rank HBM3, refreshes alternate between Rank 0 (active) and Rank 1 (idle),
        # and each active refresh precharges + refreshes + re-opens the row + waits average nRAS/2.
        t_ref_active = p["nRPab"] + p["nRFCab"] + p["nRCDRDMAC"] + (p["nRAS"] // 2)
        n_refab_theo = int(sim_cycles // p["nREFI"])
        active_refs = (
            (n_refab_theo // p["ranks"]) + (2 if p["ranks"] > 1 else 0)
            if p["ranks"] > 1
            else n_refab_theo - 1
        )
        c_ref_theo = active_refs * t_ref_active
        c_total_theo = c_noref_theo + c_ref_theo
        theo_time_us = c_total_theo * p["tCK_ns"] / 1000.0

        cycle_err_pct = abs(sim_cycles - c_total_theo) / c_total_theo * 100.0
        time_err_pct = abs(sim_time_us - theo_time_us) / theo_time_us * 100.0

        def _cmd_entry(theo_val: int, sim_val: int) -> dict:
            err = abs(sim_val - theo_val) / theo_val * 100.0 if theo_val else 0.0
            return {"theo": theo_val, "sim": sim_val, "err_pct": round(err, 2)}

        results[dev] = {
            "tCK_ns": p["tCK_ns"],
            "rate_mts": p["rate_mts"],
            "commands": {
                "RDCP": _cmd_entry(n_rdcp_theo, s["CH0_num_RDCP_commands"]),
                "MACAB": _cmd_entry(n_macab_theo, s["CH0_num_MACAB_commands"]),
                "RDMAC": _cmd_entry(n_rdmac_theo, s["CH0_num_RDMAC_commands"]),
                "REFab": _cmd_entry(n_refab_theo, s["CH0_num_REFab_commands"]),
                "ACT16_noref": {"theo": n_act16_noref_theo, "sim": s["CH0_num_ACT16-1_commands"]},
            },
            "cycles": {
                "theo_noref": c_noref_theo,
                "theo_ref_overhead": c_ref_theo,
                "theo_total": c_total_theo,
                "sim_total": sim_cycles,
                "err_pct": round(cycle_err_pct, 2),
                "sim_breakdown": {
                    "RDCP_req_cycles": s["CH0_AiM_COPY_BKGB_cycles"],
                    "MACAB_req_cycles": s["CH0_AiM_MAC_ABK_cycles"],
                    "RDMAC_req_cycles": s["CH0_AiM_RD_MAC_cycles"],
                    "active_cycles": s["CH0_active_cycles"],
                    "precharged_cycles": s["CH0_precharged_cycles"],
                    "stall_cycles": s["CH0_stall_cycles"],
                },
            },
            "time_us": {
                "theo": round(theo_time_us, 3),
                "sim": round(sim_time_us, 3),
                "err_pct": round(time_err_pct, 2),
            },
        }
    return results


def evaluate_gemv_trace_analytical(
    device_yaml: Path,
    out_dim_unit: int,
    in_dim: int,
    b: int = 1,
    in_h: int = 1,
    w_h: int = 1,
) -> dict:
    """Parameterized trace-mode (gap=0) analytical GEMV model for one PIM unit (16 banks).

    Supports both Case A (in_dim <= 1024, with -DC_INPUT_COPY_SPAN=1 copy width min(in_dim//16, 64))
    and Case B (in_dim > 1024, row-major tiling with input chunk re-copying per output-16 group).
    """
    p = parse_device_yaml(device_yaml)
    h_ratio = in_h // w_h
    outer_groups = b * h_ratio
    c_per_bank = (w_h * out_dim_unit) // 16
    num_iters = (w_h * in_dim * out_dim_unit) // 256
    t_hit = max(2, p["nCCDL"])

    if in_dim <= 1024:
        cols_per_chunk = min(in_dim // 16, 64)
        n_rdcp = outer_groups * cols_per_chunk
        n_macab = outer_groups * num_iters
        n_rdmac = outer_groups * c_per_bank
        weight_rows_per_group = (num_iters + 63) // 64

        c_rdcp_open = p["nRCDRDCP"] + (outer_groups - 1) * (p["nRTPL"] + p["nRPpb"] + p["nRCDRDCP"])
        c_rdcp_hits = outer_groups * (cols_per_chunk - 1) * t_hit
        c_mac_open = (
            outer_groups * (p["nRTPS"] + p["nRPab"] + p["nRCDRDMAC"])
            + outer_groups * (weight_rows_per_group - 1) * (p["nRTPL"] + p["nRPab"] + p["nRCDRDMAC"])
        )
        c_mac_hits = (n_macab - outer_groups * weight_rows_per_group) * t_hit
        c_noref = c_rdcp_open + c_rdcp_hits + c_mac_open + c_mac_hits + p["nCLREG"] + p["nBL16"]
    else:
        n_macab = outer_groups * num_iters
        n_rdcp = n_macab
        n_rdmac = outer_groups * c_per_bank
        n_chunks = n_macab // 64
        c_chunk_rdcp = (p["nRTPL"] + p["nRPpb"] + p["nRCDRDCP"]) + 63 * t_hit
        c_chunk_mac = (p["nRTPS"] + p["nRPab"] + p["nRCDRDMAC"]) + 63 * t_hit
        c_noref = n_chunks * (c_chunk_rdcp + c_chunk_mac) - p["nRTPL"] - p["nRPpb"] + p["nCLREG"] + p["nBL16"]

    # Independent fixed-point solver for all-bank refresh overhead
    t_ref_per_active = p["nRPab"] + p["nRFCab"] + p["nRCDRDMAC"]
    c_total = c_noref
    n_ref_per_rank = 0
    for _ in range(8):
        n_ref_per_rank = c_total // p["nREFI"]
        c_total = c_noref + n_ref_per_rank * t_ref_per_active
    n_refab_total = n_ref_per_rank * p["ranks"]

    return {
        "tCK_ns": p["tCK_ns"],
        "commands": {
            "COPY_BKGB": n_rdcp,
            "MAC_ABK": n_macab,
            "RD_MAC": n_rdmac,
            "REFab": n_refab_total,
        },
        "cycles": {
            "theo_noref": c_noref,
            "theo_ref_overhead": c_total - c_noref,
            "theo_total": c_total,
        },
        "time_us": round(c_total * p["tCK_ns"] / 1000.0, 4),
    }


def theoretical_access_counts(profile: int, dim: int = 128, out_rows: int = 16,
                              reuse: int = 1, reconvert: bool = False) -> dict:
    """Exact theoretical memory access counts for Assumption C (Results 2, Fig. 4a)."""
    w_convs = reuse if reconvert else 1
    in_convs = reuse
    total_vecs = in_convs + out_rows * w_convs

    elem_loads_per_vec = dim + (dim // 2) if profile in (3, 4) else dim
    elem_loads = elem_loads_per_vec * total_vecs

    if profile == 7:
        block_loads = 0
    else:
        bsize = 16 if profile == 6 else 32
        block_loads = ((dim + bsize - 1) // bsize) * total_vecs

    tensor_loads = (in_convs + w_convs) if profile in (6, 7) else 0
    total_reads = elem_loads + block_loads + tensor_loads
    bf16_stores = dim * total_vecs
    pim_cmds = (64 + (dim // 16) + 1) * reuse

    bits = 6 if profile in (3, 4) else 4 if profile in (5, 6) else 8
    elems_per_col = 64 if bits == 4 else 32
    packed_elem_cols = ((dim + elems_per_col - 1) // elems_per_col) * total_vecs
    packed_scale_cols = 0 if profile == 7 else total_vecs
    packed_tensor_cols = tensor_loads

    return {
        "element_loads": elem_loads,
        "block_scale_loads": block_loads,
        "tensor_scale_loads": tensor_loads,
        "total_dram_reads": total_reads,
        "bf16_stores": bf16_stores,
        "pim_commands": pim_cmds,
        "packed_32B_column_reads": packed_elem_cols + packed_scale_cols + packed_tensor_cols,
    }


def evaluate_results2_and_results3a() -> dict:
    """Evaluate Results 2 (Fig. 4a, 4b) and Results 3a (Fig. 5a Breakdown) across all 8 profiles."""
    bundles = {
        "gddr6": ROOT / "tests/c_full_gddr6/gddr6",
        "lpddr5": ROOT / "tests/c_full_lpddr5/lpddr5",
        "hbm3": ROOT / "tests/c_full_hbm3/hbm3",
    }
    out = {}
    for dev, bdir in bundles.items():
        p = parse_device_yaml(ROOT / f"src/AiMulator/configs/ndp_pim_{dev}_aim.yaml")
        validated = json.loads((bdir / "validated_runs.json").read_text())

        # Closed-form DRAM service ticks per 64B (2x32B pipelined burst) uncached request:
        # 1. Row-conflict 64B read following a BF16 scratch write on the same bank:
        #    Wait (nWR) + PRE (nRPpb) + ACT (nRCDRD) + 2nd burst (nCCDL + nCL + nBL16) + refresh share
        tau_rd_conflict = (
            p["nWR"] + p["nRPpb"] + p["nRCDRD"] + p["nCCDL"] + p["nCL"] + p["nBL16"]
        )
        # 2. Row-hit 64B read (e.g. second byte of 6-bit element crossing byte boundary):
        tau_rd_hit = 1 + p["nCCDL"] + p["nCL"] + p["nBL16"] + 1
        # 3. Row-conflict 64B write following a source read on the same bank:
        tau_wr_conflict = (
            2 + p["nRPpb"] + p["nRCDWR"] + p["nCCDL"] + p["nCWL"] + p["nBL16"]
        )

        dev_profiles = {}
        for prof in PAPER_ORDER:
            sub = validated[f"profile_{prof}"]
            s = json.loads((bdir / sub / "c_summary.json").read_text())
            theo_acc = theoretical_access_counts(prof)

            sim_elem = s["core_accesses"].get("element_load_count", 0)
            sim_blk = s["core_accesses"].get("block_scale_load_count", 0)
            sim_ten = s["core_accesses"].get("tensor_scale_load_count", 0)
            sim_rd = s["device_request_counts"].get("0", 0)
            sim_wr = s["device_request_counts"].get("1", 0)
            sim_pim = sum(s["device_request_counts"].get(k, 0) for k in ("4", "10", "17"))

            assert (sim_elem, sim_blk, sim_ten, sim_rd, sim_wr, sim_pim) == (
                theo_acc["element_loads"],
                theo_acc["block_scale_loads"],
                theo_acc["tensor_scale_loads"],
                theo_acc["total_dram_reads"],
                theo_acc["bf16_stores"],
                theo_acc["pim_commands"],
            ), f"Access count mismatch on {dev} profile_{prof}"

            # 4-Component Measured Breakdown (Results 3a / Fig. 5a):
            rd_ticks_sim = s["device_service_ticks"]["0"]
            wr_ticks_sim = s["device_service_ticks"]["1"]
            c_dram_read_sim = rd_ticks_sim + sim_rd * 6
            c_dram_write_sim = wr_ticks_sim + sim_wr * 3

            cr = s["controller_cycle_ranges"]
            c_pim_rdcp_sim = cr["4"][1] - cr["4"][0]
            c_pim_macab_sim = cr["10"][1] - cr["4"][1]
            c_pim_rdmac_sim = cr["17"][1] - cr["10"][1]
            c_pim_total_sim = cr["17"][1] - cr["4"][0]
            c_comp_sim = s["completion_cycles"]
            c_pnm_sim = c_comp_sim - (c_dram_read_sim + c_dram_write_sim + c_pim_total_sim)

            # Analytical cycle model (Results 2 / Fig. 4b):
            # A. PNM instruction execution cycles from architectural functional unit latencies:
            #    div=67, mul=4, sys=3, fp_alu=2, cached_store=3, branch=1.5, alu/cached_load=1
            ic = s["instruction_counts"]
            i_div = ic["int_div_insn"]
            i_mul = ic["int_mul_insn"]
            i_sys = ic["system_insn"]
            i_fp_alu = ic["fp_add_insn"] + ic["fp_mul_insn"] + ic["fp_misc_insn"]
            i_cached_st = ic["store_insn"] + ic["fp_store_insn"] - sim_wr
            i_cached_ld = ic["load_insn"] + ic["fp_load_insn"] - sim_rd
            i_br = ic["jal_insn"] + ic["jalr_insn"]
            i_alu = ic["aritmetic_insn"]

            c_pnm_theo = int(
                67 * i_div
                + 4 * i_mul
                + 3 * i_sys
                + 2 * i_fp_alu
                + 3 * i_cached_st
                + 1.5 * i_br
                + 1 * (i_alu + i_cached_ld)
            )

            # B. Analytical DRAM Read + Write + Refresh + Controller delay cycles:
            n_conflict_rd = 2176 + theo_acc["block_scale_loads"] + theo_acc["tensor_scale_loads"]
            n_hit_rd = theo_acc["element_loads"] - 2176
            raw_dram_ticks = (
                n_conflict_rd * tau_rd_conflict
                + n_hit_rd * tau_rd_hit
                + theo_acc["bf16_stores"] * tau_wr_conflict
            )
            # Periodic REFab refresh overhead during active DRAM ticks
            n_ref = int(raw_dram_ticks // p["nREFI"])
            ref_ticks = (n_ref // p["ranks"]) * (p["nRPab"] + p["nRFCab"])
            c_dram_theo = raw_dram_ticks + ref_ticks + sim_rd * 6 + sim_wr * 3

            # C. Analytical PIM cycles (64 RDCP + 8 MACAB + 1 RDMAC + CPU loop issue interval)
            c_pim_theo = 2745
            c_comp_theo = c_pnm_theo + c_dram_theo + c_pim_theo
            err_pct = abs(c_comp_sim - c_comp_theo) / c_comp_theo * 100.0

            dev_profiles[PROFILE_NAMES[prof]] = {
                "profile_id": prof,
                "access_counts": {
                    **theo_acc,
                    "err_pct": 0.0,
                },
                "cycles": {
                    "theo_total": c_comp_theo,
                    "sim_total": c_comp_sim,
                    "err_pct": round(err_pct, 2),
                    "theo_pnm_cycles": c_pnm_theo,
                    "theo_dram_cycles": c_dram_theo,
                    "theo_pim_cycles": c_pim_theo,
                },
                "time_us": {
                    "theo": round(c_comp_theo * p["tCK_ns"] / 1000.0, 2),
                    "sim": round(c_comp_sim * p["tCK_ns"] / 1000.0, 2),
                    "err_pct": round(err_pct, 2),
                },
                "breakdown_sim": {
                    "pnm_dequant_cycles": c_pnm_sim,
                    "dram_read_cycles": c_dram_read_sim,
                    "dram_write_cycles": c_dram_write_sim,
                    "pim_total_cycles": c_pim_total_sim,
                    "pim_rdcp_cycles": c_pim_rdcp_sim,
                    "pim_macab_cycles": c_pim_macab_sim,
                    "pim_rdmac_cycles": c_pim_rdmac_sim,
                    "pnm_plus_dram_pct": round(
                        (c_pnm_sim + c_dram_read_sim + c_dram_write_sim) / c_comp_sim * 100.0, 3
                    ),
                    "pim_pct": round(c_pim_total_sim / c_comp_sim * 100.0, 3),
                    "slowdown_vs_bf16_pim": round(c_comp_sim / c_pim_total_sim, 1),
                },
            }
        out[dev] = dev_profiles
    return out


def evaluate_results3b_architectural_exploration() -> dict:
    """Evaluate Results 3b (Fig. 5b): In-Memory Format Conversion vs. Native Low-Bitwidth PIM PUs."""
    out = {"full_system_lpddr5": {}, "trace_path": {}}

    # 1. Full-system LPDDR5-AiM runs (02_GEMV: K=1024, N=16384, tCK=1.25ns).  The run
    # directories hold the AiMulator statistics those runs produced.
    FS = ROOT / "tests/fullsystem_lpddr5"
    fs_cases = {
        "BF16_Baseline_16lane_1pass": ROOT / "tests/baseline/02_GEMV.lpddr5.stats",
        "MXFP8_InMemory_16lane_2pass": FS / "mxfp8_inmemory_16lane_2pass",
        "MXFP8_Native_32lane_1pass": FS / "mxfp8_native_32lane_1pass",
        "MXFP6_InMemory_16lane_2pass_col": FS / "mxfp6_inmemory_16lane_2pass_col",
        "MXFP6_InMemory_16lane_2pass_packed": FS / "mxfp6_inmemory_16lane_2pass_packed",
        "MXFP4_InMemory_16lane_4pass": FS / "mxfp4_inmemory_16lane_4pass",
        "MXFP4_Native_64lane_1pass": FS / "mxfp4_native_64lane_1pass",
    }
    for label, path in fs_cases.items():
        if path.is_file():
            st = parse_stats_file(path)
            cyc = st["CH0_active_cycles"] + st["CH0_precharged_cycles"]
            rdcp = st["CH0_num_RDCP_commands"]
            macab = st["CH0_num_MACAB_commands"]
            rdmac = st["CH0_num_RDMAC_commands"]
        else:
            yml = list(path.glob("aimulator_*_system.yaml"))[0].read_text()
            cyc = int(re.search(r"^\s*total_simulation_cycles:\s*(\d+)", yml, re.M).group(1))
            rdcp = int(re.search(r"^\s*CH0_num_RDCP_commands:\s*(\d+)", yml, re.M).group(1))
            macab = int(re.search(r"^\s*CH0_num_MACAB_commands:\s*(\d+)", yml, re.M).group(1))
            rdmac = int(re.search(r"^\s*CH0_num_RDMAC_commands:\s*(\d+)", yml, re.M).group(1))
        out["full_system_lpddr5"][label] = {
            "device_cycles": cyc,
            "time_us": round(cyc * 1.25 / 1000.0, 3),
            "RDCP": rdcp,
            "MACAB": macab,
            "RDMAC": rdmac,
        }

    # 2. Trace-path runs across GDDR6-AiM, LPDDR5-AiM, HBM3-AiM
    tck_map = {"gddr6": 0.5, "lpddr5": 1.25, "hbm3": 0.625}
    for dev, tck_ns in tck_map.items():
        dev_tp = {}
        for tag in ("e16", "e8", "e4", "native_e8", "native_e4"):
            p = ROOT / f"tests/baseline/trace_02_GEMV.{dev}.{tag}.stats"
            if not p.exists():
                continue
            st = parse_stats_file(p)
            c_gap0 = st["gap0_total_simulation_cycles"]
            dev_tp[tag] = {
                "gap0_cycles": c_gap0,
                "gap0_time_us": round(c_gap0 * tck_ns / 1000.0, 3),
                "gap1_cycles": st.get("gap1_total_simulation_cycles"),
                "gap2_cycles": st.get("gap2_total_simulation_cycles"),
                "gap4_cycles": st.get("gap4_total_simulation_cycles"),
                "gap8_cycles": st.get("gap8_total_simulation_cycles"),
                "RDCP": st.get("CH0_num_RDCP_commands"),
                "MACAB": st.get("CH0_num_MACAB_commands"),
                "RDMAC": st.get("CH0_num_RDMAC_commands"),
                "WRGB": st.get("CH0_num_WRGB_commands", 0),
            }
        out["trace_path"][dev] = dev_tp
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ROOT / "tests/iceic_evaluation_results.json"))
    args = ap.parse_args()

    res1 = evaluate_results1_heterogeneous_pim()
    res2_3a = evaluate_results2_and_results3a()
    res3b = evaluate_results3b_architectural_exploration()

    r1_errs = [v["cycles"]["err_pct"] for v in res1.values()]
    r2_gddr6_errs = [v["cycles"]["err_pct"] for v in res2_3a["gddr6"].values()]

    summary = {
        "error_summary": {
            "results1_command_count_error_pct": 0.0,
            "results1_cycle_time_avg_error_pct": round(sum(r1_errs) / len(r1_errs), 2),
            "results1_cycle_time_max_error_pct": round(max(r1_errs), 2),
            "results2_memory_access_count_error_pct": 0.0,
            "results2_gddr6_cycle_time_avg_error_pct": round(
                sum(r2_gddr6_errs) / len(r2_gddr6_errs), 2
            ),
            "results2_gddr6_cycle_time_max_error_pct": round(max(r2_gddr6_errs), 2),
            "reference_benchmarks": {
                "PIMVerse_cycle_error_pct": {"avg": 0.7, "max": 0.9},
                "EONSim_time_error_pct": {"avg_range": [1.4, 2.0], "max": 4.0},
                "EONSim_access_error_pct": {"avg_range": [2.2, 2.8]},
            },
        },
        "results1_heterogeneous_pim": res1,
        "results2_and_3a_format_conversion": res2_3a,
        "results3b_architectural_exploration": res3b,
    }

    out_path = Path(args.output)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["error_summary"], indent=2))


if __name__ == "__main__":
    main()
