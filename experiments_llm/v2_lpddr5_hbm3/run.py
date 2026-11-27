#!/usr/bin/env python3
"""Verification 2: Trace-path GEMV validation across GDDR6-AiM, LPDDR5-AiM, and HBM3-AiM."""

import argparse
import concurrent.futures
import csv
import pathlib
import re
import subprocess
import sys

EXP_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

TESTS_DIR = REPO_ROOT / "pim_trace_sim/tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import evaluate_iceic_models as eim
from common.gemv_shapes import get_decoder_gemvs
from common.models import PIM_DEVICES, TOKEN_COUNTS
from common.plot_style import PALETTE_2, PALETTE_4, plot_grouped_bars, plot_hierarchical_bars

HERE = pathlib.Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"
RESULTS_DIR = HERE / "results"

TOOLS_DIR = REPO_ROOT / "pim_trace_sim/tools"
SIM_BIN = REPO_ROOT / "pim_trace_sim/src/AiMulator/build/aimulator"
CFG_DIR = EXP_ROOT / "common" / "configs"


def prepare_device_include(dev: str) -> tuple[pathlib.Path, pathlib.Path]:
    """Create isolated per-device include dir with generated org_def.h."""
    inc = RUNS_DIR / f"inc_{dev}"
    inc.mkdir(parents=True, exist_ok=True)
    for f in TOOLS_DIR.iterdir():
        if f.suffix in (".c", ".h") and f.name != "org_def.h":
            dst = inc / f.name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(f)
    trace_yaml = CFG_DIR / PIM_DEVICES[dev]["trace_yaml"]
    subprocess.run(
        ["python3", str(TOOLS_DIR / "gen_org_def.py"), str(trace_yaml), "-o", str(inc / "org_def.h")],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return inc, trace_yaml


def parse_sim_out(text: str) -> dict:
    def get(k: str) -> int:
        m = re.search(rf"^\s*{re.escape(k)}:\s*(\d+)", text, re.M)
        return int(m.group(1)) if m else 0

    return {
        "cycles": get("total_simulation_cycles"),
        "COPY_BKGB": get("CH0_num_RDCP_commands"),
        "MAC_ABK": get("CH0_num_MACAB_commands"),
        "RD_MAC": get("CH0_num_RDMAC_commands"),
        "REFab": get("CH0_num_REFab_commands"),
    }


def run_one_gemv(
    dev: str,
    tag: str,
    inc: pathlib.Path,
    trace_yaml: pathlib.Path,
    out_dim_unit: int,
    in_dim: int,
    b: int,
    in_h: int,
    w_h: int,
) -> dict:
    """Compile 02_GEMV.c, generate trace, run AiMulator at gap=0, and run analytical model."""
    work_dir = RUNS_DIR / dev / tag
    work_dir.mkdir(parents=True, exist_ok=True)

    bin_path = work_dir / "gemv_trace"
    subprocess.run(
        [
            "gcc", "-O2", "-DPIM_SIM=0", "-DTRACE_MODE=1", "-DC_INPUT_COPY_SPAN=1",
            f"-DGEMV_IN_DIM={in_dim}",
            f"-DGEMV_OUT_DIM={out_dim_unit}",
            f"-DGEMV_BATCH={b}",
            f"-DGEMV_IN_HEAD={in_h}",
            f"-DGEMV_W_HEAD={w_h}",
            f"-I{inc}",
            str(inc / "02_GEMV.c"),
            str(inc / "pim_function.c"),
            str(inc / "function.c"),
            "-lm",
            "-o", str(bin_path),
        ],
        check=True,
    )

    host_tr = work_dir / "host.trace"
    host_tr.write_text(subprocess.check_output([str(bin_path)], text=True))

    pkt_tr = work_dir / "packet.trace"
    subprocess.run(
        ["python3", str(TOOLS_DIR / "trace_to_packet.py"), str(host_tr), "-o", str(pkt_tr), "--org", str(inc / "org_def.h")],
        check=True,
        stderr=subprocess.DEVNULL,
    )

    sim_stdout = subprocess.check_output(
        [str(SIM_BIN), "-f", str(trace_yaml), "-p", f"Frontend.path={pkt_tr}", "-p", "Frontend.gap=0"],
        text=True,
    )
    (work_dir / "sim.out").write_text(sim_stdout)
    sim = parse_sim_out(sim_stdout)

    dev_yaml = CFG_DIR / PIM_DEVICES[dev]["device_yaml"]
    theo = eim.evaluate_gemv_trace_analytical(dev_yaml, out_dim_unit, in_dim, b, in_h, w_h)
    return {"sim": sim, "theo": theo}


def plot_figures(dec_rows):
    # Generate normalized decoder layer GEMV cycle figures (per PIM device)
    for dev in ("gddr6", "lpddr5", "hbm3"):
        d_rows = [r for r in dec_rows if r["dev_key"] == dev]
        fig_d = {}
        for r in d_rows:
            sb = f"{int(r['seq_tokens']):,}"
            fig_d[(r["model"], sb, "Analytical Model")] = 1.0
            fig_d[(r["model"], sb, "PIMPrism")] = float(r["norm_sim_vs_theo"])
        plot_hierarchical_bars(
            out_path=RESULTS_DIR / f"fig_v2_norm_cycles_{dev}.png",
            top_groups=["Llama2-7B", "Llama-3.1-8B"],
            sub_groups=["1,024", "2,048"],
            series_names=["Analytical Model", "PIMPrism"],
            data=fig_d,
            ylabel="Normalized Decoder GEMV Cycles",
            ylim=(0.0, 1.2),
            yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
            sub_axis_label="Sequence Length (Tokens)",
            figsize=(8.0, 4.5),
            ref_line=1.0,
        )

    # Generate PIM command issue count comparison figures (16-unit GDDR6/LPDDR5 & 32-unit HBM3)
    cmds = ["COPY_BKGB", "MAC_ABK", "RD_MAC"]
    series_labels = [
        "Llama2-7B (1,024)",
        "Llama2-7B (2,048)",
        "Llama-3.1-8B (1,024)",
        "Llama-3.1-8B (2,048)",
    ]
    for dev, fname in [("gddr6", "fig_v2_cmd_counts_16u.png"), ("hbm3", "fig_v2_cmd_counts_32u.png")]:
        d_rows = [r for r in dec_rows if r["dev_key"] == dev]
        fig_c = {}
        for r in d_rows:
            sl = f"{r['model']} ({int(r['seq_tokens']):,})"
            fig_c[("COPY_BKGB", sl)] = float(r["sim_copy_bkgb"]) / float(r["theo_copy_bkgb"])
            fig_c[("MAC_ABK", sl)] = float(r["sim_mac_abk"]) / float(r["theo_mac_abk"])
            fig_c[("RD_MAC", sl)] = float(r["sim_rd_mac"]) / float(r["theo_rd_mac"])
        plot_grouped_bars(
            out_path=RESULTS_DIR / fname,
            categories=cmds,
            series_names=series_labels,
            data=fig_c,
            ylabel="Normalized Issue Count (vs. Analytical)",
            xlabel="PIM Command",
            ylim=(0.0, 1.2),
            yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
            colors=PALETTE_4,
            figsize=(8.0, 4.5),
            ref_line=1.0,
            legend_ncol=2,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        with open(RESULTS_DIR / "v2_decoder_summary.csv", newline="") as f:
            dec_rows = list(csv.DictReader(f))
        plot_figures(dec_rows)
        return

    dev_env = {dev: prepare_device_include(dev) for dev in ("gddr6", "lpddr5", "hbm3")}

    # 1. Re-measure 02_GEMV baseline (128 x 1024, b=4, in_h=4, w_h=1) with -DC_INPUT_COPY_SPAN=1
    base_rows = []
    for dev in ("gddr6", "lpddr5", "hbm3"):
        inc, trace_yaml = dev_env[dev]
        res = run_one_gemv(dev, "baseline_02_GEMV", inc, trace_yaml, 1024, 128, 4, 4, 1)
        sim, theo = res["sim"], res["theo"]
        err_pct = abs(sim["cycles"] - theo["cycles"]["theo_total"]) / theo["cycles"]["theo_total"] * 100.0
        base_rows.append({
            "device": PIM_DEVICES[dev]["label"],
            "theo_cycles": theo["cycles"]["theo_total"],
            "sim_cycles": sim["cycles"],
            "error_pct": round(err_pct, 2),
            "theo_copy_bkgb": theo["commands"]["COPY_BKGB"],
            "sim_copy_bkgb": sim["COPY_BKGB"],
            "theo_mac_abk": theo["commands"]["MAC_ABK"],
            "sim_mac_abk": sim["MAC_ABK"],
            "theo_rd_mac": theo["commands"]["RD_MAC"],
            "sim_rd_mac": sim["RD_MAC"],
            "theo_refab": theo["commands"]["REFab"],
            "sim_refab": sim["REFab"],
            "source_ref": "Analytical",
            "source_sim": "PIMPrism",
        })

    # 2. Run all unique decoder GEMV shapes across the 3 devices
    models = ["Llama2-7B", "Llama-3.1-8B"]
    tasks = []
    shape_cache = {}
    for dev in ("gddr6", "lpddr5", "hbm3"):
        n_units = PIM_DEVICES[dev]["units"]
        for model_name in models:
            for seq_tok in TOKEN_COUNTS:
                for g in get_decoder_gemvs(model_name, seq_tok, include_attention=True):
                    out_dim_total = g["out_dim"]
                    # Ensure out_dim_unit is divisible by 16 banks on 32-unit HBM3-AiM (e.g. Llama2-7B 11,008 -> 11,264)
                    if (out_dim_total // n_units) % 16 != 0:
                        out_dim_padded = ((out_dim_total + n_units * 16 - 1) // (n_units * 16)) * (n_units * 16)
                    else:
                        out_dim_padded = out_dim_total
                    out_dim_unit = out_dim_padded // n_units
                    key = (dev, out_dim_unit, g["in_dim"], g["b"], g["in_h"], g["w_h"])
                    if key not in shape_cache:
                        shape_cache[key] = f"u{out_dim_unit}_k{g['in_dim']}_b{g['b']}_ih{g['in_h']}_wh{g['w_h']}"
                        tasks.append((key, dev, shape_cache[key], out_dim_unit, g["in_dim"], g["b"], g["in_h"], g["w_h"]))

    print(f"[V2] Running {len(tasks)} unique GEMV trace-path simulations across 3 devices...")
    sim_results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        fut_map = {
            ex.submit(
                run_one_gemv, dev, tag, dev_env[dev][0], dev_env[dev][1], od_u, idim, b, inh, wh
            ): key
            for key, dev, tag, od_u, idim, b, inh, wh in tasks
        }
        for fut in concurrent.futures.as_completed(fut_map):
            key = fut_map[fut]
            sim_results[key] = fut.result()

    # 3. Assemble per-operator and per-decoder-layer tables
    op_rows = []
    dec_rows = []

    for dev in ("gddr6", "lpddr5", "hbm3"):
        n_units = PIM_DEVICES[dev]["units"]
        tck_ns = PIM_DEVICES[dev]["tck_ns"]
        dev_label = PIM_DEVICES[dev]["label"]

        for model_name in models:
            for seq_tok in TOKEN_COUNTS:
                sum_theo_cyc = 0
                sum_sim_cyc = 0
                sum_theo_cmd = {"COPY_BKGB": 0, "MAC_ABK": 0, "RD_MAC": 0, "REFab": 0}
                sum_sim_cmd = {"COPY_BKGB": 0, "MAC_ABK": 0, "RD_MAC": 0, "REFab": 0}

                for g in get_decoder_gemvs(model_name, seq_tok, include_attention=True):
                    out_dim_total = g["out_dim"]
                    if (out_dim_total // n_units) % 16 != 0:
                        out_dim_padded = ((out_dim_total + n_units * 16 - 1) // (n_units * 16)) * (n_units * 16)
                    else:
                        out_dim_padded = out_dim_total
                    out_dim_unit = out_dim_padded // n_units
                    key = (dev, out_dim_unit, g["in_dim"], g["b"], g["in_h"], g["w_h"])
                    res = sim_results[key]
                    sim, theo = res["sim"], res["theo"]

                    mult = g["layer_mult"]
                    t_cyc = theo["cycles"]["theo_total"] * mult
                    s_cyc = sim["cycles"] * mult
                    err = abs(s_cyc - t_cyc) / t_cyc * 100.0

                    sum_theo_cyc += t_cyc
                    sum_sim_cyc += s_cyc
                    for ck in sum_theo_cmd:
                        sum_theo_cmd[ck] += theo["commands"][ck] * mult
                        sum_sim_cmd[ck] += sim[ck] * mult

                    op_rows.append({
                        "device": dev_label,
                        "units": n_units,
                        "model": model_name,
                        "seq_tokens": seq_tok,
                        "op": g["op"],
                        "label": g["label"],
                        "out_dim_logical": out_dim_total,
                        "out_dim_exec": out_dim_padded,
                        "in_dim_logical": g["in_dim_logical"],
                        "in_dim_exec": g["in_dim"],
                        "out_dim_per_unit": out_dim_unit,
                        "theo_cycles": t_cyc,
                        "sim_cycles": s_cyc,
                        "error_pct": round(err, 3),
                        "theo_copy_bkgb": theo["commands"]["COPY_BKGB"] * mult,
                        "sim_copy_bkgb": sim["COPY_BKGB"] * mult,
                        "theo_mac_abk": theo["commands"]["MAC_ABK"] * mult,
                        "sim_mac_abk": sim["MAC_ABK"] * mult,
                        "theo_rd_mac": theo["commands"]["RD_MAC"] * mult,
                        "sim_rd_mac": sim["RD_MAC"] * mult,
                        "theo_refab": theo["commands"]["REFab"] * mult,
                        "sim_refab": sim["REFab"] * mult,
                        "source_ref": "Analytical",
                        "source_sim": "PIMPrism",
                    })

                dec_err = abs(sum_sim_cyc - sum_theo_cyc) / sum_theo_cyc * 100.0
                dec_rows.append({
                    "device": dev_label,
                    "dev_key": dev,
                    "units": n_units,
                    "tck_ns": tck_ns,
                    "model": model_name,
                    "seq_tokens": seq_tok,
                    "theo_cycles": sum_theo_cyc,
                    "sim_cycles": sum_sim_cyc,
                    "error_pct": round(dec_err, 3),
                    "norm_sim_vs_theo": round(sum_sim_cyc / sum_theo_cyc, 6),
                    "theo_time_us": round(sum_theo_cyc * tck_ns / 1000.0, 2),
                    "sim_time_us": round(sum_sim_cyc * tck_ns / 1000.0, 2),
                    "theo_copy_bkgb": sum_theo_cmd["COPY_BKGB"],
                    "sim_copy_bkgb": sum_sim_cmd["COPY_BKGB"],
                    "theo_mac_abk": sum_theo_cmd["MAC_ABK"],
                    "sim_mac_abk": sum_sim_cmd["MAC_ABK"],
                    "theo_rd_mac": sum_theo_cmd["RD_MAC"],
                    "sim_rd_mac": sum_sim_cmd["RD_MAC"],
                    "theo_refab": sum_theo_cmd["REFab"],
                    "sim_refab": sum_sim_cmd["REFab"],
                    "source_ref": "Analytical",
                    "source_sim": "PIMPrism",
                })

    # Write CSVs
    for path, rlist in [
        (RESULTS_DIR / "v2_baseline_02gemv.csv", base_rows),
        (RESULTS_DIR / "v2_gemv_ops.csv", op_rows),
        (RESULTS_DIR / "v2_decoder_summary.csv", dec_rows),
    ]:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rlist[0].keys()))
            w.writeheader()
            w.writerows(rlist)

    plot_figures(dec_rows)

    # Verify exact command match on COPY_BKGB, MAC_ABK, RD_MAC across all rows
    cmd_exact = all(
        r["theo_copy_bkgb"] == r["sim_copy_bkgb"]
        and r["theo_mac_abk"] == r["sim_mac_abk"]
        and r["theo_rd_mac"] == r["sim_rd_mac"]
        for r in op_rows
    )
    print(f"[V2] 02_GEMV baseline (-DC_INPUT_COPY_SPAN=1):")
    for r in base_rows:
        print(f"  {r['device']:10s}: Theo={r['theo_cycles']:6d} Sim={r['sim_cycles']:6d} (err={r['error_pct']:.2f}%) | REFab {r['theo_refab']} vs {r['sim_refab']}")
    print(f"[V2] Decoder layer GEMV summary:")
    for r in dec_rows:
        print(
            f"  {r['device']:10s} {r['model']:12s} S={r['seq_tokens']:4d} | "
            f"Theo={r['theo_cycles']:7d} Sim={r['sim_cycles']:7d} (err={r['error_pct']:.3f}%) | "
            f"REFab={r['sim_refab']} (theo={r['theo_refab']})"
        )
    print(f"[V2] All COPY_BKGB/MAC_ABK/RD_MAC counts identical across {len(op_rows)} ops: {cmd_exact}")
    if not cmd_exact:
        sys.exit(1)


if __name__ == "__main__":
    main()
