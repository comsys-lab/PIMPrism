#!/usr/bin/env python3
"""Verification 1 (Quest): Trace-path Quest sparse-attention validation across 3 PIM devices."""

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

from common.analytical.quest_model import count_trace_row_opens, evaluate_quest_analytical
from common.plot_style import PALETTE_2, PALETTE_4, plot_grouped_bars
from common.workload import PIM_DEVICES

HERE = pathlib.Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"
RESULTS_DIR = HERE / "results"

TOOLS_DIR = REPO_ROOT / "pim_trace_sim/tools"
SIM_BIN = REPO_ROOT / "pim_trace_sim/src/AiMulator/build/aimulator"
BASE_DIR = REPO_ROOT / "pim_trace_sim/tests/baseline"
CFG_DIR = EXP_ROOT / "common" / "configs"
GAPS = (0, 1, 2, 4, 8)
DEV_ORDER = ("lpddr5", "hbm3", "gddr6")


def prepare_device_include(dev: str) -> tuple[pathlib.Path, pathlib.Path]:
    """Create isolated per-device include directory with generated org_def.h."""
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
        "COPY_BKGB_reqs": get("CH0_num_COPY_BKGB_reqs"),
        "MAC_ABK_reqs": get("CH0_num_MAC_ABK_reqs"),
        "RD_MAC_reqs": get("CH0_num_RD_MAC_reqs"),
        "WR_BIAS_reqs": get("CH0_num_WR_BIAS_reqs"),
        "COPY_BKGB": get("CH0_num_RDCP_commands"),
        "MAC_ABK": get("CH0_num_MACAB_commands"),
        "RD_MAC": get("CH0_num_RDMAC_commands"),
        "WR_BIAS": get("CH0_num_WRBIAS_commands"),
        "ACT16": get("CH0_num_ACT16-1_commands"),
        "ACT": get("CH0_num_ACT-1_commands"),
        "REFab": get("CH0_num_REFab_commands"),
    }


def parse_report_issued(text: str) -> dict:
    issued = {}
    for cmd in ("COPY_BKGB", "WR_BIAS", "MAC_ABK", "RD_MAC"):
        m = re.search(rf"^issued_{cmd}\s+(\d+)$", text, re.M)
        issued[cmd] = int(m.group(1)) if m else 0
    return issued


def run_device(dev: str) -> dict:
    inc, trace_yaml = prepare_device_include(dev)
    work_dir = RUNS_DIR / dev
    work_dir.mkdir(parents=True, exist_ok=True)

    bin_path = work_dir / "quest_trace"
    subprocess.run(
        [
            "gcc", "-O2", "-DPIM_SIM=0", "-DTRACE_MODE=1",
            f"-I{inc}",
            str(inc / "09_Quest.c"),
            str(inc / "vector_search.c"),
            str(inc / "pim_function.c"),
            str(inc / "function.c"),
            "-lm",
            "-o", str(bin_path),
        ],
        check=True,
    )

    host_tr = work_dir / "host.trace"
    report_path = work_dir / "kernel.report"
    proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
    host_tr.write_text(proc.stdout)
    report_path.write_text(proc.stderr)
    issued = parse_report_issued(proc.stderr)

    pkt_tr = work_dir / "packet.trace"
    subprocess.run(
        ["python3", str(TOOLS_DIR / "trace_to_packet.py"), str(host_tr), "-o", str(pkt_tr), "--org", str(inc / "org_def.h")],
        check=True,
        stderr=subprocess.DEVNULL,
    )

    def _run_gap(gap: int) -> tuple[int, dict, str]:
        out_txt = subprocess.check_output(
            [str(SIM_BIN), "-f", str(trace_yaml), "-p", f"Frontend.path={pkt_tr}", "-p", f"Frontend.gap={gap}"],
            text=True,
        )
        (work_dir / f"sim_gap{gap}.out").write_text(out_txt)
        return gap, parse_sim_out(out_txt), out_txt

    gap_results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(GAPS)) as ex:
        for gap, parsed, _ in ex.map(_run_gap, GAPS):
            gap_results[gap] = parsed

    sim0 = gap_results[0]
    for cmd in ("COPY_BKGB", "WR_BIAS", "MAC_ABK", "RD_MAC"):
        assert issued[cmd] == sim0[f"{cmd}_reqs"], (
            f"{dev} {cmd}: kernel issued {issued[cmd]} vs device received {sim0[f'{cmd}_reqs']}"
        )

    # Verify against recorded baseline stats if present
    base_stats_path = BASE_DIR / f"vs_{dev}.09_Quest.base.stats"
    if base_stats_path.exists():
        base_text = base_stats_path.read_text()
        m_cyc = re.search(r"^gap0_total_simulation_cycles\s+(\d+)$", base_text, re.M)
        if m_cyc:
            assert int(m_cyc.group(1)) == sim0["cycles"], (
                f"{dev}: gap0 cycle {sim0['cycles']} != baseline {m_cyc.group(1)}"
            )

    dev_yaml = CFG_DIR / PIM_DEVICES[dev]["device_yaml"]
    row_info = count_trace_row_opens(pkt_tr, dev_yaml)
    key_opens = row_info["pass_mac_opens"][2]
    theo = evaluate_quest_analytical(dev_yaml, key_mac_opens=key_opens)
    return {"dev": dev, "issued": issued, "gaps": gap_results, "theo": theo, "row_info": row_info}


def plot_figures(sum_rows: list[dict]) -> None:
    cats = [PIM_DEVICES[d]["label"] for d in DEV_ORDER]
    by_dev = {r["dev_key"]: r for r in sum_rows}

    # 1. Normalized cycle comparison across 3 PIM devices
    cyc_data = {}
    for d in DEV_ORDER:
        r = by_dev[d]
        lbl = r["device"]
        cyc_data[(lbl, "Analytical Model")] = 1.0
        cyc_data[(lbl, "PIMPrism")] = float(r["norm_sim_vs_theo"])

    plot_grouped_bars(
        out_path=RESULTS_DIR / "fig_v1_quest_norm_cycles.png",
        categories=cats,
        series_names=["Analytical Model", "PIMPrism"],
        data=cyc_data,
        ylabel="Normalized Execution Cycles",
        xlabel="PIM Device",
        ylim=(0.0, 1.2),
        yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
        colors=PALETTE_2,
        figsize=(7.5, 4.2),
        ref_line=1.0,
    )

    # 2. Command issue count verification across 3 PIM devices (normalized to Analytical Model)
    cmds = ["COPY_BKGB", "MAC_ABK", "RD_MAC"]
    ser_names = ["Analytical Model", "LPDDR5-AiM", "HBM3-AiM", "GDDR6-AiM"]
    cmd_data = {}
    for cmd in cmds:
        cmd_data[(cmd, "Analytical Model")] = 1.0
        for d in DEV_ORDER:
            r = by_dev[d]
            lbl = r["device"]
            col_s = f"sim_{cmd.lower()}"
            col_t = f"theo_{cmd.lower()}"
            cmd_data[(cmd, lbl)] = float(r[col_s]) / float(r[col_t])

    plot_grouped_bars(
        out_path=RESULTS_DIR / "fig_v1_quest_cmd_counts.png",
        categories=cmds,
        series_names=ser_names,
        data=cmd_data,
        ylabel="Normalized Issue Count",
        xlabel="PIM Command",
        ylim=(0.0, 1.2),
        yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
        colors=PALETTE_4,
        figsize=(8.0, 4.3),
        ref_line=1.0,
        legend_ncol=2,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--recompute-only", action="store_true")
    args = ap.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        with open(RESULTS_DIR / "v1_quest_summary.csv", newline="") as f:
            sum_rows = list(csv.DictReader(f))
        plot_figures(sum_rows)
        return

    all_res = {}
    if args.recompute_only:
        for dev in DEV_ORDER:
            work_dir = RUNS_DIR / dev
            dev_yaml = CFG_DIR / PIM_DEVICES[dev]["device_yaml"]
            issued = parse_report_issued((work_dir / "kernel.report").read_text())
            gap_results = {g: parse_sim_out((work_dir / f"sim_gap{g}.out").read_text()) for g in GAPS}
            row_info = count_trace_row_opens(work_dir / "packet.trace", dev_yaml)
            theo = evaluate_quest_analytical(dev_yaml, key_mac_opens=row_info["pass_mac_opens"][2])
            all_res[dev] = {"dev": dev, "issued": issued, "gaps": gap_results, "theo": theo, "row_info": row_info}
    else:
        for dev in DEV_ORDER:
            all_res[dev] = run_device(dev)

    sum_rows = []
    pass_rows = []
    gap_rows = []
    dense_rows = []

    for dev in DEV_ORDER:
        res = all_res[dev]
        sim0 = res["gaps"][0]
        theo = res["theo"]
        tck_ns = PIM_DEVICES[dev]["tck_ns"]
        dev_label = PIM_DEVICES[dev]["label"]

        theo_cyc = theo["cycles"]["theo_total"]
        sim_cyc = sim0["cycles"]
        err_pct = abs(sim_cyc - theo_cyc) / theo_cyc * 100.0
        signed_err_pct = (sim_cyc - theo_cyc) / theo_cyc * 100.0

        sum_rows.append({
            "dev_key": dev,
            "device": dev_label,
            "tCK_ns": tck_ns,
            "theo_cycles_noref": theo["cycles"]["theo_noref"],
            "theo_cycles_ref": theo["cycles"]["theo_ref_overhead"],
            "theo_cycles": theo_cyc,
            "sim_cycles": sim_cyc,
            "norm_sim_vs_theo": round(sim_cyc / theo_cyc, 4),
            "error_pct": round(err_pct, 3),
            "signed_error_pct": round(signed_err_pct, 3),
            "theo_time_us": round(theo_cyc * tck_ns / 1000.0, 3),
            "sim_time_us": round(sim_cyc * tck_ns / 1000.0, 3),
            "theo_copy_bkgb": theo["commands"]["COPY_BKGB"],
            "sim_copy_bkgb": sim0["COPY_BKGB"],
            "theo_mac_abk": theo["commands"]["MAC_ABK"],
            "sim_mac_abk": sim0["MAC_ABK"],
            "theo_rd_mac": theo["commands"]["RD_MAC"],
            "sim_rd_mac": sim0["RD_MAC"],
            "theo_refab": theo["commands"]["REFab"],
            "sim_refab": sim0["REFab"],
            "sim_act16": sim0["ACT16"],
            "sim_act": sim0["ACT"],
            "source_ref": "Analytical",
            "source_sim": "PIMPrism",
        })

        for ps in theo["passes"]:
            pass_rows.append({
                "device": dev_label,
                "pass": ps["pass"],
                "label": ps["label"],
                "batches": ps["batches"],
                "COPY_BKGB": ps["COPY_BKGB"],
                "MAC_ABK": ps["MAC_ABK"],
                "RD_MAC": ps["RD_MAC"],
                "copy_row_opens": ps["copy_row_opens"],
                "mac_row_opens": ps["mac_row_opens"],
                "cycles_noref": ps["cycles_noref"],
                "source": "Analytical",
            })

        for g in GAPS:
            sg = res["gaps"][g]
            gap_rows.append({
                "device": dev_label,
                "gap": g,
                "sim_cycles": sg["cycles"],
                "sim_time_us": round(sg["cycles"] * tck_ns / 1000.0, 3),
                "sim_refab": sg["REFab"],
                "source": "PIMPrism",
            })

        dc = theo["dense_comparison"]
        dense_rows.append({
            "device": dev_label,
            "dense_MAC_ABK": dc["dense_MAC_ABK"],
            "quest_total_MAC_ABK": dc["quest_total_MAC_ABK"],
            "quest_scoring_MAC_ABK": dc["quest_scoring_MAC_ABK"],
            "quest_attn_only_MAC_ABK": dc["quest_attn_only_MAC_ABK"],
            "saving_with_scoring_pct": dc["saving_with_scoring_pct"],
            "saving_attn_only_pct": dc["saving_attn_only_pct"],
            "source": "Analytical",
        })

    for path, rows in [
        (RESULTS_DIR / "v1_quest_summary.csv", sum_rows),
        (RESULTS_DIR / "v1_quest_passes.csv", pass_rows),
        (RESULTS_DIR / "v1_quest_gap_sweep.csv", gap_rows),
        (RESULTS_DIR / "v1_quest_dense_cmp.csv", dense_rows),
    ]:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    plot_figures(sum_rows)

    print("[Quest V1] Summary:")
    for r in sum_rows:
        print(
            f"  {r['device']:10s} | theo={r['theo_cycles']:7d} | sim={r['sim_cycles']:7d} | "
            f"err={r['error_pct']:5.2f}% | COPY={r['sim_copy_bkgb']} | MAC={r['sim_mac_abk']} | RD={r['sim_rd_mac']}"
        )


if __name__ == "__main__":
    main()
