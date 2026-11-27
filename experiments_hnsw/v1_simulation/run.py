#!/usr/bin/env python3
"""Verification 1 (HNSW): Trace-path HNSW & exhaustive search validation across 3 PIM devices."""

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

from common.analytical.hnsw_model import (
    count_hnsw_trace_row_opens,
    evaluate_exhaustive_closed_form,
    evaluate_hnsw_expanded_analytical,
)
from common.plot_style import PALETTE_2, PALETTE_3, PALETTE_4, plot_grouped_bars
from common.workload import HNSW_SIM_PARAMS, HNSW_VARIANTS, PIM_DEVICES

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
        "WR_BIAS_reqs": get("CH0_num_WR_BIAS_reqs"),
        "MAC_ABK_reqs": get("CH0_num_MAC_ABK_reqs"),
        "RD_MAC_reqs": get("CH0_num_RD_MAC_reqs"),
        "AF_SBK_reqs": get("CH0_num_AF_SBK_reqs"),
        "MAC_SBK_reqs": get("CH0_num_MAC_SBK_reqs"),
        "COPY_BKGB": get("CH0_num_RDCP_commands"),
        "WR_BIAS": get("CH0_num_WRBIAS_commands"),
        "MAC_ABK": get("CH0_num_MACAB_commands"),
        "RD_MAC": get("CH0_num_RDMAC_commands"),
        "AF_SBK": get("CH0_num_AFSB_commands"),
        "MAC_SBK": get("CH0_num_MACSB_commands"),
        "ACT16": get("CH0_num_ACT16-1_commands"),
        "ACT": get("CH0_num_ACT-1_commands"),
        "REFab": get("CH0_num_REFab_commands"),
    }


def parse_report_issued(text: str) -> dict:
    issued = {}
    for cmd in ("COPY_BKGB", "WR_BIAS", "MAC_ABK", "RD_MAC", "AF_SBK", "MAC_SBK"):
        m = re.search(rf"^issued_{cmd}\s+(\d+)$", text, re.M)
        issued[cmd] = int(m.group(1)) if m else 0
    return issued


def variant_defs(vinfo: dict) -> list[str]:
    v = vinfo["variant"]
    if v == "bfull":
        return ["-DVS_MODE=1", "-DVS_MAPPING=0", "-DVS_QUERIES=4", "-DVS_TRACE_QUERIES=1"]
    if v in ("bcmp0", "bcmp1"):
        mp = 0 if v == "bcmp0" else 1
        return ["-DVS_MODE=1", f"-DVS_MAPPING={mp}", f"-DVS_N={HNSW_SIM_PARAMS['brute_cmp_n']}", "-DVS_QUERIES=4", "-DVS_TRACE_QUERIES=1"]
    layout_id = 0 if vinfo["layout"] == "index_order" else 1
    metric_id = {"inner_product": 0, "cosine": 1, "euclidean": 2}[vinfo["metric"]]
    return [f"-DVS_LAYOUT={layout_id}", f"-DVS_METRIC={metric_id}"]


def run_one_variant(dev: str, vinfo: dict, inc: pathlib.Path, trace_yaml: pathlib.Path) -> dict:
    v = vinfo["variant"]
    work_dir = RUNS_DIR / dev / v
    work_dir.mkdir(parents=True, exist_ok=True)

    bin_path = work_dir / "vecsearch_trace"
    subprocess.run(
        [
            "gcc", "-O2", "-DPIM_SIM=0", "-DTRACE_MODE=1",
            *variant_defs(vinfo),
            f"-I{inc}",
            str(inc / "08_VecSearch.c"),
            str(inc / "vector_search.c"),
            str(inc / "pim_function.c"),
            str(inc / "function.c"),
            "-lm",
            "-o", str(bin_path),
        ],
        check=True,
    )

    proc = subprocess.run([str(bin_path)], capture_output=True, text=True)
    host_tr = work_dir / "host.trace"
    report_path = work_dir / "kernel.report"
    host_tr.write_text(proc.stdout)
    report_path.write_text(proc.stderr)

    if proc.returncode == 2:
        # Layout does not fit this device's row capacity
        return {"dev": dev, "variant": v, "vinfo": vinfo, "status": "does_not_fit", "report": proc.stderr}
    if proc.returncode != 0:
        return {"dev": dev, "variant": v, "vinfo": vinfo, "status": "failed", "report": proc.stderr}

    issued = parse_report_issued(proc.stderr)
    pkt_tr = work_dir / "packet.trace"
    subprocess.run(
        ["python3", str(TOOLS_DIR / "trace_to_packet.py"), str(host_tr), "-o", str(pkt_tr), "--org", str(inc / "org_def.h")],
        check=True,
        stderr=subprocess.DEVNULL,
    )

    gap_results = {}
    for gap in GAPS:
        out_txt = subprocess.check_output(
            [str(SIM_BIN), "-f", str(trace_yaml), "-p", f"Frontend.path={pkt_tr}", "-p", f"Frontend.gap={gap}"],
            text=True,
        )
        (work_dir / f"sim_gap{gap}.out").write_text(out_txt)
        gap_results[gap] = parse_sim_out(out_txt)

    sim0 = gap_results[0]
    for cmd in ("COPY_BKGB", "WR_BIAS", "MAC_ABK", "RD_MAC", "AF_SBK", "MAC_SBK"):
        assert issued[cmd] == sim0[f"{cmd}_reqs"], (
            f"{dev}.{v} {cmd}: issued {issued[cmd]} != received {sim0[f'{cmd}_reqs']}"
        )

    base_stats_path = BASE_DIR / f"vs_{dev}.08_VecSearch.{v}.stats"
    if base_stats_path.exists():
        base_text = base_stats_path.read_text()
        m_cyc = re.search(r"^gap0_total_simulation_cycles\s+(\d+)$", base_text, re.M)
        if m_cyc:
            assert int(m_cyc.group(1)) == sim0["cycles"], (
                f"{dev}.{v}: gap0 cycle {sim0['cycles']} != baseline {m_cyc.group(1)}"
            )

    dev_yaml = CFG_DIR / PIM_DEVICES[dev]["device_yaml"]
    if vinfo["mode"] == "exhaustive":
        theo = evaluate_exhaustive_closed_form(dev_yaml, v)
    else:
        tr_info = count_hnsw_trace_row_opens(pkt_tr, dev_yaml)
        theo = evaluate_hnsw_expanded_analytical(
            dev_yaml,
            metric=vinfo["metric"],
            n_queries_trace=HNSW_SIM_PARAMS["n_trace_queries"],
            n_batches=tr_info["RD_MAC"],
            mac_row_opens=tr_info["mac_opens"],
            dim=HNSW_SIM_PARAMS["dim"],
        )

    return {
        "dev": dev,
        "variant": v,
        "vinfo": vinfo,
        "status": "ok",
        "issued": issued,
        "gaps": gap_results,
        "theo": theo,
    }


def plot_figures(rows: list[dict]) -> None:
    by_key = {(r["dev_key"], r["variant"]): r for r in rows}

    # 1. Normalized cycle bar charts per PIM device (index-order 3 metrics)
    # Kept <= 5 categories per figure per figures.pdf
    metric_short = {
        "l0m0": "IP",
        "l0m1": "Cosine",
        "l0m2": "Euclid.",
    }
    for dev in DEV_ORDER:
        cats_keys = ["l0m0", "l0m1", "l0m2"]
        cats = [metric_short[k] for k in cats_keys]
        d = {}
        for k in cats_keys:
            r = by_key[(dev, k)]
            lbl = metric_short[k]
            d[(lbl, "Analytical Model")] = 1.0
            d[(lbl, "PIMPrism")] = float(r["norm_sim_vs_theo"])
        plot_grouped_bars(
            out_path=RESULTS_DIR / f"fig_v1_hnsw_norm_cycles_{dev}.png",
            categories=cats,
            series_names=["Analytical Model", "PIMPrism"],
            data=d,
            ylabel="Normalized Execution Cycles",
            xlabel="Distance Metric",
            ylim=(0.0, 1.2),
            yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
            colors=PALETTE_2,
            figsize=(8.0, 4.3),
            ref_line=1.0,
        )

    # 2. Command issue count verification:
    # (a) Expanded-dot (l0m2 Euclidean across 3 PIM devices)
    exp_cmds = ["COPY_BKGB", "WR_BIAS", "MAC_ABK", "RD_MAC"]
    ser_dev = ["Analytical Model", "LPDDR5-AiM", "HBM3-AiM", "GDDR6-AiM"]
    d_cmd_exp = {}
    for cmd in exp_cmds:
        d_cmd_exp[(cmd, "Analytical Model")] = 1.0
        for dev in DEV_ORDER:
            r = by_key[(dev, "l0m2")]
            col = cmd.lower()
            d_cmd_exp[(cmd, r["device"])] = float(r[f"sim_{col}"]) / float(r[f"theo_{col}"])
    plot_grouped_bars(
        out_path=RESULTS_DIR / "fig_v1_hnsw_cmd_counts_expanded.png",
        categories=exp_cmds,
        series_names=ser_dev,
        data=d_cmd_exp,
        ylabel="Normalized Issue Count",
        xlabel="PIM Command (Expanded-Dot Euclidean)",
        ylim=(0.0, 1.2),
        yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
        colors=PALETTE_4,
        figsize=(8.0, 4.3),
        ref_line=1.0,
        legend_ncol=2,
    )

    # (b) Squared-difference exhaustive (bcmp1 across 3 PIM devices)
    diff_cmds = ["COPY_BKGB", "AF_SBK", "MAC_SBK", "RD_MAC"]
    d_cmd_diff = {}
    for cmd in diff_cmds:
        d_cmd_diff[(cmd, "Analytical Model")] = 1.0
        for dev in DEV_ORDER:
            r = by_key[(dev, "bcmp1")]
            col = cmd.lower()
            d_cmd_diff[(cmd, r["device"])] = float(r[f"sim_{col}"]) / float(r[f"theo_{col}"])
    plot_grouped_bars(
        out_path=RESULTS_DIR / "fig_v1_hnsw_cmd_counts_diff.png",
        categories=diff_cmds,
        series_names=ser_dev,
        data=d_cmd_diff,
        ylabel="Normalized Issue Count",
        xlabel="PIM Command (Squared-Difference Mapping)",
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
        with open(RESULTS_DIR / "v1_hnsw_summary.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        plot_figures(rows)
        return

    if args.recompute_only:
        res_map = {}
        for dev in DEV_ORDER:
            dev_yaml = CFG_DIR / PIM_DEVICES[dev]["device_yaml"]
            for vinfo in HNSW_VARIANTS:
                v = vinfo["variant"]
                work_dir = RUNS_DIR / dev / v
                rep = (work_dir / "kernel.report").read_text()
                if "layout_fits 0" in rep:
                    res_map[(dev, v)] = {"dev": dev, "variant": v, "vinfo": vinfo, "status": "does_not_fit", "report": rep}
                    continue
                issued = parse_report_issued(rep)
                gaps = {g: parse_sim_out((work_dir / f"sim_gap{g}.out").read_text()) for g in GAPS}
                pkt_tr = work_dir / "packet.trace"
                if vinfo["mode"] == "exhaustive":
                    theo = evaluate_exhaustive_closed_form(dev_yaml, v)
                else:
                    tr_info = count_hnsw_trace_row_opens(pkt_tr, dev_yaml)
                    theo = evaluate_hnsw_expanded_analytical(
                        dev_yaml, metric=vinfo["metric"],
                        n_queries_trace=HNSW_SIM_PARAMS["n_trace_queries"],
                        n_batches=tr_info["RD_MAC"], mac_row_opens=tr_info["mac_opens"],
                        dim=HNSW_SIM_PARAMS["dim"],
                    )
                res_map[(dev, v)] = {"dev": dev, "variant": v, "vinfo": vinfo, "status": "ok", "issued": issued, "gaps": gaps, "theo": theo}
    else:
        dev_env = {dev: prepare_device_include(dev) for dev in DEV_ORDER}
        tasks = [(dev, vinfo) for dev in DEV_ORDER for vinfo in HNSW_VARIANTS]

        print(f"[HNSW V1] Running {len(tasks)} trace-path simulations in parallel...")
        res_map = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            fut_map = {
                ex.submit(run_one_variant, dev, vinfo, dev_env[dev][0], dev_env[dev][1]): (dev, vinfo["variant"])
                for dev, vinfo in tasks
            }
            for fut in concurrent.futures.as_completed(fut_map):
                key = fut_map[fut]
                res_map[key] = fut.result()

    sum_rows = []
    gap_rows = []
    for dev in DEV_ORDER:
        dev_label = PIM_DEVICES[dev]["label"]
        tck_ns = PIM_DEVICES[dev]["tck_ns"]
        for vinfo in HNSW_VARIANTS:
            v = vinfo["variant"]
            res = res_map[(dev, v)]
            if res["status"] != "ok":
                status_str = "does not fit" if res["status"] == "does_not_fit" else "failed"
                sum_rows.append({
                    "dev_key": dev,
                    "device": dev_label,
                    "variant": v,
                    "mode": vinfo["mode"],
                    "layout": vinfo["layout"],
                    "metric": vinfo["metric"],
                    "mapping": vinfo["mapping"],
                    "status": status_str,
                    "theo_cycles": "",
                    "sim_cycles": "",
                    "norm_sim_vs_theo": "",
                    "error_pct": "",
                    "theo_time_us": "",
                    "sim_time_us": "",
                    "theo_copy_bkgb": "",
                    "sim_copy_bkgb": "",
                    "theo_wr_bias": "",
                    "sim_wr_bias": "",
                    "theo_mac_abk": "",
                    "sim_mac_abk": "",
                    "theo_rd_mac": "",
                    "sim_rd_mac": "",
                    "theo_af_sbk": "",
                    "sim_af_sbk": "",
                    "theo_mac_sbk": "",
                    "sim_mac_sbk": "",
                    "theo_refab": "",
                    "sim_refab": "",
                    "source_ref": "Analytical",
                    "source_sim": "PIMPrism",
                })
                continue

            sim0 = res["gaps"][0]
            theo = res["theo"]
            tc = theo["cycles"]["theo_total"]
            sc = sim0["cycles"]
            err = abs(sc - tc) / tc * 100.0
            sum_rows.append({
                "dev_key": dev,
                "device": dev_label,
                "variant": v,
                "mode": vinfo["mode"],
                "layout": vinfo["layout"],
                "metric": vinfo["metric"],
                "mapping": vinfo["mapping"],
                "status": "OK",
                "theo_cycles": tc,
                "sim_cycles": sc,
                "norm_sim_vs_theo": round(sc / tc, 4),
                "error_pct": round(err, 3),
                "theo_time_us": round(tc * tck_ns / 1000.0, 3),
                "sim_time_us": round(sc * tck_ns / 1000.0, 3),
                "theo_copy_bkgb": theo["commands"]["COPY_BKGB"],
                "sim_copy_bkgb": sim0["COPY_BKGB"],
                "theo_wr_bias": theo["commands"]["WR_BIAS"],
                "sim_wr_bias": sim0["WR_BIAS"],
                "theo_mac_abk": theo["commands"]["MAC_ABK"],
                "sim_mac_abk": sim0["MAC_ABK"],
                "theo_rd_mac": theo["commands"]["RD_MAC"],
                "sim_rd_mac": sim0["RD_MAC"],
                "theo_af_sbk": theo["commands"]["AF_SBK"],
                "sim_af_sbk": sim0["AF_SBK"],
                "theo_mac_sbk": theo["commands"]["MAC_SBK"],
                "sim_mac_sbk": sim0["MAC_SBK"],
                "theo_refab": theo["commands"]["REFab"],
                "sim_refab": sim0["REFab"],
                "source_ref": "Analytical",
                "source_sim": "PIMPrism",
            })

            for g in GAPS:
                sg = res["gaps"][g]
                gap_rows.append({
                    "device": dev_label,
                    "variant": v,
                    "gap": g,
                    "sim_cycles": sg["cycles"],
                    "sim_time_us": round(sg["cycles"] * tck_ns / 1000.0, 3),
                    "source": "PIMPrism",
                })

    for path, rows in [
        (RESULTS_DIR / "v1_hnsw_summary.csv", sum_rows),
        (RESULTS_DIR / "v1_hnsw_gap_sweep.csv", gap_rows),
    ]:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    plot_figures(sum_rows)

    print("[HNSW V1] Summary:")
    for r in sum_rows:
        if r["status"] != "OK":
            print(f"  {r['device']:10s} {r['variant']:6s} | {r['status']}")
        else:
            print(
                f"  {r['device']:10s} {r['variant']:6s} | theo={r['theo_cycles']:7d} | "
                f"sim={r['sim_cycles']:7d} | err={r['error_pct']:6.3f}%"
            )


if __name__ == "__main__":
    main()
