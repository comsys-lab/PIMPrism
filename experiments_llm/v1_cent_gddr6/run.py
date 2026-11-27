#!/usr/bin/env python3
"""Verification 1: GDDR6-AiM cross-validation against CENT simulator."""

import os
import argparse
import csv
import pathlib
import re
import subprocess
import sys

EXP_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from common.cent_trace.gen_and_translate import (
    generate_cent_decoder_trace,
    translate_cent_to_exact_trace,
)
from common.models import TOKEN_COUNTS
from common.plot_style import PALETTE_4, plot_grouped_bars, plot_hierarchical_bars

HERE = pathlib.Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"
TRACES_DIR = RUNS_DIR / "traces"
RESULTS_DIR = HERE / "results"

PIMPRISM_BIN = REPO_ROOT / "pim_trace_sim/src/AiMulator/build/aimulator"
PIMPRISM_YAML_TMPL = EXP_ROOT / "common" / "configs" / "gddr6_aim_e16.yaml"
CENT_DIR = pathlib.Path(os.environ.get("PIMPRISM_CENT_DIR", ""))
CENT_BIN = CENT_DIR / "aim_simulator/build/ramulator2"
CENT_YAML = CENT_DIR / "aim_simulator/test/example.yaml"

# Map logical command names to stat prefixes in CENT and PIMPrism (per channel)
CMD_STAT_MAP = [
    ("MAC_ABK", "MAC16", "MACAB"),
    ("WR_GB", "WRGB", "WRGB"),
    ("EWMUL", "EWMUL16", "EWMUL"),
    ("RD_MAC", "RDMAC16", "RDMAC"),
    ("WR_BIAS", "WRMAC16", "WRBIAS"),
]


def parse_stat(text: str, key: str) -> int:
    m = re.search(rf"^\s*{re.escape(key)}:\s+(\d+)", text, re.M)
    if m:
        return int(m.group(1))
    m = re.search(rf"^\s*{re.escape(key)}\s+(\d+)", text, re.M)
    return int(m.group(1)) if m else 0


def sum_channels_cmd(text: str, suffix: str, n_ch: int = 32) -> int:
    total = 0
    for ch in range(n_ch):
        total += parse_stat(text, f"CH{ch}_num_{suffix}_commands")
    return total


def run_cent(trace_path: pathlib.Path, out_path: pathlib.Path) -> str:
    if not os.environ.get("PIMPRISM_CENT_DIR"):
        sys.exit("Name the CENT repository directory in PIMPRISM_CENT_DIR.")
    res = subprocess.run(
        [str(CENT_BIN), "-f", str(CENT_YAML), "-t", str(trace_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    out_path.write_text(res.stdout)
    return res.stdout


def run_pimprism_cent_mode(trace_path: pathlib.Path, out_path: pathlib.Path) -> str:
    tmpl = PIMPRISM_YAML_TMPL.read_text()
    yaml_txt = tmpl.replace("REPLACED_AT_RUN_TIME", str(trace_path))
    yaml_txt = yaml_txt.replace("gap: 0\n", "gap: 0\n  cent_exact_match: true\n")
    yaml_txt = yaml_txt.replace("channel: 16\n", "channel: 32\n")
    yaml_txt = yaml_txt.replace("tREFI: 1666.5\n", "tREFI: 999999999\n")
    yaml_txt = yaml_txt.replace("nWPRE: 1\n", "nWPRE: 1\n      nMODCH: 32\n")
    yaml_txt = yaml_txt.replace(
        "  Controller:\n    impl: AiMController\n",
        "  Controller:\n    impl: AiMController\n    cent_exact_match: true\n",
    )
    yaml_path = out_path.with_suffix(".yaml")
    yaml_path.write_text(yaml_txt)

    res = subprocess.run(
        [str(PIMPRISM_BIN), "-f", str(yaml_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    out_path.write_text(res.stdout)
    return res.stdout


def plot_figures(cycle_rows, cmd_rows):
    # Figure 1: Normalized Core Execution Time (CENT vs PIMPrism)
    fig1_data = {}
    for r in cycle_rows:
        sb = f"{int(r['seq_tokens']):,}"
        fig1_data[(r["model"], sb, "CENT")] = float(r["norm_core_cent"])
        fig1_data[(r["model"], sb, "PIMPrism")] = float(r["norm_core_pimprism"])

    plot_hierarchical_bars(
        out_path=RESULTS_DIR / "fig_v1_norm_core_cycles.png",
        top_groups=["Llama2-7B", "Llama-3.1-8B"],
        sub_groups=["1,024", "2,048"],
        series_names=["CENT", "PIMPrism"],
        data=fig1_data,
        ylabel="Normalized Core Cycles",
        ylim=(0.0, 1.2),
        yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
        sub_axis_label="Sequence Length (Tokens)",
        figsize=(8.0, 4.5),
        ref_line=1.0,
    )

    # Figure 2: Normalized PIM Command Issue Counts across 5 commands
    cmds = [c[0] for c in CMD_STAT_MAP]
    series_labels = [
        "Llama2-7B (1,024)",
        "Llama2-7B (2,048)",
        "Llama-3.1-8B (1,024)",
        "Llama-3.1-8B (2,048)",
    ]
    fig2_data = {}
    for r in cmd_rows:
        slabel = f"{r['model']} ({int(r['seq_tokens']):,})"
        fig2_data[(r["command"], slabel)] = float(r["norm_pimprism"])

    plot_grouped_bars(
        out_path=RESULTS_DIR / "fig_v1_cmd_counts.png",
        categories=cmds,
        series_names=series_labels,
        data=fig2_data,
        ylabel="Normalized Issue Count (vs. CENT)",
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
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        with open(RESULTS_DIR / "v1_cycles.csv", newline="") as f:
            cycle_rows = list(csv.DictReader(f))
        with open(RESULTS_DIR / "v1_commands.csv", newline="") as f:
            cmd_rows = list(csv.DictReader(f))
        plot_figures(cycle_rows, cmd_rows)
        return

    models = ["Llama2-7B", "Llama-3.1-8B"]
    cycle_rows = []
    cmd_rows = []

    for model_name in models:
        mtag = model_name.lower().replace("-", "_").replace(".", "_")
        for seq_tok in TOKEN_COUNTS:
            tag = f"{mtag}_s{seq_tok}"
            cent_tr = TRACES_DIR / f"cent_{tag}.trace"
            pim_tr = TRACES_DIR / f"pimprism_{tag}.trace"
            cent_out = RUNS_DIR / f"{tag}_cent.out"
            pim_out = RUNS_DIR / f"{tag}_pimprism.out"

            generate_cent_decoder_trace(model_name, seq_tok, cent_tr)
            translate_cent_to_exact_trace(cent_tr, pim_tr)

            c_txt = run_cent(cent_tr, cent_out)
            p_txt = run_pimprism_cent_mode(pim_tr, pim_out)

            c_raw = parse_stat(c_txt, "memory_system_cycles")
            c_tmod = parse_stat(c_txt, "CH0_num_TMOD_commands")
            c_ref = parse_stat(c_txt, "CH0_num_REFab_commands")
            c_core = c_raw - c_tmod * 32

            p_raw = parse_stat(p_txt, "total_simulation_cycles")
            p_tmod = parse_stat(p_txt, "CH0_num_TMOD_commands")
            p_ref = parse_stat(p_txt, "CH0_num_REFab_commands")
            p_core = p_raw - p_tmod * 32

            raw_err = abs(p_raw - c_raw) / c_raw * 100.0
            core_err = abs(p_core - c_core) / c_core * 100.0

            cycle_rows.append({
                "model": model_name,
                "seq_tokens": seq_tok,
                "cent_raw_cycles": c_raw,
                "pimprism_raw_cycles": p_raw,
                "raw_error_pct": round(raw_err, 4),
                "cent_tmod_count": c_tmod,
                "pimprism_tmod_count": p_tmod,
                "cent_refab_count": c_ref,
                "pimprism_refab_count": p_ref,
                "cent_core_cycles": c_core,
                "pimprism_core_cycles": p_core,
                "core_error_pct": round(core_err, 4),
                "norm_core_cent": 1.0,
                "norm_core_pimprism": round(p_core / c_core, 6),
                "norm_raw_pimprism": round(p_raw / c_raw, 6),
                "source_cent": "CENT",
                "source_pimprism": "PIMPrism",
            })

            for cmd_label, c_suf, p_suf in CMD_STAT_MAP:
                c_ch0 = parse_stat(c_txt, f"CH0_num_{c_suf}_commands")
                p_ch0 = parse_stat(p_txt, f"CH0_num_{p_suf}_commands")
                c_tot = sum_channels_cmd(c_txt, c_suf, 32)
                p_tot = sum_channels_cmd(p_txt, p_suf, 32)
                cmd_rows.append({
                    "model": model_name,
                    "seq_tokens": seq_tok,
                    "command": cmd_label,
                    "cent_ch0": c_ch0,
                    "pimprism_ch0": p_ch0,
                    "cent_total_32ch": c_tot,
                    "pimprism_total_32ch": p_tot,
                    "diff_total_32ch": p_tot - c_tot,
                    "norm_pimprism": round(p_tot / c_tot, 6) if c_tot else 1.0,
                    "source_cent": "CENT",
                    "source_pimprism": "PIMPrism",
                })

    # Write CSVs
    cyc_csv = RESULTS_DIR / "v1_cycles.csv"
    with open(cyc_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cycle_rows[0].keys()))
        w.writeheader()
        w.writerows(cycle_rows)

    cmd_csv = RESULTS_DIR / "v1_commands.csv"
    with open(cmd_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cmd_rows[0].keys()))
        w.writeheader()
        w.writerows(cmd_rows)

    plot_figures(cycle_rows, cmd_rows)

    for r in cycle_rows:
        print(
            f"[V1] {r['model']:12s} S={r['seq_tokens']:4d} | "
            f"Core: CENT={r['cent_core_cycles']:,} PIMPrism={r['pimprism_core_cycles']:,} (err={r['core_error_pct']:.2f}%) | "
            f"Raw: CENT={r['cent_raw_cycles']:,} PIMPrism={r['pimprism_raw_cycles']:,} (err={r['raw_error_pct']:.2f}%)"
        )
    all_cmd_eq = all(r["diff_total_32ch"] == 0 and r["cent_ch0"] == r["pimprism_ch0"] for r in cmd_rows)
    print(f"[V1] All 5 PIM command issue counts identical (32ch & CH0): {all_cmd_eq}")
    if not all_cmd_eq:
        sys.exit(1)


if __name__ == "__main__":
    main()
