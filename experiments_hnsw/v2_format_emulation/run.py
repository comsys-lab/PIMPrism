#!/usr/bin/env python3
"""Verification 3 (HNSW): Numeric format emulation validation on BIGANN SIFT 10k."""

import argparse
import csv
from fractions import Fraction
import json
import os
import pathlib
import subprocess
import sys

VENV_PY = pathlib.Path(os.environ.get("PIMPRISM_PYTHON", sys.executable))
SYS_PY = "/usr/bin/python3"
PLOT_ONLY = "--plot-only" in sys.argv[1:]

if not PLOT_ONLY:
    try:
        import numpy as np
        import torch  # noqa: F401
    except ImportError:
        if pathlib.Path(sys.executable) != VENV_PY and VENV_PY.exists():
            os.execv(str(VENV_PY), [str(VENV_PY), __file__] + sys.argv[1:])
        sys.exit("numpy and PyTorch are required. Name a Python that has both installed in "
                 "PIMPRISM_PYTHON, or run with --plot-only.")

EXP_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

ARITH_DIR = REPO_ROOT / "emulation/pim_arith"
if str(ARITH_DIR) not in sys.path:
    sys.path.insert(0, str(ARITH_DIR))

from common.workload import EF_SEARCH_SWEEP, EMULATION_LABELS, EMULATION_PROFILES

if not PLOT_ONLY:
    import aim_mac as m
    import assumption_c as ac
    import distance as d
    import export_model_tiles as emt
    import hnsw_eval as he
    import torch_aim_mac as tam
    import torch_codec as tc

HERE = pathlib.Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"
RESULTS_DIR = HERE / "results"


def verify_parity() -> dict:
    """Run unit checks and verify exact Fraction parity across all 9 formats (including INT8)."""
    p1 = subprocess.run(["bash", str(ARITH_DIR / "run_checks.sh")], capture_output=True, text=True, check=True)
    p2 = subprocess.run([str(VENV_PY), str(ARITH_DIR / "test_torch_aim_mac.py")], capture_output=True, text=True, check=True)
    (RUNS_DIR / "run_checks.log").write_text(p1.stdout + p1.stderr + "\n" + p2.stdout + p2.stderr)

    # Verify small BIGANN SIFT Euclidean distance parity: fast path vs Fraction reference
    base_vecs, queries = he.load_bigann_vectors(16, 2, 128)
    mismatches = 0
    checked = 0
    bf16 = m.FORMATS["BF16"]
    spec = m.UnitSpec(lanes=16, acc_mantissa_bits=24)

    for prof in EMULATION_PROFILES:
        b_in = base_vecs if prof == "INT8" else base_vecs.reshape(-1)
        q_in = queries if prof == "INT8" else queries.reshape(-1)
        b_codes, b_bf16, _ = tam.quantize_fast_c(b_in, prof)
        q_codes, q_bf16, _ = tam.quantize_fast_c(q_in, prof)
        b_codes = b_codes.reshape(16, 128)
        b_bf16 = b_bf16.reshape(16, 128)
        q_codes = q_codes.reshape(2, 128)
        q_bf16 = q_bf16.reshape(2, 128)

        # Reference Fraction quantization on vector 0 and query 0
        v0_frac = [Fraction(float(x)) for x in base_vecs[0]]
        q0_frac = [Fraction(float(x)) for x in queries[0]]
        if prof == "BF16":
            ref_v0 = [int(tc._float32_to_bf16_bits_rne(np.array([float(x)], dtype=np.float32))[0]) for x in v0_frac]
            ref_q0 = [int(tc._float32_to_bf16_bits_rne(np.array([float(x)], dtype=np.float32))[0]) for x in q0_frac]
        elif prof == "NVFP4":
            g_b, blocks_b = emt.q.quantize_tensor_nvfp4([Fraction(float(x)) for x in base_vecs.reshape(-1)])
            g_q, blocks_q = emt.q.quantize_tensor_nvfp4([Fraction(float(x)) for x in queries.reshape(-1)])
            ref_v0 = [ac.convert_code("NVFP4", c, sc, g_b) for sc, cs in blocks_b[0:8] for c in cs]
            ref_q0 = [ac.convert_code("NVFP4", c, sc, g_q) for sc, cs in blocks_q[0:8] for c in cs]
        else:
            _, _, _, ref_v0 = emt.quantize_operand_for_c_source(v0_frac, prof)
            _, _, _, ref_q0 = emt.quantize_operand_for_c_source(q0_frac, prof)

        if b_codes[0].tolist() != ref_v0 or q_codes[0].tolist() != ref_q0:
            mismatches += 1
        checked += 1

        # Verify dot product (-2*q . v) bit-exactness between fast C path and Fraction bank_mac
        q_scaled = tc._float32_to_bf16_bits_rne((-2.0 * q_bf16[0]).astype(np.float32))
        _, sig_fast, exp_fast = tam.aim_linear_codes(q_scaled[None, :], b_codes[0:1], bf16, spec, return_sig_exp=True)
        sig_ref, exp_ref = m.bank_mac(q_scaled.tolist(), b_codes[0].tolist(), bf16, spec)
        if (int(sig_fast[0, 0]), int(exp_fast[0, 0])) != (sig_ref, exp_ref):
            mismatches += 1
        checked += 1

    assert mismatches == 0, f"Parity check failed with {mismatches} mismatches"
    return {"checked_cases": checked, "mismatches": mismatches}


def detect_saturation_ef(records: list[dict]) -> tuple[int, float, float]:
    """Find the smallest efSearch where Recall@10 reaches its plateau maximum."""
    max_r10 = max(float(r["recall_at_10"]) for r in records)
    for r in records:
        if float(r["recall_at_10"]) >= max_r10 - 1e-6:
            return int(r["ef_search"]), float(r["recall_at_10"]), float(r["recall_at_1"])
    last = records[-1]
    return int(last["ef_search"]), float(last["recall_at_10"]), float(last["recall_at_1"])


def export_csvs(raw: dict) -> tuple[list[dict], list[dict], list[dict]]:
    sweep_rows = []
    sat_rows = []
    dist_rows = []

    # Exact baseline from BF16 records (identical graph, unquantized Euclidean distance)
    bf16_recs = raw["BF16"]["records"]
    for r in bf16_recs:
        sweep_rows.append({
            "profile": "Exact",
            "format": "Exact (Unquantized)",
            "ef_search": int(r["ef_search"]),
            "recall_at_1": round(float(r["recall_at_1_exact"]), 4),
            "recall_at_10": round(float(r["recall_at_10_exact"]), 4),
            "source": "HNSW Exact",
        })
    sat_ef_ex = next((int(r["ef_search"]) for r in bf16_recs if float(r["recall_at_10_exact"]) >= max(float(x["recall_at_10_exact"]) for x in bf16_recs) - 1e-6), 512)
    sat_rec_ex = next(r for r in bf16_recs if int(r["ef_search"]) == sat_ef_ex)
    sat_rows.append({
        "profile": "Exact",
        "format": "Exact (Unquantized)",
        "sat_ef": sat_ef_ex,
        "sat_recall_at_1": round(float(sat_rec_ex["recall_at_1_exact"]), 4),
        "sat_recall_at_10": round(float(sat_rec_ex["recall_at_10_exact"]), 4),
        "source": "HNSW Exact",
    })

    for prof in EMULATION_PROFILES:
        info = raw[prof]
        lbl = EMULATION_LABELS[prof]
        recs = info["records"]
        for r in recs:
            sweep_rows.append({
                "profile": prof,
                "format": lbl,
                "ef_search": int(r["ef_search"]),
                "recall_at_1": round(float(r["recall_at_1"]), 4),
                "recall_at_10": round(float(r["recall_at_10"]), 4),
                "source": "Emulator",
            })

        sat_ef, sat_r10, sat_r1 = detect_saturation_ef(recs)
        sat_rows.append({
            "profile": prof,
            "format": lbl,
            "sat_ef": sat_ef,
            "sat_recall_at_1": round(sat_r1, 4),
            "sat_recall_at_10": round(sat_r10, 4),
            "source": "Emulator",
        })

        dist_rows.append({
            "profile": prof,
            "format": lbl,
            "mean_rel_err_pct": round(float(info["distance_mean_rel_err_pct"]), 4),
            "median_rel_err_pct": round(float(info["distance_median_rel_err_pct"]), 4),
            "p95_rel_err_pct": round(float(info["distance_p95_rel_err_pct"]), 4),
            "source": "Emulator",
        })

    for path, rows in [
        (RESULTS_DIR / "v2_hnsw_recall_sweep.csv", sweep_rows),
        (RESULTS_DIR / "v2_hnsw_saturation.csv", sat_rows),
        (RESULTS_DIR / "v2_hnsw_dist_error.csv", dist_rows),
    ]:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    return sweep_rows, sat_rows, dist_rows


def plot_figures(sweep_rows: list[dict], dist_rows: list[dict]) -> None:
    from common.plot_style import PALETTE_2, plot_grouped_bars, plot_recall_sweep
    # 1. Recall@10 and Recall@1 curves vs efSearch
    styles = {
        "Exact (Unquantized)": {"color": "#000000", "linestyle": "--", "marker": "s", "linewidth": 2.2, "markersize": 6, "zorder": 10},
        "BF16":       {"color": "#1A1A1A", "linestyle": "-",  "marker": "o", "linewidth": 2.2, "markersize": 6, "zorder": 9},
        "MXINT8":     {"color": "#4D4D4D", "linestyle": "-",  "marker": "^", "linewidth": 2.0, "markersize": 6, "zorder": 8},
        "INT8":       {"color": "#1F77B4", "linestyle": "-",  "marker": "D", "linewidth": 2.0, "markersize": 5, "zorder": 7},
        "MXFP6-E2M3": {"color": "#2CA02C", "linestyle": "-.", "marker": "v", "linewidth": 2.0, "markersize": 6, "zorder": 6},
        "MXFP8-E4M3": {"color": "#FF7F0E", "linestyle": "-",  "marker": "P", "linewidth": 2.0, "markersize": 6, "zorder": 5},
        "MXFP8-E5M2": {"color": "#9467BD", "linestyle": "-",  "marker": "X", "linewidth": 2.2, "markersize": 6, "zorder": 4},
        "MXFP6-E3M2": {"color": "#8C564B", "linestyle": ":",  "marker": "+", "linewidth": 2.2, "markersize": 7, "zorder": 4},
        "NVFP4":      {"color": "#D62728", "linestyle": "-",  "marker": "*", "linewidth": 2.0, "markersize": 7, "zorder": 3},
        "MXFP4-E2M1": {"color": "#7F7F7F", "linestyle": "--", "marker": "x", "linewidth": 2.0, "markersize": 6, "zorder": 2},
    }

    by_fmt_ef = {(r["format"], int(r["ef_search"])): r for r in sweep_rows}
    fmt_order = [
        "Exact (Unquantized)", "BF16", "INT8", "MXINT8",
        "MXFP8-E4M3", "MXFP8-E5M2", "MXFP6-E2M3", "MXFP6-E3M2",
        "NVFP4", "MXFP4-E2M1",
    ]

    for col, fname, ylabel, ylim in [
        ("recall_at_10", "fig_v2_hnsw_recall_curve_k10.png", "Recall@10", (0.5, 1.02)),
        ("recall_at_1", "fig_v2_hnsw_recall_curve_k1.png", "Recall@1", (0.4, 1.02)),
    ]:
        ser_list = []
        for fmt in fmt_order:
            vals = [float(by_fmt_ef[(fmt, ef)][col]) for ef in EF_SEARCH_SWEEP]
            st = styles[fmt]
            ser_list.append({"label": fmt, "values": vals, **st})
        plot_recall_sweep(
            out_path=RESULTS_DIR / fname,
            ef_values=EF_SEARCH_SWEEP,
            series_list=ser_list,
            ylabel=ylabel,
            xlabel="Search Width (efSearch)",
            ylim=ylim,
            figsize=(7.5, 4.5),
        )

    # 2. Single-distance relative error (%) bar charts (split 8-bit+ vs sub-8-bit per figures.pdf 5-cat limit)
    by_dist = {r["format"]: r for r in dist_rows}
    for fname, cats in [
        ("fig_v2_hnsw_dist_err_8bit.png", ["BF16", "INT8", "MXINT8", "MXFP8-E4M3", "MXFP8-E5M2"]),
        ("fig_v2_hnsw_dist_err_sub8.png", ["BF16", "MXFP6-E2M3", "MXFP6-E3M2", "MXFP4-E2M1", "NVFP4"]),
    ]:
        d = {(c, "Mean Relative Error"): float(by_dist[c]["mean_rel_err_pct"]) for c in cats}
        max_v = max(d.values())
        top = 0.25 if max_v <= 0.22 else (1.5 if max_v <= 1.2 else (float(int(max_v * 1.2) + 1)))
        step = round(top / 5.0, 2)
        plot_grouped_bars(
            out_path=RESULTS_DIR / fname,
            categories=cats,
            series_names=["Mean Relative Error"],
            data=d,
            ylabel="Distance Relative Error (%)",
            xlabel="Number Format",
            ylim=(0.0, top),
            yticks=[round(i * step, 2) for i in range(6)],
            colors=[PALETTE_2[1]],
            figsize=(8.0, 4.3),
            xticklabels=[c.replace("-", "\n") for c in cats],
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        with open(RESULTS_DIR / "v2_hnsw_recall_sweep.csv", newline="") as f:
            sweep_rows = list(csv.DictReader(f))
        with open(RESULTS_DIR / "v2_hnsw_dist_error.csv", newline="") as f:
            dist_rows = list(csv.DictReader(f))
        plot_figures(sweep_rows, dist_rows)
        return

    parity = verify_parity()
    print(f"[HNSW V2] Parity check passed: {parity}")

    out_json = RUNS_DIR / "hnsw_results.json"
    if not (args.skip_eval and out_json.exists()):
        subprocess.run([str(VENV_PY), str(ARITH_DIR / "hnsw_eval.py"), "--out", str(out_json)], check=True)

    raw = json.loads(out_json.read_text())
    sweep_rows, sat_rows, dist_rows = export_csvs(raw)
    subprocess.run([SYS_PY, __file__, "--plot-only"], check=True)

    print("[HNSW V2] Saturation summary:")
    for r in sat_rows:
        print(f"  {r['format']:20s} | sat_ef={r['sat_ef']:3d} | R@1={r['sat_recall_at_1']:.4f} | R@10={r['sat_recall_at_10']:.4f}")


if __name__ == "__main__":
    main()
