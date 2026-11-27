#!/usr/bin/env python3
"""Verification 2 (Quest): Numeric format emulation & LLM evaluation on Llama2-7B and Llama-3.1-8B."""

import argparse
import csv
from fractions import Fraction
import json
import math
import os
import pathlib
import random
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

from common.workload import EMULATION_LABELS, EMULATION_PROFILES

if not PLOT_ONLY:
    import aim_mac as m
    import assumption_c as ac
    import export_model_tiles as emt
    import quest_eval as qe
    import torch_aim_mac as tam
    import torch_codec as tc
    import workload_accuracy as wa

HERE = pathlib.Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"
RESULTS_DIR = HERE / "results"


def verify_parity() -> dict:
    """Run unit checks and verify Quest Fraction vs fast C parity across all 9 formats (including INT8)."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    p1 = subprocess.run(["bash", str(ARITH_DIR / "run_checks.sh")], capture_output=True, text=True, check=True)
    p2 = subprocess.run([str(VENV_PY), str(ARITH_DIR / "test_torch_aim_mac.py")], capture_output=True, text=True, check=True)
    (RUNS_DIR / "run_checks.log").write_text(p1.stdout + p1.stderr + "\n" + p2.stdout + p2.stderr)

    # Small synthetic Quest test matching workload_accuracy Section B: 32 pages, 4 tokens/page, dim=32, 16 queries
    rng = random.Random(20261112)
    dim = 32
    n_pages = 32
    page_tokens = 4
    n_queries = 16
    c_pages = np.zeros((n_pages, dim), dtype=np.float32)
    r_pages = np.zeros((n_pages, dim), dtype=np.float32)
    for p in range(n_pages):
        base_dir = np.array([rng.randrange(-400, 400) / 100.0 for _ in range(dim)], dtype=np.float32)
        keys = np.array(
            [base_dir + np.array([rng.randrange(-100, 100) / 100.0 for _ in range(dim)], dtype=np.float32)
             for _ in range(page_tokens)],
            dtype=np.float32,
        )
        lo = np.min(keys, axis=0)
        hi = np.max(keys, axis=0)
        c_pages[p] = ((lo + hi) * 0.5).astype(np.float32)
        r_pages[p] = ((hi - lo) * 0.5).astype(np.float32)
    queries = np.array([[rng.randrange(-400, 400) / 100.0 for _ in range(dim)] for _ in range(n_queries)], dtype=np.float32)

    bf16 = m.FORMATS["BF16"]
    spec = m.UnitSpec(lanes=16, acc_mantissa_bits=24)
    checked = 0
    mismatches = 0

    for prof in EMULATION_PROFILES:
        c_in = c_pages if prof == "INT8" else c_pages.reshape(-1)
        r_in = r_pages if prof == "INT8" else r_pages.reshape(-1)
        c_codes_fast, _, _ = tam.quantize_fast_c(c_in, prof)
        r_codes_fast, _, _ = tam.quantize_fast_c(r_in, prof)
        c_codes_fast = c_codes_fast.reshape(n_pages, dim)
        r_codes_fast = r_codes_fast.reshape(n_pages, dim)

        c_frac = [[Fraction(float(x)) for x in row] for row in c_pages]
        r_frac = [[Fraction(float(x)) for x in row] for row in r_pages]
        q_frac = [[Fraction(float(x)) for x in row] for row in queries]

        c_g = emt.q.quantize_tensor_nvfp4([x for row in c_frac for x in row])[0] if prof == "NVFP4" else None
        r_g = emt.q.quantize_tensor_nvfp4([x for row in r_frac for x in row])[0] if prof == "NVFP4" else None

        c_ref = [wa.quantize_vec_to_bf16_codes(row, prof, nvfp4_global_bits=c_g) for row in c_frac]
        r_ref = [wa.quantize_vec_to_bf16_codes(row, prof, nvfp4_global_bits=r_g) for row in r_frac]
        if c_codes_fast.tolist() != c_ref or r_codes_fast.tolist() != r_ref:
            mismatches += 1
        checked += 1

        # Verify query page score (q . c_p + |q| . r_p) bit-exactness across all 16 queries
        for qi in range(n_queries):
            q_abs = np.abs(queries[qi])
            qc_fast, _, _ = tam.quantize_fast_c(queries[qi], prof)
            qac_fast, _, _ = tam.quantize_fast_c(q_abs, prof)
            sc_fast = qe.evaluate_page_scores_pim(queries[qi], c_pages, r_pages, prof)

            q_g = emt.q.quantize_tensor_nvfp4(q_frac[qi])[0] if prof == "NVFP4" else None
            qa_g = emt.q.quantize_tensor_nvfp4([abs(x) for x in q_frac[qi]])[0] if prof == "NVFP4" else None
            qc_ref = wa.quantize_vec_to_bf16_codes(q_frac[qi], prof, nvfp4_global_bits=q_g)
            qac_ref = wa.quantize_vec_to_bf16_codes([abs(x) for x in q_frac[qi]], prof, nvfp4_global_bits=qa_g)
            if qc_fast.tolist() != qc_ref or qac_fast.tolist() != qac_ref:
                mismatches += 1

            for p in range(n_pages):
                sig_c, exp_c = m.bank_mac(qc_ref, c_ref[p], bf16, spec)
                sig_r, exp_r = m.bank_mac(qac_ref, r_ref[p], bf16, spec)
                val_ref = float(
                    np.float32(float(m.to_fraction((sig_c, exp_c))))
                    + np.float32(float(m.to_fraction((sig_r, exp_r))))
                )
                if float(sc_fast[p]) != val_ref:
                    mismatches += 1
            checked += 1

    assert mismatches == 0, f"Quest Fraction parity failed with {mismatches} mismatches"
    return {"checked_cases": checked, "mismatches": mismatches}


def _prof_order_key(prof: str) -> int:
    if prof == "DENSE":
        return -1
    return EMULATION_PROFILES.index(prof) if prof in EMULATION_PROFILES else 999


def export_csvs() -> tuple[list[dict], list[dict], list[dict]]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Attention output relative L2 error
    attn_rows = []
    for model in ("L27", "L31"):
        p = RUNS_DIR / f"attn_err_{model}.json"
        if p.exists():
            data = json.loads(p.read_text())
            for r in data["rows"]:
                attn_rows.append({
                    "model": r["model"],
                    "context_len": r["context_len"],
                    "page_budget": r["page_budget"],
                    "profile": r["profile"],
                    "format": r["format"],
                    "rel_err_vs_fp32_quest_pct": r["rel_err_vs_fp32_quest_pct"],
                    "rel_err_vs_fp32_dense_pct": r["rel_err_vs_fp32_dense_pct"],
                    "source": "Emulator",
                })
    if attn_rows:
        attn_rows.sort(key=lambda r: (r["model"], int(r["page_budget"]), _prof_order_key(r["profile"])))
        with open(RESULTS_DIR / "v2_quest_attn_error.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(attn_rows[0].keys()))
            w.writeheader()
            w.writerows(attn_rows)

    # 2. WikiText-2 PPL (per-condition JSONs under runs/ppl/)
    ppl_raw = []
    ppl_dir = RUNS_DIR / "ppl"
    if ppl_dir.exists():
        for jp in sorted(ppl_dir.glob("*.json")):
            if jp.name.startswith("summary_"):
                continue
            d = json.loads(jp.read_text())
            if "ppl" in d:
                ppl_raw.append(d)

    dense_ppl = {}
    for d in ppl_raw:
        if d["profile"] == "DENSE":
            dense_ppl[(d["model"], int(d["maxlen"]))] = float(d["ppl"])

    ppl_rows = []
    for d in ppl_raw:
        key = (d["model"], int(d["maxlen"]))
        base = dense_ppl.get(key)
        norm_ppl = round(float(d["ppl"]) / base, 4) if base else ""
        delta_ppl = round(float(d["ppl"]) - base, 4) if base else ""
        delta_pct = round((float(d["ppl"]) - base) / base * 100.0, 4) if base else ""
        ppl_rows.append({
            "model": d["model"],
            "maxlen": d["maxlen"],
            "stride": d["stride"],
            "budget": d["budget"],
            "profile": d["profile"],
            "format": d["format"],
            "done_windows": d["done_windows"],
            "ntok": d["ntok"],
            "ppl": round(float(d["ppl"]), 4),
            "dense_bf16_ppl": round(base, 4) if base else "",
            "norm_vs_dense": norm_ppl,
            "delta_ppl": delta_ppl,
            "delta_vs_dense_pct": delta_pct,
            "source": "Emulator",
        })
    if ppl_rows:
        ppl_rows.sort(key=lambda r: (r["model"], int(r["maxlen"]), int(r["budget"]), _prof_order_key(r["profile"])))
        with open(RESULTS_DIR / "v2_quest_ppl.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ppl_rows[0].keys()))
            w.writeheader()
            w.writerows(ppl_rows)

    # 3. Passkey retrieval accuracy (%)
    pk_rows = []
    for fname in ("passkey_L27_4k.json", "passkey_L31_4k.json", "passkey_L31_8k.json"):
        jp = RUNS_DIR / fname
        if jp.exists():
            data = json.loads(jp.read_text())
            for r in data["rows"]:
                pk_rows.append({
                    "model": r["model"],
                    "context_len": r["context_len"],
                    "budget": r["budget"],
                    "profile": r["profile"],
                    "format": r["format"],
                    "n_trials": r["n_trials"],
                    "hits": r["hits"],
                    "passkey_acc_pct": r["passkey_acc_pct"],
                    "source": "Emulator",
                })
    if pk_rows:
        pk_rows.sort(key=lambda r: (r["model"], int(r["context_len"]), int(r["budget"]), _prof_order_key(r["profile"])))
        with open(RESULTS_DIR / "v2_quest_passkey.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pk_rows[0].keys()))
            w.writeheader()
            w.writerows(pk_rows)

    return attn_rows, ppl_rows, pk_rows


def _load_csv(name: str) -> list[dict]:
    p = RESULTS_DIR / name
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def _nice_ylim(max_val: float, default_top: float) -> tuple[tuple[float, float], list[float]]:
    if max_val <= default_top * 0.92:
        top = default_top
    else:
        top = max_val * 1.15
    raw_step = top / 5.0
    for cand in (0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0):
        if raw_step <= cand:
            step = cand
            break
    else:
        step = float(int(raw_step) + 1)
    n_steps = int(math.ceil(top / step))
    if n_steps * step < max_val * 1.02:
        n_steps += 1
    final_top = round(n_steps * step, 4)
    return (0.0, final_top), [round(i * step, 4) for i in range(n_steps + 1)]


def plot_all() -> None:
    from common.plot_style import PALETTE_3, plot_grouped_bars

    cats_8bit = ["BF16", "INT8", "MXINT8", "MXFP8-E4M3", "MXFP8-E5M2"]
    cats_sub8 = ["BF16", "MXFP6-E2M3", "MXFP6-E3M2", "MXFP4-E2M1", "NVFP4"]
    budgets = [16, 32, 64]
    series = ["Page Budget=16", "Page Budget=32", "Page Budget=64"]

    # 1. Layer-0 Attention Error plots
    attn_rows = _load_csv("v2_quest_attn_error.csv")
    if attn_rows:
        for model in ("L27", "L31"):
            sub = [r for r in attn_rows if r["model"] == model]
            by_key = {(r["format"], int(r["page_budget"])): float(r["rel_err_vs_fp32_quest_pct"]) for r in sub}
            for tag, cats, dtop in [("8bit", cats_8bit, 2.5), ("sub8", cats_sub8, 10.0)]:
                d = {}
                mval = 0.0
                for fmt in cats:
                    for b, sn in zip(budgets, series):
                        val = by_key.get((fmt, b), 0.0)
                        d[(fmt, sn)] = val
                        mval = max(mval, val)
                ylim, yticks = _nice_ylim(mval, dtop)
                plot_grouped_bars(
                    out_path=RESULTS_DIR / f"fig_v2_quest_attn_err_{model}_{tag}.png",
                    categories=cats,
                    series_names=series,
                    data=d,
                    ylabel="Attention Rel. L2 Error (%)",
                    xlabel="Number Format",
                    ylim=ylim,
                    yticks=yticks,
                    colors=PALETTE_3,
                    figsize=(8.0, 4.5),
                    legend_ncol=3,
                    legend_fontsize=14,
                    xticklabels=[c.replace("-", "\n") for c in cats],
                )

    # 2. WikiText-2 Normalized PPL plots (vs Dense BF16 = 1.0)
    ppl_rows = _load_csv("v2_quest_ppl.csv")
    if ppl_rows:
        for model, ctx, ctag in [("L27", 4096, "L27_4k"), ("L31", 4096, "L31_4k"), ("L31", 8192, "L31_8k")]:
            sub = [r for r in ppl_rows if r["model"] == model and int(r["maxlen"]) == ctx and int(r["budget"]) > 0]
            if not sub:
                continue
            by_key = {(r["format"], int(r["budget"])): float(r["norm_vs_dense"]) for r in sub if r["norm_vs_dense"] != ""}
            for tag, cats in [("8bit", cats_8bit), ("sub8", cats_sub8)]:
                d = {}
                mval = 1.0
                for fmt in cats:
                    for b, sn in zip(budgets, series):
                        val = by_key.get((fmt, b), 0.0)
                        d[(fmt, sn)] = val
                        mval = max(mval, val)
                if mval <= 1.25:
                    ylim = (0.9, 1.25)
                    yticks = [0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25]
                else:
                    ylim, yticks = _nice_ylim(mval, 2.0)
                plot_grouped_bars(
                    out_path=RESULTS_DIR / f"fig_v2_quest_ppl_{ctag}_{tag}.png",
                    categories=cats,
                    series_names=series,
                    data=d,
                    ylabel="Normalized Perplexity (vs. Dense)",
                    xlabel="Number Format",
                    ylim=ylim,
                    yticks=yticks,
                    colors=PALETTE_3,
                    figsize=(8.0, 4.5),
                    ref_line=1.0,
                    legend_ncol=3,
                    legend_fontsize=14,
                    xticklabels=[c.replace("-", "\n") for c in cats],
                )

    # 3. Passkey Retrieval Accuracy (%)
    pk_rows = _load_csv("v2_quest_passkey.csv")
    if pk_rows:
        for model, ctx, ctag in [("L27", 4096, "L27_4k"), ("L31", 4096, "L31_4k"), ("L31", 8192, "L31_8k")]:
            sub = [r for r in pk_rows if r["model"] == model and int(r["context_len"]) == ctx]
            if not sub:
                continue
            dense_rows = [r for r in sub if int(r["budget"]) == 0]
            dense_acc = float(dense_rows[0]["passkey_acc_pct"]) if dense_rows else None
            by_key = {(r["format"], int(r["budget"])): float(r["passkey_acc_pct"]) for r in sub if int(r["budget"]) > 0}
            for tag, cats in [("8bit", cats_8bit), ("sub8", cats_sub8)]:
                d = {}
                for fmt in cats:
                    for b, sn in zip(budgets, series):
                        d[(fmt, sn)] = by_key.get((fmt, b), 0.0)
                plot_grouped_bars(
                    out_path=RESULTS_DIR / f"fig_v2_quest_passkey_{ctag}_{tag}.png",
                    categories=cats,
                    series_names=series,
                    data=d,
                    ylabel="Passkey Accuracy (%)",
                    xlabel="Number Format",
                    ylim=(0.0, 110.0),
                    yticks=[0.0, 20.0, 40.0, 60.0, 80.0, 100.0],
                    colors=PALETTE_3,
                    figsize=(8.0, 4.5),
                    ref_line=dense_acc,
                    legend_ncol=3,
                    legend_fontsize=14,
                    xticklabels=[c.replace("-", "\n") for c in cats],
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--recompute-only", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    if args.plot_only:
        plot_all()
        print("Plot generation completed.")
        return

    if not args.recompute_only:
        parity = verify_parity()
        print("Quest Parity:", parity)
        if args.parity_only:
            return

    attn_rows, ppl_rows, pk_rows = export_csvs()
    print(f"Exported CSV rows: attn_error={len(attn_rows)}, ppl={len(ppl_rows)}, passkey={len(pk_rows)}")
    subprocess.run([SYS_PY, __file__, "--plot-only"], check=True)
    print("Verification 2 (Quest) CSV + plot pipeline completed.")


if __name__ == "__main__":
    main()
