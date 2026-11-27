#!/usr/bin/env python3
"""Verification 4: Low-precision format emulation validation on Llama-3.1-8B.

Evaluates:
1. Bit-exact parity between fast OpenMP/NumPy codecs (including INT8) and the
   exact rational reference (mx_codec.py / assumption_c.py / export_model_tiles.py).
2. Relative L2 error (%) across all 7 Layer-0 projection GEMVs (both inputs and weights
   quantized) across BF16 + 8 low-precision formats and 2 execution levels
   (bf16_converted, pim_mac).
3. WikiText-2 perplexity aggregation & visualization.
"""

import argparse
import csv
import json
import os
import pathlib
import subprocess
import sys
import time

# Auto-reexec under venv_cpu unless --plot-only is requested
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

if not PLOT_ONLY:
    import aim_mac as m
    import assumption_c as ac
    import export_model_tiles as emt
    import torch_aim_mac as tam
    import torch_codec as tc

HERE = pathlib.Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"
RESULTS_DIR = HERE / "results"

MODEL_DIR = os.environ.get("PIMPRISM_MODEL_DIR", "")
CORPUS_TEXT = os.environ.get("PIMPRISM_CORPUS_TEXT", "")
DEFAULT_PPL_JSON = (
    RUNS_DIR / "final_ppl_results.json"
    if (RUNS_DIR / "final_ppl_results.json").exists()
    else ARITH_DIR / "ppl_results.json"
)

PROFILES = ["BF16", "INT8", "MXINT8", "E4M3", "E5M2", "E2M3", "E3M2", "E2M1", "NVFP4"]
LABELS = {
    "BF16": "BF16",
    "INT8": "INT8",
    "MXINT8": "MXINT8",
    "E4M3": "MXFP8-E4M3",
    "E5M2": "MXFP8-E5M2",
    "E2M3": "MXFP6-E2M3",
    "E3M2": "MXFP6-E3M2",
    "E2M1": "MXFP4-E2M1",
    "NVFP4": "NVFP4",
}

PROJECTION_OPS = [
    ("model.layers.0.self_attn.q_proj", "q_proj", "query projection"),
    ("model.layers.0.self_attn.k_proj", "k_proj", "key projection"),
    ("model.layers.0.self_attn.v_proj", "v_proj", "value projection"),
    ("model.layers.0.self_attn.o_proj", "o_proj", "output projection"),
    ("model.layers.0.mlp.gate_proj", "gate_proj", "FFN gate projection"),
    ("model.layers.0.mlp.up_proj", "up_proj", "FFN up projection"),
    ("model.layers.0.mlp.down_proj", "down_proj", "FFN down projection"),
]


def verify_codec_parity() -> dict:
    """Run repository checks and verify INT8 weight / BF16 activation bit-exactness on a real Llama-3.1-8B tile."""
    proc = subprocess.run(
        ["bash", str(ARITH_DIR / "run_checks.sh")],
        capture_output=True,
        text=True,
        check=True,
    )
    (RUNS_DIR / "run_checks.log").write_text(proc.stdout + proc.stderr)

    # Verify BF16 activation + INT8 weight on real Layer-0 q_proj 128 x 16 tile against Fraction reference
    if not MODEL_DIR:
        sys.exit("Name the model weight directory in PIMPRISM_MODEL_DIR.")
    act_frac, w_banks_frac = emt.load_l31_tile(MODEL_DIR, dim=128, banks=16)
    bf16_fmt = m.FORMATS["BF16"]
    ref_act_bf16 = np.array([emt.q.encode(v, bf16_fmt) for v in act_frac], dtype=np.uint16)
    ref_w_bf16 = np.array(
        [emt.quantize_operand_for_c_source(row_f, "INT8")[3] for row_f in w_banks_frac],
        dtype=np.uint16,
    )
    act_f32 = np.array([float(v) for v in act_frac], dtype=np.float32)
    w_f32 = np.array([[float(v) for v in row] for row in w_banks_frac], dtype=np.float32)

    np_act_bf16, _ = tc.quantize_to_bf16_codes(act_f32, "BF16")
    c_act_bf16, _, _ = tam.quantize_fast_c(act_f32, "BF16")
    np_w_bf16, _ = tc.quantize_to_bf16_codes(w_f32, "INT8")
    c_w_bf16, _, _ = tam.quantize_fast_c(w_f32, "INT8")

    assert np.array_equal(np_act_bf16, ref_act_bf16) and np.array_equal(c_act_bf16, ref_act_bf16)
    assert np.array_equal(np_w_bf16, ref_w_bf16) and np.array_equal(c_w_bf16, ref_w_bf16)

    _, fast_sig, fast_exp = tam.aim_linear_codes(c_act_bf16[None, :], c_w_bf16, return_sig_exp=True)
    for r in range(16):
        sig_e, exp_e = ac.bf16_dot(ref_act_bf16.tolist(), ref_w_bf16[r].tolist())
        assert int(fast_sig[0, r]) == sig_e and int(fast_exp[0, r]) == exp_e

    return {"run_checks": "PASS", "l31_bf16_act_int8_w_mismatches": 0}


def extract_layer0_projections(n_tokens: int = 16, threads: int = 64) -> dict:
    """Run one Layer-0 forward pass on WikiText-2 tokens and return {mod_name: (X_f32, W_f32)}."""
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    if not CORPUS_TEXT:
        sys.exit("Name the evaluation corpus file in PIMPRISM_CORPUS_TEXT.")
    text = pathlib.Path(CORPUS_TEXT).read_text(encoding="utf-8")
    # Tokenize first 4 KB prefix cleanly for Layer-0 activation capture
    ids = tok(text[:4096], return_tensors="pt").input_ids[:, :n_tokens].long()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).eval()
    model.config.use_cache = False

    captured = {}
    hooks = []
    name_set = {mname for mname, _, _ in PROJECTION_OPS}
    for name, mod in model.named_modules():
        if name in name_set:
            def _hook(m_obj, inp, _name=name):
                x = inp[0].detach().to(torch.float32).cpu().numpy().reshape(-1, m_obj.in_features)
                w = m_obj.weight.detach().to(torch.float32).cpu().numpy()
                captured[_name] = (np.ascontiguousarray(x), np.ascontiguousarray(w))
            hooks.append(mod.register_forward_pre_hook(_hook))

    # Stop right after Layer 0 to avoid computing all 32 layers during GEMV extraction
    def _stop_after_l0(m_obj, inp, out):
        raise StopIteration

    hooks.append(model.model.layers[0].register_forward_hook(_stop_after_l0))
    with torch.no_grad():
        try:
            model(ids)
        except StopIteration:
            pass
    for h in hooks:
        h.remove()
    return captured


def eval_gemv_l2_errors(n_tokens: int = 16, threads: int = 64) -> tuple[list[dict], list[dict]]:
    """Compute relative L2 error (%) across all 7 Layer-0 projections and 9 formats."""
    captured = extract_layer0_projections(n_tokens=n_tokens, threads=threads)
    spec = m.UnitSpec(lanes=16, acc_mantissa_bits=24)

    op_rows = []
    for mod_name, op_key, op_label in PROJECTION_OPS:
        x_f32, w_f32 = captured[mod_name]
        y_ref = x_f32.astype(np.float64) @ w_f32.astype(np.float64).T
        ref_norm = float(np.linalg.norm(y_ref))
        # Input activations stay in BF16 regardless of weight format
        a_codes, a_bf16, _ = tam.quantize_fast_c(
            x_f32, "BF16", block_size=32, need_codes=True, need_bf16_f32=True, need_dequant_f32=False
        )

        for prof in PROFILES:
            w_codes, w_bf16, _ = tam.quantize_fast_c(
                w_f32, prof, block_size=32, need_codes=True, need_bf16_f32=True, need_dequant_f32=False
            )

            y_bf16 = a_bf16.astype(np.float64) @ w_bf16.astype(np.float64).T
            y_pim = tam.aim_linear_codes(a_codes, w_codes, m.FORMATS["BF16"], spec).astype(np.float64)

            err_b = float(np.linalg.norm(y_bf16 - y_ref) / ref_norm * 100.0)
            err_p = float(np.linalg.norm(y_pim - y_ref) / ref_norm * 100.0)

            op_rows.append({
                "op": op_key,
                "label": op_label,
                "out_dim": w_f32.shape[0],
                "in_dim": w_f32.shape[1],
                "n_tokens": x_f32.shape[0],
                "profile": prof,
                "format": LABELS[prof],
                "bf16_converted_l2_pct": round(err_b, 4),
                "pim_mac_l2_pct": round(err_p, 4),
                "source": "Emulator",
            })

    summary_rows = []
    for prof in PROFILES:
        sub = [r for r in op_rows if r["profile"] == prof]
        b_vals = [r["bf16_converted_l2_pct"] for r in sub]
        p_vals = [r["pim_mac_l2_pct"] for r in sub]
        summary_rows.append({
            "profile": prof,
            "format": LABELS[prof],
            "bf16_converted_mean_pct": round(sum(b_vals) / len(b_vals), 4),
            "bf16_converted_max_pct": round(max(b_vals), 4),
            "pim_mac_mean_pct": round(sum(p_vals) / len(p_vals), 4),
            "pim_mac_max_pct": round(max(p_vals), 4),
            "source": "Emulator",
        })
    return op_rows, summary_rows


def plot_gemv_errors(summary_rows: list[dict]) -> None:
    """Plot 7-projection mean GEMV relative L2 error (%) split across 8-bit+ and sub-8-bit panels."""
    from common.plot_style import PALETTE_2, plot_grouped_bars
    series = ["BF16 Converted", "PIM MAC"]
    groups = [
        ("fig_v4_gemv_err_8bit.png", ["BF16", "INT8", "MXINT8", "MXFP8-E4M3", "MXFP8-E5M2"], (0.0, 2.5), [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]),
        ("fig_v4_gemv_err_sub8.png", ["BF16", "MXFP6-E2M3", "MXFP6-E3M2", "MXFP4-E2M1", "NVFP4"], (0.0, 12.0), [0.0, 3.0, 6.0, 9.0, 12.0]),
    ]
    by_fmt = {r["format"]: r for r in summary_rows}
    for fname, cats, ylim, yticks in groups:
        d = {}
        max_val = 0.0
        for fmt in cats:
            r = by_fmt[fmt]
            d[(fmt, "BF16 Converted")] = r["bf16_converted_mean_pct"]
            d[(fmt, "PIM MAC")] = r["pim_mac_mean_pct"]
            max_val = max(max_val, d[(fmt, "BF16 Converted")], d[(fmt, "PIM MAC")])
        if max_val > ylim[1]:
            top = float(int(max_val * 1.15) + 1)
            step = max(1.0, round(top / 5.0))
            ylim_use = (0.0, top)
            yticks_use = [i * step for i in range(int(top // step) + 1)]
        else:
            ylim_use = ylim
            yticks_use = yticks
        plot_grouped_bars(
            out_path=RESULTS_DIR / fname,
            categories=cats,
            series_names=series,
            data=d,
            ylabel="Mean Relative L2 Error (%)",
            xlabel="Number Format",
            ylim=ylim_use,
            yticks=yticks_use,
            colors=PALETTE_2,
            figsize=(8.0, 4.5),
            xticklabels=[c.replace("-", "\n") for c in cats],
        )


def export_ppl_outputs(ppl_json_path: pathlib.Path) -> None:
    """Export perplexity CSV and figures from `ppl_json_path` if present."""
    if not ppl_json_path.exists():
        return
    data = json.loads(ppl_json_path.read_text())
    if "profiles" not in data:
        return
    base_ppl = float(data["baseline_bf16_ppl"])
    present_modes = [
        md
        for md in ("storage_only", "bf16_converted", "pim_mac")
        if any(md in info.get("modes", {}) for info in data["profiles"].values())
    ]
    rows = []
    for prof, info in data["profiles"].items():
        lbl = info.get("label", LABELS.get(prof, prof))
        modes = info.get("modes", {})
        row = {
            "profile": prof,
            "format": lbl,
            "maxlen": data["maxlen"],
            "stride": data["stride"],
            "evaluated_tokens": data["evaluated_tokens"],
            "evaluated_windows": data["evaluated_windows"],
            "pim_mac_layers": ",".join(str(x) for x in data.get("pim_mac_layers", [])),
            "baseline_bf16_ppl": round(base_ppl, 4),
            "source": "Emulator",
        }
        for md in present_modes:
            if md in modes:
                row[f"{md}_ppl"] = round(modes[md]["ppl"], 4)
                d_ppl = modes[md].get("delta_ppl_vs_bf16", modes[md].get("delta_ppl", modes[md]["ppl"] - base_ppl))
                row[f"{md}_delta_ppl"] = round(d_ppl, 4)
            else:
                row[f"{md}_ppl"] = ""
                row[f"{md}_delta_ppl"] = ""
        rows.append(row)

    with open(RESULTS_DIR / "v4_perplexity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

def plot_perplexity_bars(rows: list[dict], base_ppl: float) -> None:
    from common.plot_style import PALETTE_2, PALETTE_3, plot_grouped_bars
    by_fmt = {r["format"]: r for r in rows}
    avail_series = []
    mode_map = [("storage_only_ppl", "Storage Only"), ("bf16_converted_ppl", "BF16 Converted"), ("pim_mac_ppl", "PIM MAC")]
    # Plot only formats/modes with complete data
    for col, sname in mode_map:
        if all(str(r.get(col, "")).strip() != "" for r in rows):
            avail_series.append((col, sname))

    if not avail_series:
        return

    groups = [
        ("fig_v4_ppl_8bit.png", [f for f in ["BF16", "INT8", "MXINT8", "MXFP8-E4M3", "MXFP8-E5M2"] if f in by_fmt]),
        ("fig_v4_ppl_sub8.png", [f for f in ["BF16", "MXFP6-E2M3", "MXFP6-E3M2", "MXFP4-E2M1", "NVFP4"] if f in by_fmt]),
    ]
    for fname, cats in groups:
        if not cats:
            continue
        d = {}
        max_v = 0.0
        for fmt in cats:
            for col, sname in avail_series:
                val = float(by_fmt[fmt][col])
                d[(fmt, sname)] = val
                max_v = max(max_v, val)
        top = max(10.0, float(int(max_v * 1.15) + 2))
        step = 2.0 if top <= 14.0 else (5.0 if top <= 30.0 else 10.0)
        plot_grouped_bars(
            out_path=RESULTS_DIR / fname,
            categories=cats,
            series_names=[s for _, s in avail_series],
            data=d,
            ylabel="WikiText-2 Perplexity (Lower is Better)",
            xlabel="Number Format",
            ylim=(0.0, top),
            yticks=[i * step for i in range(int(top // step) + 1)],
            colors=(PALETTE_2 if len(avail_series) == 2 else PALETTE_3[:len(avail_series)]),
            figsize=(8.0, 4.5),
            ref_line=base_ppl,
            xticklabels=[c.replace("-", "\n") for c in cats],
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tokens", type=int, default=16)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--ppl-json", default=str(DEFAULT_PPL_JSON))
    ap.add_argument("--skip-checks", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        with open(RESULTS_DIR / "v4_gemv_summary.csv", newline="") as f:
            sum_rows = [
                {
                    k: (float(v) if k not in ("profile", "format", "source") else v)
                    for k, v in r.items()
                }
                for r in csv.DictReader(f)
            ]
        plot_gemv_errors(sum_rows)
        ppl_csv = RESULTS_DIR / "v4_perplexity.csv"
        if ppl_csv.exists():
            with open(ppl_csv, newline="") as f:
                prows = list(csv.DictReader(f))
            if prows:
                plot_perplexity_bars(prows, float(prows[0]["baseline_bf16_ppl"]))
        return

    if not args.skip_checks:
        chk = verify_codec_parity()
        print(f"[V4] Parity check: {chk}")

    t0 = time.time()
    op_rows, sum_rows = eval_gemv_l2_errors(n_tokens=args.n_tokens, threads=args.threads)
    print(f"[V4] 7-projection GEMV L2 error computed in {time.time() - t0:.1f}s")

    for path, rlist in [
        (RESULTS_DIR / "v4_gemv_l2_error.csv", op_rows),
        (RESULTS_DIR / "v4_gemv_summary.csv", sum_rows),
    ]:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rlist[0].keys()))
            w.writeheader()
            w.writerows(rlist)

    export_ppl_outputs(pathlib.Path(args.ppl_json))
    subprocess.run([SYS_PY, __file__, "--plot-only"], check=True)

    print("[V4] Mean GEMV Relative L2 Error (%) across 7 Layer-0 projections:")
    for r in sum_rows:
        print(
            f"  {r['format']:12s} | bf16_conv={r['bf16_converted_mean_pct']:6.3f}% | "
            f"pim_mac={r['pim_mac_mean_pct']:6.3f}%"
        )


if __name__ == "__main__":
    main()
