#!/usr/bin/env python3
"""End-to-End WikiText-2 Perplexity (PPL) evaluator for PIM numeric formats.

Evaluates HuggingFace Causal LMs (e.g., Meta-Llama-3.1-8B `L31`, Llama-2-7b `L27`,
Mistral-7B `M7`) on WikiText-2 across all 8 numeric formats:
  BF16, MXINT8, MXFP8-E4M3, MXFP8-E5M2, MXFP6-E2M3, MXFP6-E3M2, MXFP4-E2M1, NVFP4

Supports three evaluation modes:
  1. `storage_only`: Format quantization error only (dequantized before BF16 conversion,
     summed with standard FP32 GEMM).
  2. `bf16_converted`: PNM RISC-V core conversion path (Assumption C: element + block/tensor
     scale converted to BF16 bit-accurately via `torch_codec`, accumulated in 24-bit FP32).
  3. `pim_mac`: Full AiM hardware arithmetic pipeline (Assumption C BF16 conversion +
     16-lane multiplier + 4-stage adder tree with `tree_mantissa_bits=23` alignment/truncation +
     dual accumulators with `acc_mantissa_bits=24` round-to-nearest-even via `libaim_mac.so`).
"""
import argparse
import json
import math
import os
import pathlib
import sys
import time

_VENV_PY = os.environ.get("PIMPRISM_PYTHON", sys.executable)
try:
    import torch
    import torch.nn.functional as F
except ImportError:
    if os.path.exists(_VENV_PY) and os.path.abspath(sys.executable) != os.path.abspath(_VENV_PY):
        os.execv(_VENV_PY, [_VENV_PY] + sys.argv)
    raise

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import aim_mac as m
import torch_aim_mac as tam
import torch_codec as tc

LINEAR_ROLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PROFILES = ("BF16", "INT8", "MXINT8", "E4M3", "E5M2", "E2M3", "E3M2", "E2M1", "NVFP4")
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


def quantize_activation_numpy(x_tensor, profile, mode):
    """Keep activation tensor x [..., K] in BF16 regardless of weight profile."""
    if mode in ("storage_only", "bf16_converted"):
        return x_tensor.to(torch.bfloat16).to(x_tensor.dtype)
    orig_shape = x_tensor.shape
    x_np = x_tensor.detach().to(torch.float32).cpu().numpy().reshape(-1, orig_shape[-1])
    if mode == "pim_mac":
        codes, _, _ = tam.quantize_fast_c(
            x_np, "BF16", block_size=32, need_codes=True, need_bf16_f32=False, need_dequant_f32=False
        )
        return codes
    raise ValueError(f"Unknown mode {mode}")


@torch.no_grad()
def evaluate_sliding_window_ppl(model, ids, maxlen, stride, max_windows):
    """Compute sliding-window Perplexity on token sequence `ids` (1D LongTensor)."""
    seq_len = ids.numel()
    nll_sum = 0.0
    ntok = 0
    prev_end = 0
    n_win = 0
    token_nll = []

    for b in range(0, seq_len, stride):
        e = min(b + maxlen, seq_len)
        trg_len = e - prev_end
        if trg_len <= 0:
            break
        inp = ids[b:e].unsqueeze(0)
        labels = inp.clone()
        labels[:, :-trg_len] = -100
        out = model(inp, labels=labels)
        loss_val = float(out.loss.double().item())
        nll_sum += loss_val * trg_len
        ntok += trg_len
        # Per-token NLL of the same predictions (for paired bootstrap only; PPL above is unchanged)
        sh_logits = out.logits[0, :-1, :].float()
        sh_labels = labels[0, 1:]
        valid = sh_labels != -100
        tok_nll = F.cross_entropy(sh_logits[valid], sh_labels[valid], reduction="none")
        token_nll.extend(float(v) for v in tok_nll.double())
        prev_end = e
        n_win += 1
        if (max_windows > 0 and n_win >= max_windows) or e == seq_len:
            break

    ppl = math.exp(nll_sum / max(ntok, 1))
    return ppl, nll_sum / max(ntok, 1), ntok, n_win, token_nll


def paired_bootstrap_delta_ppl(nll_a, nll_b, reps=2000, seed=0):
    """Token-level paired bootstrap of PPL(a) - PPL(b) over the same predicted tokens.

    Returns (point_estimate, standard_error, ci95_low, ci95_high). Tokens are resampled
    jointly for both runs; autocorrelation between neighbouring tokens is ignored, so the
    standard error is a lower bound."""
    a = np.asarray(nll_a, dtype=np.float64)
    b = np.asarray(nll_b, dtype=np.float64)
    n = a.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n))
    deltas = np.exp(a[idx].mean(axis=1)) - np.exp(b[idx].mean(axis=1))
    point = math.exp(a.mean()) - math.exp(b.mean())
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return point, float(deltas.std(ddof=1)), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser(description="End-to-End WikiText-2 Perplexity Evaluator for PIM Emulation")
    ap.add_argument("--model-dir", default=os.environ.get("PIMPRISM_MODEL_DIR"))
    ap.add_argument("--corpus-text", default=os.environ.get("PIMPRISM_CORPUS_TEXT"))
    ap.add_argument("--profiles", default="BF16,INT8,MXINT8,E4M3,E5M2,E2M3,E3M2,E2M1,NVFP4")
    ap.add_argument("--modes", default="storage_only,bf16_converted,pim_mac")
    ap.add_argument("--maxlen", type=int, default=256)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--max-windows", type=int, default=2)
    ap.add_argument("--pim-mac-layers", default="0,15,31",
                    help="Comma-separated layer indices (or 'all') where full C/OpenMP 16-lane tree + dual accumulator runs in pim_mac mode; other layers use bf16_converted.")
    ap.add_argument("--acc-bits", type=int, default=24)
    ap.add_argument("--lanes", type=int, default=16)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--out", default=str(_HERE / "ppl_results.json"))
    args = ap.parse_args()

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_load0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).eval()
    model.config.use_cache = False
    t_load = time.time() - t_load0

    text = pathlib.Path(args.corpus_text).read_text(encoding="utf-8")
    ids = tok(text, return_tensors="pt").input_ids.reshape(-1).long()

    # Collect target Linear modules
    targets = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and any(name.endswith("." + r) for r in LINEAR_ROLES):
            parts = name.split(".")
            layer_idx = int(parts[parts.index("layers") + 1])
            targets.append((name, layer_idx, mod))

    master_weights = {name: mod.weight.detach().clone() for name, _, mod in targets}
    n_layers = len(model.model.layers)
    if args.pim_mac_layers.strip().lower() == "all":
        pim_mac_layer_set = set(range(n_layers))
    else:
        pim_mac_layer_set = {int(x) for x in args.pim_mac_layers.split(",") if x.strip()}

    spec = m.UnitSpec(lanes=args.lanes, acc_mantissa_bits=args.acc_bits)
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    modes = [md.strip() for md in args.modes.split(",") if md.strip()]

    print(f"# PIM End-to-End Perplexity Evaluation")
    print(f"# Model: {args.model_dir} ({n_layers} layers, {len(targets)} linear projections, load {t_load:.1f}s)")
    print(f"# Corpus: {args.corpus_text} ({ids.numel():,} tokens), maxlen={args.maxlen}, stride={args.stride}, windows={args.max_windows}")
    print(f"# AiM Spec: lanes={spec.lanes}, tree_mantissa_bits={spec.tree_mantissa_bits}, accumulators={spec.accumulators}, acc_mantissa_bits={spec.acc_mantissa_bits}")
    print(f"# pim_mac exact C/OpenMP hardware-tree layers: {sorted(pim_mac_layer_set)}")

    # 1. Measure baseline BF16 reference PPL
    for name, _, mod in targets:
        mod.weight.data.copy_(master_weights[name].to(torch.bfloat16).to(torch.float32))
    t0 = time.time()
    bf16_ppl, bf16_nll, ntok, n_win, _ = evaluate_sliding_window_ppl(
        model, ids, args.maxlen, args.stride, args.max_windows
    )
    bf16_sec = time.time() - t0
    print(f"\nBaseline BF16 PPL = {bf16_ppl:.4f} (NLL={bf16_nll:.6f}, tokens={ntok}, windows={n_win}, {bf16_sec:.1f}s)\n")

    header = f"{'format':<14}"
    for md in modes:
        header += f" {md + ' PPL':>18} {'ΔPPL':>10}"
    print(header)
    print("-" * len(header))

    results = {
        "model_dir": args.model_dir,
        "corpus_text": args.corpus_text,
        "maxlen": args.maxlen,
        "stride": args.stride,
        "max_windows": args.max_windows,
        "evaluated_tokens": ntok,
        "evaluated_windows": n_win,
        "aim_spec": {
            "lanes": spec.lanes,
            "tree_mantissa_bits": spec.tree_mantissa_bits,
            "accumulators": spec.accumulators,
            "acc_mantissa_bits": spec.acc_mantissa_bits,
        },
        "pim_mac_layers": sorted(pim_mac_layer_set),
        "baseline_bf16_ppl": bf16_ppl,
        "profiles": {},
    }

    for prof in profiles:
        results["profiles"][prof] = {"label": LABELS.get(prof, prof), "modes": {}}
        row_str = f"{LABELS.get(prof, prof):<14}"

        # Precompute weight representations once per profile for all 224 Linear modules
        w_deq_map = {}
        w_bf16_map = {}
        w_codes_map = {}
        need_deq = "storage_only" in modes
        need_bf16 = ("bf16_converted" in modes) or ("pim_mac" in modes)
        need_codes = "pim_mac" in modes

        for name, lidx, mod in targets:
            w_np = master_weights[name].numpy()
            use_codes = need_codes and (lidx in pim_mac_layer_set)
            codes, bf16_f32, deq_f32 = tam.quantize_fast_c(
                w_np, prof, block_size=32,
                need_codes=use_codes, need_bf16_f32=need_bf16, need_dequant_f32=need_deq
            )
            if need_deq:
                w_deq_map[name] = torch.from_numpy(deq_f32)
            if need_bf16:
                w_bf16_map[name] = torch.from_numpy(bf16_f32)
            if use_codes:
                w_codes_map[name] = codes

        for md in modes:
            t_m0 = time.time()
            handles = []
            saved_forwards = []

            if md == "storage_only":
                for name, _, mod in targets:
                    mod.weight.data.copy_(w_deq_map[name])
                    def _pre_hook(module, inp, _prof=prof):
                        x = inp[0]
                        xq = quantize_activation_numpy(x, _prof, "storage_only")
                        return (xq,) + inp[1:]
                    handles.append(mod.register_forward_pre_hook(_pre_hook))

            elif md == "bf16_converted":
                for name, _, mod in targets:
                    mod.weight.data.copy_(w_bf16_map[name])
                    def _pre_hook(module, inp, _prof=prof):
                        x = inp[0]
                        xq = quantize_activation_numpy(x, _prof, "bf16_converted")
                        return (xq,) + inp[1:]
                    handles.append(mod.register_forward_pre_hook(_pre_hook))

            elif md == "pim_mac":
                for name, lidx, mod in targets:
                    mod.weight.data.copy_(w_bf16_map[name])
                    if lidx in pim_mac_layer_set:
                        w_codes = w_codes_map[name]
                        orig_fwd = mod.forward
                        saved_forwards.append((mod, orig_fwd))
                        def _custom_fwd(x, _mod=mod, _prof=prof, _w_codes=w_codes, _spec=spec):
                            orig_shape = x.shape
                            a_codes = quantize_activation_numpy(x, _prof, "pim_mac")
                            y_f32 = tam.aim_linear_codes(a_codes, _w_codes, m.FORMATS["BF16"], _spec)
                            y = torch.from_numpy(y_f32).reshape(*orig_shape[:-1], _w_codes.shape[0]).to(x.dtype)
                            if _mod.bias is not None:
                                y = y + _mod.bias
                            return y
                        mod.forward = _custom_fwd
                    else:
                        def _pre_hook(module, inp, _prof=prof):
                            x = inp[0]
                            xq = quantize_activation_numpy(x, _prof, "bf16_converted")
                            return (xq,) + inp[1:]
                        handles.append(mod.register_forward_pre_hook(_pre_hook))

            ppl_val, nll_val, _, _, _ = evaluate_sliding_window_ppl(
                model, ids, args.maxlen, args.stride, args.max_windows
            )
            for h in handles:
                h.remove()
            for mod, orig_fwd in saved_forwards:
                mod.forward = orig_fwd
            elapsed = time.time() - t_m0
            dppl = ppl_val - bf16_ppl
            results["profiles"][prof]["modes"][md] = {
                "ppl": ppl_val,
                "nll": nll_val,
                "delta_ppl_vs_bf16": dppl,
                "rel_pct_vs_bf16": (ppl_val / bf16_ppl - 1.0) * 100.0,
                "wall_seconds": elapsed,
            }
            row_str += f" {ppl_val:>18.4f} {dppl:>+10.4f}"

        print(row_str, flush=True)

    # Restore master weights
    for name, _, mod in targets:
        mod.weight.data.copy_(master_weights[name])

    if args.out:
        out_path = pathlib.Path(args.out)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")


if __name__ == "__main__":
    main()
