#!/usr/bin/env python3
"""GPU-accelerated Quest Sparse Attention Evaluator on Llama2-7B and Llama-3.1-8B.

Runs on `blackwell` (NVIDIA RTX PRO 4000 Blackwell) using `libaim_mac_cuda.so` for
bit-exact AiM MAC page-score emulation (`lanes=16, tree_mantissa_bits=23,
accumulators=2, acc_mantissa_bits=24, round_to_nearest_even=True`).

Supports three tasks:
  1. `attn_error`: Layer-0 attention output relative L2 error (%) vs FP32.
  2. `ppl`: WikiText-2 sliding-window perplexity across Dense and Quest budgets.
  3. `passkey`: Long-context passkey retrieval accuracy (%) across depths and budgets.
"""

import argparse
import ctypes
import json
import math
import os
import pathlib
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# Paths on blackwell (or configurable via env / CLI)
ARITH_DIR = os.environ.get("PIM_ARITH_DIR", "/home/yubin/pim_eval_work/pim_arith")
CUDA_SO = os.environ.get("AIM_CUDA_SO", "/home/yubin/pim_eval_work/libaim_mac_cuda.so")
if ARITH_DIR not in sys.path:
    sys.path.insert(0, ARITH_DIR)

import aim_mac as m
import mx_codec as q
import torch_codec as tc

LIB = ctypes.CDLL(CUDA_SO)
LIB.launch_aim_linear_bf16_t16fast.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
LIB.launch_quantize_mx.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
LIB.launch_quantize_nvfp4.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
    ctypes.c_double, ctypes.c_float,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
LIB.launch_quantize_int8.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
LIB.launch_f32_to_bf16_codes.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]

MODEL_HUB_NAMES = {
    "L27": "models--NousResearch--Llama-2-7b-hf",
    "L31": "models--NousResearch--Meta-Llama-3.1-8B",
}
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


class CudaCodecCache:
    def __init__(self, device):
        self.device = device
        self.bf16_dec = torch.from_numpy(
            np.ascontiguousarray(tc.DECODE_FLOAT_LUTS["BF16"], dtype=np.float32)
        ).to(device)
        self.mx = {}
        for prof in ("MXINT8", "E4M3", "E5M2", "E2M3", "E3M2", "E2M1"):
            fn = "INT8" if prof == "MXINT8" else prof
            fmt = m.FORMATS[fn]
            u, _, mi, ti = tc.ENCODE_TABLES[fn]
            self.mx[prof] = (
                fmt.width, fmt.exponent_bits, q.max_exponent(fmt),
                torch.from_numpy(np.ascontiguousarray(u, dtype=np.uint16)).to(device),
                torch.from_numpy(np.ascontiguousarray(mi, dtype=np.float64)).to(device),
                torch.from_numpy(np.ascontiguousarray(ti, dtype=np.uint8)).to(device),
                int(mi.size),
                torch.from_numpy(np.ascontiguousarray(tc.DECODE_FLOAT_LUTS[fn], dtype=np.float64)).to(device),
                torch.from_numpy(np.ascontiguousarray(tc.MX_CONVERT_LUT[prof], dtype=np.uint16)).to(device),
            )
        sc_u, _, sc_m, sc_t = tc.ENCODE_TABLES["E4M3"]
        el_u, _, el_m, el_t = tc.ENCODE_TABLES["E2M1"]
        self.nvfp4 = (
            torch.from_numpy(np.ascontiguousarray(sc_u, dtype=np.uint16)).to(device),
            torch.from_numpy(np.ascontiguousarray(sc_m, dtype=np.float64)).to(device),
            torch.from_numpy(np.ascontiguousarray(sc_t, dtype=np.uint8)).to(device),
            int(sc_m.size),
            torch.from_numpy(np.ascontiguousarray(tc.DECODE_FLOAT_LUTS["E4M3"], dtype=np.float64)).to(device),
            torch.from_numpy(np.ascontiguousarray(el_u, dtype=np.uint16)).to(device),
            torch.from_numpy(np.ascontiguousarray(el_m, dtype=np.float64)).to(device),
            torch.from_numpy(np.ascontiguousarray(el_t, dtype=np.uint8)).to(device),
            int(el_m.size),
            torch.from_numpy(np.ascontiguousarray(tc.DECODE_FLOAT_LUTS["E2M1"], dtype=np.float64)).to(device),
            torch.from_numpy(np.ascontiguousarray(tc.NVFP4_LOCAL_LUT, dtype=np.float32)).to(device),
        )


def quantize_cuda(x_f32, profile, cache):
    """Quantize float32 CUDA tensor to uint16 BF16 codes via libaim_mac_cuda.so."""
    x = x_f32.contiguous()
    stream = torch.cuda.current_stream(x.device).cuda_stream
    out_codes = torch.empty(x.shape, dtype=torch.uint16, device=x.device)
    c_ptr = out_codes.data_ptr()

    if profile == "BF16":
        LIB.launch_f32_to_bf16_codes(x.data_ptr(), x.numel(), cache.bf16_dec.data_ptr(), c_ptr, 0, stream)
        return out_codes

    if profile == "INT8":
        flat = x.view(-1, x.shape[-1])
        peaks = flat.abs().amax(dim=1).contiguous()
        LIB.launch_quantize_int8(
            x.data_ptr(), peaks.data_ptr(), x.numel(), x.shape[-1],
            cache.bf16_dec.data_ptr(), c_ptr, 0, 0, stream
        )
        return out_codes

    if profile == "NVFP4":
        peak = float(x.abs().max().item())
        if peak == 0.0:
            out_codes.zero_()
            return out_codes
        enc_f32 = float(np.float32((6.0 * 448.0) / peak))
        gs_f32 = float(np.float32(1.0 / enc_f32))
        (sc_u, sc_m, sc_t, sc_nm, sc_d, el_u, el_m, el_t, el_nm, el_d, loc) = cache.nvfp4
        LIB.launch_quantize_nvfp4(
            x.data_ptr(), x.numel(), 16, enc_f32, gs_f32,
            sc_u.data_ptr(), sc_m.data_ptr(), sc_t.data_ptr(), sc_nm, sc_d.data_ptr(),
            el_u.data_ptr(), el_m.data_ptr(), el_t.data_ptr(), el_nm, el_d.data_ptr(),
            loc.data_ptr(), cache.bf16_dec.data_ptr(), c_ptr, 0, 0, stream
        )
        return out_codes

    w, eb, me, u, mi, ti, nm, dec, conv = cache.mx[profile]
    LIB.launch_quantize_mx(
        x.data_ptr(), x.numel(), 32, w, eb, me,
        u.data_ptr(), mi.data_ptr(), ti.data_ptr(), nm,
        dec.data_ptr(), conv.data_ptr(), cache.bf16_dec.data_ptr(),
        c_ptr, 0, 0, stream
    )
    return out_codes


def aim_dot_cuda(a_codes: torch.Tensor, w_codes: torch.Tensor) -> torch.Tensor:
    """Compute a_codes [B, K] x w_codes [N, K]^T via AiM MAC CUDA kernel."""
    B, K = a_codes.shape
    N, K2 = w_codes.shape
    assert K == K2
    out = torch.empty((B, N), dtype=torch.float32, device=a_codes.device)
    stream = torch.cuda.current_stream(a_codes.device).cuda_stream
    LIB.launch_aim_linear_bf16_t16fast(
        a_codes.data_ptr(), w_codes.data_ptr(), B, N, K,
        23, 24, 1, 0, 0, out.data_ptr(), stream
    )
    return out


def compute_quest_page_scores_cuda(
    q_grp_f32: torch.Tensor,   # [G, Q_len, D]
    c_pages_f32: torch.Tensor, # [P, D]
    r_pages_f32: torch.Tensor, # [P, D]
    profile: str,
    cache: CudaCodecCache,
) -> torch.Tensor:
    """Compute Quest page scores [G, Q_len, P] using AiM MAC CUDA kernel."""
    G, Q_len, D = q_grp_f32.shape
    P, _ = c_pages_f32.shape
    q_flat = q_grp_f32.reshape(G * Q_len, D)
    q_abs = q_flat.abs()

    qc = quantize_cuda(q_flat, profile, cache)
    qac = quantize_cuda(q_abs, profile, cache)
    cc = quantize_cuda(c_pages_f32, profile, cache)
    rc = quantize_cuda(r_pages_f32, profile, cache)

    dot_c = aim_dot_cuda(qc, cc)
    dot_r = aim_dot_cuda(qac, rc)
    return (dot_c + dot_r).view(G, Q_len, P)


def quest_sparse_attention_forward(
    query_states: torch.Tensor,  # [1, n_q_heads, q_len, D]
    key_states: torch.Tensor,    # [1, n_kv_heads, kv_len, D]
    value_states: torch.Tensor,  # [1, n_kv_heads, kv_len, D]
    scaling: float,
    page_size: int,
    page_budget: int,
    profile: str,
    cache: CudaCodecCache,
    q_chunk: int = 1024,
    keep_sink: bool = True,
) -> torch.Tensor:
    """Execute Quest sparse attention for one layer (supports both q_len==1 decode and causal q_len==kv_len)."""
    bsz, n_q_heads, q_len, D = query_states.shape
    _, n_kv_heads, kv_len, _ = key_states.shape
    assert bsz == 1
    g = n_q_heads // n_kv_heads

    n_full = kv_len // page_size
    if page_budget <= 0 or n_full <= page_budget:
        # Dense causal fallback
        k_rep = key_states.repeat_interleave(g, dim=1)
        v_rep = value_states.repeat_interleave(g, dim=1)
        return F.scaled_dot_product_attention(
            query_states, k_rep, v_rep, is_causal=(q_len > 1), scale=scaling
        )

    # Full page bounds: [n_kv_heads, n_full, D]
    k_full = key_states[0, :, : n_full * page_size, :].float().view(n_kv_heads, n_full, page_size, D)
    lo = k_full.amin(dim=2)
    hi = k_full.amax(dim=2)
    centre = (lo + hi) * 0.5
    radius = (hi - lo) * 0.5

    out = torch.empty_like(query_states)

    if q_len == 1:
        # Decode step: query attends to top-B full pages + trailing incomplete page tokens
        rem_start = n_full * page_size
        for kh in range(n_kv_heads):
            q_grp = query_states[0, kh * g : (kh + 1) * g, :, :]  # [g, 1, D]
            scores = compute_quest_page_scores_cuda(
                q_grp.float(), centre[kh], radius[kh], profile, cache
            )[:, 0, :]  # [g, n_full]
            if keep_sink and n_full > 0:
                scores[:, 0] = 1e30
            topk_idx = torch.topk(scores, k=page_budget, dim=-1).indices  # [g, B]
            page_mask = torch.zeros((g, n_full), dtype=torch.bool, device=query_states.device)
            page_mask.scatter_(1, topk_idx, True)
            tok_mask_full = page_mask.repeat_interleave(page_size, dim=1)  # [g, rem_start]
            if rem_start < kv_len:
                rem_mask = torch.ones((g, kv_len - rem_start), dtype=torch.bool, device=query_states.device)
                tok_mask = torch.cat([tok_mask_full, rem_mask], dim=1)
            else:
                tok_mask = tok_mask_full

            k_h = key_states[0, kh].unsqueeze(0).expand(g, kv_len, D)
            v_h = value_states[0, kh].unsqueeze(0).expand(g, kv_len, D)
            logits = torch.matmul(q_grp, k_h.transpose(-1, -2)) * scaling  # [g, 1, kv_len]
            logits = logits.masked_fill(~tok_mask.unsqueeze(1), float("-inf"))
            attn = torch.softmax(logits.float(), dim=-1).to(query_states.dtype)
            out[0, kh * g : (kh + 1) * g] = torch.matmul(attn, v_h)
        return out

    # Causal sequence mode (q_len == kv_len) for sliding-window WikiText-2 PPL
    assert q_len == kv_len
    k_pos = torch.arange(kv_len, device=query_states.device)
    k_page_id = k_pos // page_size

    for kh in range(n_kv_heads):
        q_grp = query_states[0, kh * g : (kh + 1) * g, :, :]  # [g, L, D]
        scores_all = compute_quest_page_scores_cuda(
            q_grp.float(), centre[kh], radius[kh], profile, cache
        )  # [g, L, n_full]

        k_h = key_states[0, kh].unsqueeze(0).expand(g, kv_len, D)
        v_h = value_states[0, kh].unsqueeze(0).expand(g, kv_len, D)

        for qs in range(0, q_len, q_chunk):
            qe = min(qs + q_chunk, q_len)
            qc_len = qe - qs
            q_pos = torch.arange(qs, qe, device=query_states.device)
            cur_pages = q_pos // page_size  # [qc_len]

            sc_chunk = scores_all[:, qs:qe, :].clone()  # [g, qc_len, n_full]
            p_idx = torch.arange(n_full, device=query_states.device)
            past_page_mask = p_idx.unsqueeze(0) < cur_pages.unsqueeze(1)  # [qc_len, n_full]
            sc_chunk = sc_chunk.masked_fill(~past_page_mask.unsqueeze(0), -1e30)
            if keep_sink:
                # Retain sink page 0 for tokens past page 0
                sink_valid = cur_pages >= 1
                sc_chunk[:, sink_valid, 0] = 1e30

            topk_idx = torch.topk(sc_chunk, k=page_budget, dim=-1).indices  # [g, qc_len, B]
            sel_pages = torch.zeros((g, qc_len, n_full), dtype=torch.bool, device=query_states.device)
            sel_pages.scatter_(2, topk_idx, True)
            # Ensure only strictly past pages are marked via sel_pages
            sel_pages = sel_pages & past_page_mask.unsqueeze(0)

            # Expand page selection to token positions [g, qc_len, n_full * page_size]
            tok_mask_full = sel_pages.repeat_interleave(page_size, dim=2)
            if n_full * page_size < kv_len:
                pad_false = torch.zeros((g, qc_len, kv_len - n_full * page_size), dtype=torch.bool, device=query_states.device)
                tok_mask = torch.cat([tok_mask_full, pad_false], dim=2)
            else:
                tok_mask = tok_mask_full

            # Always attend to causal tokens in the current page (k_page_id == cur_pages and k_pos <= q_pos)
            same_page_causal = (k_page_id.unsqueeze(0) == cur_pages.unsqueeze(1)) & (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1))
            tok_mask = tok_mask | same_page_causal.unsqueeze(0)

            q_blk = q_grp[:, qs:qe, :]
            res_blk = F.scaled_dot_product_attention(
                q_blk.unsqueeze(0), k_h.unsqueeze(0), v_h.unsqueeze(0),
                attn_mask=tok_mask.unsqueeze(0), scale=scaling
            )
            out[0, kh * g : (kh + 1) * g, qs:qe, :] = res_blk[0]

    return out


def install_quest_hooks(model, page_size: int, page_budget: int, profile: str, cache: CudaCodecCache, keep_sink: bool = True):
    """Wrap all LlamaAttention.forward calls to use Quest sparse attention."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    state = {"enabled": True}
    saved = []
    for lyr in model.model.layers:
        attn = lyr.self_attn
        orig_fwd = attn.forward
        saved.append((attn, orig_fwd))

        def _make_fwd(_attn, _orig):
            def _quest_fwd(
                hidden_states,
                position_embeddings=None,
                attention_mask=None,
                past_key_values=None,
                **kwargs,
            ):
                if not state["enabled"]:
                    return _orig(
                        hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        **kwargs,
                    )
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, _attn.head_dim)
                q_s = _attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                k_s = _attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                v_s = _attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                cos, sin = position_embeddings
                q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                if past_key_values is not None:
                    k_s, v_s = past_key_values.update(k_s, v_s, _attn.layer_idx)

                attn_out = quest_sparse_attention_forward(
                    q_s, k_s, v_s, _attn.scaling, page_size, page_budget, profile, cache, keep_sink=keep_sink
                )
                attn_out = attn_out.transpose(1, 2).contiguous().reshape(*input_shape, -1)
                attn_out = _attn.o_proj(attn_out)
                return attn_out, None
            return _quest_fwd

        attn.forward = _make_fwd(attn, orig_fwd)
    return saved, state


def resolve_model_dir(model_key: str, model_dir_arg: str | None) -> str:
    if model_dir_arg:
        return model_dir_arg
    hub_root = pathlib.Path.home() / ".cache" / "huggingface" / "hub" / MODEL_HUB_NAMES[model_key] / "snapshots"
    snaps = sorted(hub_root.iterdir()) if hub_root.exists() else []
    if snaps:
        return str(snaps[0])
    cache_root = os.environ.get("PIMPRISM_MODEL_CACHE")
    if cache_root:
        local_dir = pathlib.Path(cache_root) / model_key
        if local_dir.exists():
            return str(local_dir)
    raise FileNotFoundError(f"Cannot resolve model {model_key} in {hub_root}")


@torch.no_grad()
def run_attn_error(args) -> dict:
    """Measure Layer-0 attention output relative L2 error (%) vs FP32 across 9 formats & budgets."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    dev = torch.device("cuda:0")
    model_dir = resolve_model_dir(args.model, args.model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    text = pathlib.Path(args.corpus_text).read_text(encoding="utf-8")
    ids = tok(text[:32768], return_tensors="pt").input_ids[:, :args.maxlen].long().to(dev)

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).eval()
    model.config.use_cache = False
    model.model.embed_tokens.to(dev)
    model.model.rotary_emb.to(dev)
    lyr0 = model.model.layers[0].to(dev)

    hidden = model.model.embed_tokens(ids)
    pos_ids = torch.arange(ids.shape[1], device=dev).unsqueeze(0)
    pos_emb = model.model.rotary_emb(hidden, pos_ids)
    normed = lyr0.input_layernorm(hidden)
    attn = lyr0.self_attn
    h_shape = (1, ids.shape[1], -1, attn.head_dim)
    q_s = attn.q_proj(normed).view(h_shape).transpose(1, 2)
    k_s = attn.k_proj(normed).view(h_shape).transpose(1, 2)
    v_s = attn.v_proj(normed).view(h_shape).transpose(1, 2)
    cos, sin = pos_emb
    q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)

    # Free model weights before scoring
    del model, lyr0, hidden, normed
    torch.cuda.empty_cache()

    n_q = args.attn_queries  # e.g. 32 decode query tokens at tail of context
    n_kv_heads = k_s.shape[1]
    n_q_heads = q_s.shape[1]
    g = n_q_heads // n_kv_heads
    D = attn.head_dim
    scaling = attn.scaling
    page_size = args.page_size
    kv_len = ids.shape[1]
    n_full = kv_len // page_size

    q_tail = q_s[0, :, -n_q:, :]  # [n_q_heads, n_q, D]
    k_full = k_s[0, :, : n_full * page_size, :].view(n_kv_heads, n_full, page_size, D)
    lo = k_full.amin(dim=2)
    hi = k_full.amax(dim=2)
    centre = (lo + hi) * 0.5
    radius = (hi - lo) * 0.5

    # Exact FP32 Dense reference for the tail query tokens
    k_rep = k_s[0].repeat_interleave(g, dim=0)  # [n_q_heads, kv_len, D]
    v_rep = v_s[0].repeat_interleave(g, dim=0)
    q_pos = torch.arange(kv_len - n_q, kv_len, device=dev).unsqueeze(1)
    k_pos = torch.arange(kv_len, device=dev).unsqueeze(0)
    causal_mask = k_pos <= q_pos  # [n_q, kv_len]

    logits_dense = torch.matmul(q_tail, k_rep.transpose(-1, -2)) * scaling
    logits_dense = logits_dense.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))
    y_fp32_dense = torch.matmul(torch.softmax(logits_dense, dim=-1), v_rep)  # [n_q_heads, n_q, D]
    dense_norm = float(torch.linalg.norm(y_fp32_dense).item())

    # BF16 KV cache for remaining compute (Section 3.4)
    k_bf16 = k_s.to(torch.bfloat16)
    v_bf16 = v_s.to(torch.bfloat16)

    cache = CudaCodecCache(dev)
    budgets = [int(x) for x in args.budgets.split(",")]
    rows = []

    for budget in budgets:
        # Exact FP32 Quest reference (FP32 page scores + FP32 attention over selected pages)
        y_fp32_quest = torch.empty_like(y_fp32_dense)
        for kh in range(n_kv_heads):
            qg = q_tail[kh * g : (kh + 1) * g]  # [g, n_q, D]
            sc_fp32 = torch.matmul(qg, centre[kh].T) + torch.matmul(qg.abs(), radius[kh].T)  # [g, n_q, n_full]
            cur_p = (kv_len - n_q + torch.arange(n_q, device=dev)) // page_size
            past_p = torch.arange(n_full, device=dev).unsqueeze(0) < cur_p.unsqueeze(1)
            sc_fp32 = sc_fp32.masked_fill(~past_p.unsqueeze(0), -1e30)
            sc_fp32[:, :, 0] = 1e30
            idx = torch.topk(sc_fp32, k=budget, dim=-1).indices
            pmask = torch.zeros((g, n_q, n_full), dtype=torch.bool, device=dev)
            pmask.scatter_(2, idx, True)
            pmask = pmask & past_p.unsqueeze(0)
            tmask = pmask.repeat_interleave(page_size, dim=2)
            same_p = ((torch.arange(kv_len, device=dev) // page_size).unsqueeze(0) == cur_p.unsqueeze(1)) & causal_mask
            tmask = tmask | same_p.unsqueeze(0)

            kh_mat = k_s[0, kh].unsqueeze(0).expand(g, kv_len, D)
            vh_mat = v_s[0, kh].unsqueeze(0).expand(g, kv_len, D)
            lg = torch.matmul(qg, kh_mat.transpose(-1, -2)) * scaling
            lg = lg.masked_fill(~tmask, float("-inf"))
            y_fp32_quest[kh * g : (kh + 1) * g] = torch.matmul(torch.softmax(lg, dim=-1), vh_mat)

        quest_norm = float(torch.linalg.norm(y_fp32_quest).item())

        for prof in PROFILES:
            y_fmt = torch.empty_like(y_fp32_dense)
            for kh in range(n_kv_heads):
                qg = q_tail[kh * g : (kh + 1) * g]
                sc_pim = compute_quest_page_scores_cuda(qg, centre[kh], radius[kh], prof, cache)
                cur_p = (kv_len - n_q + torch.arange(n_q, device=dev)) // page_size
                past_p = torch.arange(n_full, device=dev).unsqueeze(0) < cur_p.unsqueeze(1)
                sc_pim = sc_pim.masked_fill(~past_p.unsqueeze(0), -1e30)
                sc_pim[:, :, 0] = 1e30
                idx = torch.topk(sc_pim, k=budget, dim=-1).indices
                pmask = torch.zeros((g, n_q, n_full), dtype=torch.bool, device=dev)
                pmask.scatter_(2, idx, True)
                pmask = pmask & past_p.unsqueeze(0)
                tmask = pmask.repeat_interleave(page_size, dim=2)
                same_p = ((torch.arange(kv_len, device=dev) // page_size).unsqueeze(0) == cur_p.unsqueeze(1)) & causal_mask
                tmask = tmask | same_p.unsqueeze(0)

                # Remaining compute in BF16 (Section 3.4)
                qg_bf16 = qg.to(torch.bfloat16)
                kh_bf16 = k_bf16[0, kh].unsqueeze(0).expand(g, kv_len, D)
                vh_bf16 = v_bf16[0, kh].unsqueeze(0).expand(g, kv_len, D)
                lg = torch.matmul(qg_bf16, kh_bf16.transpose(-1, -2)) * scaling
                lg = lg.masked_fill(~tmask, float("-inf"))
                attn_w = torch.softmax(lg.float(), dim=-1).to(torch.bfloat16)
                y_fmt[kh * g : (kh + 1) * g] = torch.matmul(attn_w, vh_bf16).float()

            err_vs_quest = float(torch.linalg.norm(y_fmt - y_fp32_quest).item()) / quest_norm * 100.0
            err_vs_dense = float(torch.linalg.norm(y_fmt - y_fp32_dense).item()) / dense_norm * 100.0
            rows.append({
                "model": args.model,
                "context_len": kv_len,
                "page_budget": budget,
                "profile": prof,
                "format": LABELS[prof],
                "rel_err_vs_fp32_quest_pct": round(err_vs_quest, 4),
                "rel_err_vs_fp32_dense_pct": round(err_vs_dense, 4),
            })
            print(f"[AttnErr] {args.model} B={budget:2d} {LABELS[prof]:12s} | vs_fp32_quest={err_vs_quest:7.4f}% | vs_fp32_dense={err_vs_dense:7.4f}%", flush=True)

    return {"model": args.model, "context_len": kv_len, "n_queries": n_q, "rows": rows}


@torch.no_grad()
def run_ppl(args) -> dict:
    """Measure WikiText-2 sliding-window Perplexity for Dense BF16 or Quest sparse attention."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda:0")
    model_dir = resolve_model_dir(args.model, args.model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).eval().to(dev)
    model.config.use_cache = False

    text = pathlib.Path(args.corpus_text).read_text(encoding="utf-8")
    ids = tok(text, return_tensors="pt").input_ids.reshape(-1).long()

    cache = CudaCodecCache(dev)

    seq_len = ids.numel()
    all_wins = []
    prev_end = 0
    for b in range(0, seq_len, args.stride):
        e = min(b + args.maxlen, seq_len)
        trg_len = e - prev_end
        if trg_len <= 0:
            break
        all_wins.append((b, e, trg_len))
        prev_end = e
        if e == seq_len:
            break

    w_end = len(all_wins) if args.win_end < 0 else min(args.win_end, len(all_wins))
    # Support evaluating multiple (budget, profile) conditions with a single model load
    conds = []
    if args.ppl_conditions:
        for tok_c in args.ppl_conditions.split(";"):
            b_s, p_s = tok_c.split(":")
            conds.append((int(b_s), p_s.strip()))
    else:
        conds.append((args.budget, args.profile))

    saved_orig = [(lyr.self_attn, lyr.self_attn.forward) for lyr in model.model.layers]
    all_out = []
    out_dir_p = pathlib.Path(args.out_dir) if args.out_dir else None
    if out_dir_p:
        out_dir_p.mkdir(parents=True, exist_ok=True)

    for b_val, prof_val in conds:
        cond_tag = f"{args.model}_L{args.maxlen}_B{b_val}_{'DENSE' if b_val == 0 else prof_val}"
        cond_file = (out_dir_p / f"{cond_tag}.json") if out_dir_p else None
        if cond_file is not None and cond_file.exists():
            print(f"[PPL] SKIP existing {cond_tag}", flush=True)
            all_out.append(json.loads(cond_file.read_text()))
            continue

        for attn, orig in saved_orig:
            attn.forward = orig
        if b_val > 0:
            install_quest_hooks(
                model, args.page_size, b_val, prof_val, cache, keep_sink=(not args.no_sink)
            )

        nll_sum = 0.0
        ntok = 0
        done_wins = 0
        t0 = time.time()
        for wi in range(args.win_start, w_end):
            b, e, trg_len = all_wins[wi]
            inp = ids[b:e].unsqueeze(0).to(dev)
            out = model(inp)
            logits_bf16 = out.logits[0, :-1, :]
            labels_all = inp[0, 1:]
            valid_len = min(trg_len, logits_bf16.shape[0])
            logits_valid = logits_bf16[-valid_len:, :]
            labels_valid = labels_all[-valid_len:]
            del out
            for cs in range(0, valid_len, 1024):
                ce = min(cs + 1024, valid_len)
                loss = F.cross_entropy(
                    logits_valid[cs:ce].float(), labels_valid[cs:ce], reduction="sum"
                )
                nll_sum += float(loss.item())
            ntok += valid_len
            done_wins += 1
            if wi == args.win_start:
                print(f"[PPL] First window ({e-b} tok) took {time.time() - t0:.2f}s", flush=True)

        elapsed = time.time() - t0
        ppl = math.exp(nll_sum / max(ntok, 1))
        res = {
            "model": args.model,
            "maxlen": args.maxlen,
            "stride": args.stride,
            "budget": b_val,
            "profile": "DENSE" if b_val == 0 else prof_val,
            "format": "Dense (BF16)" if b_val == 0 else LABELS[prof_val],
            "win_start": args.win_start,
            "win_end": w_end,
            "total_windows": len(all_wins),
            "done_windows": done_wins,
            "ntok": ntok,
            "nll_sum": nll_sum,
            "ppl": ppl,
            "wall_seconds": round(elapsed, 2),
        }
        print(f"[PPL] {args.model} L={args.maxlen} B={b_val:2d} {res['format']:12s} | wins={done_wins} | PPL={ppl:.4f} | {elapsed:.1f}s", flush=True)
        if cond_file is not None:
            cond_file.write_text(json.dumps(res, indent=2) + "\n")
        all_out.append(res)

    for attn, orig in saved_orig:
        attn.forward = orig
    return all_out[0] if len(all_out) == 1 else {"runs": all_out}


def build_passkey_prompt(tok, target_tokens: int, depth_ratio: float, passkey: int) -> torch.Tensor:
    """Build a passkey prompt of approximately `target_tokens` tokens with passkey at `depth_ratio`."""
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n"
    needle = f"The passkey is {passkey}. Remember it. {passkey} is the passkey.\n"
    question = "What is the passkey? The passkey is"

    filler_ids = tok.encode(filler, add_special_tokens=False)
    needle_ids = tok.encode(needle, add_special_tokens=False)
    q_ids = tok.encode(question, add_special_tokens=False)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []

    avail_filler = target_tokens - len(bos) - len(needle_ids) - len(q_ids)
    n_pre = int(avail_filler * depth_ratio)
    n_post = avail_filler - n_pre

    def _repeat_to_len(seq, length):
        if length <= 0:
            return []
        reps = (length + len(seq) - 1) // len(seq)
        return (seq * reps)[:length]

    ids = bos + _repeat_to_len(filler_ids, n_pre) + needle_ids + _repeat_to_len(filler_ids, n_post) + q_ids
    return torch.tensor([ids], dtype=torch.long)


@torch.no_grad()
def run_passkey(args) -> dict:
    """Evaluate passkey retrieval accuracy (%) across depths, budgets, and formats."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    dev = torch.device("cuda:0")
    model_dir = resolve_model_dir(args.model, args.model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).eval().to(dev)
    model.config.use_cache = True

    depths = [0.1, 0.3, 0.5, 0.7, 0.9]
    rng = random.Random(42)
    prompts = []
    for t_idx in range(args.n_trials):
        depth = depths[t_idx % len(depths)]
        passkey = rng.randint(10000, 99999)
        inp = build_passkey_prompt(tok, args.maxlen, depth, passkey)
        prompts.append((t_idx, depth, str(passkey), inp))

    cache = CudaCodecCache(dev)
    budgets = [int(x) for x in args.budgets.split(",")]
    profiles = [p.strip() for p in args.profiles.split(",")]
    conditions = [(0, "DENSE")] + [(b, p) for b in budgets for p in profiles]

    saved_orig = [(lyr.self_attn, lyr.self_attn.forward) for lyr in model.model.layers]
    hits_map = {(b, p): 0 for b, p in conditions}
    t_pk0 = time.time()

    for t_idx, depth, pk_str, inp in prompts:
        # 1. Dense prefill of [:-1] tokens once per prompt (so predicting the passkey uses Quest!)
        for attn, orig in saved_orig:
            attn.forward = orig
        inp_gpu = inp.to(dev)
        prefill_len = inp_gpu.shape[1] - 1
        last_prompt_tok = inp_gpu[:, -1:]
        pkv_base = DynamicCache()
        out = model(inp_gpu[:, :-1], past_key_values=pkv_base, use_cache=True)
        del out
        if hasattr(pkv_base, "key_cache"):
            kv_snap = [(k.clone(), v.clone()) for k, v in zip(pkv_base.key_cache, pkv_base.value_cache)]
        else:
            kv_snap = [(lyr.keys.clone(), lyr.values.clone()) for lyr in pkv_base.layers]
        del pkv_base

        # 2. Evaluate all conditions on this prompt's KV cache (all passkey tokens via Quest)
        for b, prof in conditions:
            for attn, orig in saved_orig:
                attn.forward = orig
            if b > 0:
                install_quest_hooks(
                    model, args.page_size, b, prof, cache, keep_sink=(not args.no_sink)
                )

            pkv = DynamicCache()
            for li, (k_t, v_t) in enumerate(kv_snap):
                pkv.update(k_t.clone(), v_t.clone(), li)
            gen = []
            cur_tok = last_prompt_tok
            for step in range(8):
                pos_ids = torch.tensor([[prefill_len + step]], device=dev)
                out = model(cur_tok, position_ids=pos_ids, past_key_values=pkv, use_cache=True)
                cur_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen.append(int(cur_tok.item()))
                del out
            decoded = tok.decode(gen, skip_special_tokens=True)
            if pk_str in decoded:
                hits_map[(b, prof)] += 1
            del pkv

        del kv_snap
        torch.cuda.empty_cache()
        print(f"[Passkey] {args.model} L={args.maxlen} prompt {t_idx+1}/{len(prompts)} done ({time.time() - t_pk0:.1f}s)", flush=True)

    for attn, orig in saved_orig:
        attn.forward = orig

    summary_rows = []
    for b, prof in conditions:
        hits = hits_map[(b, prof)]
        acc = hits / len(prompts) * 100.0
        lbl = "Dense (BF16)" if b == 0 else LABELS[prof]
        summary_rows.append({
            "model": args.model,
            "context_len": args.maxlen,
            "budget": b,
            "profile": prof,
            "format": lbl,
            "n_trials": len(prompts),
            "hits": hits,
            "passkey_acc_pct": round(acc, 2),
        })
        print(f"[Passkey] {args.model} L={args.maxlen} B={b:2d} {lbl:12s} | {hits:2d}/{len(prompts)} = {acc:6.2f}%", flush=True)

    return {"model": args.model, "context_len": args.maxlen, "n_trials": len(prompts), "rows": summary_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["attn_error", "ppl", "passkey"])
    ap.add_argument("--model", required=True, choices=["L27", "L31"])
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--corpus-text", default="/home/yubin/pim_eval_work/test.txt")
    ap.add_argument("--maxlen", type=int, default=4096)
    ap.add_argument("--stride", type=int, default=4096)
    ap.add_argument("--win-start", type=int, default=0)
    ap.add_argument("--win-end", type=int, default=-1)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--budgets", default="16,32,64")
    ap.add_argument("--profile", default="BF16")
    ap.add_argument("--profiles", default=",".join(PROFILES))
    ap.add_argument("--ppl-conditions", default=None, help="Semicolon-separated budget:profile pairs")
    ap.add_argument("--out-dir", default=None, help="Optional directory to save per-condition JSON files")
    ap.add_argument("--attn-queries", type=int, default=32)
    ap.add_argument("--n-trials", type=int, default=25)
    ap.add_argument("--no-sink", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.task == "attn_error":
        res = run_attn_error(args)
    elif args.task == "ppl":
        res = run_ppl(args)
    else:
        res = run_passkey(args)

    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
