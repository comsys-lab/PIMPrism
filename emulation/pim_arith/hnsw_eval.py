#!/usr/bin/env python3
r"""HNSW Vector Search Evaluator with PIM Arithmetic & 8 Numeric Formats.

Evaluates HNSW approximate nearest neighbour search on BIGANN (N=10,000, dim=128, Q=100)
across 8 numeric formats (BF16, MXINT8, MXFP8-E4M3, MXFP8-E5M2, MXFP6-E2M3, MXFP6-E3M2,
MXFP4-E2M1, NVFP4) and parameter sweep efSearch in {10, 16, 32, 64, 128, 256, 512}, K in {1, 10}.

Outputs:
- Top-1 and Top-10 Recall against exact Euclidean ground truth
- PIM hardware execution cycles per query and QPS
- Pareto frontier curves (Cycles/QPS vs Recall)
- Saved to `emulation/pim_arith/hnsw_results.json`
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import aim_mac as m
import torch_aim_mac as tam
import torch_codec as tc

BIGANN_BASE = pathlib.Path("/sub_storage/choi_sub_storage/bigann/bigann_base.bvecs")
BIGANN_LEARN = pathlib.Path("/sub_storage/choi_sub_storage/bigann/bigann_learn.bvecs")
BIN_PATH = _HERE / "vecsearch_10k_bin"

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

# AiMulator hardware timing model:
# 128 dimensions = 8 column passes of 16 multipliers each
# t_mac = 32 cycles (8 passes * 4 cycles/pass)
# t_burst depends on format bitwidth (memory bandwidth reduction):
# BF16: 16-bit -> 8 bursts * 4 cycles = 32 cycles
# 8-bit: 4 bursts * 4 cycles = 16 cycles
# 6-bit: 3 bursts * 4 cycles = 12 cycles
# 4-bit: 2 bursts * 4 cycles = 8 cycles
CYCLES_PER_BATCH = {
    "BF16": 32 + 32,    # 64
    "INT8": 32 + 16,    # 48
    "MXINT8": 32 + 16,  # 48
    "E4M3": 32 + 16,    # 48
    "E5M2": 32 + 16,    # 48
    "E2M3": 32 + 12,    # 44
    "E3M2": 32 + 12,    # 44
    "E2M1": 32 + 8,     # 40
    "NVFP4": 32 + 8,    # 40
}
EXPANSION_OVERHEAD = 16  # Host-to-device pointer lookup and queue overhead


def load_bigann_vectors(n_base=10000, n_queries=100, dim=128):
    record_bytes = 4 + dim
    with open(BIGANN_BASE, "rb") as f:
        raw_b = f.read(n_base * record_bytes)
    base_vecs = np.frombuffer(raw_b, dtype=np.uint8).reshape(n_base, record_bytes)[:, 4:].astype(np.float32)

    with open(BIGANN_LEARN, "rb") as f:
        raw_q = f.read(n_queries * record_bytes)
    queries = np.frombuffer(raw_q, dtype=np.uint8).reshape(n_queries, record_bytes)[:, 4:].astype(np.float32)
    return base_vecs, queries


def float_to_bf16_bits(f_val):
    u32 = int(np.asarray(f_val, dtype=np.float32).view(np.uint32))
    exp = (u32 >> 23) & 0xFF
    man = u32 & 0x7FFFFF
    if exp == 0xFF:
        return 0x7FC0 if man != 0 else (((u32 >> 16) & 0x8000) | 0x7F80)
    bias = 0x7FFF + ((u32 >> 16) & 1)
    return (u32 + bias) >> 16


def prepare_quantized_codes_and_bias(base_vecs, queries, prof, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    codes_path = out_dir / f"base_codes_{prof}.bin"
    bias_path = out_dir / f"base_bias_{prof}.bin"
    qcodes_path = out_dir / f"query_codes_{prof}.bin"

    if codes_path.exists() and bias_path.exists() and qcodes_path.exists():
        return codes_path, bias_path, qcodes_path

    n_base, dim = base_vecs.shape
    base_in = base_vecs if prof == "INT8" else base_vecs.reshape(-1)
    base_codes, base_bf16_f32, _ = tam.quantize_fast_c(base_in, prof)
    base_codes = base_codes.reshape(n_base, dim)
    base_bf16_f32 = base_bf16_f32.reshape(n_base, dim)

    # Compute Euclidean bias: squared norm of the quantized BF16 elements
    sq_norms = np.sum(base_bf16_f32 ** 2, axis=1)
    # Encode each squared norm into BF16
    bias_codes = np.array([float_to_bf16_bits(x) for x in sq_norms], dtype=np.uint16)

    # Queries
    n_q = queries.shape[0]
    q_in = queries if prof == "INT8" else queries.reshape(-1)
    query_codes, _, _ = tam.quantize_fast_c(q_in, prof)
    query_codes = query_codes.reshape(n_q, dim)

    base_codes.tofile(str(codes_path))
    bias_codes.tofile(str(bias_path))
    query_codes.tofile(str(qcodes_path))
    return codes_path, bias_path, qcodes_path


def compute_distance_relative_error(base_vecs, queries, codes_path, bias_path, qcodes_path):
    """Compute relative error (%) of PIM expanded-dot Euclidean distance vs exact FP64 distance."""
    n_base, dim = base_vecs.shape
    n_q = queries.shape[0]

    base_codes = np.fromfile(str(codes_path), dtype=np.uint16).reshape(n_base, dim)
    base_bias = np.fromfile(str(bias_path), dtype=np.uint16).reshape(n_base)
    q_codes = np.fromfile(str(qcodes_path), dtype=np.uint16).reshape(n_q, dim)

    bf16_lut = tc.DECODE_FLOAT_LUTS["BF16"]
    q_vals = bf16_lut[q_codes].astype(np.float64)
    q_sq = np.sum(q_vals ** 2, axis=1)
    q_scaled_codes = tc._float32_to_bf16_bits_rne((-2.0 * q_vals).astype(np.float32))
    bias_vals = bf16_lut[base_bias].astype(np.float64)

    dots = tam.aim_linear_codes(q_scaled_codes, base_codes, m.FORMATS["BF16"], m.UnitSpec()).astype(np.float64)
    d_pim = dots + bias_vals[None, :] + q_sq[:, None]

    # Exact Euclidean distance: ||q||^2 + ||v||^2 - 2 q.v
    q64 = queries.astype(np.float64)
    b64 = base_vecs.astype(np.float64)
    d_exact = np.sum(q64 ** 2, axis=1, keepdims=True) + np.sum(b64 ** 2, axis=1)[None, :] - 2.0 * (q64 @ b64.T)

    mask = d_exact > 0.0
    rel = np.abs(d_pim[mask] - d_exact[mask]) / d_exact[mask] * 100.0
    return {
        "distance_mean_rel_err_pct": float(np.mean(rel)),
        "distance_median_rel_err_pct": float(np.median(rel)),
        "distance_p95_rel_err_pct": float(np.percentile(rel, 95)),
    }


def build_vecsearch_binary(build_inc_dir: pathlib.Path, bin_path: pathlib.Path) -> pathlib.Path:
    """Generate org_def.h explicitly from lpddr5_aim_e16.yaml and compile 08_VecSearch.c."""
    tools_dir = _HERE.parent.parent / "pim_trace_sim" / "tools"
    trace_yaml = _HERE.parent.parent / "pim_trace_sim" / "tests" / "trace_path" / "lpddr5_aim_e16.yaml"
    build_inc_dir.mkdir(parents=True, exist_ok=True)
    for f in tools_dir.iterdir():
        if f.suffix in (".c", ".h") and f.name != "org_def.h":
            dst = build_inc_dir / f.name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(f)
    org_h = build_inc_dir / "org_def.h"
    subprocess.run(
        ["python3", str(tools_dir / "gen_org_def.py"), str(trace_yaml), "-o", str(org_h)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "gcc", "-O3", "-DPIM_SIM=0", "-DTRACE_MODE=1",
            "-DVS_N=10000", "-DVS_QUERIES=100", "-DVS_DIM=128", "-DVS_QUEUE=1024",
            f"-I{build_inc_dir}",
            str(build_inc_dir / "08_VecSearch.c"),
            str(build_inc_dir / "vector_search.c"),
            str(build_inc_dir / "pim_function.c"),
            str(build_inc_dir / "function.c"),
            "-o", str(bin_path), "-lm",
        ],
        check=True,
    )
    return org_h


def run_hnsw_search(codes_path, bias_path, qcodes_path, ef_search, k):
    env = os.environ.copy()
    env["AIM_BASE_CODES"] = str(codes_path)
    env["AIM_BASE_BIAS"] = str(bias_path)
    env["AIM_QUERY_CODES"] = str(qcodes_path)
    env["AIM_EF_SEARCH"] = str(ef_search)
    env["AIM_K"] = str(k)

    cmd = [str(BIN_PATH)]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    metrics = None
    for line in res.stdout.splitlines():
        if line.startswith("HNSW_METRICS:"):
            metrics = json.loads(line[len("HNSW_METRICS:"):])
            break
    if metrics is None:
        raise RuntimeError(f"HNSW_METRICS not found in output: {res.stdout}\nSTDERR: {res.stderr}")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(_HERE / "hnsw_results.json"))
    args = parser.parse_args()

    print("=== Loading 10,000 BIGANN Vectors and 100 Queries ===")
    t0 = time.time()
    base_vecs, queries = load_bigann_vectors(10000, 100, 128)
    print(f"Loaded in {time.time() - t0:.2f}s. Base: {base_vecs.shape}, Queries: {queries.shape}")

    data_dir = _HERE / "data_hnsw"
    data_dir.mkdir(parents=True, exist_ok=True)
    build_inc_dir = data_dir / "build_inc"
    org_h = build_vecsearch_binary(build_inc_dir, BIN_PATH)
    org_h_text = org_h.read_text()

    ef_list = [10, 16, 32, 64, 128, 256, 512]
    all_results = {}

    print("\n=== Running HNSW Vector Search Across 9 Numeric Formats and efSearch Sweep ===")
    print(f"{'Format':<14} {'ef':>6} {'Recall@1':>10} {'Exact@1':>10} {'Recall@10':>10} {'Exact@10':>10} {'DistErr%':>10}")
    print("-" * 80)

    for prof in PROFILES:
        lbl = LABELS[prof]
        codes_p, bias_p, qcodes_p = prepare_quantized_codes_and_bias(base_vecs, queries, prof, data_dir)
        dist_err = compute_distance_relative_error(base_vecs, queries, codes_p, bias_p, qcodes_p)
        cyc_batch = CYCLES_PER_BATCH[prof]

        prof_records = []
        for ef in ef_list:
            m10 = run_hnsw_search(codes_p, bias_p, qcodes_p, ef, 10)
            m1 = run_hnsw_search(codes_p, bias_p, qcodes_p, ef, 1)

            rec10 = m10["recall_pim"]
            rec10_exact = m10["recall_exact"]
            rec1 = m1["recall_pim"]
            rec1_exact = m1["recall_exact"]
            dist_per_q = m10["distances_pim"] / 100.0

            total_cycles = m10["batches"] * cyc_batch + m10["expansions"] * EXPANSION_OVERHEAD
            cycles_per_q = total_cycles / 100.0
            qps = 1e9 / max(cycles_per_q, 1.0)

            rec_data = {
                "ef_search": ef,
                "recall_at_1": float(rec1),
                "recall_at_1_exact": float(rec1_exact),
                "recall_at_10": float(rec10),
                "recall_at_10_exact": float(rec10_exact),
                "distances_per_query": float(dist_per_q),
                "batches_per_query": float(m10["batches"] / 100.0),
                "expansions_per_query": float(m10["expansions"] / 100.0),
                "cycles_per_query": float(cycles_per_q),
                "qps": float(qps),
                "same_results_with_exact": float(m10["same_results"]),
            }
            prof_records.append(rec_data)

            print(
                f"{lbl:<14} {ef:>6} {rec1:>10.4f} {rec1_exact:>10.4f} {rec10:>10.4f} "
                f"{rec10_exact:>10.4f} {dist_err['distance_mean_rel_err_pct']:>9.3f}%"
            )

        all_results[prof] = {
            "label": lbl,
            "dataset": "BIGANN (N=10,000, dim=128, Q=100)",
            "cycles_per_batch": cyc_batch,
            "org_def_header": org_h_text,
            **dist_err,
            "records": prof_records,
        }

    with open(args.out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll HNSW results successfully saved to {args.out}")


if __name__ == "__main__":
    main()
