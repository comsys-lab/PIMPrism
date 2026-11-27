"""Analytical models for HNSW index search and exhaustive vector search (08_VecSearch)."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
TESTS_DIR = REPO_ROOT / "pim_trace_sim/tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from evaluate_iceic_models import parse_device_yaml
from common.workload import HNSW_SIM_PARAMS


def count_hnsw_trace_row_opens(packet_trace_path: Path, device_yaml: Path | None = None) -> dict:
    """Parse packet.trace and compute MAC_ABK row opens under controller FR-FCFS ordering.

    When `device_yaml` is provided and `nCCDL < nRTPL`, a row-hit MAC_ABK in
    `m_aim_bank_buffer` becomes ready before a row-miss PREA, coalescing same-row
    batches within each `COPY_BKGB` scope-barrier segment as batches arrive at 1 req/tick.
    """
    copy_opens = 0
    mac_opens_inorder = 0
    prev_b0_row = None
    prev_all_row = None
    n_copy = 0
    n_wrbias = 0
    n_macab = 0
    n_rdmac = 0
    n_afsb = 0
    n_macsb = 0

    segments: list[list[int]] = []
    cur_seg: list[int] = []
    in_copy = False
    mac_in_batch = 0

    for line in packet_trace_path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        op = parts[0]
        if op == "COPY_BKGB":
            n_copy += 1
            if not in_copy and cur_seg:
                segments.append(cur_seg)
                cur_seg = []
            in_copy = True
            row = int(parts[5])
            if prev_b0_row != row:
                copy_opens += 1
                prev_b0_row = row
        elif op == "WR_BIAS":
            n_wrbias += 1
        elif op == "MAC_ABK":
            in_copy = False
            n_macab += 1
            row = int(parts[5])
            if mac_in_batch % 8 == 0:
                cur_seg.append(row)
            mac_in_batch += 1
            if prev_all_row != row:
                mac_opens_inorder += 1
                prev_all_row = row
                prev_b0_row = row
        elif op == "RD_MAC":
            n_rdmac += 1
        elif op == "AF_SBK":
            n_afsb += 1
        elif op == "MAC_SBK":
            n_macsb += 1
    if cur_seg:
        segments.append(cur_seg)

    mac_opens = mac_opens_inorder
    if device_yaml is not None:
        p = parse_device_yaml(device_yaml)
        t_hit = max(2, p["nCCDL"])
        if p["nCCDL"] < p["nRTPL"]:
            reqs_per_batch = 10 if n_wrbias > 0 else 9
            t_open = p["nRTPL"] + p["nRPab"] + p["nRCDRDMAC"]
            t_batch_hit = 8 * t_hit
            t_copy_seg = p["nRTPL"] + p["nRPpb"] + p["nRCDRDCP"] + 7 * t_hit
            mac_opens = 0
            cur_clk = 0
            arr_clk = 0
            for seg in segments:
                cur_clk += t_copy_seg
                q_arr_base = arr_clk + 8
                rem = list(enumerate(seg))
                cur_row = None
                while rem:
                    max_b = max(1, (cur_clk - q_arr_base) // reqs_per_batch + 1)
                    arrived = [x for x in rem if x[0] < max_b]
                    if not arrived:
                        arrived = [rem[0]]
                    hit = next((x for x in arrived if x[1] == cur_row), None)
                    if hit is not None:
                        rem.remove(hit)
                        cur_clk += t_batch_hit
                    else:
                        chosen = arrived[0]
                        rem.remove(chosen)
                        cur_row = chosen[1]
                        mac_opens += 1
                        cur_clk += t_open + 7 * t_hit
                arr_clk = q_arr_base + reqs_per_batch * len(seg)

    return {
        "copy_opens": copy_opens,
        "mac_opens": mac_opens,
        "mac_opens_inorder": mac_opens_inorder,
        "COPY_BKGB": n_copy,
        "WR_BIAS": n_wrbias,
        "MAC_ABK": n_macab,
        "RD_MAC": n_rdmac,
        "AF_SBK": n_afsb,
        "MAC_SBK": n_macsb,
    }


def evaluate_hnsw_expanded_analytical(
    device_yaml: Path,
    metric: str,
    n_queries_trace: int,
    n_batches: int,
    mac_row_opens: int,
    dim: int = 128,
) -> dict:
    """Analytical model for expanded-dot HNSW index search and exhaustive search (bfull, bcmp0)."""
    p = parse_device_yaml(device_yaml)
    cols_per_vec = dim // 16  # 8
    t_hit = max(2, p["nCCDL"])

    n_copy = cols_per_vec * n_queries_trace
    n_wrbias = n_batches if metric == "euclidean" else 0
    n_mac = cols_per_vec * n_batches
    n_rdmac = n_batches
    n_copy_open = n_queries_trace

    c_copy = (
        p["nRCDRDCP"]
        + (n_copy_open - 1) * (p["nRTPL"] + p["nRPpb"] + p["nRCDRDCP"])
        + (n_copy - n_copy_open) * t_hit
    )
    c_mac = (
        n_copy_open * (p["nRTPS"] + p["nRPab"] + p["nRCDRDMAC"])
        + (mac_row_opens - n_copy_open) * (p["nRTPL"] + p["nRPab"] + p["nRCDRDMAC"])
        + (n_mac - mac_row_opens) * t_hit
        + p["nCLREG"]
        + p["nBL16"]
    )
    c_noref = c_copy + c_mac

    t_ref_active = p["nRPab"] + p["nRFCab"] + p["nRCDRDMAC"]
    c_total = c_noref
    n_ref_per_rank = 0
    for _ in range(8):
        n_ref_per_rank = c_total // p["nREFI"]
        c_total = c_noref + n_ref_per_rank * t_ref_active
    n_refab_total = n_ref_per_rank * p["ranks"]

    return {
        "tCK_ns": p["tCK_ns"],
        "commands": {
            "COPY_BKGB": n_copy,
            "WR_BIAS": n_wrbias,
            "MAC_ABK": n_mac,
            "RD_MAC": n_rdmac,
            "AF_SBK": 0,
            "MAC_SBK": 0,
            "REFab": n_refab_total,
            "batches": n_batches,
        },
        "cycles": {
            "theo_noref": c_noref,
            "theo_ref_overhead": c_total - c_noref,
            "theo_total": c_total,
        },
        "time_us": round(c_total * p["tCK_ns"] / 1000.0, 4),
    }


def evaluate_hnsw_diff_analytical(
    device_yaml: Path,
    n_vectors: int = 1600,
    n_queries_trace: int = 1,
    dim: int = 128,
) -> dict:
    """Analytical model for squared-difference exhaustive search (bcmp1)."""
    p = parse_device_yaml(device_yaml)
    cols_per_vec = dim // 16  # 8
    t_hit = max(2, p["nCCDL"])

    n_pairs = n_vectors * n_queries_trace
    n_copy = cols_per_vec * n_pairs
    n_af = cols_per_vec * n_pairs
    n_mac = cols_per_vec * n_pairs
    n_rdmac = n_pairs

    # Single-bank stream: initial row activation + 3 CAS commands per column at nCCDL spacing + RD_MAC BL16
    total_col_cmds = n_copy + n_af + n_mac
    c_noref = p["nRCDRDCP"] + (total_col_cmds - 1) * t_hit + n_rdmac * p["nBL16"]

    t_ref_active = p["nRPab"] + p["nRFCab"] + p["nRCDRDMAC"]
    c_total = c_noref
    n_ref_per_rank = 0
    for _ in range(8):
        n_ref_per_rank = c_total // p["nREFI"]
        c_total = c_noref + n_ref_per_rank * t_ref_active
    n_refab_total = n_ref_per_rank * p["ranks"]

    return {
        "tCK_ns": p["tCK_ns"],
        "commands": {
            "COPY_BKGB": n_copy,
            "WR_BIAS": 0,
            "MAC_ABK": 0,
            "RD_MAC": n_rdmac,
            "AF_SBK": n_af,
            "MAC_SBK": n_mac,
            "REFab": n_refab_total,
            "batches": n_pairs,
        },
        "cycles": {
            "theo_noref": c_noref,
            "theo_ref_overhead": c_total - c_noref,
            "theo_total": c_total,
        },
        "time_us": round(c_total * p["tCK_ns"] / 1000.0, 4),
    }


def evaluate_exhaustive_closed_form(device_yaml: Path, variant: str) -> dict:
    """Closed-form analytical model for exhaustive variants (bfull, bcmp0, bcmp1)."""
    dim = HNSW_SIM_PARAMS["dim"]
    banks = HNSW_SIM_PARAMS["banks"]
    slots_per_row = HNSW_SIM_PARAMS["slots_per_row"]

    if variant == "bfull":
        n_vecs = HNSW_SIM_PARAMS["n_vectors"]
        n_batches = (n_vecs + banks - 1) // banks  # 6,250
        mac_opens = (n_batches + slots_per_row - 1) // slots_per_row  # 782
        return evaluate_hnsw_expanded_analytical(device_yaml, "euclidean", 1, n_batches, mac_opens, dim)
    if variant == "bcmp0":
        n_vecs = HNSW_SIM_PARAMS["brute_cmp_n"]
        n_batches = (n_vecs + banks - 1) // banks  # 100
        mac_opens = (n_batches + slots_per_row - 1) // slots_per_row  # 13
        return evaluate_hnsw_expanded_analytical(device_yaml, "euclidean", 1, n_batches, mac_opens, dim)
    if variant == "bcmp1":
        n_vecs = HNSW_SIM_PARAMS["brute_cmp_n"]
        return evaluate_hnsw_diff_analytical(device_yaml, n_vectors=n_vecs, n_queries_trace=1, dim=dim)
    raise ValueError(f"Unknown exhaustive variant: {variant}")
