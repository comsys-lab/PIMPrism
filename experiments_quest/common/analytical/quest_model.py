"""Analytical model for Quest sparse attention (09_Quest) on the trace path."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
TESTS_DIR = REPO_ROOT / "pim_trace_sim/tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from evaluate_iceic_models import parse_device_yaml
from common.workload import QUEST_PASSES, QUEST_SIM_PARAMS


def count_trace_row_opens(packet_trace_path: Path, device_yaml: Path | None = None) -> dict:
    """Parse packet.trace and compute COPY_BKGB and MAC_ABK row opens under FR-FCFS."""
    copy_opens = 0
    mac_opens_inorder = 0
    prev_b0_row = None
    prev_all_row = None

    # Group MAC_ABK batch rows per pass across 128 passes (32 trials * 4 passes)
    pass_segments: list[list[int]] = []
    cur_seg: list[int] = []
    in_copy = False
    mac_in_batch = 0

    for line in packet_trace_path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        op = parts[0]
        if op == "COPY_BKGB":
            if not in_copy and cur_seg:
                pass_segments.append(cur_seg)
                cur_seg = []
            in_copy = True
            row = int(parts[5])
            if prev_b0_row != row:
                copy_opens += 1
                prev_b0_row = row
        elif op == "MAC_ABK":
            in_copy = False
            row = int(parts[5])
            if mac_in_batch % 8 == 0:
                cur_seg.append(row)
            mac_in_batch += 1
            if prev_all_row != row:
                mac_opens_inorder += 1
                prev_all_row = row
                prev_b0_row = row
    if cur_seg:
        pass_segments.append(cur_seg)

    # Wait: pass 3 (value_attention) has 16 MAC_ABKs per batch, not 8; extract per-batch row cleanly
    # Actually we can group directly by RD_MAC / pass index! Let's re-parse cleanly using RD_MAC.
    pass_segments = []
    cur_seg = []
    cur_batch_row = None
    in_copy = False
    for line in packet_trace_path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        op = parts[0]
        if op == "COPY_BKGB":
            if not in_copy and cur_seg:
                pass_segments.append(cur_seg)
                cur_seg = []
            in_copy = True
        elif op == "MAC_ABK":
            in_copy = False
            cur_batch_row = int(parts[5])
        elif op == "RD_MAC":
            if cur_batch_row is not None:
                cur_seg.append(cur_batch_row)
                cur_batch_row = None
    if cur_seg:
        pass_segments.append(cur_seg)

    pass_mac_opens = [0, 0, 0, 0]
    for p_idx, seg in enumerate(pass_segments):
        prev = None
        for r in seg:
            if r != prev:
                pass_mac_opens[p_idx % 4] += 1
                prev = r

    if device_yaml is not None:
        p = parse_device_yaml(device_yaml)
        t_hit = max(2, p["nCCDL"])
        if p["nCCDL"] < p["nRTPL"]:
            pass_mac_opens = [0, 0, 0, 0]
            t_open = p["nRTPL"] + p["nRPab"] + p["nRCDRDMAC"]
            cur_clk = 0
            arr_clk = 0
            for p_idx, seg in enumerate(pass_segments):
                macs_per_batch = 16 if (p_idx % 4) == 3 else 8
                reqs_per_batch = macs_per_batch + 1
                n_copy_cmds = 16 if (p_idx % 4) == 3 else 8
                t_copy_seg = p["nRTPL"] + p["nRPpb"] + p["nRCDRDCP"] + (n_copy_cmds - 1) * t_hit
                cur_clk += t_copy_seg
                q_arr_base = arr_clk + n_copy_cmds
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
                        cur_clk += macs_per_batch * t_hit
                    else:
                        chosen = arrived[0]
                        rem.remove(chosen)
                        cur_row = chosen[1]
                        pass_mac_opens[p_idx % 4] += 1
                        cur_clk += t_open + (macs_per_batch - 1) * t_hit
                arr_clk = q_arr_base + reqs_per_batch * len(seg)

    return {
        "copy_opens": copy_opens,
        "mac_opens": sum(pass_mac_opens),
        "mac_opens_inorder": mac_opens_inorder,
        "pass_mac_opens": pass_mac_opens,
    }


def evaluate_quest_analytical(device_yaml: Path, key_mac_opens: int | None = None) -> dict:
    """Compute closed-form command counts and cycle breakdown for 09_Quest.

    If `key_mac_opens` is None, uses the worst-case bound where each of the 16 selected
    pages in a key-attention pass may switch rows; when supplied from the trace, uses
    exact in-order row transitions.
    """
    p = parse_device_yaml(device_yaml)
    n_trials = QUEST_SIM_PARAMS["n_decode_steps"] * QUEST_SIM_PARAMS["n_kv_heads"]  # 32
    t_hit = max(2, p["nCCDL"])

    # Closed-form row opens for centre (2/trial), radius (2/trial), value (2/trial)
    # Key attention: default worst-case 16/trial = 512, or exact in-order from trace (496)
    pass_row_opens = {
        "centre": 2 * n_trials,
        "radius": 2 * n_trials,
        "key_attention": key_mac_opens if key_mac_opens is not None else (QUEST_SIM_PARAMS["page_budget"] * n_trials),
        "value_attention": 2 * n_trials,
    }

    pass_breakdown = []
    c_noref_total = 0
    total_copy = 0
    total_mac = 0
    total_rdmac = 0
    total_batches = 0

    for idx, ps in enumerate(QUEST_PASSES):
        pname = ps["pass"]
        n_copy = ps["copy_bkgb_per_trial"] * n_trials
        n_mac = ps["mac_abk_per_trial"] * n_trials
        n_rdmac = ps["rd_mac_per_trial"] * n_trials
        n_batches = ps["batches_per_trial"] * n_trials
        n_copy_open = n_trials  # one operand load per pass per trial on bank 0
        n_mac_open = pass_row_opens[pname]

        if idx == 0:
            # First COPY_BKGB of the run opens closed bank 0; remaining (n_trials - 1) precharge bank 0
            c_copy_open = p["nRCDRDCP"] + (n_copy_open - 1) * (p["nRTPL"] + p["nRPpb"] + p["nRCDRDCP"])
        else:
            c_copy_open = n_copy_open * (p["nRTPL"] + p["nRPpb"] + p["nRCDRDCP"])
        c_copy_hit = (n_copy - n_copy_open) * t_hit
        c_copy = c_copy_open + c_copy_hit

        # First MAC_ABK of each pass follows COPY_BKGB; remaining row opens follow RD_MAC
        c_mac_open = (
            n_copy_open * (p["nRTPS"] + p["nRPab"] + p["nRCDRDMAC"])
            + (n_mac_open - n_copy_open) * (p["nRTPL"] + p["nRPab"] + p["nRCDRDMAC"])
        )
        c_mac_hit = (n_mac - n_mac_open) * t_hit
        c_mac = c_mac_open + c_mac_hit

        c_tail = (p["nCLREG"] + p["nBL16"]) if idx == len(QUEST_PASSES) - 1 else 0
        c_pass_noref = c_copy + c_mac + c_tail
        c_noref_total += c_pass_noref

        total_copy += n_copy
        total_mac += n_mac
        total_rdmac += n_rdmac
        total_batches += n_batches

        pass_breakdown.append({
            "pass": pname,
            "label": ps["label"],
            "batches": n_batches,
            "COPY_BKGB": n_copy,
            "MAC_ABK": n_mac,
            "RD_MAC": n_rdmac,
            "copy_row_opens": n_copy_open,
            "mac_row_opens": n_mac_open,
            "cycles_noref": c_pass_noref,
            "source": "Analytical",
        })

    # Fixed-point solver for all-bank refresh (REFab) overhead
    t_ref_active = p["nRPab"] + p["nRFCab"] + p["nRCDRDMAC"]
    c_total = c_noref_total
    n_ref_per_rank = 0
    for _ in range(8):
        n_ref_per_rank = c_total // p["nREFI"]
        c_total = c_noref_total + n_ref_per_rank * t_ref_active
    n_refab_total = n_ref_per_rank * p["ranks"]

    # Dense attention MAC_ABK comparison (same 32 trials, context=4096, head_dim=128)
    cols_per_vec = QUEST_SIM_PARAMS["head_dim"] // 16
    dense_key_mac = QUEST_SIM_PARAMS["n_pages"] * cols_per_vec  # 256 * 8 = 2,048
    dense_val_mac = (QUEST_SIM_PARAMS["head_dim"] // QUEST_SIM_PARAMS["banks"]) * (QUEST_SIM_PARAMS["context_len"] // 16)  # 8 * 256 = 2,048
    dense_mac_total = n_trials * (dense_key_mac + dense_val_mac)  # 131,072
    scoring_mac = pass_breakdown[0]["MAC_ABK"] + pass_breakdown[1]["MAC_ABK"]  # 8,192
    attn_only_mac = pass_breakdown[2]["MAC_ABK"] + pass_breakdown[3]["MAC_ABK"]  # 8,192

    return {
        "tCK_ns": p["tCK_ns"],
        "commands": {
            "COPY_BKGB": total_copy,
            "WR_BIAS": 0,
            "MAC_ABK": total_mac,
            "RD_MAC": total_rdmac,
            "REFab": n_refab_total,
            "batches": total_batches,
        },
        "cycles": {
            "theo_noref": c_noref_total,
            "theo_ref_overhead": c_total - c_noref_total,
            "theo_total": c_total,
        },
        "time_us": round(c_total * p["tCK_ns"] / 1000.0, 4),
        "passes": pass_breakdown,
        "dense_comparison": {
            "dense_MAC_ABK": dense_mac_total,
            "quest_total_MAC_ABK": total_mac,
            "quest_scoring_MAC_ABK": scoring_mac,
            "quest_attn_only_MAC_ABK": attn_only_mac,
            "saving_with_scoring_pct": round((1.0 - total_mac / dense_mac_total) * 100.0, 2),
            "saving_attn_only_pct": round((1.0 - attn_only_mac / dense_mac_total) * 100.0, 2),
        },
    }
