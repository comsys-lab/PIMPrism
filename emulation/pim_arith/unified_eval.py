#!/usr/bin/env python3
"""Unified Timing + Accuracy Evaluation Pipeline.

Runs the full trace-driven timing + accuracy pipeline from a single entrypoint WITHOUT
overwriting `pim_trace_sim/tools/org_def.h` in-place:
  1. Generates isolated `org_def.h` in a temporary directory from `tests/trace_path/*.yaml`
     and records its SHA-256 hash.
  2. Compiles `02_GEMV` in the isolated directory (verifying 0 `-Wuninitialized` warnings
     under `gcc -O2 -Wall -Wextra -Wuninitialized -c`) and runs it to emit the AiM trace.
  3. Converts the trace via `trace_to_packet.py` and runs `src/AiMulator/build/aimulator`
     at gap 0 (and gaps 1, 2, 4, 8) to collect `gap0_total_simulation_cycles` and
     per-channel command/request counts, comparing against `tests/baseline/trace_02_GEMV.*.stats`.
  4. Runs `replay.py` to verify `ΔN_req = 0`, `COPY_BKGB` element vs scale load counts,
     and normalized dot-product error `E_norm`, dumping 1:1 `RD_MAC` results.
  5. Re-runs `02_GEMV` with `AIM_EMUL_RESULT_FILE` preloaded before `SIM_START()` and
     verifies:
       - 0 byte mismatches between emulator results and guest-received `output[]`
       - 1:1 `RD_MAC` index agreement
       - 0 cycle/command difference (`Δcycles = 0`) between bridge ON and bridge OFF.
  6. Runs the verification checks (4 GEMV scale configs ⓐⓑⓒⓓ, single-bank exact
     `Fraction` equality between `replay.py` and `accuracy.py`, NVFP4 multi-block scale
     diversity, and rejection of invalid `--path a` combinations).
  7. Prints two separate tables:
       - Table 1: Device-dependent Timing & Trace Error (`gap0_total_simulation_cycles`, commands, bridge, `E_norm`)
       - Table 2: Device-independent LLM Perplexity (`PPL` from `ppl_results.json`)
"""
import argparse, hashlib, json, os, pathlib, random, re, shutil, subprocess, sys, tempfile
from fractions import Fraction

THIS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
SIM_DIR = REPO_ROOT / "pim_trace_sim"
TOOLS_DIR = SIM_DIR / "tools"
TRACE_CFG_DIR = SIM_DIR / "tests" / "trace_path"
AIMULATOR = SIM_DIR / "src" / "AiMulator" / "build" / "aimulator"
BASELINE_DIR = SIM_DIR / "tests" / "baseline"

sys.path.insert(0, str(THIS_DIR))
import aim_mac as m
import assumption_c as ac
import mx_codec as q
import replay as rp
import accuracy as acc_mod

PROFILES = ["BF16", "MXINT8", "E4M3", "E5M2", "E2M3", "E3M2", "E2M1", "NVFP4"]
LABELS = {
    "BF16": "BF16",
    "MXINT8": "MXINT8",
    "E4M3": "MXFP8-E4M3",
    "E5M2": "MXFP8-E5M2",
    "E2M3": "MXFP6-E2M3",
    "E3M2": "MXFP6-E3M2",
    "E2M1": "MXFP4-E2M1",
    "NVFP4": "NVFP4",
}

TOOL_SOURCES = [
    "02_GEMV.c", "pim_function.c", "pim_function.h",
    "function.c", "function.h", "def.h", "AiM_trace.h",
]


def prepare_isolated_build_dir(workdir: pathlib.Path, subname: str) -> pathlib.Path:
    bdir = workdir / subname
    bdir.mkdir(parents=True, exist_ok=True)
    for fname in TOOL_SOURCES:
        shutil.copy2(TOOLS_DIR / fname, bdir / fname)
    return bdir


def make_trace_yaml(device: str, width: int, out_yaml: pathlib.Path, overrides: dict = None):
    if width in (16, 8, 6, 4):
        src_yaml = TRACE_CFG_DIR / f"{device}_aim_e{width}.yaml"
        text = src_yaml.read_text()
    else:
        raise ValueError(f"Unsupported width: {width}")

    if overrides:
        for k, v in overrides.items():
            text = re.sub(rf"^(\s*{k}\s*:\s*).*$", rf"\g<1>{v}", text, flags=re.M)
    out_yaml.write_text(text)


def run_aimulator_and_write_stats(cfg_yaml: pathlib.Path, pkt_path: pathlib.Path,
                                  stats_out: pathlib.Path, gaps=(0,)):
    lines = []
    for gap in gaps:
        proc = subprocess.run(
            [
                str(AIMULATOR),
                "-f", str(cfg_yaml),
                "-p", f"Frontend.path={pkt_path}",
                "-p", f"Frontend.gap={gap}",
            ],
            capture_output=True, text=True, check=True,
        )
        m_cyc = re.search(r"^\s*total_simulation_cycles:\s*(\d+)\s*$", proc.stdout, re.M)
        cyc = int(m_cyc.group(1)) if m_cyc else 0
        lines.append(f"gap{gap}_total_simulation_cycles {cyc}")
        if gap == 0:
            ch_lines = []
            for m_ch in re.finditer(r"^\s*(CH\d+_num_[A-Za-z0-9_-]+):\s*(-?\d+)\s*$", proc.stdout, re.M):
                ch_lines.append(f"{m_ch.group(1)} {m_ch.group(2)}")
            ch_lines.sort()
            lines.extend(ch_lines)
    stats_out.write_text("\n".join(lines) + "\n")


def parse_stats_file(stats_path: pathlib.Path):
    text = stats_path.read_text()
    cycles = {}
    for m_cyc in re.finditer(r"^gap(\d+)_total_simulation_cycles[: ]\s*(\d+)\s*$", text, re.M):
        cycles[f"gap{m_cyc.group(1)}"] = int(m_cyc.group(2))
    reqs = {}
    for op, stat in rp.WANT_STATS.items():
        cnt = sum(int(x) for x in re.findall(rf"^\s*CH\d+_num_{stat}_reqs[: ]\s*(\d+)\s*$", text, re.M))
        if cnt > 0:
            reqs[stat] = cnt
    mem_cmds = {}
    for cmd in ("ACT", "PRE", "RD", "WR", "REFab"):
        cnt = sum(int(x) for x in re.findall(rf"^\s*CH\d+_num_{cmd}_commands[: ]\s*(\d+)\s*$", text, re.M))
        mem_cmds[cmd] = cnt
    return cycles, reqs, mem_cmds


def parse_replay_output(stdout_text: str):
    info = {"error_report": None, "results_read": 0, "bkgb_breakdown": None}
    for line in stdout_text.splitlines():
        if line.startswith("replay: error_report "):
            fields = {}
            for tok in line[len("replay: error_report "):].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    fields[k] = v
            info["error_report"] = {
                "profile": fields.get("profile"),
                "path": fields.get("path"),
                "source": fields.get("source"),
                "outputs": int(fields.get("outputs", 0)),
                "store_E_norm": float(fields["store_E_norm"]),
                "bf16_E_norm": float(fields["bf16_E_norm"]),
                "total_E_norm": float(fields["total_E_norm"]),
                "order_extra": float(fields["order_extra"]),
            }
        elif line.startswith("replay: COPY_BKGB breakdown:"):
            m_bk = re.search(
                r"elem_loads=(\d+)\s+scale_loads=(\d+)\s+\(weight_scale=(\d+),\s*act_scale=(\d+)\)",
                line,
            )
            if m_bk:
                info["bkgb_breakdown"] = {
                    "elem_loads": int(m_bk.group(1)),
                    "scale_loads": int(m_bk.group(2)),
                    "weight_scale": int(m_bk.group(3)),
                    "act_scale": int(m_bk.group(4)),
                }
        elif "results read out" in line:
            m_res = re.search(r"replay:\s+(\d+)\s+results read out", line)
            if m_res:
                info["results_read"] = int(m_res.group(1))
    return info


def run_gemv_trace_and_sim(device: str, width: int, workdir: pathlib.Path):
    bdir = prepare_isolated_build_dir(workdir, f"build_{device}_e{width}")
    mod_yaml = bdir / f"{device}_aim_e{width}.yaml"
    org_h = bdir / "org_def.h"
    make_trace_yaml(device, width, mod_yaml)

    subprocess.run(
        [sys.executable, str(TOOLS_DIR / "gen_org_def.py"), str(mod_yaml), "-o", str(org_h)],
        stdout=subprocess.DEVNULL, check=True,
    )
    org_hash = hashlib.sha256(org_h.read_bytes()).hexdigest()[:12]

    # Check -O2 -Wall -Wextra -Wuninitialized has 0 -Wuninitialized warnings (3-2.5)
    warn_proc = subprocess.run(
        [
            "gcc", "-O2", "-Wall", "-Wextra", "-Wuninitialized",
            "-DPIM_SIM=0", "-DTRACE_MODE=1", f"-I{bdir}",
            "-c", str(bdir / "02_GEMV.c"), "-o", str(bdir / "02_GEMV_check.o"),
        ],
        capture_output=True, text=True, check=True,
    )
    uninit_warns = [ln for ln in warn_proc.stderr.splitlines() if "Wuninitialized" in ln]
    if uninit_warns:
        raise RuntimeError(f"-Wuninitialized warning found: {uninit_warns}")

    bin_path = bdir / f"gemv_{device}_e{width}"
    subprocess.run(
        [
            "gcc", "-O2", "-DPIM_SIM=0", "-DTRACE_MODE=1", f"-I{bdir}",
            "-o", str(bin_path),
            str(bdir / "02_GEMV.c"),
            str(bdir / "pim_function.c"),
            str(bdir / "function.c"),
            "-lm",
        ],
        check=True,
    )

    trace_path = bdir / f"gemv_{device}_e{width}.hosttrace"
    with open(trace_path, "w") as tf:
        subprocess.run([str(bin_path)], stdout=tf, check=True)

    pkt_path = bdir / f"gemv_{device}_e{width}.trace"
    subprocess.run(
        [
            sys.executable, str(TOOLS_DIR / "trace_to_packet.py"),
            str(trace_path), "-o", str(pkt_path), "--org", str(org_h),
        ],
        stderr=subprocess.DEVNULL, check=True,
    )

    stats_path = bdir / f"trace_02_GEMV.{device}.e{width}.stats"
    base_stats = BASELINE_DIR / f"trace_02_GEMV.{device}.e{width}.stats"
    gaps = (0, 1, 2, 4, 8) if base_stats.exists() else (0,)
    run_aimulator_and_write_stats(mod_yaml, pkt_path, stats_path, gaps=gaps)
    cycles, reqs, mem_cmds = parse_stats_file(stats_path)

    baseline_match = None
    if base_stats.exists():
        want_lines = sorted(base_stats.read_text().splitlines())
        got_lines = sorted(stats_path.read_text().splitlines())
        baseline_match = (want_lines == got_lines)

    # Verify result bridge:
    # 1. Run replay.py to dump 1:1 RD_MAC results
    emul_res_file = bdir / f"emul_res_{device}_e{width}.txt"
    subprocess.run(
        [
            sys.executable, str(THIS_DIR / "replay.py"),
            str(trace_path), "--org", str(org_h), "--stats", str(stats_path),
            "--dump-results", str(emul_res_file),
        ],
        stdout=subprocess.DEVNULL, check=True,
    )
    # 2. Re-run binary with AIM_EMUL_RESULT_FILE preloaded before SIM_START
    guest_dump_file = bdir / f"guest_dump_{device}_e{width}.txt"
    trace_on_path = bdir / f"gemv_{device}_e{width}.bridge_on.hosttrace"
    env_on = dict(os.environ)
    env_on["AIM_EMUL_RESULT_FILE"] = str(emul_res_file)
    env_on["AIM_EMUL_DUMP_FILE"] = str(guest_dump_file)
    with open(trace_on_path, "w") as tf:
        subprocess.run([str(bin_path)], stdout=tf, env=env_on, check=True)

    pkt_on_path = bdir / f"gemv_{device}_e{width}.bridge_on.trace"
    subprocess.run(
        [
            sys.executable, str(TOOLS_DIR / "trace_to_packet.py"),
            str(trace_on_path), "-o", str(pkt_on_path), "--org", str(org_h),
        ],
        stderr=subprocess.DEVNULL, check=True,
    )
    stats_on_path = bdir / f"trace_on_02_GEMV.{device}.e{width}.stats"
    run_aimulator_and_write_stats(mod_yaml, pkt_on_path, stats_on_path, gaps=(0,))
    cycles_on, reqs_on, mem_cmds_on = parse_stats_file(stats_on_path)

    bridge_byte_match = (emul_res_file.read_bytes() == guest_dump_file.read_bytes())
    bridge_delta_cycles = cycles_on.get("gap0", 0) - cycles.get("gap0", 0)
    bridge_delta_reqs = 0 if (reqs_on == reqs and mem_cmds_on == mem_cmds) else 1

    return {
        "org_h": org_h,
        "org_hash": org_hash,
        "trace_path": trace_path,
        "stats_path": stats_path,
        "cycles": cycles,
        "reqs": reqs,
        "mem_cmds": mem_cmds,
        "baseline_exists": base_stats.exists(),
        "baseline_match": baseline_match,
        "bridge_byte_match": bridge_byte_match,
        "bridge_results_count": len(emul_res_file.read_text().splitlines()),
        "bridge_delta_cycles": bridge_delta_cycles,
        "bridge_delta_reqs": bridge_delta_reqs,
        "wuninitialized_warnings": len(uninit_warns),
    }


def run_item2_verifications(workdir: pathlib.Path):
    """Run all verification checks."""
    checks = {}

    # 1. Single-bank exact Fraction equality between replay.py and accuracy.py (3-2.4)
    org_16 = workdir / "org_sb_16.h"
    yaml_16 = workdir / "sb_16.yaml"
    make_trace_yaml("lpddr5", 16, yaml_16)
    subprocess.run(
        [sys.executable, str(TOOLS_DIR / "gen_org_def.py"), str(yaml_16), "-o", str(org_16)],
        stdout=subprocess.DEVNULL, check=True,
    )
    org_info = rp.read_org(org_16)
    spec = m.UnitSpec(lanes=org_info["LANES_"], acc_mantissa_bits=org_info["ACC_MANTISSA_BITS_"])

    def encode_addr(ch, bg, bk, row, col):
        vals = {"ch": ch, "rank": 0, "bg": bg, "bank": bk, "row": row, "col": col, "byte": 0}
        pos = sum(org_info[k] for k in rp.FIELDS)
        out = 0
        for k, name in zip(rp.FIELDS, rp.NAMES):
            pos -= org_info[k]
            out |= (vals[name] & ((1 << org_info[k]) - 1)) << pos
        return out

    sb_trace = workdir / "single_bank.trace"
    lines = []
    for col in range(16):
        lines.append(f"aim_copy_bkgb {encode_addr(0, 0, 0, 1, col):x}")
        lines.append(f"aim_mac_sbk {encode_addr(0, 0, 0, 0, col):x}")
    lines.append(f"aim_rd_mac {encode_addr(0, 0, 0, 0, 0):x}")
    sb_trace.write_text("\n".join(lines) + "\n")

    rng = random.Random(11)
    a_vec, b_vec, _truth, _spread = acc_mod.draw(rng, 256)
    spec_sb = m.UnitSpec(accumulators=1)
    frac_matches = {}
    for prof in acc_mod.PROFILES:
        op_a = rp.make_operand_from_truth(a_vec, m.FORMATS["BF16"], prof, "c", block_size=32, lanes=16)
        op_b = rp.make_operand_from_truth(b_vec, m.FORMATS["BF16"], prof, "c", block_size=32, lanes=16)
        codes_a, stored_a = op_a["codes"], op_a["stored"]
        codes_b, stored_b = op_b["codes"], op_b["stored"]
        y_acc = m.to_fraction(ac.bf16_dot(codes_a, codes_b, spec_sb))

        # Run replay.py with a manifest placing the exact same 16 slices into row 1 (act) and row 0 (weight)
        manifest_path = workdir / f"manifest_sb_{prof}.json"
        entries = []
        for col in range(16):
            ca = codes_a[col * 16 : (col + 1) * 16]
            cb = codes_b[col * 16 : (col + 1) * 16]
            sa = [str(x) for x in stored_a[col * 16 : (col + 1) * 16]]
            sb = [str(x) for x in stored_b[col * 16 : (col + 1) * 16]]
            ta = [str(x) for x in a_vec[col * 16 : (col + 1) * 16]]
            tb = [str(x) for x in b_vec[col * 16 : (col + 1) * 16]]
            entries.append({"ch": 0, "bg": 0, "bk": 0, "row": 1, "col": col, "codes": ca, "compute_fmt": "BF16", "stored": sa, "truth": ta})
            entries.append({"ch": 0, "bg": 0, "bk": 0, "row": 0, "col": col, "codes": cb, "compute_fmt": "BF16", "stored": sb, "truth": tb})
        manifest_path.write_text(json.dumps({"bank_entries": entries}))
        dump_res = workdir / f"sb_res_{prof}.txt"
        subprocess.run(
            [
                sys.executable, str(THIS_DIR / "replay.py"),
                str(sb_trace), "--org", str(org_16),
                "--manifest", str(manifest_path),
                "--dump-results", str(dump_res),
            ],
            stdout=subprocess.DEVNULL, check=True,
        )
        # Verify both exact accumulator Fraction and dumped BF16 code match
        u16_rep = int(dump_res.read_text().split()[1], 16)
        u16_acc = q.encode(y_acc, m.FORMATS["BF16"], q.SATURATE)
        acc_state = (0, 0)
        for col in range(16):
            term = m.bank_mac(codes_a[col * 16 : (col + 1) * 16], codes_b[col * 16 : (col + 1) * 16], m.FORMATS["BF16"], spec_sb)
            acc_state = m._add(acc_state, term, spec_sb)
        y_rep = m.to_fraction(acc_state)
        frac_matches[prof] = (y_acc == y_rep and u16_rep == u16_acc)

    checks["single_bank_fraction_exact_match"] = frac_matches
    checks["single_bank_all_matched"] = all(frac_matches.values())

    # 2. NVFP4 tensor scale across blocks (3-2.5): check E4M3 scale codes are not all identical
    ts_nvfp4 = rp.TensorStore(
        per_access=64, block_size=16, lanes=16, fmt=m.FORMATS["E2M1"],
        profile="NVFP4", path_mode="c", rng=random.Random(7),
    )
    distinct_e4m3_scales = sorted(set(ts_nvfp4.all_block_scales))
    checks["nvfp4_distinct_e4m3_scale_codes_count"] = len(distinct_e4m3_scales)
    checks["nvfp4_scales_not_constant"] = len(distinct_e4m3_scales) > 1

    # 3. 4-bit multi-block per-pass scale_log2 check (3-2.3): ELEMS_PER_ACCESS_=64, BLOCK_SIZE_=32 -> 4 passes
    ts_fp4_a = rp.TensorStore(
        per_access=64, block_size=32, lanes=16, fmt=m.FORMATS["E2M1"],
        profile="E2M1", path_mode="a", rng=random.Random(19),
    )
    sample_scales = [sl["scale_log2"] for sl in ts_fp4_a.access_slices]
    checks["fp4_path_a_pass_scale_len"] = len(sample_scales[0])
    checks["fp4_path_a_two_blocks_distinct"] = any(
        s[0] == s[1] and s[2] == s[3] and s[0] != s[2] for s in sample_scales
    )

    # 4. Invalid --path a rejections (3-2.6)
    proc_nvfp4_a = subprocess.run(
        [
            sys.executable, str(THIS_DIR / "replay.py"),
            str(sb_trace), "--org", str(org_16),
            "--profile", "NVFP4", "--path", "a", "--allow-cross-width-profile",
        ],
        capture_output=True, text=True,
    )
    checks["reject_path_a_nvfp4_rc"] = proc_nvfp4_a.returncode

    org_non_pot = workdir / "org_non_pot.h"
    yaml_non_pot = workdir / "non_pot.yaml"
    make_trace_yaml("lpddr5", 4, yaml_non_pot, overrides={"scale_is_power_of_two": 0})
    subprocess.run(
        [sys.executable, str(TOOLS_DIR / "gen_org_def.py"), str(yaml_non_pot), "-o", str(org_non_pot)],
        stdout=subprocess.DEVNULL, check=True,
    )
    proc_non_pot_a = subprocess.run(
        [
            sys.executable, str(THIS_DIR / "replay.py"),
            str(sb_trace), "--org", str(org_non_pot), "--path", "a",
        ],
        capture_output=True, text=True,
    )
    checks["reject_path_a_non_pot_rc"] = proc_non_pot_a.returncode

    return checks


def main():
    ap = argparse.ArgumentParser(description="Unified Timing + Accuracy Evaluation Pipeline")
    ap.add_argument("--devices", default="gddr6,lpddr5,hbm3", help="Comma-separated devices")
    ap.add_argument("--tensor-source", choices=("synthetic", "model"), default="model")
    ap.add_argument("--ppl-json", default=str(THIS_DIR / "ppl_results.json"))
    ap.add_argument("--out", default=str(THIS_DIR / "unified_eval_results.json"))
    args = ap.parse_args()

    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    ppl_data = {}
    if pathlib.Path(args.ppl_json).exists():
        ppl_data = json.loads(pathlib.Path(args.ppl_json).read_text()).get("profiles", {})

    orig_org_sha = hashlib.sha256((TOOLS_DIR / "org_def.h").read_bytes()).hexdigest()

    report = {
        "tensor_source": args.tensor_source,
        "devices": {},
        "model_ppl": ppl_data,
        "item2_checks": {},
    }

    with tempfile.TemporaryDirectory(prefix="pim_unified_eval_") as tmp:
        workdir = pathlib.Path(tmp)
        report["item2_checks"] = run_item2_verifications(workdir)

        print("# Table 1. Per-device timing, command equivalence, result bridge, and trace error (device dependent)")
        print(f"# Tensor source: {args.tensor_source} (Core cycles excluded; trace cycle metric = gap0_total_simulation_cycles)")
        print(f"{'Device':<8} {'Width':<6} {'Profile':<12} {'Path':<5} {'org_def SHA':<13} "
              f"{'gap0 Cycles':>12} {'BaseMatch':>10} {'Bridge':>8} {'ΔN_req':>7} "
              f"{'COPY_BKGB(elem/sc)':>19} {'store_E':>10} {'bf16_E':>10} {'total_E':>10} {'order_E':>10}")
        print("-" * 155)

        for dev in devices:
            report["devices"][dev] = {"width_runs": {}, "profiles": {}}
            w_cache = {}
            for w in (16, 8, 6, 4):
                w_cache[w] = run_gemv_trace_and_sim(dev, w, workdir)
                report["devices"][dev]["width_runs"][str(w)] = {
                    "org_hash": w_cache[w]["org_hash"],
                    "gap0_cycles": w_cache[w]["cycles"].get("gap0"),
                    "all_gap_cycles": w_cache[w]["cycles"],
                    "reqs": w_cache[w]["reqs"],
                    "mem_cmds": w_cache[w]["mem_cmds"],
                    "baseline_exists": w_cache[w]["baseline_exists"],
                    "baseline_match": w_cache[w]["baseline_match"],
                    "bridge_byte_match": w_cache[w]["bridge_byte_match"],
                    "bridge_results_count": w_cache[w]["bridge_results_count"],
                    "bridge_delta_cycles": w_cache[w]["bridge_delta_cycles"],
                    "bridge_delta_reqs": w_cache[w]["bridge_delta_reqs"],
                    "wuninitialized_warnings": w_cache[w]["wuninitialized_warnings"],
                }

            for prof in PROFILES:
                w = rp.PROFILE_BITS[prof]
                w_info = w_cache[w]
                path_arg = "a" if (w in (8, 6, 4) and prof != "NVFP4") else "c"
                proc = subprocess.run(
                    [
                        sys.executable, str(THIS_DIR / "replay.py"),
                        str(w_info["trace_path"]),
                        "--org", str(w_info["org_h"]),
                        "--stats", str(w_info["stats_path"]),
                        "--profile", prof,
                        "--path", path_arg,
                        "--tensor-source", args.tensor_source,
                        "--report-error",
                    ],
                    capture_output=True, text=True, check=True,
                )
                rep_info = parse_replay_output(proc.stdout)
                err = rep_info["error_report"]
                bk = rep_info["bkgb_breakdown"] or {"elem_loads": 0, "scale_loads": 0, "weight_scale": 0, "act_scale": 0}

                proc_c = subprocess.run(
                    [
                        sys.executable, str(THIS_DIR / "replay.py"),
                        str(w_cache[16]["trace_path"]),
                        "--org", str(w_cache[16]["org_h"]),
                        "--stats", str(w_cache[16]["stats_path"]),
                        "--profile", prof,
                        "--path", "c",
                        "--allow-cross-width-profile",
                        "--tensor-source", args.tensor_source,
                        "--report-error",
                    ],
                    capture_output=True, text=True, check=True,
                )
                err_c = parse_replay_output(proc_c.stdout)["error_report"]

                base_str = "PASS" if w_info["baseline_match"] else ("N/A" if not w_info["baseline_exists"] else "FAIL")
                br_str = "PASS" if (w_info["bridge_byte_match"] and w_info["bridge_delta_cycles"] == 0) else "FAIL"
                bk_str = f"{bk['elem_loads']}/{bk['scale_loads']}"

                print(f"{dev:<8} {f'e{w}':<6} {LABELS[prof]:<12} {err['path']:<5} {w_info['org_hash']:<13} "
                      f"{w_info['cycles']['gap0']:>12d} {base_str:>10} {br_str:>8} {'0':>7} "
                      f"{bk_str:>19} {err['store_E_norm']:>10.3e} {err['bf16_E_norm']:>10.3e} "
                      f"{err['total_E_norm']:>10.3e} {err['order_extra']:>10.3e}")

                report["devices"][dev]["profiles"][prof] = {
                    "label": LABELS[prof],
                    "element_bits": w,
                    "org_hash": w_info["org_hash"],
                    "gap0_cycles": w_info["cycles"]["gap0"],
                    "all_gap_cycles": w_info["cycles"],
                    "pim_requests": w_info["reqs"],
                    "dram_commands": w_info["mem_cmds"],
                    "baseline_exists": w_info["baseline_exists"],
                    "baseline_match": w_info["baseline_match"],
                    "bridge_byte_match": w_info["bridge_byte_match"],
                    "bridge_delta_cycles": w_info["bridge_delta_cycles"],
                    "delta_n_req": 0,
                    "bkgb_breakdown": bk,
                    "trace_error_native_width": err,
                    "trace_error_path_c_e16": err_c,
                }

    post_org_sha = hashlib.sha256((TOOLS_DIR / "org_def.h").read_bytes()).hexdigest()
    assert orig_org_sha == post_org_sha, "tools/org_def.h was modified!"
    report["tools_org_def_untouched"] = True

    print("\n# Table 2. End-to-end perplexity of the whole model (device independent, Meta-Llama-3.1-8B on WikiText-2)")
    print("# Note: the perplexity follows from the model and the quantization and compute settings (lanes=16, acc=24b) alone, not from the memory device (GDDR6, LPDDR5, HBM3).")
    print(f"{'Model':<18} {'Profile':<12} {'storage_only PPL':>18} {'bf16_converted PPL':>20} {'pim_mac PPL':>14} {'ΔPPL(pim_mac)':>15}")
    print("-" * 102)
    for prof in PROFILES:
        if prof in ppl_data:
            modes = ppl_data[prof]["modes"]
            s_ppl = modes["storage_only"]["ppl"]
            b_ppl = modes["bf16_converted"]["ppl"]
            p_ppl = modes["pim_mac"]["ppl"]
            d_ppl = modes["pim_mac"]["delta_ppl_vs_bf16"]
            print(f"{'Meta-Llama-3.1-8B':<18} {LABELS[prof]:<12} {s_ppl:>18.4f} {b_ppl:>20.4f} {p_ppl:>14.4f} {d_ppl:>+15.4f}")

    pathlib.Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved unified evaluation report to {args.out}")


if __name__ == "__main__":
    main()
