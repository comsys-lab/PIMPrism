#!/usr/bin/env python3
"""Export real LLM (Meta-Llama-3.1-8B `L31` Layer 0 `q_proj`) activation & weight tiles
into packed PIM format fixtures and verify 100% bit-exact agreement between:
  1. Python reference (`mx_codec.py` + `assumption_c.py` + `aim_mac.py`)
  2. Guest C conversion & address layout (`pim_trace_sim/tools/assumption_c.c` + `07_AssumptionC.c`)
"""
import os
import argparse
import ctypes as ct
from fractions import Fraction
import json
import math
import mmap
import pathlib
import struct
import subprocess
import sys

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import aim_mac as m
import assumption_c as ac
import mx_codec as q

SIM_ROOT = _HERE.parent.parent / "pim_trace_sim"
DATA_DIR = SIM_ROOT / "data"


def _bf16_u16_to_float(u16):
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def load_l31_tile(model_dir, dim=128, banks=16, token_row=42):
    """Read real Layer-0 RMSNorm activation vector [dim] and 16-bank q_proj weight tile [banks, dim]."""
    st_path = pathlib.Path(model_dir) / "model-00001-of-00004.safetensors"
    with open(st_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen

        def read_row(tname, r, count):
            info = hdr[tname]
            cols = info["shape"][-1]
            f.seek(base + info["data_offsets"][0] + (r * cols) * 2)
            raw = f.read(count * 2)
            return [_bf16_u16_to_float(u) for u in struct.unpack(f"<{count}H", raw)]

        ln_w = read_row("model.layers.0.input_layernorm.weight", 0, 4096)
        emb = read_row("model.embed_tokens.weight", token_row, 4096)
        ms = sum(v * v for v in emb) / 4096.0
        inv_rms = 1.0 / math.sqrt(ms + 1e-5)
        act_f64 = [emb[i] * inv_rms * ln_w[i] for i in range(dim)]
        act_frac = [Fraction(v) for v in act_f64]

        weight_banks_frac = []
        for b in range(banks):
            w_row = read_row("model.layers.0.self_attn.q_proj.weight", b, dim)
            weight_banks_frac.append([Fraction(v) for v in w_row])

    return act_frac, weight_banks_frac


def quantize_operand_for_c_source(vec_frac, profile, fixed_global_bits=None):
    """Quantize `vec_frac` into (codes, scales, global_bits, expected_bf16) matching CSource layout."""
    n = len(vec_frac)
    if profile == "INT8":
        peak = max((abs(v) for v in vec_frac), default=Fraction(0))
        if fixed_global_bits is not None:
            g_bits = fixed_global_bits
        else:
            g_bits = ac.ieee_bits(peak / Fraction(127), 24) if peak > 0 else 0x3F800000
            if g_bits == 0:
                g_bits = 0x3F800000
        g_val = Fraction(ac.fp32(g_bits))
        codes = []
        for v in vec_frac:
            scaled = v / g_val if g_val != 0 else Fraction(0)
            q_int = max(-128, min(127, ac._rne(scaled)))
            codes.append(q_int & 0xFF)
        scales = [127] * (n // 32)
        expected = [ac.convert_code("INT8", c, 127, g_bits) for c in codes]
        return codes, scales, g_bits, expected

    if profile == "NVFP4":
        g_bits, blocks = q.quantize_tensor_nvfp4(vec_frac)
        if fixed_global_bits is not None:
            g_bits = fixed_global_bits
        codes = [c for _, blk_c in blocks for c in blk_c]
        scales = [sc for sc, _ in blocks]
        expected = [
            ac.convert_code("NVFP4", codes[i], scales[i // 16], g_bits)
            for i in range(n)
        ]
        return codes, scales, g_bits, expected

    fmt = m.FORMATS["INT8" if profile == "MXINT8" else profile]
    codes, scales, expected = [], [], []
    for off in range(0, n, 32):
        sc_exp, blk_codes = q.quantize_block(vec_frac[off : off + 32], fmt)
        sc_biased = sc_exp + 127
        scales.append(sc_biased)
        codes.extend(blk_codes)
        expected.extend(ac.convert_code(profile, c, sc_biased, 0x3F800000) for c in blk_codes)
    return codes, scales, 0x3F800000, expected


def generate_real_tile_artifacts(model_dir, out_dir):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    act_frac, weight_banks_frac = load_l31_tile(model_dir, dim=128, banks=16)

    # Compute tensor-level scales over the full 16-bank weight tile (2,048 elements)
    all_w_frac = [v for b in weight_banks_frac for v in b]
    nv_act_g, _ = q.quantize_tensor_nvfp4(act_frac)
    nv_w_g, nv_w_all_blocks = q.quantize_tensor_nvfp4(all_w_frac)
    c_global = [nv_act_g, nv_w_g]

    int8_act_peak = max((abs(v) for v in act_frac), default=Fraction(0))
    int8_w_peak = max((abs(v) for v in all_w_frac), default=Fraction(0))
    int8_act_g = ac.ieee_bits(int8_act_peak / Fraction(127), 24) if int8_act_peak > 0 else 0x3F800000
    int8_w_g = ac.ieee_bits(int8_w_peak / Fraction(127), 24) if int8_w_peak > 0 else 0x3F800000

    rows = []
    expected = []
    bank_tiles = {}
    bf16_fmt = m.FORMATS["BF16"]
    act_raw_bf16 = [q.encode(v, bf16_fmt) for v in act_frac]

    bank0_truth = sum(a * b for a, b in zip(act_frac, weight_banks_frac[0]))
    bank0_spread = sum(abs(a * b) for a, b in zip(act_frac, weight_banks_frac[0]))

    for fmt_idx, name in enumerate(ac.PROFILES):
        # 07_AssumptionC.c shares a single 2-entry `c_global[2]` across NVFP4 and INT8
        fix_g0 = c_global[0] if name in ("NVFP4", "INT8") else 0x3F800000
        fix_g1 = c_global[1] if name in ("NVFP4", "INT8") else 0x3F800000

        a_codes_c, a_scales_c, _, a_exp_c = quantize_operand_for_c_source(act_frac, name, fixed_global_bits=fix_g0)
        if name == "NVFP4":
            b0_blocks = nv_w_all_blocks[0:8]
            w0_codes_c = [c for _, blk_c in b0_blocks for c in blk_c]
            w0_scales_c = [sc for sc, _ in b0_blocks]
            w0_exp_c = [ac.convert_code("NVFP4", w0_codes_c[i], w0_scales_c[i // 16], nv_w_g) for i in range(128)]
        else:
            w0_codes_c, w0_scales_c, _, w0_exp_c = quantize_operand_for_c_source(weight_banks_frac[0], name, fixed_global_bits=fix_g1)
        rows.append((a_codes_c, a_scales_c, fix_g0))
        rows.append((w0_codes_c, w0_scales_c, fix_g1))
        expected.append(a_exp_c)
        expected.append(w0_exp_c)

        tile_g0 = nv_act_g if name == "NVFP4" else (int8_act_g if name == "INT8" else 0x3F800000)
        tile_g1 = nv_w_g if name == "NVFP4" else (int8_w_g if name == "INT8" else 0x3F800000)
        a_codes, a_scales, _, a_exp = quantize_operand_for_c_source(act_frac, name, fixed_global_bits=tile_g0)

        b_codes_list, b_scales_list, b_exp_list, b_dots, b_l1_errs, b_l1_norms = [], [], [], [], [], []
        for b in range(16):
            if name == "NVFP4":
                b_blocks = nv_w_all_blocks[b * 8 : (b + 1) * 8]
                bc = [c for _, blk_c in b_blocks for c in blk_c]
                bs = [sc for sc, _ in b_blocks]
                be = [ac.convert_code("NVFP4", bc[i], bs[i // 16], nv_w_g) for i in range(128)]
            else:
                bc, bs, _, be = quantize_operand_for_c_source(weight_banks_frac[b], name, fixed_global_bits=tile_g1)
            b_codes_list.append(bc)
            b_scales_list.append(bs)
            b_exp_list.append(be)
            sig, exp = ac.bf16_dot(act_raw_bf16, be)
            b_dots.append(float(m.to_fraction((sig, exp))))
            for w_ref, code_bf16 in zip(weight_banks_frac[b], be):
                b_l1_errs.append(abs(float(m.decode(code_bf16, bf16_fmt)) - float(w_ref)))
                b_l1_norms.append(abs(float(w_ref)))

        dot0 = b_dots[0]
        bank0_err_spread = float(abs(Fraction(str(dot0)) - bank0_truth) / bank0_spread) if bank0_spread else 0.0
        bank0_err_rel = float(abs(Fraction(str(dot0)) - bank0_truth) / abs(bank0_truth)) if bank0_truth else 0.0

        bank_tiles[name] = {
            "act_raw_bf16": act_raw_bf16,
            "act_codes": a_codes,
            "act_scales": a_scales,
            "act_expected_bf16": a_exp,
            "weight_bank_codes": b_codes_list,
            "weight_bank_scales": b_scales_list,
            "weight_bank_expected_bf16": b_exp_list,
            "global_bits": [tile_g0, tile_g1],
            "bank_dots": b_dots,
            "bank0_truth": float(bank0_truth),
            "bank0_spread": float(bank0_spread),
            "bank0_err_spread": bank0_err_spread,
            "bank0_err_rel": bank0_err_rel,
            "weight_rel_l1_error": sum(b_l1_errs) / sum(b_l1_norms),
        }

    # Write c_fixture.h compatible header with real L31 Layer 0 q_proj tiles
    def array_3d(name, type_, values):
        return f"static const {type_} {name}[8][2][128] = {{\n" + ",\n".join(
            "{" + ",".join("{" + ",".join(str(v) for v in values[fmt * 2 + op]) + "}"
                            for op in range(2)) + "}" for fmt in range(8)) + "\n};\n"

    text = "/* Generated by emulation/pim_arith/export_model_tiles.py from real Meta-Llama-3.1-8B (L31) Layer 0 q_proj */\n"
    text += "static const uint16_t c_input_bf16[128] = {" + ",".join(str(v) for v in act_raw_bf16) + "};\n"
    text += array_3d("c_codes", "uint8_t", [r[0] for r in rows])
    text += array_3d("c_scales", "uint8_t", [r[1] + [0] * (128 - len(r[1])) for r in rows])
    text += array_3d("c_expected", "uint16_t", expected)
    text += f"static const uint32_t c_global[2] = {{0x{c_global[0]:08x}u, 0x{c_global[1]:08x}u}};\n"

    edges = []
    for fmt, name in enumerate(ac.PROFILES):
        width = 6 if fmt in (3, 4) else 4 if fmt in (5, 6) else 8
        tests = []
        for i in range(16):
            code = (0, 1, 1 << (width - 1), (1 << width) - 1)[i % 4]
            scale = (0, 1, 127, 254, 255)[i % 5]
            global_bits = 0x3F800000
            if fmt == 7:
                global_bits = (0x3F800000, 0x3EAAAAAB, 0x00000001, 0x7F7FFFFF, 0x3F808001)[i % 5]
            elif fmt == 6:
                scale = (0, 0x80, 0x7F, 0xFF, 0x7E, 1)[i % 6]
                global_bits = (0x3F800000, 0x80000000, 0x7F800000, 0x7FC12345, 0x00000001, 0x7F7FFFFF)[i // 3]
            tests.append((code, scale, global_bits, ac.convert_code(name, code, scale, global_bits)))
        edges.append(tests)

    text += "static const struct CEdge c_edges[8][16] = {\n" + ",\n".join(
        "{" + ",".join("{" + ",".join(str(v) for v in row) + "}" for row in tests) + "}"
        for tests in edges) + "\n};\n"

    hdr_path = out_dir / "c_fixture_model_L31.h"
    hdr_path.write_text(text, encoding="utf-8")

    json_path = out_dir / "real_tile_L31_q_proj.json"
    json_path.write_text(json.dumps({
        "model": "Meta-Llama-3.1-8B (L31)",
        "layer": "model.layers.0.self_attn.q_proj",
        "dim": 128,
        "banks": 16,
        "c_global": c_global,
        "profiles": bank_tiles,
    }, indent=2) + "\n", encoding="utf-8")

    # Also write compact binary pack (.bin) of all 8 formats x 16 banks
    bin_path = out_dir / "real_tile_L31_q_proj.bin"
    with open(bin_path, "wb") as bf:
        bf.write(b"PIMTILE1")
        bf.write(struct.pack("<II", 128, 16))
        for name in ac.PROFILES:
            pt = bank_tiles[name]
            bf.write(struct.pack("<II", pt["global_bits"][0], pt["global_bits"][1]))
            bf.write(bytes(pt["act_codes"]))
            bf.write(struct.pack("<128H", *pt["act_expected_bf16"]))
            for b in range(16):
                bf.write(bytes(pt["weight_bank_codes"][b]))
                bf.write(struct.pack("<128H", *pt["weight_bank_expected_bf16"][b]))

    return hdr_path, json_path, bin_path, bank_tiles


def verify_guest_c_conversion_on_real_tiles(bank_tiles, out_dir):
    """Run guest C `c_convert` (from `tools/assumption_c.c`) over all 16 banks of real L31 tiles."""
    sys.path.insert(0, str(SIM_ROOT / "tests"))
    import check_assumption_c as cac

    org_json = out_dir / "device_gddr6.json"
    org_h = out_dir / "org_def.h"
    cfg = SIM_ROOT / "src" / "AiMulator" / "configs" / "ndp_pim_gddr6_aim.yaml"
    subprocess.run(
        [sys.executable, str(SIM_ROOT / "tools" / "gen_org_def.py"),
         str(cfg), "-o", str(org_h), "--json", str(org_json)],
        check=True, capture_output=True, text=True,
    )
    org = json.loads(org_json.read_text())

    # Compile conversion.so against out_dir/org_def.h (via symlinked header & source dir)
    inc_dir = out_dir / "inc"
    inc_dir.mkdir(exist_ok=True)
    for f in (SIM_ROOT / "tools").glob("*.[ch]"):
        target = inc_dir / f.name
        if target.exists() or target.is_symlink():
            target.unlink()
        if f.name == "org_def.h":
            target.write_text(org_h.read_text())
        else:
            target.symlink_to(f)
    so_path = out_dir / "conversion.so"
    subprocess.run(
        ["gcc", "-O2", "-shared", "-fPIC", "-DTRACE_MODE=1", "-DPIM_SIM=0",
         f"-I{inc_dir}", str(inc_dir / "assumption_c.c"),
         str(inc_dir / "pim_function.c"), "-o", str(so_path), "-lm"],
        check=True,
    )
    # Also verify that 07_AssumptionC.c cross-compiles cleanly with riscv64-linux-gnu-gcc
    # against the real L31 model fixture (c_fixture_model_L31.h -> c_fixture.h)
    c_fix_link = inc_dir / "c_fixture.h"
    if c_fix_link.exists() or c_fix_link.is_symlink():
        c_fix_link.unlink()
    c_fix_link.write_text((out_dir / "c_fixture_model_L31.h").read_text(), encoding="utf-8")
    rv_bin = out_dir / "run_07_AssumptionC_model_L31_p0"
    subprocess.run(
        ["riscv64-linux-gnu-gcc", "-O2", "-Wall", "-static", "-DPIM_SIM=1", "-DTRACE_MODE=0",
         "-DC_PROFILE=0", "-DC_FAST_CONVERT=1", "-DC_COLWISE_CONVERT=1", "-DC_LUT_DECODE=1",
         f"-I{inc_dir}", str(inc_dir / "07_AssumptionC.c"), str(inc_dir / "assumption_c.c"),
         str(inc_dir / "pim_function.c"), str(inc_dir / "function.c"), str(inc_dir / "AiM_asm.c"),
         "-o", str(rv_bin), "-lm"],
        check=True,
    )
    lib = ct.CDLL(str(so_path.resolve()))
    lib.c_decode_bf16.argtypes = [ct.c_int, ct.c_uint, ct.c_uint, ct.c_float]
    lib.c_decode_bf16.restype = ct.c_uint16
    lib.c_source_alloc.argtypes = [ct.POINTER(cac.Manager), ct.POINTER(cac.Source), ct.c_int, ct.c_int, ct.c_int]
    lib.PIMmalloc.argtypes = [ct.POINTER(cac.Manager), ct.c_int, ct.c_int]
    lib.PIMmalloc.restype = ct.POINTER(cac.Buffer)
    lib.PIMfree.argtypes = [ct.POINTER(cac.Buffer)]
    lib.c_convert.argtypes = [ct.POINTER(cac.Manager), ct.POINTER(cac.Source), ct.POINTER(cac.Buffer)]
    lib.c_bf16_address.argtypes = [ct.POINTER(cac.Buffer), ct.c_int, ct.c_int]
    lib.c_bf16_address.restype = ct.c_uint64
    for name in ("c_element_address", "c_scale_address"):
        getattr(lib, name).argtypes = [ct.POINTER(cac.Source), ct.c_int, ct.c_int]
        getattr(lib, name).restype = ct.c_uint64

    bank_stride = 1 << org["field_starts"]["bank"]
    storage = mmap.mmap(-1, bank_stride * 16)
    anchor = ct.c_char.from_buffer(storage)
    memory_address = ct.addressof(anchor)
    manager = cac.Manager(memory_address, 0, 1, 0, None, 0)

    results = []
    for fmt_idx, name in enumerate(ac.PROFILES):
        pt = bank_tiles[name]
        length = 128
        manager.next_idx = 0

        # 1. Convert 16-bank real weight tile [16, 128]
        source = cac.Source()
        assert lib.c_source_alloc(ct.byref(manager), ct.byref(source), fmt_idx, length * 16, 0)
        dst = lib.PIMmalloc(ct.byref(manager), length * 16, 0)
        assert dst

        for bank in range(16):
            for row in range(source.rows):
                base = cac.address(org, bank, source.row + row)
                storage[base : base + 2048] = bytes(2048)
            b_codes = pt["weight_bank_codes"][bank]
            b_scales = pt["weight_bank_scales"][bank]
            blk_sz = 16 if fmt_idx == 6 else 32
            for i in range(length):
                code = b_codes[i]
                a = lib.c_element_address(ct.byref(source), bank, i)
                shift = (i % source.elements_per_column) * source.bits % 8
                storage[a] |= (code << shift) & 255
                if shift + source.bits > 8:
                    storage[a + 1] |= code >> (8 - shift)
                if source.blocks_per_column and i % blk_sz == 0:
                    sa = lib.c_scale_address(ct.byref(source), bank, i)
                    storage[sa] = b_scales[i // blk_sz]

        if source.metadata_row >= 0:
            a = cac.address(org, 0, source.metadata_row)
            storage[a : a + 4] = struct.pack("<I", pt["global_bits"][1])

        assert lib.c_convert(ct.byref(manager), ct.byref(source), dst)

        mismatches = 0
        total_checked = 0
        for bank in range(16):
            want_vec = pt["weight_bank_expected_bf16"][bank]
            for i in range(length):
                a = lib.c_bf16_address(dst, bank, i)
                got = int.from_bytes(storage[a : a + 2], "little")
                total_checked += 1
                if got != want_vec[i]:
                    mismatches += 1
        lib.PIMfree(dst)

        results.append({
            "profile": name,
            "elements_checked": total_checked,
            "bit_mismatches": mismatches,
            "weight_rel_l1_error": pt["weight_rel_l1_error"],
            "bank0_dot": pt["bank_dots"][0],
            "bank0_err_spread": pt["bank0_err_spread"],
            "bank0_err_rel": pt["bank0_err_rel"],
        })

    del anchor
    storage.close()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("PIMPRISM_MODEL_DIR"))
    ap.add_argument("--out-dir", default=str(DATA_DIR))
    args = ap.parse_args()

    hdr_path, json_path, bin_path, bank_tiles = generate_real_tile_artifacts(args.model_dir, args.out_dir)
    results = verify_guest_c_conversion_on_real_tiles(bank_tiles, pathlib.Path(args.out_dir))

    print(f"# Real LLM Tile Export & Guest C Conversion Verification (Meta-Llama-3.1-8B Layer 0 q_proj)")
    print(f"# Fixture Header : {hdr_path}")
    print(f"# Binary Tile    : {bin_path} ({bin_path.stat().st_size:,} bytes)")
    print(f"# JSON Metadata  : {json_path}")
    print(f"{'format':<12} {'elements':>14} {'rel L1 quant err':>20} {'bit mismatches':>14} {'Bank 0 dot product':>16} {'err vs reference (spread)':>24}")
    print("-" * 105)
    total_err = 0
    for r in results:
        total_err += r["bit_mismatches"]
        print(f"{r['profile']:<12} {r['elements_checked']:>14} {r['weight_rel_l1_error']:>20.3e} {r['bit_mismatches']:>14} {r['bank0_dot']:>16.6f} {r['bank0_err_spread']:>24.4e}")
    if total_err != 0:
        sys.exit(1)
    print("OK: all 8 profiles × 2,048 real L31 weight elements converted by guest C with 0 bit mismatches")


if __name__ == "__main__":
    main()
