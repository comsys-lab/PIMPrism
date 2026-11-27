#!/usr/bin/env python3
"""Replay the guest kernel's trace and compute with the same decomposition.

The simulator and this model have to agree on how the work was split,
or the accuracy figure belongs to a different computation than the timing figure.  The
decomposition is decided by the kernel, so this reads the kernel's trace and follows
it: the order of the commands, which column each one addresses, and when a result is
read out.

The trace carries addresses and no data, which is the right division -- the emulator
owns the data.  Operands are generated from a seed (or loaded from real LLM tensors or
an explicit manifest) so that a run is repeatable.

  usage: replay.py <guest-trace> [--org tools/org_def.h]
                   [--stats <simulator stats yaml>] [--seed N]
                   [--profile {BF16,MXINT8,E4M3,E5M2,E2M3,E3M2,E2M1,NVFP4}]
                   [--path {auto,c,a}] [--tensor-source {synthetic,model}]
                   [--af {abs,relu,identity}] [--allow-uninitialized-gb]
                   [--manifest <json>] [--dump-results <path>] [--report-error]
"""
import os
import argparse, json, math, pathlib, random, re, struct, sys
from fractions import Fraction

import aim_mac as m
import assumption_c as ac
import mx_codec as q

FIELDS = ["NUM_CH_BIT_", "NUM_RANK_BIT_", "NUM_BG_BIT_", "NUM_BANK_BIT_",
          "NUM_ROW_BIT_", "NUM_COL_BIT_", "NUM_OFFSET_BIT_"]
NAMES = ["ch", "rank", "bg", "bank", "row", "col", "byte"]

PROFILE_BITS = {
    "BF16": 16, "MXINT8": 8, "E4M3": 8, "E5M2": 8,
    "E2M3": 6, "E3M2": 6, "E2M1": 4, "NVFP4": 4,
}

# All 17 AiM ISA instructions mapped to their AiMulator statistics counter names
WANT_STATS = {
    "aim_rd_af": "RD_AF",
    "aim_mac_sbk": "MAC_SBK",
    "aim_af_sbk": "AF_SBK",
    "aim_copy_bkgb": "COPY_BKGB",
    "aim_copy_gbbk": "COPY_GBBK",
    "aim_rd_mac": "RD_MAC",
    "aim_wr_gb": "WR_GB",
    "aim_wr_mac": "WR_MAC",
    "aim_wr_bias": "WR_BIAS",
    "aim_mac_4bk_intra_bg": "MAC_4BK_INTRA_BG",
    "aim_af_4bk_intra_bg": "AF_4BK_INTRA_BG",
    "aim_ewmul": "EWMUL",
    "aim_ewadd": "EWADD",
    "aim_mac_abk": "MAC_ABK",
    "aim_af_abk": "AF_ABK",
    "aim_wr_aflut": "WR_AFLUT",
    "aim_wr_bk": "WR_BK",
}


def read_org(path):
    text = pathlib.Path(path).read_text()
    out = {}
    required = FIELDS + [
        "ELEMS_PER_ACCESS_", "ELEMENT_BITS_", "BLOCK_SIZE_",
        "EXPONENT_BITS_", "MANTISSA_BITS_", "OVERFLOW_MODE_",
        "ACC_MANTISSA_BITS_", "LANES_",
    ]
    optional = [
        "SCALE_BITS_", "SCALE_IN_ACCESS_", "SCALE_PLACEMENT_",
        "ACTIVATION_SCALE_FROM_HOST_", "SCALE_IS_POWER_OF_TWO_",
    ]
    for name in required:
        mo = re.search(rf"^#define {name} (\d+)$", text, re.M)
        if not mo:
            sys.exit(f"replay: {path} has no {name}")
        out[name] = int(mo.group(1))
    for name in optional:
        mo = re.search(rf"^#define {name} (\d+)$", text, re.M)
        out[name] = int(mo.group(1)) if mo else 0

    # Enforce the same scale configuration invariants as gen_org_def.py:148-155
    sb = out["SCALE_BITS_"]
    sia = out["SCALE_IN_ACCESS_"]
    sp = out["SCALE_PLACEMENT_"]
    bs = out["BLOCK_SIZE_"]
    if sb == 0 and sia != 0:
        sys.exit("replay: scale_in_access is set but scale_bits is 0")
    if sb > 0 and bs == 0:
        sys.exit("replay: scale_bits > 0 requires block_size > 0")
    if sb > 0 and sia == 0 and sp not in (2, 3):
        sys.exit("replay: separate scale needs placement 2 (column) or 3 (row)")
    if sb > 0 and sia != 0 and sp != 1:
        sys.exit("replay: in-access scale is placement 1")

    # Derive ELEM_COLS and MAC_PER_SCALE_ACCESS using def.h:63-104 formulas
    num_cols = 1 << out["NUM_COL_BIT_"]
    access_bits = (1 << out["NUM_OFFSET_BIT_"]) * 8
    elems_per_access = out["ELEMS_PER_ACCESS_"]
    blocks_per_access = (elems_per_access // bs) if bs > 0 else 1
    scales_per_access = (access_bits // sb) if (sb > 0 and not sia) else 0
    mac_per_scale_access = (scales_per_access // blocks_per_access) if scales_per_access > 0 else 0
    if sb > 0 and not sia and sp == 2:
        elem_cols = (num_cols * mac_per_scale_access) // (mac_per_scale_access + 1)
    else:
        elem_cols = num_cols

    out["NUM_COLS_"] = num_cols
    out["BLOCKS_PER_ACCESS_"] = blocks_per_access
    out["SCALES_PER_ACCESS_"] = scales_per_access
    out["MAC_PER_SCALE_ACCESS_"] = mac_per_scale_access
    out["ELEM_COLS_"] = elem_cols
    return out


def split_addr(offset, org):
    pos = sum(org[k] for k in FIELDS)
    out = {}
    for k, name in zip(FIELDS, NAMES):
        pos -= org[k]
        out[name] = (offset >> pos) & ((1 << org[k]) - 1) if org[k] else 0
    return out


def random_codes(n, fmt, rng):
    """Element codes that decode to finite values."""
    codes = []
    while len(codes) < n:
        c = rng.randrange(1 << fmt.width)
        if isinstance(m.decode(c, fmt), str):
            continue
        codes.append(c)
    return codes


class ModelTensorStream:
    """Provides deterministic slices of real Meta-Llama-3.1-8B (L31) Layer-0 activations & weights."""
    def __init__(self, model_dir):
        st_path = pathlib.Path(model_dir) / "model-00001-of-00004.safetensors"
        with open(st_path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            base = 8 + hlen

            def read_rows(tname, n_rows, row_len):
                info = hdr[tname]
                cols = info["shape"][-1]
                f.seek(base + info["data_offsets"][0])
                raw = f.read(n_rows * cols * 2)
                u16s = struct.unpack(f"<{n_rows * cols}H", raw)
                out = []
                for r in range(n_rows):
                    row_u16 = u16s[r * cols : r * cols + row_len]
                    out.append([
                        struct.unpack("<f", struct.pack("<I", (u & 0xFFFF) << 16))[0]
                        for u in row_u16
                    ])
                return out

            ln_w = read_rows("model.layers.0.input_layernorm.weight", 1, 4096)[0]
            embs = read_rows("model.embed_tokens.weight", 24, 4096)
            self.acts = []
            for emb in embs[16:]:
                ms = sum(v * v for v in emb) / 4096.0
                inv_rms = 1.0 / math.sqrt(ms + 1e-5)
                self.acts.append([Fraction(emb[i] * inv_rms * ln_w[i]) for i in range(512)])
            w_rows = read_rows("model.layers.0.self_attn.q_proj.weight", 8, 512)
            self.weights = [[Fraction(v) for v in r] for r in w_rows]
            self.act_cursor = 0
            self.w_cursor = 0

    def next_act(self, n):
        out = []
        while len(out) < n:
            row = self.acts[(self.act_cursor // 512) % len(self.acts)]
            off = self.act_cursor % 512
            take = min(n - len(out), 512 - off)
            out.extend(row[off : off + take])
            self.act_cursor += take
        return out

    def next_weight(self, n):
        out = []
        while len(out) < n:
            row = self.weights[(self.w_cursor // 512) % len(self.weights)]
            off = self.w_cursor % 512
            take = min(n - len(out), 512 - off)
            out.extend(row[off : off + take])
            self.w_cursor += take
        return out


def make_operand_from_truth(truth, fmt, profile, path_mode, block_size=32, lanes=16,
                            nvfp4_global_bits=None):
    """Quantize a raw rational slice `truth` of length `n` according to `profile` and `path_mode`.

    Shared between `replay.py` and `accuracy.py` so single-bank dot products match to the exact Fraction.
    In Path A (`path_mode == 'a'`), `scale_log2` is a per-pass list of length `len(truth) // lanes`,
    where pass `p` receives the scale exponent of block `(p * lanes) // block_size`.
    """
    bf16 = m.FORMATS["BF16"]
    n = len(truth)
    if profile == "BF16":
        codes = [q.encode(v, bf16) for v in truth]
        stored = [m.decode(c, bf16) for c in codes]
        return {
            "codes": codes,
            "compute_fmt": bf16,
            "scale_log2": None,
            "truth": list(truth),
            "stored": stored,
            "block_scales": [],
        }

    if profile == "NVFP4":
        if nvfp4_global_bits is None:
            g_bits, blocks = q.quantize_tensor_nvfp4(truth)
        else:
            # Quantize blocks against pre-computed tensor-wide global_bits
            g_bits = nvfp4_global_bits
            e4m3, e2m1 = m.FORMATS["E4M3"], m.FORMATS["E2M1"]
            e4m3_max = q.max_normal(e4m3)
            e2m1_max = q.max_normal(e2m1)
            tensor_scale = Fraction(ac.fp32(g_bits))
            blocks = []
            for off in range(0, n, q.NVFP4_BLOCK):
                chunk = truth[off : off + q.NVFP4_BLOCK]
                bmax = max((abs(v) for v in chunk), default=Fraction(0))
                if bmax == 0 or tensor_scale == 0:
                    blocks.append((0, [0] * len(chunk)))
                    continue
                target = min(bmax / (tensor_scale * e2m1_max), e4m3_max)
                sc = q.encode(target, e4m3, q.SATURATE)
                s_dec = m.decode(sc, e4m3)
                eff = tensor_scale * s_dec
                if eff == 0:
                    blocks.append((sc, [0] * len(chunk)))
                else:
                    blocks.append((sc, [q.encode(v / eff, e2m1, q.SATURATE) for v in chunk]))
        codes = [ac.convert_code("NVFP4", c, sc, g_bits) for sc, cs in blocks for c in cs]
        stored = q.dequantize_tensor_nvfp4(g_bits, blocks)
        return {
            "codes": codes,
            "compute_fmt": bf16,
            "scale_log2": None,
            "truth": list(truth),
            "stored": stored,
            "block_scales": [sc for sc, _ in blocks],
            "nvfp4_global_bits": g_bits,
        }

    elem_fmt = m.FORMATS["INT8" if profile == "MXINT8" else profile]
    blk = block_size if block_size > 0 else 32
    if path_mode == "c":
        codes, stored, b_scales = [], [], []
        for off in range(0, n, blk):
            sc_exp, blk_codes = q.quantize_block(truth[off : off + blk], elem_fmt)
            codes.extend(ac.convert_code(profile, c, sc_exp + 127) for c in blk_codes)
            stored.extend(q.dequantize_block(sc_exp, blk_codes, elem_fmt))
            b_scales.append(sc_exp)
        return {
            "codes": codes,
            "compute_fmt": bf16,
            "scale_log2": None,
            "truth": list(truth),
            "stored": stored,
            "block_scales": b_scales,
        }
    else:
        # Path A: hardware block scale shift at accumulator input, per-pass scale_log2 list
        codes, stored, b_scales = [], [], []
        for off in range(0, n, blk):
            sc_exp, blk_codes = q.quantize_block(truth[off : off + blk], elem_fmt)
            codes.extend(blk_codes)
            stored.extend(q.dequantize_block(sc_exp, blk_codes, elem_fmt))
            b_scales.append(sc_exp)
        n_passes = max(1, n // lanes)
        pass_scales = [b_scales[min(len(b_scales) - 1, (p * lanes) // blk)] for p in range(n_passes)]
        return {
            "codes": codes,
            "compute_fmt": elem_fmt,
            "scale_log2": pass_scales,
            "truth": list(truth),
            "stored": stored,
            "block_scales": b_scales,
        }


class TensorStore:
    """Contiguous pre-quantized tensor store indexed by element offset.

    Ensures that:
      1. One physical bank address `(ch, bg, bk, row, col)` maps to a single deterministic value.
      2. When `BLOCK_SIZE_ > ELEMS_PER_ACCESS_`, adjacent columns share the same block scale.
      3. When `ELEMS_PER_ACCESS_ > BLOCK_SIZE_`, one column access spans multiple blocks and
         carries distinct block scales per pass.
      4. For NVFP4, the FP32 tensor scale `global_bits` is computed ONCE across the entire
         tensor store rather than per column access.
    """
    def __init__(self, per_access, block_size, lanes, fmt, profile, path_mode, rng,
                 model_stream=None, n_Forced_blocks=64):
        self.per_access = per_access
        self.block_size = block_size if block_size > 0 else 32
        self.lanes = lanes
        self.fmt = fmt
        self.profile = profile
        self.path_mode = path_mode
        self.rng = rng

        chunk_unit = max(self.per_access, self.block_size, q.NVFP4_BLOCK)
        self.total_elems = chunk_unit * n_Forced_blocks

        if not profile and path_mode == "raw":
            self.raw_chunks = []
            for _ in range(self.total_elems // per_access):
                codes = random_codes(per_access, fmt, rng)
                dec = [m.decode(c, fmt) for c in codes]
                self.raw_chunks.append({
                    "codes": codes,
                    "compute_fmt": fmt,
                    "scale_log2": None,
                    "truth": dec,
                    "stored": dec,
                    "block_scales": [],
                })
            self.nvfp4_global_bits = None
            self.all_block_scales = []
            return

        if model_stream is not None:
            half = self.total_elems // 2
            truth_all = model_stream.next_act(half) + model_stream.next_weight(self.total_elems - half)
        else:
            truth_all = [
                Fraction(rng.randrange(-10**4, 10**4), rng.randrange(1, 10**3))
                for _ in range(self.total_elems)
            ]

        self.nvfp4_global_bits = None
        if profile == "NVFP4":
            self.nvfp4_global_bits, full_blocks = q.quantize_tensor_nvfp4(truth_all)
            self.all_block_scales = [sc for sc, _ in full_blocks]
        else:
            self.all_block_scales = []

        # Quantize over contiguous macro-windows of size max(per_access, block_size)
        # so block boundaries are respected even when block_size > per_access.
        macro = max(self.per_access, self.block_size)
        self.access_slices = []
        for m_off in range(0, self.total_elems, macro):
            m_truth = truth_all[m_off : m_off + macro]
            m_op = make_operand_from_truth(
                m_truth, fmt, profile, path_mode,
                block_size=self.block_size, lanes=self.lanes,
                nvfp4_global_bits=self.nvfp4_global_bits,
            )
            if profile != "NVFP4":
                self.all_block_scales.extend(m_op["block_scales"])
            # Split macro-window into column-access slices of length `per_access`
            n_sub = macro // self.per_access
            n_passes = max(1, self.per_access // self.lanes)
            for s in range(n_sub):
                s0 = s * self.per_access
                s1 = s0 + self.per_access
                if m_op["scale_log2"] is not None:
                    p0 = s * n_passes
                    sub_scales = m_op["scale_log2"][p0 : p0 + n_passes]
                else:
                    sub_scales = None
                b_per_sub = max(1, self.per_access // self.block_size)
                b0 = (s * self.per_access) // self.block_size
                sub_bscales = m_op["block_scales"][b0 : b0 + b_per_sub]
                self.access_slices.append({
                    "codes": m_op["codes"][s0:s1],
                    "compute_fmt": m_op["compute_fmt"],
                    "scale_log2": sub_scales,
                    "truth": m_op["truth"][s0:s1],
                    "stored": m_op["stored"][s0:s1],
                    "block_scales": sub_bscales,
                })

    def get_slice_for_addr(self, ch, bg, bk, row, col, elem_cols):
        if not self.profile and self.path_mode == "raw":
            idx = ((row * elem_cols + (col % max(1, elem_cols))) + bk * 17 + bg * 67 + ch * 257) % len(self.raw_chunks)
            return self.raw_chunks[idx]
        # Contiguous column index along a row so consecutive columns share macro-blocks
        linear_col = row * max(1, elem_cols) + (col % max(1, elem_cols))
        bank_id = (ch * 16) + (bg * 4) + bk
        idx = (bank_id * 16 + linear_col) % len(self.access_slices)
        return self.access_slices[idx]


def apply_af(val, fmt, af_mode):
    if af_mode == "abs":
        y = abs(val)
    elif af_mode == "relu":
        y = val if val > 0 else Fraction(0)
    else:
        y = val
    return q.encode(y, fmt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--org", default="../../pim_trace_sim/tools/org_def.h")
    ap.add_argument("--stats")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--profile", choices=("BF16", "MXINT8", "E4M3", "E5M2", "E2M3", "E3M2", "E2M1", "NVFP4"),
                    default=None, help="Quantization format profile for scale-aware trace replay")
    ap.add_argument("--path", choices=("auto", "c", "a"), default="auto",
                    help="Scale handling path: 'c' (PNM BF16 conversion) or 'a' (in-AiM exponent shift)")
    ap.add_argument("--allow-cross-width-profile", action="store_true",
                    help="Allow --profile whose element bitwidth differs from ELEMENT_BITS_ in org_def.h (for Path C host-converted traces)")
    ap.add_argument("--tensor-source", choices=("synthetic", "model"), default="synthetic")
    ap.add_argument("--model-dir", default=os.environ.get("PIMPRISM_MODEL_DIR"))
    ap.add_argument("--af", choices=("abs", "relu", "identity"), default="abs",
                    help="Activation function approximation for AF_* instructions (LUT contents are not modeled)")
    ap.add_argument("--allow-uninitialized-gb", action="store_true",
                    help="Auto-initialize global buffer if MAC executes before COPY_BKGB/WR_GB (needed only for 05_InstCheck)")
    ap.add_argument("--manifest", default=None,
                    help="JSON manifest mapping bank addresses to exact operand arrays for 0-error cross-verification")
    ap.add_argument("--dump-results", default=None,
                    help="Write 1:1 RD_MAC sequence index and BF16 hex code to file for guest bridge verification")
    ap.add_argument("--report-error", action="store_true",
                    help="Report normalized error E_norm (storage, BF16 conversion, PIM compute order) over trace")
    args = ap.parse_args()

    org = read_org(args.org)
    fmt = m.from_fields(org["EXPONENT_BITS_"], org["MANTISSA_BITS_"])
    if fmt.width != org["ELEMENT_BITS_"]:
        sys.exit(f"replay: {args.org} says elements are {org['ELEMENT_BITS_']} bits "
                 f"wide but its field widths add up to {fmt.width}")
    spec = m.UnitSpec(lanes=org["LANES_"],
                      acc_mantissa_bits=org["ACC_MANTISSA_BITS_"])
    per_access = org["ELEMS_PER_ACCESS_"]
    block_size = org["BLOCK_SIZE_"]
    elem_cols = org["ELEM_COLS_"]
    rng = random.Random(args.seed)

    # Fanout verification against trace_to_packet.py:32-37 (R4-6 / 4-2.6)
    n_bg, n_bk = 1 << org["NUM_BG_BIT_"], 1 << org["NUM_BANK_BIT_"]
    if n_bg * n_bk != 16:
        sys.exit(f"replay: n_bg * n_bk is {n_bg * n_bk}, expected 16 to match trace_to_packet.py ABK fanout")

    # Determine profile & scale path, validating width and power-of-two scale invariants (2-2.4, 2-2.5)
    derived_profile = "MXINT8" if fmt.name == "INT8" else fmt.name
    profile = args.profile
    if profile is not None:
        want_bits = PROFILE_BITS[profile]
        if want_bits != org["ELEMENT_BITS_"] and not args.allow_cross_width_profile:
            sys.exit(
                f"replay: --profile {profile} ({want_bits} bits) conflicts with "
                f"ELEMENT_BITS_={org['ELEMENT_BITS_']} in {args.org} "
                f"(pass --allow-cross-width-profile only for host-converted Path C traces)"
            )

    if args.path == "auto":
        if profile is not None:
            path_mode = "a" if (org["SCALE_BITS_"] > 0 and org["SCALE_IS_POWER_OF_TWO_"] and profile != "NVFP4") else "c"
        elif org["SCALE_BITS_"] > 0:
            profile = derived_profile
            path_mode = "a" if org["SCALE_IS_POWER_OF_TWO_"] else "c"
        elif args.report_error:
            profile = derived_profile
            path_mode = "c"
        else:
            path_mode = "raw"
    else:
        path_mode = args.path
        if profile is None:
            profile = derived_profile

    if path_mode == "a":
        if profile == "NVFP4" or org["SCALE_IS_POWER_OF_TWO_"] == 0:
            sys.exit(
                "replay: --path a requires a power-of-two shared scale (SCALE_IS_POWER_OF_TWO_=1); "
                "NVFP4 has two scales, neither a power of two (an E4M3 float per 16-element block and "
                "a binary32 float per tensor), so bank_mac's scale_log2 shift cannot carry it "
                "(mx_codec.py:145-150)."
            )
        if block_size <= 0 or (block_size % spec.lanes) != 0:
            sys.exit(
                f"replay: --path a requires BLOCK_SIZE_ ({block_size}) to be a positive multiple "
                f"of LANES_ ({spec.lanes})"
            )

    model_stream = ModelTensorStream(args.model_dir) if args.tensor_source == "model" else None
    t_store = TensorStore(
        per_access=per_access,
        block_size=block_size if block_size > 0 else 32,
        lanes=spec.lanes,
        fmt=fmt,
        profile=profile,
        path_mode=path_mode,
        rng=rng,
        model_stream=model_stream,
    )

    # Single unified bank storage (2-2.2, 4-2.3)
    bank_store = {}
    if args.manifest:
        m_data = json.loads(pathlib.Path(args.manifest).read_text())
        for entry in m_data.get("bank_entries", []):
            k = (entry["ch"], entry["bg"], entry["bk"], entry["row"], entry["col"])
            if "codes" in entry:
                c_fmt = m.FORMATS[entry.get("compute_fmt", fmt.name)]
                dec = [m.decode(c, c_fmt) for c in entry["codes"]]
                bank_store[k] = {
                    "codes": entry["codes"],
                    "compute_fmt": c_fmt,
                    "scale_log2": entry.get("scale_log2"),
                    "truth": [Fraction(x) for x in entry.get("truth", dec)],
                    "stored": [Fraction(x) for x in entry.get("stored", dec)],
                    "block_scales": entry.get("block_scales", []),
                }
            else:
                truth_vals = [Fraction(x) for x in entry["truth"]]
                bank_store[k] = make_operand_from_truth(
                    truth_vals, fmt, profile or derived_profile,
                    path_mode if path_mode != "raw" else "c",
                    block_size=block_size if block_size > 0 else 32,
                    lanes=spec.lanes,
                )

    def get_bank_op(key):
        if key not in bank_store:
            ch, bg, bk, row, col = key
            bank_store[key] = t_store.get_slice_for_addr(ch, bg, bk, row, col, elem_cols)
        return bank_store[key]

    gb_by_ch = {}         # (ch, col) -> operand dict
    gb_last_op = {}       # ch -> most recently loaded element operand dict
    scale_reg = {}        # ch -> {"weight_scale_loads": int, "act_scale_loads": int, "last_scale_col": int}
    last_bkgb_addr = {}   # ch -> (row, col) of previous COPY_BKGB before any MAC
    acc = {}              # (ch, bg, bk) -> (man, exp)
    acc_ref = {}          # (ch, bg, bk) -> {"truth": F, "stored": F, "rounded": F, "spread": F}
    af_reg = {}
    aflut = {}
    warned_no_aflut = False
    used_auto_gb = False
    results = []
    error_records = []
    counts = {}
    elem_bkgb_count = 0
    weight_scale_bkgb_count = 0
    act_scale_bkgb_count = 0

    pair_cache = {}

    def is_scale_copy_bkgb(ch, row, col):
        """Distinguish scale COPY_BKGB from element COPY_BKGB (2-2.3, R2-2)."""
        if org["SCALE_BITS_"] == 0 or org["SCALE_IN_ACCESS_"] != 0:
            return None
        # Placement 2: weight scale columns are placed at col >= ELEM_COLS
        if org["SCALE_PLACEMENT_"] == 2 and col >= elem_cols:
            return "weight"
        # Placement 3: weight scales are placed in dedicated scale rows (row >= 2 in 02_GEMV)
        if org["SCALE_PLACEMENT_"] == 3 and row >= 2:
            return "weight"
        # Activation scale load in load_input_to_pim when ACTIVATION_SCALE_FROM_HOST_ == 0:
        # After copying element columns 0 .. columns-1 of `row`, load_input_to_pim issues
        # COPY_BKGB on the same `row` resetting `col` back to 0..scale_accesses-1 before any MAC.
        if org["ACTIVATION_SCALE_FROM_HOST_"] == 0 and ch in last_bkgb_addr:
            prev_row, prev_col = last_bkgb_addr[ch]
            if prev_row == row and col <= prev_col:
                return "act"
        return None

    def mac_one_bank(ch, bg, bk, row, col):
        nonlocal used_auto_gb
        gb_op = gb_by_ch.get((ch, col)) or gb_last_op.get(ch)
        if gb_op is None:
            if not args.allow_uninitialized_gb:
                sys.exit(
                    f"replay: MAC executed on channel {ch} before global buffer was initialized "
                    f"(pass --allow-uninitialized-gb only for instruction-check traces like 05_InstCheck)"
                )
            used_auto_gb = True
            gb_op = get_bank_op((ch, 0, 0, row, col))
            gb_by_ch[(ch, col)] = gb_op
            gb_last_op[ch] = gb_op

        wkey = (ch, bg, bk, row, col)
        w_op = get_bank_op(wkey)
        pkey = (id(gb_op), id(w_op))
        cached = pair_cache.get(pkey)
        if cached is None:
            c_fmt = gb_op["compute_fmt"]
            sc_log2 = None
            if gb_op["scale_log2"] is not None or w_op["scale_log2"] is not None:
                n_passes = max(1, per_access // spec.lanes)
                g_sc = gb_op["scale_log2"] or [0] * n_passes
                w_sc = w_op["scale_log2"] or [0] * n_passes
                sc_log2 = [g_sc[p] + w_sc[p] for p in range(n_passes)]
            term = m.bank_mac(gb_op["codes"], w_op["codes"], c_fmt, spec, scale_log2=sc_log2)
            if args.report_error:
                t_dot = sum(x * y for x, y in zip(gb_op["truth"], w_op["truth"]))
                s_dot = sum(x * y for x, y in zip(gb_op["stored"], w_op["stored"]))
                if sc_log2 is not None:
                    # Path A: each pass p scales its `lanes` products by 2**sc_log2[p]
                    r_dot = Fraction(0)
                    for p, s_exp in enumerate(sc_log2):
                        i0, i1 = p * spec.lanes, (p + 1) * spec.lanes
                        r_dot += m.exact_dot(gb_op["codes"][i0:i1], w_op["codes"][i0:i1], c_fmt) * (Fraction(2) ** s_exp)
                else:
                    r_dot = m.exact_dot(gb_op["codes"], w_op["codes"], c_fmt)
                sp_dot = sum(abs(x * y) for x, y in zip(gb_op["truth"], w_op["truth"]))
                cached = (term, t_dot, s_dot, r_dot, sp_dot)
            else:
                cached = (term, None, None, None, None)
            pair_cache[pkey] = cached
        else:
            term = cached[0]

        akey = (ch, bg, bk)
        acc[akey] = m._add(acc.get(akey, (0, 0)), term, spec)

        if args.report_error:
            ref = acc_ref.setdefault(akey, {
                "truth": Fraction(0),
                "stored": Fraction(0),
                "rounded": Fraction(0),
                "spread": Fraction(0),
            })
            ref["truth"] += cached[1]
            ref["stored"] += cached[2]
            ref["rounded"] += cached[3]
            ref["spread"] += cached[4]

    for raw in pathlib.Path(args.trace).read_text().splitlines():
        parts = raw.split()
        if len(parts) != 2 or not parts[0].startswith("aim_"):
            continue
        op, f = parts[0], split_addr(int(parts[1], 16), org)
        counts[op] = counts.get(op, 0) + 1
        ch, bg, bk, row, col = f["ch"], f["bg"], f["bank"], f["row"], f["col"]
        key = (ch, bg, bk, row, col)

        if op == "aim_copy_bkgb":
            sc_kind = is_scale_copy_bkgb(ch, row, col)
            sreg = scale_reg.setdefault(ch, {"weight": 0, "act": 0, "last_col": None})
            if sc_kind == "weight":
                weight_scale_bkgb_count += 1
                sreg["weight"] += 1
                sreg["last_col"] = col
            elif sc_kind == "act":
                act_scale_bkgb_count += 1
                sreg["act"] += 1
            else:
                elem_bkgb_count += 1
                op_val = get_bank_op(key)
                gb_by_ch[(ch, col)] = op_val
                gb_last_op[ch] = op_val
                last_bkgb_addr[ch] = (row, col)
        elif op == "aim_copy_gbbk":
            last_bkgb_addr.pop(ch, None)
            op_val = gb_by_ch.get((ch, col)) or gb_last_op.get(ch)
            if op_val is not None:
                bank_store[key] = op_val
        elif op == "aim_wr_gb":
            # Host write to global buffer (either element vector or host activation scale in option 4)
            if org["SCALE_BITS_"] > 0 and not org["SCALE_IN_ACCESS_"] and org["ACTIVATION_SCALE_FROM_HOST_"] and ch in gb_last_op:
                sreg = scale_reg.setdefault(ch, {"weight": 0, "act": 0, "last_col": None})
                sreg["act"] += 1
            else:
                op_val = get_bank_op(key)
                gb_by_ch[(ch, col)] = op_val
                gb_last_op[ch] = op_val
        elif op == "aim_wr_bk":
            bank_store[key] = get_bank_op(key)
        elif op == "aim_wr_bias":
            bias_op = get_bank_op(key)
            c_fmt = bias_op["compute_fmt"]
            idx = 0
            for bgi in range(n_bg):
                for bki in range(n_bk):
                    code = bias_op["codes"][idx % len(bias_op["codes"])]
                    s, man, exp = m._split(code, c_fmt)
                    acc[(ch, bgi, bki)] = (-man if s else man, exp)
                    if args.report_error:
                        val = m.decode(code, c_fmt)
                        acc_ref[(ch, bgi, bki)] = {
                            "truth": bias_op["truth"][idx % len(bias_op["truth"])],
                            "stored": bias_op["stored"][idx % len(bias_op["stored"])],
                            "rounded": val,
                            "spread": abs(bias_op["truth"][idx % len(bias_op["truth"])]),
                        }
                    idx += 1
        elif op == "aim_wr_mac":
            bias_op = get_bank_op(key)
            c_fmt = bias_op["compute_fmt"]
            code = bias_op["codes"][0]
            s, man, exp = m._split(code, c_fmt)
            acc[(ch, bg, bk)] = (-man if s else man, exp)
            if args.report_error:
                val = m.decode(code, c_fmt)
                acc_ref[(ch, bg, bk)] = {
                    "truth": bias_op["truth"][0],
                    "stored": bias_op["stored"][0],
                    "rounded": val,
                    "spread": abs(bias_op["truth"][0]),
                }
        elif op == "aim_wr_aflut":
            aflut[ch] = True
        elif op == "aim_mac_sbk":
            last_bkgb_addr.pop(ch, None)
            mac_one_bank(ch, bg, bk, row, col)
        elif op == "aim_mac_4bk_intra_bg":
            if n_bk != 4:
                sys.exit(f"replay: aim_mac_4bk_intra_bg requires 4 banks per BG, got {n_bk}")
            last_bkgb_addr.pop(ch, None)
            for bki in range(n_bk):
                mac_one_bank(ch, bg, bki, row, col)
        elif op == "aim_mac_abk":
            last_bkgb_addr.pop(ch, None)
            for bgi in range(n_bg):
                for bki in range(n_bk):
                    mac_one_bank(ch, bgi, bki, row, col)
        elif op in ("aim_af_sbk", "aim_af_4bk_intra_bg", "aim_af_abk"):
            if not aflut.get(ch) and not warned_no_aflut:
                print(f"replay: warning: {op} executed on ch {ch} before aim_wr_aflut "
                      f"(using --af={args.af}; LUT contents are not modeled)")
                warned_no_aflut = True
            if op == "aim_af_sbk":
                targets = [(bg, bk)]
            elif op == "aim_af_4bk_intra_bg":
                if n_bk != 4:
                    sys.exit(f"replay: aim_af_4bk_intra_bg requires 4 banks per BG, got {n_bk}")
                targets = [(bg, bki) for bki in range(n_bk)]
            else:
                targets = [(bgi, bki) for bgi in range(n_bg) for bki in range(n_bk)]
            for bgi, bki in targets:
                val = m.to_fraction(acc.get((ch, bgi, bki), (0, 0)))
                af_reg[(ch, bgi, bki)] = apply_af(val, fmt, args.af)
        elif op == "aim_ewadd":
            # Convention (the same one distance.py pim_pool follows):
            # Fan-in across the n_bk banks of (ch, bg) at (row, col), one rounding per command,
            # result stored into bank 0 of that bank group in the unified bank_store.
            bank_ops = [get_bank_op((ch, bg, bki, row, col)) for bki in range(n_bk)]
            c_fmt = bank_ops[0]["compute_fmt"]
            summed_codes, summed_vals, summed_truth = [], [], []
            for i in range(per_access):
                tot = sum((m.decode(bop["codes"][i], c_fmt) for bop in bank_ops), Fraction(0))
                t_tot = sum((bop["truth"][i] for bop in bank_ops), Fraction(0))
                code = q.encode(tot, c_fmt)
                summed_codes.append(code)
                summed_vals.append(m.decode(code, c_fmt))
                summed_truth.append(t_tot)
            bank_store[(ch, bg, 0, row, col)] = {
                "codes": summed_codes,
                "compute_fmt": c_fmt,
                "scale_log2": None,
                "truth": summed_truth,
                "stored": summed_vals,
                "block_scales": [],
            }
        elif op == "aim_ewmul":
            # Convention: elementwise product of bank 0 and bank 1 in (ch, bg) at (row, col),
            # one rounding per command, result stored into bank 0 of that bank group.
            bank_ops = [get_bank_op((ch, bg, bki, row, col)) for bki in range(n_bk)]
            c_fmt = bank_ops[0]["compute_fmt"]
            prod_codes, prod_vals, prod_truth = [], [], []
            for i in range(per_access):
                prod = m.decode(bank_ops[0]["codes"][i], c_fmt) * m.decode(bank_ops[1]["codes"][i], c_fmt)
                t_prod = bank_ops[0]["truth"][i] * bank_ops[1]["truth"][i]
                code = q.encode(prod, c_fmt)
                prod_codes.append(code)
                prod_vals.append(m.decode(code, c_fmt))
                prod_truth.append(t_prod)
            bank_store[(ch, bg, 0, row, col)] = {
                "codes": prod_codes,
                "compute_fmt": c_fmt,
                "scale_log2": None,
                "truth": prod_truth,
                "stored": prod_vals,
                "block_scales": [],
            }
        elif op == "aim_rd_mac":
            # Pop ONE bank accumulator per aim_rd_mac in deterministic bank order (2-2.7, R2-9)
            ch_keys = sorted(k for k in acc.keys() if k[0] == ch)
            if ch_keys:
                akey = ch_keys[0]
                res = acc.pop(akey)
                results.append((akey, res))
                if args.report_error and akey in acc_ref:
                    ref = acc_ref.pop(akey)
                    if ref["spread"] > 0:
                        got = m.to_fraction(res)
                        # Direct non-negative step errors (2-2.6, R2-8)
                        e_store = abs(ref["stored"] - ref["truth"]) / ref["spread"]
                        e_bf16 = abs(ref["rounded"] - ref["stored"]) / ref["spread"]
                        e_order = abs(got - ref["rounded"]) / ref["spread"]
                        e_total = abs(got - ref["truth"]) / ref["spread"]
                        error_records.append((e_store, e_bf16, e_total, e_order))
            else:
                results.append(((ch, 0, 0), (0, 0)))
        elif op == "aim_rd_af":
            ch_keys = sorted(k for k in af_reg.keys() if k[0] == ch)
            if ch_keys:
                akey = ch_keys[0]
                results.append((akey, (af_reg.pop(akey), 0)))
            else:
                results.append(((ch, 0, 0), (0, 0)))

    print(f"replay: format {fmt.name} ({org['EXPONENT_BITS_']} exponent bits, "
          f"{org['MANTISSA_BITS_']} mantissa bits), {per_access} elements per column "
          f"access, {spec.lanes} multipliers, accumulator "
          f"{spec.acc_mantissa_bits} bits")
    if used_auto_gb:
        print("replay: note: --allow-uninitialized-gb was used to auto-initialize global buffer")
    if any(op.startswith("aim_af_") for op in counts):
        print(f"replay: note: AF instructions used --af={args.af} (activation LUT contents are not modeled)")
    for op in sorted(counts):
        print(f"replay: {op} {counts[op]}")
    if "aim_copy_bkgb" in counts:
        total_sc = weight_scale_bkgb_count + act_scale_bkgb_count
        print(f"replay: COPY_BKGB breakdown: elem_loads={elem_bkgb_count} "
              f"scale_loads={total_sc} (weight_scale={weight_scale_bkgb_count}, act_scale={act_scale_bkgb_count})")
    print(f"replay: {len(results)} results read out ({len(acc)} unread accumulators remaining)")

    if args.dump_results:
        bf16_fmt = m.FORMATS["BF16"]
        lines = []
        for idx, (_akey, res) in enumerate(results):
            val = m.to_fraction(res)
            u16 = q.encode(val, bf16_fmt, q.SATURATE)
            lines.append(f"{idx} 0x{u16:04x}")
        pathlib.Path(args.dump_results).write_text("\n".join(lines) + ("\n" if lines else ""))

    if args.report_error and error_records:
        n_rec = len(error_records)
        st_mean = sum(r[0] for r in error_records) / n_rec
        bf_mean = sum(r[1] for r in error_records) / n_rec
        tot_mean = sum(r[2] for r in error_records) / n_rec
        ord_mean = sum(r[3] for r in error_records) / n_rec
        print(f"replay: error_report profile={profile} path={path_mode} source={args.tensor_source} "
              f"outputs={n_rec} store_E_norm={float(st_mean):.3e} bf16_E_norm={float(bf_mean):.3e} "
              f"total_E_norm={float(tot_mean):.3e} order_extra={float(ord_mean):.3e}")

    if args.stats:
        text = pathlib.Path(args.stats).read_text()
        bad = 0
        checked = 0
        unissued = []
        for op, stat in WANT_STATS.items():
            device = sum(int(x) for x in re.findall(
                rf"^\s*CH\d+_num_{stat}_reqs[: ]\s*(\d+)\s*$", text, re.M))
            emul_cnt = counts.get(op, 0)
            if op not in counts and device == 0:
                print(f"replay: {stat:<16} emulator        0  device        0  not issued")
                unissued.append(stat)
                continue
            checked += 1
            print(f"replay: {stat:<16} emulator {emul_cnt:>8}  device {device:>8}  "
                  f"{'OK' if device == emul_cnt else '<-- mismatch'}")
            if device != emul_cnt:
                bad += 1
        unissued_note = f" (not issued {len(unissued)}/17: {', '.join(unissued)})" if unissued else ""
        print(f"replay: compared {checked}/17{unissued_note}")
        if bad:
            sys.exit(f"replay: {bad} counts differ from the simulator")
        print("replay: issue counts match the simulator")


if __name__ == "__main__":
    main()
