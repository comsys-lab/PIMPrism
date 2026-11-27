#!/usr/bin/env python3
"""Measure what a format costs on a dot product, with the PIM's own order of operations.

Two numbers per format: the error that comes from storing the values
in that format at all, and the extra error that comes from the compute unit's order of
operations.  Splitting them is the point -- the reference package reports only the
first, and the second is what the proposal asks for.

Every format in ONE table, which takes two things that a per-format table does not
need.  First, every format is measured on the SAME operands -- one set of trials is
drawn before the loop over formats and each format gets that same set.  Second, the
error is divided by the sum of the magnitudes of the products rather than by the dot
product.  Both are explained under `one_table` below; without them the table puts two
formats in the wrong order.

The table is the conversion path: the PNM core applies every scale and stores BF16, and
an unchanged BF16 AiM computes.  That is the year-1 baseline and it is the only
path every format fits -- NVFP4's block scale is an E4M3 number with a tensor scale
above it, so applying it is a multiplication and not a shift.

`--path a` keeps the older per-format measurement, in which the compute unit applies the
block scale itself as a shift at the accumulator's input.  Only formats whose scale is a
power of two fit there, and it is kept because the published figures come from it.

  usage: accuracy.py [--path {c,a}] [--length N] [--trials N] [--seed N] [--acc-bits N]
"""
import os
import argparse, json, math, pathlib, random, struct
from fractions import Fraction as F

import aim_mac as m
import assumption_c as ac
import mx_codec as q
import replay as rp

FORMATS = ["E4M3", "E5M2", "E2M3", "E3M2", "E2M1", "INT8"]

# Every format of the conversion path, in the order assumption_c.PROFILES lists them.
# The eighth, tensor-scale INT8, is left out: it needs a quantiser of its own and it is
# not an element format of this comparison.
PROFILES = ["MXINT8", "E4M3", "E5M2", "E2M3", "E3M2", "E2M1", "NVFP4"]

# What each name is, for the table.
LABELS = {"MXINT8": "MXINT8", "E4M3": "MXFP8-E4M3", "E5M2": "MXFP8-E5M2",
          "E2M3": "MXFP6-E2M3", "E3M2": "MXFP6-E3M2", "E2M1": "MXFP4-E2M1",
          "NVFP4": "NVFP4"}


def relative(got, want):
    return abs(F(got) - F(want)) / abs(F(want)) if want else F(0)


def quantise(profile, values, block):
    """One operand, converted to the BF16 codes the compute unit would be fed.

    Returns (BF16 codes, the values those codes stand for before BF16 rounding).  The
    second is what the format itself represents, so the two together separate the error
    of storing the values from the error the conversion to BF16 adds."""
    fmt = m.FORMATS["E2M1" if profile == "NVFP4" else ("INT8" if profile == "MXINT8" else profile)]
    op = rp.make_operand_from_truth(values, fmt, profile, "c", block_size=block)
    return op["codes"], op["stored"]


def draw(rng, length):
    """One trial: two operands and the two denominators the table can use."""
    a = [F(rng.randrange(-10**4, 10**4), rng.randrange(1, 10**3)) for _ in range(length)]
    b = [F(rng.randrange(-10**4, 10**4), rng.randrange(1, 10**3)) for _ in range(length)]
    return a, b, sum(x * y for x, y in zip(a, b)), sum(abs(x * y) for x, y in zip(a, b))


def _bf16_u16_to_float(u16):
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def draw_model_trials(rng, length, n_trials, model_dir):
    """Draw real activation-weight inner-product trials from Meta-Llama-3.1-8B (L31) Layer 0 q_proj."""
    st_path = pathlib.Path(model_dir) / "model-00001-of-00004.safetensors"
    with open(st_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen

        def read_row_f64(tensor_name, row_idx, row_len):
            info = hdr[tensor_name]
            cols = info["shape"][-1]
            off = base + info["data_offsets"][0] + (row_idx * cols) * 2
            f.seek(off)
            raw = f.read(row_len * 2)
            u16s = struct.unpack(f"<{row_len}H", raw)
            return [_bf16_u16_to_float(u) for u in u16s]

        ln_w = read_row_f64("model.layers.0.input_layernorm.weight", 0, 4096)
        trials = []
        # Deterministic realistic token IDs from WikiText-2 vocabulary range
        for t in range(n_trials):
            tok_id = rng.randrange(100, 32000)
            out_ch = rng.randrange(0, 4096)
            col_off = (t * 128) % max(1, 4096 - length + 1)

            emb = read_row_f64("model.embed_tokens.weight", tok_id, 4096)
            ms = sum(v * v for v in emb) / 4096.0
            inv_rms = 1.0 / math.sqrt(ms + 1e-5)
            act_full = [emb[i] * inv_rms * ln_w[i] for i in range(col_off, col_off + length)]

            w_row = read_row_f64("model.layers.0.self_attn.q_proj.weight", out_ch, col_off + length)
            w_slice = w_row[col_off:col_off + length]

            a = [F(v) for v in act_full]
            b = [F(v) for v in w_slice]
            truth = sum(x * y for x, y in zip(a, b))
            spread = sum(abs(x * y) for x, y in zip(a, b))
            if spread != 0:
                trials.append((a, b, truth, spread))
        return trials


def one_table(args, rng, spec, block):
    """Every format on the same trials, with the same denominator.

    Why the same trials.  Drawing new operands inside the loop over formats makes each
    format's figure come from different vectors, and the figures are then not comparable
    at all -- which format looks better depends on which vectors it happened to draw.

    Why this denominator.  Dividing by the dot product looks like the natural choice and
    is not usable here.  These operands have mixed signs, so the dot product comes out
    far below the sum of the magnitudes of the products -- about a third of it on
    average, and in one trial of twenty under a hundredth.  The mean of error-over-dot-
    product is then decided by those one or two trials: the most cancelled trial of the
    twenty supplies a third of the mean.  Which format is worse in that single trial is
    noise, and it was enough to report NVFP4 as four times worse than MXFP4 when its
    error per element is half of MXFP4's.  Dividing by the sum of the magnitudes of the
    products removes the near-zero denominator and leaves the format's own error.  The
    figures are therefore NOT relative errors of the dot product and must not be read as
    such; the cancellation line below says how far apart the two denominators are."""
    bf16 = m.FORMATS["BF16"]
    if getattr(args, "tensor_source", "synthetic") == "model":
        trials = draw_model_trials(rng, args.length, args.trials, args.model_dir)
        src_desc = f"real LLM tensor ({pathlib.Path(args.model_dir).name} Layer 0 q_proj)"
    else:
        trials = [draw(rng, args.length) for _ in range(args.trials)]
        trials = [t for t in trials if t[3] != 0]
        src_desc = "synthetic random tensor"

    print(f"path in which the AiM unit computes the BF16 values the PNM core scaled ({src_desc}). "
          f"vector length {args.length}, {len(trials)} trials, MX block {block}, "
          f"NVFP4 block {q.NVFP4_BLOCK}, accumulator {spec.acc_mantissa_bits} bits, "
          f"{spec.lanes} lanes")
    print("every format uses the same input, and the error is divided by the sum of the product magnitudes.")
    print(f"{'format':<12} {'storage err':>12} {'BF16 conv err':>15} {'total':>12} "
          f"{'share from order':>20}")

    for profile in PROFILES:
        store_err, bf16_err, total_err, order_err = F(0), F(0), F(0), F(0)
        for a, b, truth, spread in trials:
            codes_a, stored_a = quantise(profile, a, block)
            codes_b, stored_b = quantise(profile, b, block)

            # What the format represents, summed exactly.
            stored = sum(x * y for x, y in zip(stored_a, stored_b))
            store_err += abs(stored - truth) / spread
            # The step error added by the conversion to BF16, summed exactly.
            rounded = m.exact_dot(codes_a, codes_b, bf16)
            bf16_err += abs(rounded - stored) / spread
            # And through the compute unit, in its own order.
            got = m.to_fraction(ac.bf16_dot(codes_a, codes_b, spec))
            total_err += abs(got - truth) / spread
            order_err += abs(got - rounded) / spread

        n = len(trials)
        store, bf16_step, total, order = (
            store_err / n, bf16_err / n, total_err / n, order_err / n
        )
        print(f"{LABELS[profile]:<12} {float(store):>12.3e} {float(bf16_step):>15.3e} "
              f"{float(total):>12.3e} {float(order):>20.3e}")

    # How far the two denominators are apart, so the figures above can be placed.
    ratio = [abs(truth) / spread for _, _, truth, spread in trials]
    mean = sum(ratio) / len(ratio)
    print(f"\nthe reference value is {float(mean):.3f} times the sum of the product magnitudes on "
          f"average and {float(min(ratio)):.3f} times at the minimum. A ratio near 1 means no "
          f"cancellation and a ratio near 0 means heavy cancellation. Dividing by the reference "
          f"value lets the single trial at that minimum set the average.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", choices=("c", "a"), default="c")
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--acc-bits", type=int, default=m.UnitSpec().acc_mantissa_bits)
    ap.add_argument("--tensor-source", choices=("synthetic", "model"), default="synthetic",
                    help="Operand source: synthetic random fractions or real LLM (L31) Layer-0 activations & weights")
    ap.add_argument("--model-dir", default=os.environ.get("PIMPRISM_MODEL_DIR"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    spec = m.UnitSpec(acc_mantissa_bits=args.acc_bits)
    exact_spec = m.UnitSpec(acc_mantissa_bits=4096, tree_mantissa_bits=4096)
    block = 32

    if args.path == "c":
        one_table(args, rng, spec, block)
        return

    print(f"vector length {args.length}, {args.trials} trials, block {block}, "
          f"accumulator {spec.acc_mantissa_bits} bits, {spec.lanes} lanes")
    print(f"{'format':<6} {'storage err':>12} {'err through sum':>16} {'share from sum':>16}")

    for name in FORMATS:
        fmt = m.FORMATS[name]
        store_err, total_err, order_err = F(0), F(0), F(0)
        for _ in range(args.trials):
            a = [F(rng.randrange(-10**4, 10**4), rng.randrange(1, 10**3))
                 for _ in range(args.length)]
            b = [F(rng.randrange(-10**4, 10**4), rng.randrange(1, 10**3))
                 for _ in range(args.length)]
            truth = sum(x * y for x, y in zip(a, b))
            if truth == 0:
                continue

            codes_a, codes_b, scales = [], [], []
            for off in range(0, args.length, block):
                sa, ca = q.quantize_block(a[off:off + block], fmt)
                sb, cb = q.quantize_block(b[off:off + block], fmt)
                codes_a.append(ca)
                codes_b.append(cb)
                scales.append(sa + sb)

            # The error from storing the values, with the sum itself left exact.
            stored = sum(m.exact_dot(ca, cb, fmt) * F(2) ** s
                         for ca, cb, s in zip(codes_a, codes_b, scales))
            store_err += relative(stored, truth)

            # The same blocks through the compute unit, block by block as the kernel
            # feeds them, with the shared scale applied at the accumulator's input.
            parts = [m.bank_mac(ca, cb, fmt, spec, scale_log2=s)
                     for ca, cb, s in zip(codes_a, codes_b, scales)]
            got = m.to_fraction(m.combine(parts, spec))
            total_err += relative(got, truth)
            order_err += abs(F(got) - F(stored)) / abs(F(truth))

        n = args.trials
        store, total, extra = store_err / n, total_err / n, order_err / n
        print(f"{name:<6} {float(store):>12.3e} {float(total):>16.3e} "
              f"{float(extra):>16.3e}")


if __name__ == "__main__":
    main()
