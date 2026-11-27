#!/usr/bin/env python3
"""Generate the guest-side organization macros from a device configuration file.

The organization is written in exactly one place -- the device's YAML --
and this script derives the guest's address field widths from it.  Before this,
tools/def.h carried a second hand-maintained copy and nothing compared the two;
the comment in def.h said as much ("Changing one side without the other goes
unnoticed").  HBM3-AiM is where they first disagree: rank goes from 0 to 1 bit
and row from 17 to 15.

  usage: gen_org_def.py <device.yaml> [-o tools/org_def.h]

The guest addresses memory in units of one column access, not one device column:
a column command moves prefetch_size x dq bits, so the guest's column field is
column / prefetch_size wide and the byte offset inside one access is
prefetch_size * dq / 8.

The device's format block carries element_bits, and this script emits it so
that tools/def.h derives the element count per column access from the device
configuration file instead of dividing the access size by a hard-coded 2.
"""
import argparse, hashlib, json, pathlib, re, sys


def log2_exact(name, value):
    if value <= 0 or (value & (value - 1)):
        sys.exit(f"gen_org_def: {name} = {value} is not a power of two")
    return value.bit_length() - 1


def read_block(path, name):
    """Pull one named block out of the YAML without requiring a YAML library."""
    text = path.read_text()
    matches = list(re.finditer(rf"^([ \t]*){name}:\s*$", text, re.M))
    if len(matches) != 1:
        sys.exit(f"gen_org_def: no {name} block in {path}")
    m = matches[0]
    indent = len(m.group(1))
    block = {}
    seen = set()
    for line in text[m.end():].split("\n"):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if len(line) - len(line.lstrip()) <= indent:
            break
        key = re.match(r"\s*([A-Za-z_]+)\s*:", line)
        if key:
            if key.group(1) in seen:
                sys.exit(f"gen_org_def: duplicate {name}.{key.group(1)} in {path}")
            seen.add(key.group(1))
            kv = re.fullmatch(r"\s*[A-Za-z_]+\s*:\s*([0-9]+)\s*(?:#.*)?", line)
            if kv:
                block[key.group(1)] = int(kv.group(1))
    return block


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("-o", "--output", default="tools/org_def.h")
    ap.add_argument("--json", help="write the device organization used by host checks")
    args = ap.parse_args()

    cfg = pathlib.Path(args.config)
    org = read_block(cfg, "org")
    required = ["channel", "rank", "bankgroup", "bank", "row", "column",
                "dq", "prefetch_size"]
    missing = [k for k in required if k not in org]
    if missing:
        sys.exit(f"gen_org_def: {cfg} is missing org entries: {', '.join(missing)}")

    fmt = read_block(cfg, "format")
    for key in ("element_bits", "block_size", "scale_bits", "scale_placement",
                "exponent_bits", "mantissa_bits", "overflow_mode",
                "scale_is_power_of_two", "activation_scale_from_host",
                "lanes", "accumulator_mantissa_bits"):
        if key not in fmt:
            sys.exit(f"gen_org_def: {cfg} is missing format entry: {key}")
    element_bits = fmt["element_bits"]
    block_size = fmt["block_size"]
    scale_bits = fmt["scale_bits"]
    placement = fmt["scale_placement"]
    exp_bits = fmt["exponent_bits"]
    man_bits = fmt["mantissa_bits"]
    overflow = fmt["overflow_mode"]
    scale_pow2 = fmt["scale_is_power_of_two"]
    act_from_host = fmt["activation_scale_from_host"]
    lanes = fmt["lanes"]
    acc_man_bits = fmt["accumulator_mantissa_bits"]

    if not org["prefetch_size"] or (org["prefetch_size"] * org["dq"]) % 8 or \
            org["column"] % org["prefetch_size"] or org["dq"] != org.get("channel_width"):
        sys.exit("gen_org_def: access bytes must be integral, column/prefetch must be integral, and dq must equal channel_width")
    access_bytes = org["prefetch_size"] * org["dq"] // 8
    elems_per_access = access_bytes * 8 // element_bits if element_bits > 0 else 0

    # An element width that does not divide a column access evenly
    # needs the padding rule: one column access carries one whole
    # block and the rest of the access is left empty.  MXFP6 is the case that needs
    # it -- 32 elements of 6 bits are 24 bytes in a 32-byte access.  The rule applies
    # only when the format has a block, because the block is what defines the unit
    # that must stay whole.
    padded = element_bits > 0 and access_bytes * 8 % element_bits and block_size
    if padded:
        block_bytes = (block_size * element_bits + 7) // 8
        if block_bytes > access_bytes:
            sys.exit(f"gen_org_def: one block is {block_bytes} bytes, which does not "
                     f"fit in a column access of {access_bytes} bytes")
        elems_per_access = block_size

    # Placement option 1: when the padding rule
    # leaves room in the column access, the block's scale rides in the same access
    # and costs no extra access at all.  MXFP6 is the only format here with room --
    # 24 bytes of elements and one byte of scale in a 32-byte access.
    scale_in_access = False
    if scale_bits:
        if placement not in (1, 2, 3):
            sys.exit(f"gen_org_def: scale_placement = {placement} is not one of 1, 2, 3")
        if placement == 1:
            used = ((block_size * element_bits + 7) // 8
                    + (scale_bits + 7) // 8)
            if used > access_bytes:
                sys.exit(f"gen_org_def: scale_placement 1 needs the block and its "
                         f"scale to fit in one column access, but they take {used} "
                         f"bytes of {access_bytes}")
            scale_in_access = True

    # The element's fields have to describe the element width, counting
    # the sign bit.  An integer element type has no exponent.
    if 1 + exp_bits + man_bits != element_bits:
        sys.exit(f"gen_org_def: 1 sign bit plus exponent_bits {exp_bits} plus "
                 f"mantissa_bits {man_bits} is {1 + exp_bits + man_bits}, which is "
                 f"not element_bits {element_bits}")
    if overflow not in (1, 2):
        sys.exit(f"gen_org_def: overflow_mode = {overflow} is not 1 (saturate) or "
                 f"2 (overflow)")
    if scale_pow2 not in (0, 1):
        sys.exit(f"gen_org_def: scale_is_power_of_two = {scale_pow2} is not 0 or 1")
    if lanes <= 0:
        sys.exit(f"gen_org_def: lanes = {lanes} is not a positive count of multipliers")
    if acc_man_bits <= 0:
        sys.exit(f"gen_org_def: accumulator_mantissa_bits = {acc_man_bits} is not a "
                 f"positive width")
    if scale_bits == 0 and scale_pow2:
        sys.exit("gen_org_def: scale_is_power_of_two is set but there is no block "
                 "scale (scale_bits is 0)")

    if (block_size == 0) != (scale_bits == 0):
        sys.exit("gen_org_def: block_size and scale_bits must both be 0 or both be "
                 f"non-zero (got {block_size} and {scale_bits})")
    if scale_bits:
        if access_bytes * 8 % scale_bits:
            sys.exit(f"gen_org_def: scale_bits = {scale_bits} does not divide one "
                     f"column access of {access_bytes} bytes evenly")
        if elems_per_access % block_size:
            sys.exit(f"gen_org_def: one column access holds {elems_per_access} "
                     f"elements, which is not a whole number of blocks of "
                     f"{block_size}. The guest would have to carry part of a block "
                     f"between commands.")
    if element_bits <= 0 or (access_bytes * 8 % element_bits and not padded):
        sys.exit(f"gen_org_def: element_bits = {element_bits} does not divide one "
                 f"column access of {access_bytes} bytes into a whole number of "
                 f"elements, and the padding rule needs a block "
                 f"(block_size is {block_size}).")
    bits = {
        "NUM_ROW_BIT_":    log2_exact("row", org["row"]),
        "NUM_COL_BIT_":    log2_exact("column / prefetch_size",
                                      org["column"] // org["prefetch_size"]),
        "NUM_BANK_BIT_":   log2_exact("bank", org["bank"]),
        "NUM_BG_BIT_":     log2_exact("bankgroup", org["bankgroup"]),
        "NUM_CH_BIT_":     log2_exact("channel", org["channel"]),
        "NUM_RANK_BIT_":   log2_exact("rank", org["rank"]),
        "NUM_OFFSET_BIT_": log2_exact("prefetch_size * dq / 8", access_bytes),
    }
    total = sum(bits.values())

    out = pathlib.Path(args.output)
    lines = [
        "/* Generated by tools/gen_org_def.py -- do not edit.",
        f" * Source: {cfg.as_posix()}",
        " * Regenerate with tools/build_kernels.sh, which runs the generator first.",
        " */",
        "#ifndef ORG_DEF_H",
        "#define ORG_DEF_H",
        "",
    ]
    for name, value in bits.items():
        lines.append(f"#define {name} {value}")
    lines += [
        "",
        (f"/* One column access of {access_bytes} bytes holds {elems_per_access} "
         f"elements of {element_bits} bits"
         + (f", one whole block, and leaves "
            f"{access_bytes - (block_size * element_bits + 7) // 8} bytes empty "
            f"(padding rule). */" if padded else ". */")),
        f"#define ELEMENT_BITS_ {element_bits}",
        f"#define ELEMS_PER_ACCESS_ {elems_per_access}",
        f"#define BLOCK_SIZE_ {block_size}",
        f"#define SCALE_BITS_ {scale_bits}",
        f"#define SCALE_IN_ACCESS_ {1 if scale_in_access else 0}",
        f"#define SCALE_PLACEMENT_ {placement}",
        f"#define ACTIVATION_SCALE_FROM_HOST_ {act_from_host}",
        "",
        "/* read by the emulator, never by the simulator.  The emulator takes",
        " * the element format from these three widths rather than by name, so a",
        " * configuration and the arithmetic run on it cannot describe two different",
        " * formats (ACC_MANTISSA_BITS_ is its accumulator, LANES_ its multipliers). */",
        f"#define EXPONENT_BITS_ {exp_bits}",
        f"#define MANTISSA_BITS_ {man_bits}",
        f"#define OVERFLOW_MODE_ {overflow}",
        f"#define SCALE_IS_POWER_OF_TWO_ {scale_pow2}",
        f"#define ACC_MANTISSA_BITS_ {acc_man_bits}",
        "",
        "/* multipliers in one bank's compute unit.  The device model",
        " * reads the same entry from the device configuration file. */",
        f"#define LANES_ {lanes}",
    ]
    lines += [
        "",
        f"/* {total} address bits = {1 << total} bytes of PIM window. */",
        f"#define PIM_SIZE_GENERATED 0x{1 << total:X}",
        "",
        "#endif /* ORG_DEF_H */",
        "",
    ]
    if args.json:
        timing = read_block(cfg, "timing")
        mapper_block = cfg.read_text().split("  AddrMapper:")
        mapper = re.findall(r"(?m)^\s+impl:\s*(\w+)\s*$", mapper_block[1]) if len(mapper_block) == 2 else []
        if "tCK_ps" not in timing or timing["tCK_ps"] <= 0 or len(mapper) != 1 or mapper[0] != "ChRaBaRoCo":
            sys.exit("gen_org_def: C checks require tCK_ps and ChRaBaRoCo mapper")
        fields = ("offset", "column", "row", "bank", "bankgroup", "rank", "channel")
        widths = dict(zip(fields, (bits["NUM_OFFSET_BIT_"], bits["NUM_COL_BIT_"],
                                   bits["NUM_ROW_BIT_"], bits["NUM_BANK_BIT_"],
                                   bits["NUM_BG_BIT_"], bits["NUM_RANK_BIT_"],
                                   bits["NUM_CH_BIT_"])))
        starts = {}
        position = 0
        for field in fields:
            starts[field] = position
            position += widths[field]
        data = dict(device=cfg.stem, config=str(cfg),
                    config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest(),
                    mapper=mapper[0], org=org, address_bits=total,
                    field_bits=widths, field_starts=starts,
                    access_bytes=access_bytes,
                    columns_per_row=org["column"] // org["prefetch_size"],
                    row_bytes=access_bytes * org["column"] // org["prefetch_size"],
                    capacity_bytes=1 << total, tCK_ps=timing["tCK_ps"],
                    element_bits=element_bits, lanes=lanes)
        pathlib.Path(args.json).write_text(json.dumps(data, indent=2) + "\n")
    out.write_text("\n".join(lines))
    print(f"gen_org_def: wrote {out} from {cfg} "
          f"({total} address bits, {1 << total >> 30} GiB, "
          f"{element_bits}-bit elements, block {block_size}, scale {scale_bits}"
          f", placement {placement}{', in access' if scale_in_access else ''})")


if __name__ == "__main__":
    main()
