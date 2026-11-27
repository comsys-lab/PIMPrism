#!/usr/bin/env python3
"""Turn the guest trace build's output into the device model's packet trace.

The trace build prints one line per AiM instruction with the byte
offset the guest computed; the device model's trace frontend wants the address broken
into its fields.  This script does that split, using the field widths the generator
wrote into tools/org_def.h so that there is still only one place the organization is
written down.

  usage: trace_to_packet.py <guest-trace> [-o out.trace] [--org tools/org_def.h]


The spacing between requests is not set here.  The device model's trace frontend sends
one request per tick when the memory system accepts it, and its own "gap" parameter is
what holds it off between requests, so the sweep is done there and not by rewriting the
trace.
"""
import argparse, pathlib, re, sys

# The trace build's name for each instruction, and the device model's name for it.
NAMES = {
    "aim_mac_sbk": "MAC_SBK", "aim_af_sbk": "AF_SBK",
    "aim_copy_bkgb": "COPY_BKGB", "aim_copy_gbbk": "COPY_GBBK",
    "aim_mac_4bk_intra_bg": "MAC_4BK_INTRA_BG",
    "aim_af_4bk_intra_bg": "AF_4BK_INTRA_BG",
    "aim_ewmul": "EWMUL", "aim_ewadd": "EWADD",
    "aim_mac_abk": "MAC_ABK", "aim_af_abk": "AF_ABK",
    "aim_wr_aflut": "WR_AFLUT", "aim_wr_bk": "WR_BK",
    "aim_wr_gb": "WR_GB", "aim_wr_mac": "WR_MAC", "aim_wr_bias": "WR_BIAS",
    "aim_rd_mac": "RD_MAC", "aim_rd_af": "RD_AF",
}
# How many banks each one speaks to, which is what decides the line's shape.
BANKS = {
    "MAC_SBK": 1, "AF_SBK": 1, "COPY_BKGB": 1, "COPY_GBBK": 1,
    "MAC_4BK_INTRA_BG": 4, "AF_4BK_INTRA_BG": 4, "EWMUL": 4, "EWADD": 4,
    "MAC_ABK": 16, "AF_ABK": 16, "WR_AFLUT": 16, "WR_BK": 16,
    "WR_GB": 0, "WR_MAC": 0, "WR_BIAS": 0, "RD_MAC": 0, "RD_AF": 0,
}


def read_widths(org_path):
    text = pathlib.Path(org_path).read_text()
    want = ["NUM_CH_BIT_", "NUM_RANK_BIT_", "NUM_BG_BIT_", "NUM_BANK_BIT_",
            "NUM_ROW_BIT_", "NUM_COL_BIT_", "NUM_OFFSET_BIT_"]
    w = {}
    for name in want:
        m = re.search(rf"^#define {name} (\d+)$", text, re.M)
        if not m:
            sys.exit(f"trace_to_packet: {org_path} has no {name}")
        w[name] = int(m.group(1))
    return w


def split_addr(offset, w):
    """Undo addr_gen.  The guest lays the fields out, from the top of the address
    down: channel, rank, bankgroup, bank, row, column, then the byte offset inside
    one column access."""
    order = ["NUM_CH_BIT_", "NUM_RANK_BIT_", "NUM_BG_BIT_", "NUM_BANK_BIT_",
             "NUM_ROW_BIT_", "NUM_COL_BIT_", "NUM_OFFSET_BIT_"]
    total = sum(w[k] for k in order)
    pos = total
    out = []
    for k in order:
        pos -= w[k]
        out.append((offset >> pos) & ((1 << w[k]) - 1) if w[k] else 0)
    return dict(zip(["ch", "rank", "bg", "bank", "row", "col", "byte"], out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("-o", "--output", default="-")
    ap.add_argument("--org", default="tools/org_def.h")
    args = ap.parse_args()

    w = read_widths(args.org)
    lines, counts = [], {}
    for raw in pathlib.Path(args.trace).read_text().splitlines():
        parts = raw.split()
        if len(parts) != 2 or parts[0] not in NAMES:
            continue
        name = NAMES[parts[0]]
        f = split_addr(int(parts[1], 16), w)
        n_banks = BANKS[name]
        ch_mask = 1 << f["ch"]
        if n_banks == 0:
            lines.append(f"{name} {ch_mask}")
        elif n_banks == 1:
            # channel mask, rank, pseudochannel, bank, row, column, then the address
            lines.append(f"{name} {ch_mask} {f['rank']} 0 {f['bank']} {f['row']} "
                         f"{f['col']} {int(parts[1], 16)}")
        else:
            lines.append(f"{name} {ch_mask} {f['rank']} 0 {f['bank']} {f['row']} "
                         f"{f['col']}")
        counts[name] = counts.get(name, 0) + 1

    text = "\n".join(lines) + "\n"
    if args.output == "-":
        sys.stdout.write(text)
    else:
        pathlib.Path(args.output).write_text(text)
    for name in sorted(counts):
        print(f"trace_to_packet: {name} {counts[name]}", file=sys.stderr)


if __name__ == "__main__":
    main()
