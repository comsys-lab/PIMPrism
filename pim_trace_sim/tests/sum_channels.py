#!/usr/bin/env python3
"""Add up one run's per-channel AiMulator counters.

04_Decoder uses all sixteen channels, so a per-channel figure says
nothing on its own; what the format comparison needs is the total.  A regression
comparison keeps the counters apart on purpose (it compares them one by one), so
summing them is a separate step.

  usage: sum_channels.py <log-dir> [<log-dir> ...]

Every counter is printed, including the ones that move between runs of identical code.
Which ones those are is the point of running a width twice: the AiM request counts came
out identical and the plain read and write counts and the row activations did not.
"""
import glob, re, sys


def totals(log_dir):
    files = glob.glob(f"{log_dir}/aimulator_*_system.yaml")
    if not files:
        sys.exit(f"sum_channels: no aimulator statistics in {log_dir}")
    out = {}
    for line in open(files[0]):
        m = re.match(r"\s*CH\d+_(num_[A-Za-z0-9_-]+)\s*:\s*(\d+)\s*$", line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0) + int(m.group(2))
        m = re.match(r"\s*(total_simulation_cycles)\s*:\s*(\d+)", line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def main():
    dirs = sys.argv[1:]
    if not dirs:
        sys.exit(__doc__)
    runs = [(d, totals(d)) for d in dirs]
    keys = sorted({k for _, t in runs for k in t if any(t.get(k) for _, t in runs)})
    width = max(len(k) for k in keys) + 2
    print("".ljust(width) + "".join(f"{d.split('/')[-2] if '/' in d else d:>16}"
                                    for d, _ in runs))
    for k in keys:
        print(k.ljust(width) + "".join(f"{t.get(k, 0):>16,}" for _, t in runs))


if __name__ == "__main__":
    main()
