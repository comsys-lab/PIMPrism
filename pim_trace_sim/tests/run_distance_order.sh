#!/bin/bash
# Does the C dot product the search decides its path with agree with the arithmetic
# model?  See tests/check_distance_order.c for why that has to be shown separately.
#
#   ./tests/run_distance_order.sh [cases]
#
#     DEVICE=gddr6 ./tests/run_distance_order.sh      # another device's field widths
#
# The comparison is over rationals, so a disagreement is a defect in one of the two
# routines and not rounding noise.  No device model run is involved -- this is a host
# build and a Python recomputation, which is why it is cheap enough to run before every
# measurement (tests/run_vector_search.sh calls it).
set -u
cd "$(dirname "$0")/.."

CASES=${1:-200}
DEVICE=${DEVICE:-lpddr5}
cfg="tests/trace_path/${DEVICE}_aim_e16.yaml"
[ -f "$cfg" ] || { echo "no $cfg"; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# The element field widths come from the device configuration file, the same way the
# measurement kernels get them.
(cd tools && python3 gen_org_def.py "../$cfg" -o org_def.h) > "$work/org.log" 2>&1 \
    || { echo "the generator refused $cfg"; cat "$work/org.log"; exit 1; }

gcc -O2 -DPIM_SIM=0 -DTRACE_MODE=1 -DCASES="$CASES" -Itools -o "$work/dump" \
    tests/check_distance_order.c tools/vector_search.c tools/pim_function.c \
    tools/function.c -lm > "$work/build.log" 2>&1 \
    || { echo "the build failed"; cat "$work/build.log"; exit 1; }

"$work/dump" > "$work/dump.txt" || { echo "the dump failed"; exit 1; }
python3 tests/check_distance_order.py "$work/dump.txt"
