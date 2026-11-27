#!/bin/bash
# Cross-compiles the guest kernels.
#
#   ./tools/build_kernels.sh [sim|trace|both] [kernel ...]
#     e.g. ./tools/build_kernels.sh            # the four measurement builds (default)
#          ./tools/build_kernels.sh both        # measurement plus trace builds
#         ./tools/build_kernels.sh trace 02_GEMV
#
# There are two builds, selected with -D rather than by editing def.h.
#
#   measurement (sim)  -DPIM_SIM=1 -DTRACE_MODE=0  -> tools/run_<kernel>
#                      inserts SIM_START and SIM_STOP and accesses the real PIM
#                      addresses.  This build runs as a guest under full-system
#                      simulation.
#   trace (trace)      (defaults in def.h)          -> tools/trace_<kernel>
#                      prints the address computation and does not access memory.
#
# The outputs are ignored by .gitignore and therefore absent from the repository, so the
# flags used for a build have to live in the sources, which is what this script holds.
set -eu
cd "$(dirname "$0")"

CC=${CC:-riscv64-linux-gnu-gcc}
CFLAGS=${CFLAGS:--O2 -Wall -static}
LIBS="-lm"
# The trace build leaves out AiM_asm.c: under TRACE_MODE, pim_function.c includes
# AiM_trace.h, and that header defines functions of the same names.
COMMON_SIM="pim_function.c function.c AiM_asm.c"
COMMON_TRACE="pim_function.c function.c"

MODE="${1:-sim}"
case "$MODE" in
    sim|trace|both) shift || true ;;
    *)              MODE=sim ;;
esac

KERNELS=("$@")
[ ${#KERNELS[@]} -eq 0 ] && KERNELS=(01_Memcpy 02_GEMV 03_UpdateKV 04_Decoder)

command -v "$CC" >/dev/null || { echo "no $CC"; exit 1; }

# def.h takes the seven address field widths from org_def.h, which is
# generated here from the device configuration file. Point DEVICE_CONFIG at a
# different device's file to build guest kernels for that device.
DEVICE_CONFIG=${DEVICE_CONFIG:-../src/AiMulator/configs/ndp_pim_lpddr5_aim.yaml}
[ -f "$DEVICE_CONFIG" ] || { echo "no $DEVICE_CONFIG"; exit 1; }
python3 gen_org_def.py "$DEVICE_CONFIG" -o org_def.h

build() { # build <kernel> <sim|trace>
    local k=$1 mode=$2 out defs common
    if [ "$mode" = sim ]; then
        out="run_$k";   defs="-DPIM_SIM=1 -DTRACE_MODE=0"; common="$COMMON_SIM"
    else
        out="trace_$k"; defs="";                           common="$COMMON_TRACE"
    fi
    # shellcheck disable=SC2086
    $CC $CFLAGS $defs -o "$out" "$k.c" $common $LIBS
    echo "  $out  ($mode)  $(md5sum "$out" | cut -c1-12)"
}

for k in "${KERNELS[@]}"; do
    [ -f "$k.c" ] || { echo "no tools/$k.c"; exit 1; }
    echo "$k.c:"
    [ "$MODE" = sim   ] || build "$k" trace
    [ "$MODE" = trace ] || build "$k" sim
done
