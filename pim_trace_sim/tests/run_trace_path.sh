#!/bin/bash
# Runs the main measurement path and compares it against
# tests/baseline/trace_*.stats.
#
#   ./tests/run_trace_path.sh [--record] [outdir]
#
#     (no flag)   run the three element widths and compare against the baselines
#     --record    run them and overwrite the baselines instead
#
#     WIDTHS="8" ./tests/run_trace_path.sh      # one width, while iterating
#
# WHY THIS PATH EXISTS.  A full-system path sends the device one request at a time and
# waits for it to finish before the next one leaves the core, so requests there never
# overlap and the cycle count it reports is close to the sum of the per-request
# latencies.  This path hands the device model a
# request trace instead: the frontend offers the next request as soon as the memory
# system takes the last one, which is the overlapping case, and the configuration's
# `gap` entry spaces them back out again so the sensitivity to the spacing is reported
# next to the figure.  This is the main path and the
# full-system path the comparison.
#
# WHAT IT RUNS.  tests/trace_path/lpddr5_aim_e{16,8,4}.yaml, one per element width.
# For each one it
#   1. generates tools/org_def.h from that file,
#   2. builds the guest trace kernel with the host compiler (the trace build uses no
#      RISC-V code, so it runs here directly and finishes immediately),
#   3. runs it to get one line per AiM instruction,
#   4. turns those lines into the device model's packet trace,
#   5. runs the device model on the trace, at gap 0 and then at 1, 2, 4 and 8.
# Steps 1 and 2 take the organization and the format from the same file the device
# model reads, so the addresses in the trace and the device cannot disagree.
#
# NOT A SUBSTITUTE FOR A FULL-SYSTEM RUN.  That drives the whole machine and takes about
# half an hour; this one takes seconds and does not exercise the core model, the address
# translation or the guest's control flow.  Both baselines have to hold.
#
# LEAVES tools/org_def.h holding the last width's values.  Rebuild the measurement
# kernels before measuring the full-system path again.
set -u
cd "$(dirname "$0")/.."

SIM=src/AiMulator/build/aimulator
DEVICE_NAME=${DEVICE_NAME:-lpddr5}
CFG_TAG=${CFG_TAG:-e}
DEVICE=src/AiMulator/configs/ndp_pim_${DEVICE_NAME}_aim.yaml
BASE=tests/baseline
WIDTHS=${WIDTHS:-"16 8 4"}
GAPS=${GAPS:-"0 1 2 4 8"}

RECORD=0
[ "${1:-}" = "--record" ] && { RECORD=1; shift; }
OUT="${1:-tests/last_trace_run}"

[ -x "$SIM" ] || { echo "no $SIM -- build AiMulator first"; exit 1; }
mkdir -p "$OUT" "$BASE"

fail=0

# The three configuration files carry a copy of the device, because a device file is
# meant to be readable on its own and because the generator in step 1 reads a
# whole device file.  A copy goes stale silently, so compare the copies against the
# device file here: everything from MemorySystem: down has to match apart from the
# format block, which is the thing that differs between the three.
device_tail() {  # device_tail <yaml>: the device, with the format block cut out
    python3 - "$1" <<'PYEOF'
import pathlib, re, sys
t = pathlib.Path(sys.argv[1]).read_text()
t = t[t.index("\nMemorySystem:") + 1:]
start = re.search(r"^    # the number format", t, re.M).start()
end = re.search(r"^    org:", t, re.M).start()
sys.stdout.write(t[:start] + t[end:])
PYEOF
}
for bits in $WIDTHS; do
    cfg="tests/trace_path/${DEVICE_NAME}_aim_${CFG_TAG}$bits.yaml"
    [ -f "$cfg" ] || { echo "[!] no $cfg"; fail=1; continue; }
    if ! diff -u <(device_tail "$DEVICE") <(device_tail "$cfg") > "$OUT/${DEVICE_NAME}_${CFG_TAG}$bits.drift"; then
        echo "[!] $cfg and $DEVICE have drifted apart - see $OUT/${DEVICE_NAME}_${CFG_TAG}$bits.drift"
        echo "    copy the device rows across again, or the trace path is measuring"
        echo "    a device the full-system path is not."
        fail=1
    fi
done
[ "$fail" = 0 ] || exit 1

for bits in $WIDTHS; do
    cfg="tests/trace_path/${DEVICE_NAME}_aim_${CFG_TAG}$bits.yaml"
    echo "### ${DEVICE_NAME} ${CFG_TAG}$bits  ($cfg)"

    if ! (cd tools && python3 gen_org_def.py "../$cfg" -o org_def.h) \
            > "$OUT/${DEVICE_NAME}_${CFG_TAG}$bits.build.log" 2>&1; then
        echo "  [!] the generator refused $cfg - see $OUT/${DEVICE_NAME}_${CFG_TAG}$bits.build.log"
        fail=1
        continue
    fi
    # The trace build is plain C -- no RISC-V instructions and no SIM_START/SIM_STOP --
    # so the host compiler builds it and it runs here.  Same flags as the emulator
    # comparison uses.
    if ! (cd tools && gcc -O2 -DPIM_SIM=0 -DTRACE_MODE=1 -I. \
            -o "../$OUT/trace_02_GEMV.${DEVICE_NAME}.${CFG_TAG}$bits" 02_GEMV.c pim_function.c function.c -lm) \
            >> "$OUT/${DEVICE_NAME}_${CFG_TAG}$bits.build.log" 2>&1; then
        echo "  [!] the guest trace build failed - see $OUT/${DEVICE_NAME}_${CFG_TAG}$bits.build.log"
        fail=1
        continue
    fi
    if ! "./$OUT/trace_02_GEMV.${DEVICE_NAME}.${CFG_TAG}$bits" > "$OUT/02_GEMV.${DEVICE_NAME}.${CFG_TAG}$bits.hosttrace" 2>&1; then
        echo "  [!] the guest trace run failed"
        fail=1
        continue
    fi
    if ! python3 tools/trace_to_packet.py "$OUT/02_GEMV.${DEVICE_NAME}.${CFG_TAG}$bits.hosttrace" \
            -o "$OUT/02_GEMV.${DEVICE_NAME}.${CFG_TAG}$bits.trace" --org tools/org_def.h \
            2> "$OUT/${DEVICE_NAME}_${CFG_TAG}$bits.convert.log"; then
        echo "  [!] the conversion failed - see $OUT/${DEVICE_NAME}_${CFG_TAG}$bits.convert.log"
        fail=1
        continue
    fi
    sed 's/^/      /' "$OUT/${DEVICE_NAME}_${CFG_TAG}$bits.convert.log"

    got="$OUT/trace_02_GEMV.${DEVICE_NAME}.${CFG_TAG}$bits.stats"
    : > "$got"
    for gap in $GAPS; do
        run="$OUT/${DEVICE_NAME}_${CFG_TAG}$bits.gap$gap.out"
        if ! "$SIM" -f "$cfg" -p Frontend.path="$OUT/02_GEMV.${DEVICE_NAME}.${CFG_TAG}$bits.trace" \
                -p Frontend.gap="$gap" > "$run" 2>&1; then
            echo "  [!] the device model failed at gap $gap - see $run"
            fail=1
            continue
        fi
        cycles=$(sed -n 's/^ *total_simulation_cycles: *\([0-9]\+\) *$/\1/p' "$run")
        echo "gap${gap}_total_simulation_cycles ${cycles:-MISSING}" >> "$got"
        # Gap 0 is the recorded case -- requests as close together as the device will
        # take them.  Its counters go into the baseline too; the other gaps move only
        # the time, so only their cycle count is compared.
        if [ "$gap" = 0 ]; then
            sed -n 's/^ *\([A-Za-z0-9_-]*\): *\(-\?[0-9]\+\) *$/\1 \2/p' "$run" \
                | grep -E '^CH[0-9]+_num_' | sort >> "$got"
        fi
    done

    want="$BASE/trace_02_GEMV.${DEVICE_NAME}.${CFG_TAG}$bits.stats"
    if [ "$RECORD" = 1 ]; then
        cp "$got" "$want"
        echo "  recorded $(wc -l < "$want") values -> $want"
    elif [ ! -f "$want" ]; then
        echo "  [!] no baseline at $want - record one with --record"
        fail=1
    elif diff -u <(LC_ALL=C sort "$want") <(LC_ALL=C sort "$got") > "$OUT/${DEVICE_NAME}_${CFG_TAG}$bits.diff"; then
        echo "  OK  $(wc -l < "$got") values match $want"
    else
        echo "  [!] $(grep -c '^+[^+]' "$OUT/${DEVICE_NAME}_${CFG_TAG}$bits.diff") values differ - see $OUT/${DEVICE_NAME}_${CFG_TAG}$bits.diff"
        head -20 "$OUT/${DEVICE_NAME}_${CFG_TAG}$bits.diff" | sed 's/^/      /'
        fail=1
    fi
done

# the comparison that says the two paths are running the same
# addresses.  Matching issue counts do not say that -- an issue count is the same
# wherever the address lands.  The number of row activations is not: it depends on
# which row each address fell in and in what order they arrived.  At 16-bit elements
# the trace path opens one more row than the full-system path (143 against 142), and
# that one is the trace path's last row staying open where the full-system path's run
# ended differently.  A larger gap than that would mean the two paths are addressing
# memory differently, and then the 6.5% figure would not be comparing like with
# like.
FULL="$BASE/02_GEMV.${DEVICE_NAME}.stats"
if [ -f "$FULL" ] && [ -f "$OUT/trace_02_GEMV.${DEVICE_NAME}.e16.stats" ]; then
    f=$(awk '$1=="CH0_num_ACT16-1_commands"{print $2}' "$FULL")
    t=$(awk '$1=="CH0_num_ACT16-1_commands"{print $2}' "$OUT/trace_02_GEMV.${DEVICE_NAME}.e16.stats")
    f_ref=$(awk '$1=="CH0_num_REFab_commands"{print $2}' "$FULL")
    t_ref=$(awk '$1=="CH0_num_REFab_commands"{print $2}' "$OUT/trace_02_GEMV.${DEVICE_NAME}.e16.stats")
    f_noref=$((f - f_ref))
    t_noref=$((t - t_ref))
    echo "### row opens compared between the two paths (${DEVICE_NAME} 16 bits): full system $f (excluding refresh $f_noref), trace $t (excluding refresh $t_noref)"
    if [ -n "$f" ] && [ -n "$t" ] && [ "$((t_noref - f_noref))" -ge -2 ] && [ "$((t_noref - f_noref))" -le 2 ]; then
        echo "  OK  difference excluding refresh is $((t_noref - f_noref)) - the addresses land on the same row and column"
    else
        echo "  [!] the difference excluding refresh is above 2 - the two paths are using different addresses"
        fail=1
    fi
fi

echo "tools/org_def.h now holds element_bits $(echo "$WIDTHS" | awk '{print $NF}')."
[ "$fail" = 0 ] && echo "trace path: all comparisons passed" || echo "trace path: FAILED"
exit "$fail"
