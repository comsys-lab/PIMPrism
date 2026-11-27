#!/bin/bash
# The vector-search and sparse-attention workloads on the trace path.
#
#   ./tests/run_vector_search.sh [--record] [outdir]
#
#     (no flag)   run them and compare against tests/baseline/vs_*.stats
#     --record    run them and overwrite the baselines instead
#
#     DEVICES="lpddr5" KERNELS="08_VecSearch" ./tests/run_vector_search.sh
#     LAYOUTS="0 1" METRICS="0 1 2" ./tests/run_vector_search.sh
#
# WHY A SCRIPT OF ITS OWN.  tests/run_trace_path.sh walks three element widths of one
# kernel whose work is fixed before it starts.  These two kernels instead decide what
# to compute from values they compute, so what varies here is the measure, the storage
# layout and the workload, and the element width stays at the device's own 16 bits.
# The four steps are the same ones that script uses, and for the same reason: steps 1
# and 2 take the organization from the file the device model reads, so the addresses in
# the trace and the device cannot disagree.
#
#   1. generate tools/org_def.h from tests/trace_path/<device>_aim_e16.yaml,
#   2. build the kernel with the host compiler (the trace build is plain C),
#   3. run it -- which reads the vectors, builds the index and searches -- to get one
#      line per AiM instruction and the counts the kernel meant to issue,
#   4. turn those lines into the device model's packet trace,
#   5. run the device model on the trace at several command spacings,
#   6. compare the device's received counts against the kernel's intended counts, and
#      the whole set of counters against the recorded baseline.
#
# Step 6 is the check that matters here.  A cycle count says nothing about whether the
# commands the search decided to issue are the commands the device performed, and the
# search's command stream is not predictable from the kernel's source.
#
# LEAVES tools/org_def.h holding the last device's values, the same way the other two
# scripts do.  Rebuild the measurement kernels before measuring the full-system path.
set -u
cd "$(dirname "$0")/.."

SIM=src/AiMulator/build/aimulator
BASE=tests/baseline
DEVICES=${DEVICES:-"lpddr5 gddr6 hbm3"}
KERNELS=${KERNELS:-"08_VecSearch 09_Quest 10_EmbLookup 11_Elementwise"}
GAPS=${GAPS:-"0 1 2 4 8"}
LAYOUTS=${LAYOUTS:-"0 1"}
METRICS=${METRICS:-"2"}
# The exhaustive search's variants.  "full" sweeps the whole stored set with the
# expanded transform -- the workload that shows the distance running on a device without
# the graph's data-dependent control flow.  "cmp0" and "cmp1" sweep a smaller set with
# the two mappings, so their command counts are comparable at equal work; the smaller
# set is there because the squared-difference mapping addresses one bank at a time and
# issues about forty times as many commands.
BRUTES=${BRUTES:-"full cmp0 cmp1"}
BRUTE_CMP_N=${BRUTE_CMP_N:-1600}

RECORD=0
[ "${1:-}" = "--record" ] && { RECORD=1; shift; }
OUT="${1:-tests/last_vector_search_run}"

[ -x "$SIM" ] || { echo "no $SIM -- build AiMulator first"; exit 1; }
mkdir -p "$OUT" "$BASE"

fail=0

# Step 0.  The search picks its path from distances the host computes, so if that
# routine is not the arithmetic the accuracy model describes, the recall figure and the
# cycle figure belong to two different computations.  Checked over rationals before any
# measurement, because it is cheap and it invalidates everything below when it fails.
echo "### the host's order of operations against the arithmetic model"
if ./tests/run_distance_order.sh > "$OUT/distance_order.log" 2>&1; then
    sed -n '$p' "$OUT/distance_order.log" | sed 's/^/      /'
else
    echo "  [!] the host's dot product disagrees with the model - see $OUT/distance_order.log"
    fail=1
fi

for device in $DEVICES; do
    cfg="tests/trace_path/${device}_aim_e16.yaml"
    [ -f "$cfg" ] || { echo "[!] no $cfg"; fail=1; continue; }

    if ! (cd tools && python3 gen_org_def.py "../$cfg" -o org_def.h) \
            > "$OUT/$device.org.log" 2>&1; then
        echo "[!] the generator refused $cfg - see $OUT/$device.org.log"
        fail=1
        continue
    fi

    for kernel in $KERNELS; do
        [ -f "tools/$kernel.c" ] || { echo "[!] no tools/$kernel.c"; fail=1; continue; }

        # The vector search has a storage layout and a distance measure to vary; the
        # sparse attention has neither, so it runs once.
        if [ -n "${VARIANTS:-}" ]; then
            # An explicit list, for re-running or recording one variant without walking
            # the whole set -- the index search spends about two minutes building its
            # index before it issues anything.
            variants="$VARIANTS"
        elif [ "$kernel" = "08_VecSearch" ]; then
            variants=""
            for layout in $LAYOUTS; do
                for metric in $METRICS; do
                    variants="$variants l${layout}m${metric}"
                done
            done
            for brute in $BRUTES; do
                variants="$variants b$brute"
            done
        else
            variants="base"
        fi

        for variant in $variants; do
            case "$variant" in
            base)
                defs=""
                ;;
            bfull)
                # The whole stored set, expanded transform.  One query's commands go
                # into the trace; the recall figures still use every query.
                defs="-DVS_MODE=1 -DVS_MAPPING=0 -DVS_QUERIES=4 -DVS_TRACE_QUERIES=1"
                ;;
            bcmp0|bcmp1)
                defs="-DVS_MODE=1 -DVS_MAPPING=${variant#bcmp}"
                defs="$defs -DVS_N=$BRUTE_CMP_N -DVS_QUERIES=4 -DVS_TRACE_QUERIES=1"
                ;;
            *)
                defs="-DVS_LAYOUT=${variant%m*}"
                defs="${defs#-DVS_LAYOUT=l}"
                defs="-DVS_LAYOUT=$defs -DVS_METRIC=${variant#*m}"
                ;;
            esac
            tag="$device.$kernel.$variant"

            if ! (cd tools && gcc -O2 -DPIM_SIM=0 -DTRACE_MODE=1 -I. $defs \
                    -o "../$OUT/trace_$tag" "$kernel.c" vector_search.c \
                    pim_function.c function.c -lm) > "$OUT/$tag.build.log" 2>&1; then
                echo "  [!] the trace build failed - see $OUT/$tag.build.log"
                fail=1
                continue
            fi
            "./$OUT/trace_$tag" > "$OUT/$tag.hosttrace" 2> "$OUT/$tag.report"
            status=$?
            echo "### $tag"
            if [ "$status" = 2 ]; then
                # The kernel refused the combination rather than issuing addresses the
                # device cannot hold.  Reported, not a failure.
                sed -n '/layout_fits 0/,$p' "$OUT/$tag.report" | sed 's/^/      /'
                echo "  --  skipped: this layout does not fit this device"
                continue
            fi
            if [ "$status" != 0 ]; then
                echo "  [!] the kernel failed - see $OUT/$tag.report"
                fail=1
                continue
            fi
            grep -E '^(recall_|same_results|distances_|selected_|pages_|identical_)' \
                "$OUT/$tag.report" | sed 's/^/      /'

            if ! python3 tools/trace_to_packet.py "$OUT/$tag.hosttrace" \
                    -o "$OUT/$tag.trace" --org tools/org_def.h \
                    > "$OUT/$tag.convert.log" 2>&1; then
                echo "  [!] the conversion failed - see $OUT/$tag.convert.log"
                fail=1
                continue
            fi

            got="$OUT/$tag.stats"
            : > "$got"
            for gap in $GAPS; do
                run="$OUT/$tag.gap$gap.out"
                if ! "$SIM" -f "$cfg" -p Frontend.path="$OUT/$tag.trace" \
                        -p Frontend.gap="$gap" > "$run" 2>&1; then
                    echo "  [!] the device model failed at gap $gap - see $run"
                    fail=1
                    continue
                fi
                cycles=$(sed -n 's/^ *total_simulation_cycles: *\([0-9]\+\) *$/\1/p' "$run")
                echo "gap${gap}_total_simulation_cycles ${cycles:-MISSING}" >> "$got"
                if [ "$gap" = 0 ]; then
                    sed -n 's/^ *\([A-Za-z0-9_-]*\): *\(-\?[0-9]\+\) *$/\1 \2/p' "$run" \
                        | grep -E '^CH[0-9]+_num_' | sort >> "$got"
                fi
            done

            # The check this path exists for: what the search decided to issue against
            # what the device received.  The kernel counted its own commands while it
            # walked the graph; the device counted the requests that reached it.
            for name in COPY_BKGB COPY_GBBK WR_BIAS MAC_ABK RD_MAC AF_SBK MAC_SBK \
                        EWADD EWMUL WR_AFLUT AF_ABK RD_AF; do
                meant=$(sed -n "s/^issued_$name \([0-9]*\)$/\1/p" "$OUT/$tag.report")
                [ -n "$meant" ] || continue
                received=$(awk -v n="CH0_num_${name}_reqs" '$1==n{s+=$2} END{print s+0}' \
                    "$OUT/$tag.gap0.out" 2>/dev/null)
                if [ -z "$received" ] || [ "$received" = 0 ]; then
                    received=$(awk -v n="CH0_num_${name}_reqs" '$1==n{s+=$2} END{print s+0}' \
                        "$got")
                fi
                if [ "$meant" != "$received" ]; then
                    echo "  [!] $name: the search issued $meant, the device received $received"
                    fail=1
                else
                    echo "  OK  $name $meant issued and received"
                fi
            done

            want="$BASE/vs_$tag.stats"
            if [ "$RECORD" = 1 ]; then
                cp "$got" "$want"
                echo "  recorded $(wc -l < "$want") values -> $want"
            elif [ ! -f "$want" ]; then
                echo "  [!] no baseline at $want - record one with --record"
                fail=1
            elif diff -u <(LC_ALL=C sort "$want") <(LC_ALL=C sort "$got") \
                    > "$OUT/$tag.diff"; then
                echo "  OK  $(wc -l < "$got") values match $want"
            else
                echo "  [!] $(grep -c '^+[^+]' "$OUT/$tag.diff") values differ - see $OUT/$tag.diff"
                head -10 "$OUT/$tag.diff" | sed 's/^/      /'
                fail=1
            fi
        done
    done
done

echo "tools/org_def.h now holds the last device's values."
[ "$fail" = 0 ] && echo "vector search: all comparisons passed" \
                || echo "vector search: FAILED"
exit "$fail"
