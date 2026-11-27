#!/bin/bash
# Runs the checks of the arithmetic model and the format codec in one pass.
#
#   ./run_checks.sh
#
# Both compute over rationals, so a failure points to a defect in the model rather than
# to rounding noise.  Comparing the issue counts needs a simulator run and is not here.
#
# Whether the dot product of tools/vector_search.c, the C implementation of the same
# transform as distance.py, gives the value of this model is checked by
# pim_trace_sim/tests/run_distance_order.sh.  That check needs a C build, so it lives
# there, and tests/run_vector_search.sh runs it before a measurement.
set -uo pipefail
cd "$(dirname "$0")"
PY="${PIMPRISM_PYTHON:-python3}"
[ -x "$PY" ] || command -v "$PY" >/dev/null || PY=python3
fail=0
for t in test_aim_mac.py test_mx_codec.py test_assumption_c.py test_distance.py test_torch_aim_mac.py; do
    echo "=== $t ==="
    if "$PY" "$t" | tail -1; then :; else fail=1; fi
done
if [ "$fail" != 0 ]; then
    echo "checks failed"
    exit 1
fi
echo "all checks passed"
