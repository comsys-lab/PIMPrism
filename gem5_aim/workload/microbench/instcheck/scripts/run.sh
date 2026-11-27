#!/bin/sh
# run the instcheck microbenchmark (see workload/microbench/README.md).
here=$(dirname "$0")
exec python3 "$here/../../../common/bench.py" run "$here/.." "$@"
