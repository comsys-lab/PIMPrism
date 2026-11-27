#!/bin/sh
# collect the conversion microbenchmark (see workload/microbench/README.md).
here=$(dirname "$0")
exec python3 "$here/../../../common/bench.py" collect "$here/.." "$@"
