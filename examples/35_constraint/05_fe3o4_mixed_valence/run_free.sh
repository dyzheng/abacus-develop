#!/bin/bash
set -e
export OMP_NUM_THREADS=1
ABACUS=${ABACUS:-abacus}
"$ABACUS" > run_free.log 2>&1
