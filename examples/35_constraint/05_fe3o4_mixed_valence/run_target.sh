#!/bin/bash
set -e
TARGET=${1:-targets/nominal.json}
TAG=${2:-$(basename "$TARGET" .json)}
ABACUS=${ABACUS:-abacus}

REF="OUT.fe3o4_ref/fe3o4_ref-CHARGE-DENSITY.restart"
if [ ! -f "$REF" ]; then
    REF="fe3o4_ref-CHARGE-DENSITY.restart"
fi
if [ ! -f "$REF" ]; then
    echo "reference restart not found; run run_free.sh first" >&2
    exit 1
fi

rm -rf "run_$TAG"
mkdir -p "run_$TAG"
cp STRU KPT INPUT.constrained "run_$TAG"/
cp "$TARGET" "run_$TAG"/constraint_target.json
cp INPUT.constrained "run_$TAG"/INPUT
cp "$REF" "run_$TAG"/fe3o4_mbis-CHARGE-DENSITY.restart
if [ -f "OUT.fe3o4_ref/onsite.dm" ]; then cp "OUT.fe3o4_ref/onsite.dm" "run_$TAG"/onsite.dm; fi
if [ -f "onsite.dm" ]; then cp "onsite.dm" "run_$TAG"/onsite.dm; fi

cd "run_$TAG"
OMP_NUM_THREADS=1 "$ABACUS" > run.log 2>&1
