#!/bin/bash
set -e
for t in targets/near_*.json; do
    ./run_target.sh "$t"
done
