#!/bin/bash
set -e
for t in targets/*.json; do
    ./run_target.sh "$t"
done
