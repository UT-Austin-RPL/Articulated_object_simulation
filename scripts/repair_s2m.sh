#!/bin/bash
set -euo pipefail

G=/hy-tmp/workspace/Ditto-DataGeneration
T=/hy-tmp/workspace/Ditto
STAGE=/hy-tmp/workspace/occupancy_v2

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

cd "$G"
mkdir -p "$STAGE/logs"

for src in "$T/data/Shape2Motion"/*; do
    test -d "$src/scenes" || continue

    split=$(basename "$src")
    out="$STAGE/data/Shape2Motion/$split"

    echo "===== Repairing $split ====="

    python -u scripts/repair_npz_occupancy.py \
        "$src" \
        --asset-root "$G" \
        --output "$out" \
        --sample-method mix \
        --num-point-occ 100000 \
        --occ-var 0.005 \
        --workers 4 \
        --only-affected \
        --link-unaffected \
        --resume \
        > "$STAGE/logs/repair_${split}.log" 2>&1 || {
            echo "WARNING: Repair failed in $split"
        }

    tail -n 5 "$STAGE/logs/repair_${split}.log"
    df -h /hy-tmp
done

echo "All Shape2Motion splits repaired."