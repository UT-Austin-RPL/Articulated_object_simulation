#!/bin/bash
# nohup bash scripts/check_data_s2m_v2.sh > logs/check_s2m_v2.log 2>&1 &

set -euo pipefail

G=/hy-tmp/workspace/Ditto-DataGeneration
T=/hy-tmp/workspace/Ditto
STAGE=/hy-tmp/workspace/occupancy_v2

cd "$G"

for root in "$STAGE/data/Shape2Motion"/*; do
    test -d "$root/scenes" || continue

    split=$(basename "$root")
    expected=$(find "$T/data/Shape2Motion/$split/scenes" \
        -maxdepth 1 -name '*.npz' | wc -l)
    actual=$(find "$root/scenes" \
        -maxdepth 1 -name '*.npz' | wc -l)

    echo "===== Checking $split: $actual/$expected ====="

    if [ "$actual" -ne "$expected" ]; then
        echo "WARNING: Retained $actual/$expected samples"
    fi

    python -u scripts/check_s2m_npz.py \
        "$root" \
        --asset-root "$G" \
        --expected-count "$actual" \
        > "$STAGE/logs/check_${split}.log" 2>&1 || {
            echo "Check returned an error: $split"
            tail -n 20 "$STAGE/logs/check_${split}.log"
        }

    tail -n 10 "$STAGE/logs/check_${split}.log"
done