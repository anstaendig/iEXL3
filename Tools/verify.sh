#!/bin/bash
set -euo pipefail
shopt -s nullglob
cd "$(dirname "$0")/.."
ci=0
for arg in "$@"; do
    if [[ "$arg" == "--ci" ]]; then
        ci=1
    fi
done
python3 Tools/check-comments.py
Tools/metal.sh macosx
if [[ "$ci" -eq 1 ]]; then
    Tools/core-test.sh --cpu-only
else
    IEXL3_SKIP_METAL=1 Tools/core-test.sh
fi
swift build -c release
swift test -c release
swiftc -swift-version 6 Benchmarks/Phone/TrialQueue.swift Tests/QueueCheck.swift -o .build/queue-check
.build/queue-check
python3 -B Tests/queue_check.py
python3 -B Benchmarks/verify_duo.py Benchmarks/results/duo-1536.jsonl --manifest Benchmarks/results/duo-transfer.json >/dev/null
python3 -B Benchmarks/verify_duo.py Benchmarks/results/duo-2304.jsonl --manifest Benchmarks/results/duo-transfer.json >/dev/null
python3 -B Benchmarks/verify_duo.py Benchmarks/results/duo-replies-1536.jsonl --manifest Benchmarks/results/duo-transfer.json >/dev/null
for trial in Benchmarks/results/duo-a20-*.jsonl; do
    python3 -B Benchmarks/verify_turns.py "$trial" --iexl3-only --manifest Benchmarks/results/duo-a20-transfer.json >/dev/null
done
