#!/bin/bash
set -euo pipefail
shopt -s nullglob
cd "$(dirname "$0")/.."
python3 Tools/check-comments.py
if [[ "${1:-}" == --ci ]]; then
    Tools/metal.sh macosx
    Tools/core-test.sh --cpu-only
else
    Tools/core-test.sh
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
