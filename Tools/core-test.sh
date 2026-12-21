#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build
cpu_only=0
for arg in "$@"; do
    if [[ "$arg" == "--cpu-only" ]]; then
        cpu_only=1
    fi
done
xcrun clang++ -fobjc-arc -std=c++20 -O3 -Wall -Wextra -Werror -ISources/iEXL3Core \
    Sources/iEXL3Core/*.mm Tests/CoreTests/main.mm -framework Metal -framework Foundation -o .build/core-tests
if [[ "$cpu_only" -eq 1 ]]; then
    .build/core-tests "$@"
else
    if [[ "${IEXL3_SKIP_METAL:-0}" != "1" ]]; then
        Tools/metal.sh
    fi
    .build/core-tests .build/shaders/macosx/iEXL3.metallib "$@"
fi
