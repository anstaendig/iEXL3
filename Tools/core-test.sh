#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build
xcrun clang++ -fobjc-arc -std=c++20 -O3 -Wall -Wextra -Werror -ISources/iEXL3Core \
    Sources/iEXL3Core/*.mm Tests/CoreTests/main.mm -framework Metal -framework Foundation -o .build/core-tests
if [[ "${1:-}" == --cpu-only ]]; then
    .build/core-tests "$@"
else
    Tools/metal.sh
    .build/core-tests .build/shaders/macosx/iEXL3.metallib "$@"
fi
