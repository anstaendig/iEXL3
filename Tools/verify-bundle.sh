#!/bin/bash


set -euo pipefail
engine=$(cd "$(dirname "$0")/.." && pwd)
app=${1:?expected a path to iEXL3Lab.app}
for key in UIFileSharingEnabled LSSupportsOpeningDocumentsInPlace; do
    if [[ "$(plutil -extract "$key" raw "$app/Info.plist")" != true ]]; then
        printf 'Missing %s in %s\n' "$key" "$app" >&2
        exit 1
    fi
done
test -s "$app/iEXL3.metallib" || test -s "$app/default.metallib"
test -s "$app/IEXL3Tensor.metallib"
for name in Models Imports Benchmark; do
    cmp "$engine/Sources/iEXL3Kit/Resources/$name.json" "$app/iEXL3_iEXL3Kit.bundle/$name.json"
done
python3 -B Tools/benchmark-source.py "$app/iEXL3Source.json" --verify
cmp Benchmarks/Phone/Workloads.json "$app/Workloads.json"
cmp Benchmarks/nv-files.json "$app/nv-files.json"
printf 'Verified %s\n' "$app"
