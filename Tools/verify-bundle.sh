#!/bin/bash


set -euo pipefail
engine=$(cd "$(dirname "$0")/.." && pwd)
app=${1:?expected a path to Rill.app or iEXL3Lab.app}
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
if [[ "$(basename "$app")" == Rill.app || "$(basename "$app")" == iEXL3.app ]]; then
    if [[ -d DeviceShaders ]]; then
        test -s DeviceShaders/iEXL3.metallib || test -s DeviceShaders/default.metallib
        test -s DeviceShaders/IEXL3Tensor.metallib
        for library in iEXL3.metallib default.metallib IEXL3Tensor.metallib; do
            if [[ -f "DeviceShaders/$library" ]]; then
                cmp "DeviceShaders/$library" "$app/$library"
            fi
        done
    fi
    bundle=$(plutil -extract CFBundleIdentifier raw "$app/Info.plist")
    test "$(plutil -extract BGTaskSchedulerPermittedIdentifiers.0 raw "$app/Info.plist")" = "$bundle.install.*"
    test "$(plutil -extract UIBackgroundModes.0 raw "$app/Info.plist")" = processing
    plutil -lint "$app/PrivacyInfo.xcprivacy"
    cmp App/PrivacyInfo.xcprivacy "$app/PrivacyInfo.xcprivacy"
    for key in NSMicrophoneUsageDescription NSSpeechRecognitionUsageDescription; do
        test -n "$(plutil -extract "$key" raw "$app/Info.plist")"
    done
elif [[ "$(basename "$app")" == iEXL3Lab.app ]]; then
    python3 -B Tools/benchmark-source.py "$app/iEXL3Source.json" --verify
    cmp Benchmarks/Phone/Workloads.json "$app/Workloads.json"
    cmp Benchmarks/nv-files.json "$app/nv-files.json"
else
    printf 'Unknown release bundle %s\n' "$app" >&2
    exit 1
fi
printf 'Verified %s\n' "$app"
