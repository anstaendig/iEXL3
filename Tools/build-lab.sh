#!/bin/bash

set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-phone}" in
  phone) destination="generic/platform=iOS"; sdk=iphoneos ;;
  simulator) destination="generic/platform=iOS Simulator"; sdk=iphonesimulator ;;
  *) printf 'usage: %s [phone|simulator]\n' "$0" >&2; exit 2 ;;
esac
archive=".build/tf-lab/$sdk/libtfqwen4.a"
if [[ ! -s "$archive" || ! -s .build/tf-lab/include/tfqwen4.h ||
      Benchmarks/lab_probe.zig -nt "$archive" || Tools/build-lab-libs.sh -nt "$archive" ]]; then
    Tools/build-lab-libs.sh
fi
xcodegen generate --spec Benchmarks/Lab.yml
xcodebuild -project Benchmarks/iEXL3Lab.xcodeproj -scheme iEXL3Lab -configuration Release \
    -destination "$destination" -derivedDataPath ".derived/lab-${1:-phone}" \
    CODE_SIGNING_ALLOWED=NO ONLY_ACTIVE_ARCH=NO ARCHS=arm64 build
Tools/verify-bundle.sh ".derived/lab-${1:-phone}/Build/Products/Release-$sdk/iEXL3Lab.app"
