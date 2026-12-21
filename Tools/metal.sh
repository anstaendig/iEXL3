#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
sdk=${1:-macosx}
out=${2:-.build/shaders/$sdk}
mkdir -p "$out"
air=()
for f in Shaders/*.metal; do
    obj="$out/$(basename "$f" .metal).air"
    xcrun -sdk "$sdk" metal -std=metal3.1 -O3 -Wall -Werror -c "$f" -o "$obj"
    air+=("$obj")
    if grep -q '^#define IEXL3_MODEL_SHAPE' "$f"; then
        xcrun -sdk "$sdk" metal -std=metal3.1 -DIEXL3_STATIC_35B -O3 -Wall -Werror -c "$f" -o "${obj%.air}.35b.air"
        air+=("${obj%.air}.35b.air")
    fi
done
xcrun -sdk "$sdk" metallib "${air[@]}" -o "$out/iEXL3.metallib"

version=$(xcrun --sdk "$sdk" --show-sdk-version)
if (( ${version%%.*} >= 26 )); then
    case "$sdk" in
      macosx) minimum=-mmacosx-version-min=26.0 ;;
      iphoneos) minimum=-mios-version-min=26.0 ;;
      iphonesimulator) minimum=-mios-simulator-version-min=26.0 ;;
      *) printf 'Unsupported SDK %s\n' "$sdk" >&2; exit 2 ;;
    esac
    xcrun -sdk "$sdk" metal -std=metal4.0 "$minimum" -O3 -Wall -Werror \
        -c Accelerators/Prompt.metal -o "$out/Prompt.air"
    xcrun -sdk "$sdk" metallib "$out/Prompt.air" -o "$out/IEXL3Tensor.metallib"
fi
