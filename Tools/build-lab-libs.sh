#!/bin/bash


set -euo pipefail
cd "$(dirname "$0")/.."
rev=dfc9e456ce80a58ead9449ee56116dc331431ce5
cache="$PWD/.research"
src="$cache/upstream"
if [[ ! -d "$src" ]]; then
    git clone --no-checkout https://github.com/ThinkOffApp/TensorFold.git "$src"
    git -C "$src" checkout --detach "$rev"
fi
if [[ "$(git -C "$src" rev-parse HEAD)" != "$rev" ]] || ! git -C "$src" diff --quiet HEAD; then
    printf 'Expected clean pinned engine at %s\n' "$src" >&2
    exit 1
fi
version=$(cat "$src/.zig-version")
zig="${ZIG:-zig}"
[[ "$zig" = /* ]] || zig="$(command -v "$zig")"
if [[ "$("$zig" version)" != "$version" ]]; then
    printf 'Set ZIG to the Zig %s executable\n' "$version" >&2
    exit 1
fi
export ZIG_GLOBAL_CACHE_DIR="$cache/zig-global-cache"


lib=$("$zig" env | sed -n 's/.*\.lib_dir = "\(.*\)".*/\1/p')
[[ -n "$lib" ]] || { printf 'zig env printed no lib_dir\n' >&2; exit 1; }
[[ "$lib" = /* ]] || lib="$PWD/$lib"
stage=$(mktemp -d "$cache/lab-archives.XXXXXX")
trap 'rm -rf "$stage"' EXIT
ios_lib="$stage/ios-lib"
"$src/tools/ios/zig_lib_ios.sh" "$lib" "$ios_lib"


mkdir "$stage/src"
git -C "$src" archive "$rev" | tar -xf - -C "$stage/src"
cp Benchmarks/lab_probe.zig "$stage/src/zig/iexl3_lab.zig"
python3 -B - "$stage/src/zig/build/qwen4_app.zig" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1])
s=p.read_text()
root='"zig/qwen4_app_lib.zig", true'
if s.count(root)!=2:
    raise SystemExit("Unexpected upstream library target")
p.write_text(s.replace(root,'"zig/iexl3_lab.zig", true'))
PY
out=.build/tf-lab
mkdir -p "$out/include"
build() {
    local target="$1" dir="$2" sdk="$3"
    (cd "$stage/src" && "$zig" build "$target" "-Dios-zig-lib=$ios_lib" --summary all)
    local archive="$stage/src/zig-out/$dir/libtfqwen4.a"
    mkdir -p "$out/$sdk"
    mv "$archive" "$out/$sdk/libtfqwen4.a"
    shasum -a 256 "$out/$sdk/libtfqwen4.a"
}
build qwen4-app-lib ios iphoneos
build qwen4-app-lib-sim ios-sim iphonesimulator
cp "$src/tools/ios/tfqwen4.h" "$out/include/tfqwen4.h"
shasum -a 256 "$out/include/tfqwen4.h"
