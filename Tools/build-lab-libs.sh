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
case "${1:-}" in
    --with-mac) host=1 ;;
    "") host=0 ;;
    *) printf 'usage: %s [--with-mac]\n' "$0" >&2; exit 2 ;;
esac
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
anchor='    const app = engine(b, b.graph.host,'
if s.count(root)!=2 or s.count(anchor)!=1:
    raise SystemExit("Unexpected upstream library target")
s=s.replace(root,'"zig/iexl3_lab.zig", true')
p.write_text(s.replace(anchor, '''    const lab = b.addLibrary(.{ .name = "tfqwen4", .linkage = .static, .root_module = engine(b, b.graph.host, .fast, draft_ids, "zig/iexl3_lab.zig", true) });
    lab.bundle_compiler_rt = true;
    b.step("iexl3-lab-host", "Mac lab integration test").dependOn(&b.addInstallArtifact(lab, .{ .dest_dir = .{ .override = .{ .custom = "macosx" } } }).step);
'''+anchor))
PY
out=.build/tf-lab
mkdir -p "$out/include"
entries=(tf_qwen4_greedy tf_qwen4_open tf_qwen4_chat tf_qwen4_chat_image tf_qwen4_tool_result
         tf_qwen4_prime tf_qwen4_reset tf_qwen4_close tf_qwen4_flash_bench tf_qwen4_gemv_bench iexl3_lab_last_turn)
build() {
    local target="$1" dir="$2" sdk="$3"
    (cd "$stage/src" && "$zig" build "$target" "-Dios-zig-lib=$ios_lib" --summary all)
    local archive="$stage/src/zig-out/$dir/libtfqwen4.a"
    nm -arch arm64 -gU "$archive" >"$stage/symbols"
    for entry in "${entries[@]}"; do
        grep -q " T _${entry}\$" "$stage/symbols" || { printf '%s: missing arm64 entry %s\n' "$sdk" "$entry" >&2; exit 1; }
    done
    mkdir -p "$out/$sdk"
    mv "$archive" "$out/$sdk/libtfqwen4.a"
    shasum -a 256 "$out/$sdk/libtfqwen4.a"
}
if ((host)); then build iexl3-lab-host macosx macosx; fi
build qwen4-app-lib ios iphoneos
build qwen4-app-lib-sim ios-sim iphonesimulator
cp "$src/tools/ios/tfqwen4.h" "$out/include/tfqwen4.h"
shasum -a 256 "$out/include/tfqwen4.h"
