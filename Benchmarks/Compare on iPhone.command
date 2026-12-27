#!/bin/bash

set -euo pipefail
cd "$(dirname "$0")/.."
usage() {
    printf 'Usage: "%s" [--check] [balanced|compact-plus|precision|all]\n' "$(basename "$0")"
    printf 'Use --check for a local transfer inventory without signing or contacting a phone.\n'
}
operation=--install
case "${1:-}" in
    --check) operation=--dry-run; shift ;;
    --help|-h) usage; exit 0 ;;
esac
if [[ $# -gt 1 ]]; then usage >&2; exit 2; fi
choice="${1:-}"
if [[ -z "$choice" && "$operation" == --install ]]; then
    cat <<'MENU'

iEXL3 Lab   ·   Local iPhone Duo comparison

  1   Balanced and TensorFold Fast       91.3 GB
  2   Compact Plus and TensorFold Fast   88.8 GB
  3   Precision and TensorFold Exact     91.1 GB
  4   All six profiles                 136.5 GB

Allow extra space for prepared weights on the phone.
Both predictors and the BF16 scores are included.
You’ll confirm the phone, team and transfer before signing.

MENU
    read -r -p "Comparison number (Return for Balanced, q to cancel) " choice || exit 1
fi
case "$choice" in
    ""|1|balanced) rates=(2.65); control=fast ;;
    2|compact-plus) rates=(K2); control=fast ;;
    3|precision) rates=(4.17); control=exact ;;
    4|all) rates=(2.17 K2 2.65 4.17); control=both ;;
    q|Q) exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
for reference in "Ready for iPhone/reference.bf16" .research/reference.bf16 .research/matched/hf-bf16.bf16; do
    if [[ -f "$reference" ]]; then break; fi
done
if [[ ! -f "$reference" || ! -d .research/models/nv || ! -d .research/models/mtp4 ]]; then
    echo "Prepare the comparison models, TensorFold predictor and BF16 reference as described in docs/benchmarks.md." >&2
    exit 1
fi
if [[ "$operation" == --install ]]; then
    export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"
    if ! command -v xcodegen >/dev/null; then
        echo "iEXL3 Lab needs XcodeGen. See docs/benchmarks.md." >&2
        exit 1
    fi
    zig="$PWD/.research/zig-aarch64-macos-0.17.0/zig"
    if [[ -z "${ZIG:-}" && -x "$zig" ]]; then export ZIG="$zig"; fi
fi
exec /usr/bin/xcrun python3 -EBsu Tools/prepare-lab.py .research/models .research \
    --iexl3 "${rates[@]}" --baseline "$control" --prediction --tf-prediction \
    --reference "$reference" "$operation"
