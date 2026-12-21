#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

dry_run=0
repo=""
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry_run=1 ;;
        *) repo="$arg" ;;
    esac
done

if [[ -n "$(git status --porcelain)" ]]; then
    printf 'Working tree must be clean before posting gpu-verify status.\n' >&2
    exit 1
fi

sha="$(git rev-parse HEAD)"
base="$(git merge-base HEAD "${IEXL3_BASE:-origin/main}")"
critical='^(Sources/iEXL3Core/|Shaders/|Accelerators/|Sources/iEXL3Kit/Structured/|Sources/iEXL3Kit/Engine/(Session|Tokenizer)\.swift|Tests/iEXL3KitTests/Fixtures/|Sources/iEXL3CLI/Bench\.swift|Benchmarks/parity\.py)'
parity=0
changed="$(git diff --name-only "$base" HEAD)"
if grep -qE "$critical" <<< "$changed"; then
    parity=1
    if [[ -z "${IEXL3_PARITY_MODEL:-}" ]]; then
        printf 'Parity-critical files changed. Set IEXL3_PARITY_MODEL to a verified checkpoint folder.\n' >&2
        exit 1
    fi
fi
if [[ -n "${IEXL3_PARITY_MODEL:-}" ]]; then
    export IEXL3_TEST_MODEL="${IEXL3_TEST_MODEL:-$IEXL3_PARITY_MODEL}"
fi

Tools/verify.sh
if [[ "$parity" -eq 1 ]]; then
    python3 Benchmarks/parity.py --model "$IEXL3_PARITY_MODEL" --bits "${IEXL3_PARITY_BITS:-8}" --cache "${IEXL3_PARITY_CACHE:-2560}"
fi

chip="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
macos="$(sw_vers -productVersion 2>/dev/null || uname -r)"
desc="Passed Tools/verify.sh and required parity on ${chip} (macOS ${macos})"

if [[ "$dry_run" -eq 1 ]]; then
    printf 'dry-run: gpu-verify=success sha=%s desc="%s"\n' "$sha" "$desc"
    exit 0
fi

if [[ -z "$repo" ]]; then
    repo="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
fi

gh api "repos/${repo}/statuses/${sha}" \
    -f state=success \
    -f context=gpu-verify \
    -f description="$desc" >/dev/null

printf 'Posted gpu-verify=success for %s on %s\n' "$sha" "$repo"
