#!/bin/bash

set -euo pipefail
if [[ $# -gt 1 || "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf 'Usage: "%s" [Comparison-ID.jsonl]\n' "$(basename "$0")"
    printf 'Choose a iEXL3 Lab export to verify and save an offline report alongside it.\n'
    if [[ $# -gt 1 ]]; then exit 2; fi
    exit 0
fi
input="${1:-}"
if [[ -z "$input" ]]; then
    input=$(/usr/bin/osascript <<'APPLESCRIPT'
try
    return POSIX path of (choose file with prompt "Select the Comparison JSONL file shared from iEXL3 Lab.")
on error number -128
    return ""
end try
APPLESCRIPT
    )
    if [[ -z "$input" ]]; then exit 0; fi
fi
if [[ "$input" != /* ]]; then input="$PWD/$input"; fi
if [[ ! -f "$input" || "$input" != *.jsonl ]]; then
    echo "Choose a complete Comparison-ID.jsonl file from iEXL3 Lab." >&2
    exit 1
fi
base="${input%.*}"
out="$base.html"
i=1
while [[ -e "$out" || -L "$out" ]]; do
    i=$((i + 1))
    out="$base ($i).html"
done
cd "$(dirname "$0")"
if ! /usr/bin/xcrun python3 -EBsu verify_duo.py "$input" --html "$out"; then
    echo "No comparison created. See docs/benchmarks.md for the required schedule." >&2
    exit 1
fi
/usr/bin/open "$out"
