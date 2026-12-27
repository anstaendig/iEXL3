import argparse
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

MODES = ("serial", "mtp", "pair")
WIDTHS = {"serial": 1, "mtp": 4, "pair": 2}
COVERAGE = {"mtp": "quad_passes", "pair": "verified"}
ROLLBACK = {"mtp": ("quad_passes", "full_quads"), "pair": ("verified", "accepted")}
BLOCK = 64
PREFILL_KL = 0.01
BINARY = Path(".build/release/iexl3")
LIBRARY = Path(".build/shaders/macosx/iEXL3.metallib")
PROMPT_TOKENS = 1100
PROMPT_SEED = 1234
LIMIT = 64
TEMPERATURE = 0.8
ROLLBACK_TEMPERATURE = 2.0
ROLLBACK_ATTEMPTS = 8


def generate_prompt(path: Path, count: int) -> int:
    rng = random.Random(PROMPT_SEED)
    block = [rng.randrange(248320) for _ in range(BLOCK)]
    ids = [block[i % BLOCK] for i in range(count)]
    path.write_bytes(b"".join(struct.pack("<I", token) for token in ids))
    return block[count % BLOCK]


def log_softmax(path: Path) -> list:
    data = path.read_bytes()
    row = struct.unpack(f"<{len(data) // 4}f", data)
    peak = max(row)
    total = math.log(sum(math.exp(value - peak) for value in row))
    return [value - peak - total for value in row]


def check_prefill(args: argparse.Namespace, prompt: Path, expected: int, scratch: Path) -> dict:
    common = (args, prompt, 1, "serial", 0.0, args.seed)
    tiled, single = scratch / f"{prompt.stem}-tiled.f32", scratch / f"{prompt.stem}-single.f32"
    run = run_mode(*common, "--prompt-logits", str(tiled))
    run_mode(*common, "--serial-prefill", "--prompt-logits", str(single))
    batched, rows = log_softmax(tiled), log_softmax(single)
    return {"tokens": run["prompt"], "window": run["prompt_window"], "batch": run["batch"],
            "kl": sum(math.exp(p) * (p - q) for p, q in zip(batched, rows)),
            "tops": [row.index(max(row)) for row in (batched, rows)], "expected": expected}


def run_mode(args: argparse.Namespace, prompt: Path, limit: int, mode: str, temperature: float, seed: int, *extra: str) -> dict:
    command = [str(BINARY), "--bench-generate", str(LIBRARY), str(args.model), str(args.bits), str(args.cache),
               str(prompt), str(limit), mode, str(temperature), str(seed), *extra]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{mode} mode failed: {result.stderr.strip() or result.stdout.strip()}")
    return json.loads(result.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description="Assert bit-identical tokens, RNG state, and final target logits across serial, MTP, and pair decoding, and check multi-window prefill against one-row prefill.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--bits", type=int, required=True)
    parser.add_argument("--cache", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not BINARY.exists():
        raise SystemExit(f"Missing benchmark binary: {BINARY}")
    if not LIBRARY.exists():
        raise SystemExit(f"Missing Metal library: {LIBRARY}")
    if not args.model.is_dir():
        raise SystemExit(f"Missing model directory: {args.model}")

    temporary = tempfile.TemporaryDirectory()
    scratch = Path(temporary.name)
    prompt, split = scratch / "prompt.u32", scratch / "split.u32"
    expected = generate_prompt(prompt, PROMPT_TOKENS)

    def decode(temperature: float, seed: int) -> dict:
        return {mode: run_mode(args, prompt, LIMIT, mode, temperature, seed) for mode in MODES}

    runs = decode(TEMPERATURE, args.seed)
    hot = {}
    for seed in range(args.seed, args.seed + ROLLBACK_ATTEMPTS):
        hot[seed] = decode(ROLLBACK_TEMPERATURE, seed)
        untested = [mode for mode, (verified, accepted) in ROLLBACK.items()
                    if all(group[mode][verified] <= group[mode][accepted] for group in hot.values())]
        if not untested:
            break
    cases = [(prompt, expected), (split, generate_prompt(split, runs["serial"]["batch"] + 3))]
    prefill = [check_prefill(args, path, target, scratch) for path, target in cases]
    baseline = runs["serial"]
    failures = [f"{mode} never verified a speculative block" for mode, field in COVERAGE.items() if runs[mode][field] == 0]
    for label, group in (("", runs), *((f"hot seed {seed} ", group) for seed, group in hot.items())):
        for mode, run in group.items():
            if run["prediction_width"] != WIDTHS[mode]:
                failures.append(f"{label}{mode} ran at prediction width {run['prediction_width']}, expected {WIDTHS[mode]}")
            if mode in MODES[1:]:
                for field in ("ids", "rng", "emitted", "stopped", "steps", "final_logits_sha256"):
                    if run[field] != group["serial"][field]:
                        failures.append(f"{label}{mode} {field} differs from serial")
    for mode in untested:
        failures.append(f"hot {mode} never rejected part of a speculative block, so rollback went untested")
    for case in prefill:
        if case["kl"] > PREFILL_KL:
            failures.append(f"{case['tokens']}-token batched prefill diverges from one-row prefill (KL {case['kl']:.3g} > {PREFILL_KL})")
        if case["tops"][0] != case["tops"][1] or case["tops"][0] != case["expected"]:
            failures.append(f"{case['tokens']}-token prefill top tokens {case['tops']} differ from each other or from the repeated block ({case['expected']})")
    if not any(case["window"] < case["tokens"] for case in prefill):
        failures.append("no prefill case split the prompt into several windows")
    if not any(case["window"] > case["batch"] for case in prefill):
        failures.append("no prefill case ran several parts in one window; free memory and rerun")
    summary = {
        "status": "pass" if not failures else "fail",
        "modes": list(MODES),
        "tokens": baseline["emitted"],
        "steps": baseline["steps"],
        "quad_passes": runs["mtp"]["quad_passes"],
        "pair_verified": runs["pair"]["verified"],
        "rollback": {name: sum(group[mode][field] for group in hot.values()) for name, mode, field in (
            ("quad_passes", "mtp", "quad_passes"), ("full_quads", "mtp", "full_quads"),
            ("pair_verified", "pair", "verified"), ("pair_accepted", "pair", "accepted"))},
        "rng": baseline["rng"],
        "final_logits_sha256": baseline["final_logits_sha256"],
        "prefill": [{key: case[key] for key in ("tokens", "window", "batch", "kl")} for case in prefill],
        "failures": failures,
    }
    print(json.dumps(summary, indent=2))
    temporary.cleanup()
    raise SystemExit(0 if not failures else 1)


if __name__ == "__main__":
    main()