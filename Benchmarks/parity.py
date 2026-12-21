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


def generate_prompt(path: Path, count: int, seed: int) -> int:
    rng = random.Random(seed)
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


def check_prefill(binary: Path, library: Path, args: argparse.Namespace, prompt: Path,
                  expected, scratch: Path) -> dict:
    common = (binary, library, args.model, args.bits, args.cache, prompt, 1, "serial", 0.0, args.seed)
    tiled, single = scratch / f"{prompt.stem}-tiled.f32", scratch / f"{prompt.stem}-single.f32"
    run = run_mode(*common, "--prompt-logits", str(tiled))
    run_mode(*common, "--serial-prefill", "--prompt-logits", str(single))
    batched, rows = log_softmax(tiled), log_softmax(single)
    return {"tokens": run["prompt"], "window": run["prompt_window"], "batch": run["batch"],
            "kl": sum(math.exp(p) * (p - q) for p, q in zip(batched, rows)),
            "tops": [row.index(max(row)) for row in (batched, rows)], "expected": expected}


def run_mode(binary: Path, library: Path, model: Path, bits: int, cache: int,
             prompt: Path, limit: int, mode: str, temperature: float, seed: int, *extra: str) -> dict:
    command = [str(binary), "--bench-generate", str(library), str(model), str(bits), str(cache),
               str(prompt), str(limit), mode, str(temperature), str(seed), *extra]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{mode} mode failed: {result.stderr.strip() or result.stdout.strip()}")
    return json.loads(result.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description="Assert bit-identical tokens, RNG state, and final target logits across serial, MTP, and pair decoding, and check multi-window prefill against one-row prefill.")
    parser.add_argument("--binary", type=Path, default=Path(".build/release/iexl3"))
    parser.add_argument("--library", type=Path, default=None)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--bits", type=int, required=True)
    parser.add_argument("--cache", type=int, required=True)
    parser.add_argument("--prompt", type=Path, default=None)
    parser.add_argument("--prompt-tokens", type=int, default=1100)
    parser.add_argument("--prompt-seed", type=int, default=1234)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--rollback-temperature", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    binary = args.binary
    if not binary.exists():
        raise SystemExit(f"Missing benchmark binary: {binary}")
    library = args.library
    if library is None:
        library = binary.parent.parent / "shaders" / "macosx" / "iEXL3.metallib"
    if not library.exists():
        raise SystemExit(f"Missing Metal library: {library} (pass --library)")
    if not args.model.is_dir():
        raise SystemExit(f"Missing model directory: {args.model}")
    if args.limit < 16 or not 0.0 <= args.temperature <= 2.0 or not 0.0 <= args.rollback_temperature <= 2.0 or args.prompt_tokens <= 0:
        raise SystemExit("Use a limit of at least 16 tokens, a temperature in [0, 2], and a positive prompt size.")

    temporary = tempfile.TemporaryDirectory()
    scratch = Path(temporary.name)
    generated = args.prompt is None
    expected = None
    if generated:
        args.prompt = scratch / "prompt.u32"
        expected = generate_prompt(args.prompt, args.prompt_tokens, args.prompt_seed)

    def decode(temperature: float) -> dict:
        return {mode: run_mode(binary, library, args.model, args.bits, args.cache, args.prompt,
                               args.limit, mode, temperature, args.seed) for mode in MODES}

    runs = decode(args.temperature)
    hot = decode(args.rollback_temperature)
    cases = [(args.prompt, expected)]
    if generated:
        split = scratch / "split.u32"
        cases.append((split, generate_prompt(split, runs["serial"]["batch"] + 3, args.prompt_seed)))
    prefill = [check_prefill(binary, library, args, prompt, target, scratch) for prompt, target in cases]
    baseline = runs["serial"]
    failures = []
    for label, group in (("", runs), ("hot ", hot)):
        for mode, run in group.items():
            if run["prediction_width"] != WIDTHS[mode]:
                failures.append(f"{label}{mode} ran at prediction width {run['prediction_width']}, expected {WIDTHS[mode]}")
            if mode in COVERAGE and run[COVERAGE[mode]] == 0:
                failures.append(f"{label}{mode} never verified a speculative block")
            if mode in MODES[1:]:
                for field in ("ids", "rng", "emitted", "stopped", "steps", "final_logits_sha256"):
                    if run[field] != group["serial"][field]:
                        failures.append(f"{label}{mode} {field} differs from serial")
    for mode, (verified, accepted) in ROLLBACK.items():
        if hot[mode][verified] <= hot[mode][accepted]:
            failures.append(f"hot {mode} never rejected part of a speculative block, so rollback went untested")
    for case in prefill:
        if case["kl"] > PREFILL_KL:
            failures.append(f"{case['tokens']}-token batched prefill diverges from one-row prefill (KL {case['kl']:.3g} > {PREFILL_KL})")
        if case["tops"][0] != case["tops"][1] or (case["expected"] is not None and case["tops"][0] != case["expected"]):
            failures.append(f"{case['tokens']}-token prefill top tokens {case['tops']} differ from each other or from the repeated block ({case['expected']})")
    if generated and not any(case["window"] < case["tokens"] for case in prefill):
        failures.append("no prefill case split the prompt into several windows")
    if generated and not any(case["window"] > case["batch"] for case in prefill):
        failures.append("no prefill case ran several parts in one window; free memory and rerun")
    summary = {
        "status": "pass" if not failures else "fail",
        "modes": list(MODES),
        "tokens": baseline["emitted"],
        "steps": baseline["steps"],
        "quad_passes": runs["mtp"]["quad_passes"],
        "pair_verified": runs["pair"]["verified"],
        "rollback": {"quad_passes": hot["mtp"]["quad_passes"], "full_quads": hot["mtp"]["full_quads"],
                     "pair_verified": hot["pair"]["verified"], "pair_accepted": hot["pair"]["accepted"]},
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