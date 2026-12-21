import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct
import sys

HERE = Path(__file__).resolve().parent
ENGINE_REVISION = "dfc9e456ce80a58ead9449ee56116dc331431ce5"
RESOURCES = HERE.parent / "Sources/iEXL3Kit/Resources"
CATALOG = {m["id"]: m for name in ("Models.json", "Imports.json")
           for m in json.loads((RESOURCES / name).read_bytes())}
NV = json.loads((HERE / "nv-files.json").read_bytes())
PROMPT_IDS = json.loads((HERE / "prompts.json").read_bytes())
DEFAULT_PROMPTS = ("code", "writing", "list", "proof")
RELEASES = {"2.17": (4, 2.0), "2.65": (8, 2.5), "4.17": (8, 4.0), "K2": (8, 2.0)}
TRACE = json.loads((RESOURCES / "Benchmark.json").read_text())
MODELS = {m["id"]: m["revision"] for m in json.loads((RESOURCES / "Models.json").read_text())}
IMPORTS = {m["id"]: m["revision"] for m in json.loads((RESOURCES / "Imports.json").read_text())}
BASELINE = ENGINE_REVISION + "/7d83fac3c8f038eebf69d6373e332853fb5001a7"
ROWS = 400
STEPS = ROWS - 1


LAB_RILL = {"Rill 2.17": ("2.17", 4), "Rill K2": ("K2", 8),
            "Rill 2.65": ("2.65", 8), "Rill 2.65 Q6": ("2.65", 6), "Rill 2.65 Q4": ("2.65", 4),
            "Rill 4.17": ("4.17", 8),
            "iEXL3 2.17": ("2.17", 4), "iEXL3 K2": ("K2", 8),
            "iEXL3 2.65": ("2.65", 8), "iEXL3 2.65 Q6": ("2.65", 6), "iEXL3 2.65 Q4": ("2.65", 4),
            "iEXL3 4.17": ("4.17", 8)}
BALANCED = {bits: profile for profile, (checkpoint, bits) in LAB_RILL.items() if checkpoint == "2.65"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def cache_bytes(bits, context, batch):
    if bits == 16:
        return 10 * context * 2048
    return 10 * ((128 + batch + 512) * 2048 + (context - 128) * (128 * bits + 128))


def check_prediction(row, mtp):
    fields = ("passes", "proposals", "verified", "accepted", "triple_passes",
              "quad_passes", "full_triples", "full_quads", "prediction_width")
    check(all(type(row[k]) is int and row[k] >= 0 for k in fields), "Invalid verification counts")
    passes, proposals, verified, accepted, triples, quads, two, three, width = (row[k] for k in fields)
    filtered, first = row.get("filtered", 0), row.get("filtered_first", 0)
    check(("filtered" in row) == ("filtered_first" in row) and type(filtered) is type(first) is int
          and 0 <= first <= filtered <= min(proposals, passes), "Invalid verification counts")
    check(row["steps"] == passes + accepted, "Invalid verification counts")
    if not mtp:
        check(width == 1 and not (proposals or verified or accepted or triples or quads or two or three),
              "Invalid verification counts")
        return
    pairs = proposals - filtered - triples - quads
    one = accepted - two - three
    later = pairs - quads if width == 4 else pairs - triples if width == 3 else 0
    check(2 <= width <= 4 and (width >= 3 or not triples) and (width == 4 or not quads) and
          passes - pairs - first in (0, 1) and filtered - first <= later and
          0 <= quads <= triples <= pairs and
          0 <= three <= two <= one <= pairs and three <= quads and two <= triples,
          "Invalid verification counts")
    lower = max(two, one - (pairs - triples)) + max(three, two - (triples - quads))
    upper = min(one, triples) + min(two, quads)
    check(lower <= verified - pairs <= upper, "Invalid verification counts")


def check_precisions(profiles):
    check(len(set(BALANCED.values()).intersection(profiles)) <= 1,
          "Choose one resident precision per checkpoint")


def digest(tokens):
    check(len(tokens) == ROWS and all(type(t) is int and 0 <= t < 248320 for t in tokens), "Invalid token IDs")
    return hashlib.sha256(struct.pack(f"<{ROWS}I", *tokens)).hexdigest()


def close(a, b, field):
    check(math.isfinite(a) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12), f"Invalid {field}")


def quantile(values, q):
    rank = (len(values)-1)*q
    low = int(rank)
    return values[low] + (values[min(low+1, len(values)-1)] - values[low])*(rank-low)


def check_build(row):
    build = row["build"]
    if "source" in build:
        source = build["source"]
        check(isinstance(source, dict) and isinstance(source.get("sha256"), str)
              and re.fullmatch(r"[a-f0-9]{64}", source["sha256"]), "Invalid benchmark source digest")
        if "baseRevision" in source or "modified" in source:
            check(isinstance(source.get("baseRevision"), str)
                  and re.fullmatch(r"[a-f0-9]{40}(?:[a-f0-9]{24})?", source["baseRevision"])
                  and type(source.get("modified")) is bool, "Invalid benchmark source revision")
    for field in ("executableSHA256", "shadersSHA256"):
        check(re.fullmatch(r"[a-f0-9]{64}", build[field]), f"Invalid {field}")
    for field in ("tensorLibrarySHA256", "debugLibrarySHA256"):
        if build.get(field) is not None:
            check(re.fullmatch(r"[a-f0-9]{64}", build[field]), f"Invalid {field}")
    check(type(row["simulator"]) is bool, "Missing simulator flag")
    check(type(row["lowPower"]) is bool, "Invalid Low Power Mode flag")
    return build


def verify(row):
    check("error" not in row, str(row.get("error", "")))
    lab = "profile" in row
    if lab:
        profile = row["profile"]
        baseline = profile in ("TensorFold Fast", "TensorFold Exact")
        if not baseline:
            check(profile in LAB_RILL, "Unknown lab profile")
            variant, bits = LAB_RILL[profile]
    else:
        baseline = False
        variant = row["model"]
        profile = f"Rill {variant}"
    trace = row["tokenHash" if lab else "traceHash"]
    check(trace == TRACE["sha256"] == digest(TRACE["tokens"]), "Wrong forced trace")
    check(row["referenceHash"] == TRACE["referenceHash"], "Wrong BF16 reference")
    transfer = row.get("transferHash")
    if transfer is not None:
        check(lab and isinstance(transfer, str) and re.fullmatch(r"[a-f0-9]{64}", transfer),
              "Invalid transfer hash")
    digest(TRACE["teacher"])
    check(row["decodeSteps"] == STEPS, "Wrong decode count")
    ids = row["predictedIDs"]
    output = digest(ids)
    check(output == row["outputHash" if lab else "outputsHash"], "Output digest differs")
    close(row["agreement"], sum(x == y for x, y in zip(TRACE["teacher"], ids))/ROWS, "top-1 agreement")
    build = check_build(row)
    revision = BASELINE if baseline else MODELS.get(variant) or IMPORTS.get(variant)
    check(revision and row["revision"] == revision, "Mismatched revision")
    cache = row.get("cacheMiB")
    if baseline:
        check("rill" not in row and type(cache) is int and cache > 0, "Invalid baseline cache or telemetry")
        stride = (960 if profile.endswith("Fast") else 1728) * 1024
        expected = (cache << 20) // stride * stride
        check(expected > 0 and row.get("actualCacheBytes") == expected, "Baseline cache changed")
    else:
        r = row["rill" if lab else "end"]
        check(r.get("openingExperts", 0) == 0, "Idle preloading must be off for comparisons")
        check(r["position"] == ROWS and min(r["cacheHits"], r["cacheMisses"]) >= 0
              and r["cacheHits"] + r["cacheMisses"] == ROWS*40*8, "Missing expert routes")
        check(0 <= r["usefulPredictions"] <= r["predictedReads"], "Invalid expert prefetch counts")
        check(all(r[k] == 0 for k in ("proposedTokens", "verifiedPairs", "acceptedPairs", "draftBytes"))
              and not r.get("filteredProposals",0) and not r.get("filteredFirst",0),
              "Prediction must be disabled for teacher forcing")
        check(r["expertBits"] == {"K2": 2, "2.17": 2, "2.65": 2.5, "3.17": 3, "4.17": 4, "5.13": 5}[variant],
              "Wrong expert format")
        if lab:
            check(type(cache) is int and r["cacheBytes"] > 0 and 0 <= (cache << 20) - r["cacheBytes"] < 2 << 20,
                  "Cache budget changed")
            check(row.get("actualCacheBytes") == r["cacheBytes"], "Cache telemetry differs")
            check(type(r["residentBits"]) is int and r["residentBits"] == bits, "Wrong lab precision")
        else:
            check(row["settings"]["prediction"] is False, "Unexpected predictor setting")
            cache = round(r["cacheBytes"] / 2**20, 2)
            kv = row["settings"].get("attentionBits",16)
            check(kv in (4,8,16), "Unexpected attention cache")
            if kv != 16:
                check(row["settings"]["context"] >= 8192, "Short compressed cache")
                check(r["attentionBytes"] == cache_bytes(kv,row["settings"]["context"],r["promptBatch"]),
                      "Wrong compressed cache allocation")
            profile += f" · {r['residentBits']}-bit · NG{4 if row['storageSaver'] else 8}"
            if kv != 16:
                profile += f" · KV{kv}"
    q = row.get("quality")
    check(not lab or "logits" not in row, "Unexpected lab logit export")
    timed = q is None and not row.get("logits", False)
    if timed:
        t = row["decodeSeconds"]
        check(math.isfinite(t) and t > 0, "Invalid decode duration")
        close(row["decodeRate"], STEPS/t, "decode rate")
        if not baseline:
            v = sorted(row["stepMilliseconds"])
            check(len(v) == STEPS and v[0] > 0 and math.isfinite(v[-1]), "Invalid step times")
            check(sum(v) <= t*1000 + 1e-3, "Step times exceed wall time")
            if not lab:
                close(row["p50Milliseconds"], v[STEPS//2], "p50")
                close(row["p95Milliseconds"], v[STEPS*95//100], "p95")
    else:
        check((not lab or "decodeSeconds" not in row) and
              all(k not in row for k in ("decodeRate", "stepMilliseconds", "p50Milliseconds", "p95Milliseconds")),
              "Scoring and speed measurements must be separate")
    if q is not None:
        check(q["referenceHash"] == TRACE["referenceHash"], "KL reference differs")
        v = sorted(q["perPosition"])
        check(len(v) == ROWS and v[0] >= -1e-10 and all(map(math.isfinite, v)), "Invalid KL array")
        close(q["mean"], statistics.fmean(v), "mean KL")
        close(q["median"], quantile(v, .5), "median KL")
        close(q["p95"], quantile(v, .95), "p95 KL")
    return dict(profile=profile, lab=lab, simulator=row["simulator"], hardware=row["hardware"],
                os=row["operatingSystem" if lab else "os"], build=build, cache_mib=cache,
                transfer_hash=transfer, agreement=row["agreement"], output_sha256=output, mean_kl=q and q["mean"],
                decode_tps=row.get("decodeRate"), round=row.get("round"),
                thermal=[row["thermalStart"], row["thermalEnd"]], low_power=row["lowPower"])


def validate_lab(reports, minimum):

    check(minimum >= 1 and reports, "No matched trials")
    anchor = reports[0]
    grouped = {}
    for trial in reports:
        check(trial["lab"], "Use Rill Lab exports for matched trials")
        for key in ("simulator", "hardware", "os", "build", "cache_mib", "low_power", "transfer_hash"):
            check(trial[key] == anchor[key], f"Different {key} across trials")
        check(not trial["simulator"], "Simulator trials cannot qualify phone performance")
        check(not trial["low_power"] and all(s == "nominal" for s in trial["thermal"]),
              "Require nominal thermal state and Low Power Mode off for a matched summary")
        profile = trial["profile"]
        group = grouped.setdefault(profile, dict(hash=trial["output_sha256"], rates={}, scores=[]))
        check(group["hash"] == trial["output_sha256"], f"{profile} predictions changed")
        if trial["decode_tps"] is not None:
            n = trial["round"]
            check(type(n) is int and n >= 0 and n not in group["rates"], f"{profile} duplicated or invalid round")
            group["rates"][n] = trial["decode_tps"]
        else:
            check(trial["mean_kl"] is not None, f"{profile} missing KL measurement")
            group["scores"].append(trial["mean_kl"])
    check_precisions(grouped)
    check(any(p.startswith("Rill ") for p in grouped) and any(p.startswith("TensorFold ") for p in grouped),
          "Both engines are required")
    rounds = set(next(iter(grouped.values()))["rates"])
    check(len(rounds) >= minimum and rounds == set(range(len(rounds))), "Too few or missing timing rounds")
    result = {}
    for profile, group in grouped.items():
        check(set(group["rates"]) == rounds and group["scores"], f"{profile} lacks matched timing or quality")
        for x in group["scores"]:
            close(x, group["scores"][0], f"{profile} repeated KL")
        result[profile] = dict(median_tps=statistics.median(group["rates"].values()), mean_kl=group["scores"][0],
                               rounds=len(rounds), output_sha256=group["hash"])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--matched", action="store_true", help="Require a controlled physical Rill Lab comparison")
    parser.add_argument("--minimum", type=int, default=3, help="Minimum matched timing rounds")
    args = parser.parse_args()
    reports = []
    for path in args.files:
        with path.open() as f:
            records = [json.loads(line) for line in f] if path.suffix == ".jsonl" else [json.load(f)]
        check(records, "Empty file")
        for i, record in enumerate(records, 1):
            try:
                reports.append(verify(record))
            except (TypeError, KeyError, ValueError) as error:
                raise ValueError(f"{path.name} record {i}: {error}") from error
    summary = validate_lab(reports, args.minimum) if args.matched else None
    print(json.dumps(dict(trials=reports, matched=summary), allow_nan=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"Verification failed: {exc}")
