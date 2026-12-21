import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import uuid

import verify_phone
import verify_turns
from verify_phone import check
from verify_turns import PROFILES, TASKS, REST_INTERVALS

DUO = "iPhone19,4"
FORCED = ("warmup", "decode", "quality")


def schedule(profiles, rounds, chat, predictions):
    for phase in FORCED:
        for i in range(rounds if phase == "decode" else 1):
            for k in range(len(profiles)):
                yield phase, i, profiles[(i+k) % len(profiles)], "", False
    if chat:
        for phase in ("prefill", "chat"):
            modes = [(profile, enabled) for profile in profiles for enabled in (False, True)
                     if not enabled or (phase == "chat" and profile in predictions)]
            for i in range(rounds):
                for part, name in enumerate(TASKS[phase]):
                    for k in range(len(modes)):
                        profile, enabled = modes[(i+part+k) % len(modes)]
                        yield phase, i, profile, name, enabled


def replies_schedule(profiles, rounds, predictions):

    for profile in profiles:
        for enabled in (False, True):
            if not enabled or profile in predictions:
                yield "warmup", 0, profile, TASKS["chat"][0], enabled
    for job in schedule(profiles, rounds, True, predictions):
        if job[0] == "chat":
            yield job


def comparisons(scores, rates):
    results = []
    for candidate in scores:
        if not candidate.startswith("Rill "):
            continue
        for control in scores:
            if not control.startswith("TensorFold "):
                continue
            a, b = scores[candidate], scores[control]
            ratio = a["median_tps"] / b["median_tps"]
            delta = a["mean_kl"]-b["mean_kl"]
            results.append(dict(candidate=candidate, control=control, speed_ratio=ratio, kl_delta=delta,
                                rounds_faster=sum(x > y for x, y in zip(rates[candidate], rates[control])),
                                faster_and_lower_kl=ratio > 1 and delta < 0))
    return results


def verify(entries, diagnostic=False):
    return _validate(entries, diagnostic=diagnostic, partial=False)


def inspect_replies(entries):

    return _validate(entries, diagnostic=True, partial=True)


def _validate(entries, *, diagnostic, partial):
    check(entries and all(isinstance(e, dict) for e in entries), "Expected comparison records")
    check(all("error" not in e for e in entries), "The lab recorded an error")
    first = entries[0]
    suite = first.get("suite")
    check(suite in (None, "replies") and all(e.get("suite") == suite for e in entries),
          "Unknown or mixed comparison suites")
    replies = suite == "replies"
    if partial:
        check(diagnostic and replies and type(first["count"]) is int and len(entries) < first["count"],
              "Use this option only for an interrupted reply test")
    batch = 128 if replies else 1024
    rounds = first["rounds"]
    rest = first.get("restSeconds", 0)
    check(type(rest) is int and rest in REST_INTERVALS, "Invalid rest interval")
    check(isinstance(first["session"], str) and str(uuid.UUID(first["session"])).upper() == first["session"],
          "Invalid comparison session")
    check(type(rounds) is int and (1 if diagnostic and not partial else 3) <= rounds <= 8,
          "Unexpected round count")
    count = first["count"] if partial else len(entries)
    rows = []
    for index, e in enumerate(entries):
        check(type(e["sequence"]) is int and e["sequence"] == index and
              type(e["count"]) is int and e["count"] == count, "Out of order or incomplete export")
        check(e["session"] == first["session"] and type(e["rounds"]) is int and e["rounds"] == rounds,
              "Mixed comparison sessions or rounds")
        check(type(e.get("restSeconds", 0)) is int and e.get("restSeconds", 0) == rest,
              "Mixed rest intervals")
        check(isinstance(e["record"], dict), "Malformed record")
        rows.append(e["record"])

    anchor = rows[0]
    profiles = [p for p in PROFILES if any(row["profile"] == p for row in rows)]
    verify_phone.check_precisions(profiles)
    chat = any(e["phase"] in TASKS for e in entries)
    predictions = {r["profile"] for r in rows if r.get("prediction")}
    expected = list(replies_schedule(profiles, rounds, predictions) if replies
                    else schedule(profiles, rounds, chat, predictions))
    check(profiles and count == len(expected), "Incomplete comparison schedule")
    if not diagnostic or partial:
        check(not anchor["simulator"] and anchor["hardware"] == DUO, "Physical iPhone Duo required")
        check(anchor.get("transferHash"), "Use a verified comparison transfer")
        check(anchor["build"].get("tensorLibrarySHA256") and not anchor["build"].get("debugLibrarySHA256"),
              "Use the Release build with the TensorOps library")
    forced, outputs, actual = [], {}, {}
    turns = {phase: [] for phase in TASKS}
    rates = {p: [] for p in profiles}
    for e, row, (phase, repeat, profile, name, prediction) in zip(entries, rows, expected):
        for key in ("hardware", "operatingSystem", "simulator", "build", "cacheMiB", "transferHash"):
            check(row.get(key) == anchor.get(key), "Mixed "+key)
        check(e["phase"] == phase and row["profile"] == profile and type(row["round"]) is int and
              row["round"] == repeat and row.get("name", "") == name and row.get("prediction", False) is prediction,
              "Wrong phase, rotation or trial")
        check(actual.setdefault(profile, row["actualCacheBytes"]) == row["actualCacheBytes"],
              "Actual cache changed between tests")
        check(outputs.setdefault((profile, name), row["outputHash"]) == row["outputHash"],
              "Output changed between repeats, warm-up, scoring or prediction modes")
        if phase in FORCED and not replies:
            check("task" not in row and ("quality" in row) == (phase == "quality"), "Wrong forced trial")
            report = verify_phone.verify(row)
            check(report["lab"] and (report["mean_kl"] is not None) == (phase == "quality") and
                  (report["decode_tps"] is not None) == (phase != "quality"), "Missing measurement")
            if phase != "warmup":
                forced.append(report)
            if phase == "decode":
                rates[profile].append(report["decode_tps"])
        else:
            check(row["task"] == ("chat" if replies else phase), "Wrong conversation workload")
            verify_turns.verify(row, prompt_batch=batch)
            if phase != "warmup":
                turns[phase].append(row)
        if profile.startswith("Rill "):
            stats = row["rill"]
            tag = verify_phone.LAB_RILL[profile][0]
            check(stats.get("nativeHeadBits", 0) == (4 if tag in ("2.65", "K2") else 0) and
                  stats["promptBatch"] == batch, "Unexpected head or batch")
            check(stats["preparedBytes"] >= stats["mappedBytes"] > 0 and
                  (phase == "warmup" or stats["reusedWeights"] is True), "Prepared weights were not reused")
        if not diagnostic:
            check(not row["lowPower"] and row["thermalStart"] == row["thermalEnd"] == "nominal",
                  "Thermal or Low Power Mode confounder")
    result = dict(session=first["session"], records=len(rows), rounds=rounds, profiles=profiles,
                  hardware=anchor["hardware"], simulator=anchor["simulator"], os=anchor["operatingSystem"],
                  cache_mib=anchor["cacheMiB"], actual_cache_bytes=actual, build=anchor["build"],
                  transfer_hash=anchor.get("transferHash"), diagnostic=diagnostic, rest_seconds=rest)
    timing = verify_turns.windows(entries, session=first["session"], partial=partial)
    if timing:
        check(timing["rest_seconds"] == rest, "Window rest interval changed")
        result["windows"] = timing["windows"]
    if replies:
        result["suite"] = suite
        check(len({row.get("baselinePredictorHash") for row in rows
                   if row.get("prediction") and row["profile"].startswith("TensorFold")}) <= 1,
              "Mixed TensorFold prediction formats")
    if partial:
        modes = sum(phase == "warmup" for phase, *_ in expected)
        check(len(rows) >= modes and any(p.startswith("Rill ") for p in profiles) and
              any(p.startswith("TensorFold ") for p in profiles), "Need all warm-ups and both engines")
        observed = turns["chat"]
        width = modes * len(TASKS["chat"])
        completed, tail = divmod(len(observed), width)
        result.update(planned_records=count, complete_rounds=completed, trailing_trials=tail,
                      interrupted=True, warmups=modes,
                      confounded=[i for i, r in enumerate(rows) if r["lowPower"] or
                                  r["thermalStart"] != "nominal" or r["thermalEnd"] != "nominal"])
        result["observations"] = [dict(verify_turns.verify(r, prompt_batch=batch),
                                       sequence=modes+i) for i, r in enumerate(observed)]
        if completed and not result["confounded"]:


            raw = result["observations"]
            result["round_rates"] = []
            for start in range(0, width*completed, width):
                group = raw[start:start+width]
                rates = {}
                for label in dict.fromkeys(r["mode"] for r in group):
                    same = [r for r in group if r["mode"] == label]
                    rates[label] = sum(r["units"] for r in same) / math.fsum(r["seconds"] for r in same)
                result["round_rates"].append(rates)
        return result
    if diagnostic:
        return result
    if not replies:
        scores = verify_phone.validate_lab(forced, rounds)
        result.update(scores=scores, decode_tps=rates, pairs=comparisons(scores, rates))
    for phase, group in turns.items():
        if group:
            result[phase] = verify_turns.matched(group, rounds, prompt_batch=batch)["summary"]
    return result


def fields(pairs):
    record = dict(pairs)
    check(len(record) == len(pairs), "Duplicate JSON field")
    return record


def check_transfer(path, result, entries, *, rill_only=False):

    from verify_phone import CATALOG, NV
    with path.open("rb") as file:
        raw = file.read(65536)
    check(len(raw) < 65536 and hashlib.sha256(raw).hexdigest() == result["transfer_hash"],
          "Different transfer manifest")
    manifest = json.loads(raw, object_pairs_hook=fields)
    check(type(manifest["version"]) is int and manifest["version"] == 1 and
          isinstance(manifest["files"], list), "Invalid manifest version or inventory")
    parts = {}
    for part in manifest["files"]:
        name, size, sha = part["path"], part["size"], part["sha256"]
        check(name not in parts and type(size) is int and size > 0 and re.fullmatch("[a-f0-9]{64}", sha),
              "Duplicate or invalid transfer file")
        parts[name] = (size, sha)

    table = "ngram_embedding.safetensors"
    expected = {}
    if not rill_only or "reference.bf16" in parts:
        expected["reference.bf16"] = (400 * 248320 * 2, verify_phone.TRACE["referenceHash"])
    rows = entries if rill_only else [e["record"] for e in entries]
    profiles = {r["profile"] for r in rows} if rill_only else set(result["profiles"])
    drafted = {r["profile"] for r in rows if r.get("prediction")}
    for label, (tag, _) in verify_phone.LAB_RILL.items():
        prefix = "exl"+tag+"/"
        if label not in profiles and prefix+"config.json" not in parts:
            continue
        model = CATALOG[tag]
        for item in model["files"]:
            key = item["name"] if item["name"] == table else prefix+item["name"]
            expected[key] = (item["size"], item["sha256"])
        item = model["predictor"]
        if label in drafted or prefix+item["name"] in parts:
            expected[prefix+item["name"]] = (item["size"], item["sha256"])
    if rill_only:
        check(profiles <= verify_phone.LAB_RILL.keys() and parts == expected, "Unexpected Rill transfer")
        return
    for item in NV["files"]:
        expected["nv/"+item["name"]] = (item["size"], item["sha256"])


    if "nv/chat_template.jinja" in parts:
        template = NV["chatTemplate"]
        expected["nv/"+template["name"]] = (template["size"], template["sha256"])
    draft = NV["predictor"]
    if "nv/"+draft["name"] in parts or any(e["record"].get("baselinePredictorHash") for e in entries):
        expected["nv/"+draft["name"]] = (draft["size"], draft["sha256"])
    for name, files in (
        ("TensorFold Fast", {"nv/Qwen4-35B-A3B-NVFP4.experts_q2": 8084537344,
                             "nv/tf-resident-q4.bin": 1286914048}),
        ("TensorFold Exact", {"nv/tf-resident-q8.bin": 2430648320}),
    ):
        if name in profiles or parts.keys() & files.keys():
            for key, size in files.items():
                check(key in parts and parts[key][0] == size, "Incomplete TensorFold cache")
                expected[key] = parts[key]
    check(parts == expected, "Transfer does not match the pinned files for this comparison")


def read_export(path):


    checksum = hashlib.sha256()
    entries = []
    with path.open("rb") as file:
        for line in file:
            checksum.update(line)
            entries.append(json.loads(line.decode("utf-8"), object_pairs_hook=fields))
    return entries, checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnostic", action="store_true", help="Check records without ranking engines")
    mode.add_argument("--inspect-replies", action="store_true",
                      help="Check an unfinished reply schedule and list observations without ranking")
    mode.add_argument("--html", type=Path, help="Write a new offline comparison after all phone checks pass")
    mode.add_argument("--check-html", type=Path, help="Recompute and check an existing offline report")
    parser.add_argument("--manifest", type=Path, help="Check transfer.json and pins without reading the weights")
    args = parser.parse_args()
    entries, checksum = read_export(args.export)
    result = inspect_replies(entries) if args.inspect_replies else verify(entries, args.diagnostic)
    if args.manifest:
        check_transfer(args.manifest, result, entries)
    if args.check_html:
        import duo_report
        check(args.check_html.read_bytes() == duo_report.render(result, entries, checksum).encode("utf-8"),
              "Offline report differs from the verified export")
        print("Verified", args.check_html)
    elif args.html:
        import duo_report
        duo_report.publish(args.html, duo_report.render(result, entries, checksum))
        print("Verified", args.html)
    else:
        print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError) as error:
        sys.exit(f"Verification failed: {error}")
