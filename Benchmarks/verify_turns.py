import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean, median
import struct
import sys
import uuid

from verify_phone import (BASELINE, DEFAULT_PROMPTS, IMPORTS, LAB_RILL, MODELS, NV, PROMPT_IDS,
                          RELEASES, check, check_build, check_precisions, check_prediction)

PROFILES = ("TensorFold Fast", *LAB_RILL, "TensorFold Exact")
TASKS = {"prefill": ("corpus-1", "corpus-6"), "chat": DEFAULT_PROMPTS}
LANGUAGES = ("chinese", "japanese", "russian", "spanish", "finnish", "arabic")
STOPS = {248044, 248046}
MINUTES = (5, 10, 15, 30, 60)
REST_INTERVALS = (0, 15, 30, 60, 120)


def windows(rows, *, session=None, partial=False):
    if not any("window" in r for r in rows):
        return {}
    first = rows[0].get("window")
    check(isinstance(first, dict), "Mixed queued and unqueued records")
    key = first["session"]
    count = first["count"]
    rest = first["restSeconds"]
    check(isinstance(key, str) and str(uuid.UUID(key)).upper() == key and (session is None or session == key),
          "Wrong queue session")
    check(type(count) is int and len(rows) <= count <= 1024 and (partial or len(rows) == count),
          "Incomplete trial queue")
    check(type(rest) is int and rest in REST_INTERVALS, "Invalid queue rest interval")
    spans = {}
    attempts = "thermalRetries" in first
    transfer_history = "transferRetried" in first
    rechecks = "transferRechecks" in first
    check(not rechecks or transfer_history, "Missing transfer retry history")
    check(not transfer_history or attempts, "Missing thermal history")
    current = None
    for i, row in enumerate(rows):
        w = row.get("window")
        check(isinstance(w, dict), "Missing trial window")
        counts(w, "sequence", "count", "minutes", "restSeconds")
        check(w["session"] == key and w["count"] == count and w["sequence"] == i and
              w["minutes"] in MINUTES and w["restSeconds"] == rest and row.get("restSeconds", rest) == rest,
              "Mixed trial queues, rest intervals or sequence")
        if w["id"] != current or not i:
            current = w["id"]
            check(isinstance(current, str) and str(uuid.UUID(current)).upper() == current and current not in spans,
                  "Invalid or repeated window")
            check(row.get("task") != "reuse" or not row["shared"] or row["index"] == 0,
                  "A shared reply block cannot span windows")
            spans[current] = dict(minutes=w["minutes"], trials=0)
        check(spans[current]["minutes"] == w["minutes"], "Window duration changed")
        span = spans[current]
        check(("thermalRetries" in w) == ("coolingSeconds" in w) == attempts, "Incomplete thermal history")
        if attempts:
            counts(w, "thermalRetries", "coolingSeconds")
            check(span.get("cooling_seconds", 0) <= w["coolingSeconds"] <= w["minutes"] * 60, "Invalid cooling time")
            span["cooling_seconds"] = w["coolingSeconds"]
            span["thermal_retries"] = span.get("thermal_retries", 0) + w["thermalRetries"]
            if w["thermalRetries"]:
                check(row.get("task") != "reuse" or not row["shared"], "Retried part of a shared session")
                span.setdefault("retried_trials", []).append(i + 1)
        check(("transferRetried" in w) == transfer_history, "Incomplete transfer retry history")
        if transfer_history:
            check(type(w["transferRetried"]) is bool, "Invalid transfer retry")
            retried = span.setdefault("transfer_retried_trials", [])
            if w["transferRetried"]:
                check(row.get("task") != "reuse" or not row["shared"], "Retried part of a shared session")
                retried.append(i + 1)
        check(("transferRechecks" in w) == rechecks, "Incomplete transfer recheck history")
        if rechecks:
            counts(w, "transferRechecks")
            last = span.get("transfer_rechecks", 0)
            check(w["transferRechecks"] >= last, "Invalid transfer recheck count")
            if row.get("task") == "reuse" and row["shared"] and row["index"]:
                check(w["transferRechecks"] == last, "Rechecked part of a shared session")
            span["transfer_rechecks"] = w["transferRechecks"]
        span["trials"] += 1
    return dict(session=key, rest_seconds=rest, windows=list(spans.values()))


def counts(row, *keys):
    check(all(type(row.get(k)) is int and row[k] >= 0 for k in keys), "Invalid counters")


def check_rill(row, tag, steps, budget, prompt_batch=1024):
    r = row["rill"]
    check(r.get("openingExperts", 0) == 0, "Idle preloading must be off for comparisons")
    if "tensorPanelDispatches" in r or "foldedExpertTiles" in r:
        counts(r, "tensorPanelDispatches", "foldedExpertTiles", "tensorDispatches")
        check(r["tensorPanelDispatches"] <= r["tensorDispatches"] and
              (not r["foldedExpertTiles"] or r["expertBits"] == 2.5), "Inconsistent prefill kernels")
    bits, rate = LAB_RILL[row["profile"]][1], RELEASES[tag][1]
    counts(r, "cacheBytes", "cacheHits", "cacheMisses", "position", "predictedReads",
           "usefulPredictions", "verifiedPairs", "acceptedPairs", "draftBytes", "preparedBytes",
           "mappedBytes", "proposedTokens", "promptBatch", "promptRewinds")
    check(r["cacheBytes"] == row["actualCacheBytes"] and 0 <= budget-r["cacheBytes"] < 2 << 20,
          "Cache budget changed")
    check(type(r["residentBits"]) is int and r["residentBits"] == bits and r["expertBits"] == rate and
          r.get("nativeHeadBits", 0) == (4 if tag in ("2.65", "K2") else 0), "Wrong model precision")
    check(r["promptBatch"] == prompt_batch and r["position"] == row["tokens"]+steps and
          r["promptRewinds"] == 0, "Inconsistent prompt evaluation")
    if "boundAttentionBytes" in r:
        counts(r, "boundAttentionBytes", "attentionBytes")
        row_bytes = (10 + int(row["prediction"])) * 2048
        bound, extra = divmod(r["boundAttentionBytes"], row_bytes)
        check(r["attentionBytes"] == 4096 * row_bytes and not extra and
              bound in (512, 1024, 2048, 4096) and r["position"] <= bound, "Invalid attention allocation")
    check(r["preparedBytes"] >= r["mappedBytes"] > 0 and type(r["reusedWeights"]) is bool,
          "Prepared weights unavailable")
    if "residencyRequests" in r or "compactDrafts" in r:
        counts(r, "residencyRequests", "compactDrafts")
        eligible = row["prediction"] and bits in (4, 6) and r.get("nativeHeadBits") == 4
        check(r["residencyRequests"] <= int(eligible and row["tokens"] <= 128 and r["reusedWeights"]) and
              r["compactDrafts"] in (0, r["proposedTokens"] if eligible else 0), "Inconsistent prediction kernels")
    check(r["verifiedPairs"] == row["verified"] and r["acceptedPairs"] == row["accepted"] and
          bool(r["draftBytes"]) == row["prediction"], "Prediction telemetry differs")
    check(("filteredProposals" in r) == ("filteredFirst" in r), "Incomplete draft filters")
    filtered = r.get("filteredProposals",0)
    check_prediction(dict(steps=steps, passes=row["passes"], proposals=r["proposedTokens"],
                          filtered=filtered, filtered_first=r.get("filteredFirst",0),
                          verified=row["verified"], accepted=row["accepted"],
                          triple_passes=r["verifiedTriples"], quad_passes=r["verifiedQuads"],
                          full_triples=r["acceptedTriples"], full_quads=r["acceptedQuads"],
                          prediction_width=r["predictionWidth"]), row["prediction"])

    rows = row["tokens"] + row["passes"] + r["proposedTokens"] - filtered
    check(r["cacheHits"]+r["cacheMisses"] == rows*40*8 and r["usefulPredictions"] <= r["predictedReads"],
          "Inconsistent expert counters")


def verify(row, *, prompt_batch=1024):
    check("error" not in row, str(row.get("error", "")))
    check_build(row)
    check(row["platform"] in ("iOS", "macOS") and row["hardware"] and row["operatingSystem"],
          "Missing platform")
    if row.get("transferHash") is not None:
        check(re.fullmatch(r"[a-f0-9]{64}", row["transferHash"]), "Invalid transfer hash")
    task, name, profile = row["task"], row["name"], row["profile"]
    if task == "languages":
        check(name in LANGUAGES and profile in LAB_RILL, "Unknown language trial")
    else:
        check(task in TASKS and name in TASKS[task] and profile in PROFILES, "Unknown trial")
    spec = PROMPT_IDS[name]
    counts(row, "tokens", "passes", "verified", "accepted", "cacheMiB", "actualCacheBytes", "round", "limit")
    check(row["tokens"] == spec["tokens"] and row["tokenHash"] == spec["token_sha256"] and
          row["textHash"] == spec["text_sha256"], "Unexpected prompt")
    chat, mtp = task in ("chat", "languages"), row["prediction"]
    if "targetTraceHash" in row:
        trace = row["targetTraceHash"]
        check("projectedCacheMisses" in row and task == "chat" and profile in LAB_RILL
              and isinstance(trace, str) and re.fullmatch(r"[a-f0-9]{64}", trace), "Invalid target score digest")
    logits = row.get("prefillLogitsHash")
    if "prefillLogitsHash" in row:
        check(not chat and profile in LAB_RILL and isinstance(logits, str) and
              re.fullmatch(r"[a-f0-9]{64}", logits), "Unexpected prompt logits digest")
    check(prompt_batch == 1024 or (prompt_batch == 128 and chat and row["tokens"] <= 128),
          "Invalid reply batch")
    check(type(mtp) is bool and (chat or not mtp) and row["limit"] == (128 if chat else 1),
          "Unexpected mode")
    ids = row["samples"]
    check(isinstance(ids, list) and (2 if chat else 1) <= len(ids) <= row["limit"] and
          all(type(i) is int and 0 <= i < 248320 for i in ids) and STOPS.isdisjoint(ids[:-1]) and
          (len(ids) == row["limit"] or ids[-1] in STOPS), "Invalid sampled tokens")
    digest = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
    check(digest == row["outputHash"], "Output digest differs")
    steps = len(ids)-1
    check(row["passes"]+row["accepted"] == steps and row["accepted"] <= row["verified"] and
          (mtp or not row["verified"]), "Inconsistent prediction counts")
    check(("decodeSeconds" in row) == chat, "Unexpected timing fields")
    for key in ["loadSeconds", "prefillSeconds"] + (["decodeSeconds"] if chat else []):
        t = row[key]
        check(type(t) in (float, int) and math.isfinite(t) and t > 0, "Invalid "+key)
    if "timing" in row:
        check(chat and profile in LAB_RILL and "projectedCacheMisses" not in row,
              "Unexpected Rill reply timing")
        check_timing(row)
    budget = row["cacheMiB"] << 20
    check(0 < row["actualCacheBytes"] <= budget, "Invalid cache")
    packed = "baselinePredictorHash" in row
    if packed:
        check(profile.startswith("TensorFold") and mtp and row.get("transferHash") and
              row["baselinePredictorHash"] == NV["predictor"]["sha256"], "Unexpected TensorFold draft file")
    if profile.startswith("TensorFold"):
        stride = (960 if profile.endswith("Fast") else 1728)*1024
        check(row["revision"] == BASELINE and "rill" not in row, "Wrong baseline")
        check(row["actualCacheBytes"] == budget//stride*stride, "Baseline cache changed")
        check(row["verified"] <= row["passes"] and (not mtp or row["passes"] > 0),
              "Invalid baseline predictions")
    else:
        tag = LAB_RILL[profile][0]
        check(row["revision"] == (IMPORTS if tag == "K2" else MODELS)[tag], "Wrong checkpoint revision")
        check_rill(row, tag, steps, budget, prompt_batch)
    units = steps if chat else row["tokens"]
    seconds = row["decodeSeconds" if chat else "prefillSeconds"]
    return dict(name=name, mode=profile+(" + MTP NVFP4" if packed else " + MTP" if mtp else ""), units=units, seconds=seconds,
                tokens_s=units/seconds, prefill_s=row["prefillSeconds"], load_s=row["loadSeconds"],
                round=row["round"], output_sha256=digest, platform=row["platform"], simulator=row["simulator"],
                **({"timing": row["timing"]} if "timing" in row else {}),
                **({"prefill_logits_sha256": logits} if logits else {}))


def check_timing(row):
    t = row["timing"]
    keys = {"setupSeconds", "firstTokenSeconds", "totalSeconds"}
    check(isinstance(t, dict) and keys <= t.keys() <= keys | {"firstTextSeconds"} and
          all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in t.values()),
          "Invalid Rill reply timing")
    sampled = t["firstTokenSeconds"]
    complete = t["totalSeconds"]
    prefilled = row["loadSeconds"]+t["setupSeconds"]+row["prefillSeconds"]
    check(prefilled-1e-6 <= sampled <= t.get("firstTextSeconds", complete) <= complete and
          math.isclose(prefilled+row["decodeSeconds"], complete, abs_tol=1e-6, rel_tol=0),
          "Inconsistent Rill reply timing")


def reply_times(turns):
    if "timing" in turns[0]:
        rows = [r["timing"] for r in turns]
        text = [r["firstTextSeconds"] for r in rows if "firstTextSeconds" in r]
        return dict(pooled_tokens_s=sum(r["units"] for r in turns)/math.fsum(r["seconds"] for r in turns),
                    mean_first_token_s=fmean(r["firstTokenSeconds"] for r in rows),
                    mean_total_s=fmean(r["totalSeconds"] for r in rows),
                    median_first_token_s=median(r["firstTokenSeconds"] for r in rows),
                    median_first_text_s=median(text) if text else None, replies_with_text=len(text),
                    median_total_s=median(r["totalSeconds"] for r in rows))
    first = [r["load_s"]+r["prefill_s"] for r in turns]
    total = [start+r["seconds"] for start,r in zip(first, turns)]
    return dict(median_load_and_prefill_s=median(first), median_load_prefill_and_decode_s=median(total))


def matched(rows, minimum=3, *, prompt_batch=1024, rill_only=False):
    check(rows and minimum >= 1, "No matched trials")
    timing = windows(rows)
    projection = rill_only and "projectedCacheMisses" in rows[0]
    if projection:
        check(rows[0]["task"] == "chat", "Cache replay requires short chat turns")
        prompt_batch = 128
    records = [verify(r, prompt_batch=prompt_batch) for r in rows]
    anchor = rows[0]
    check(anchor["platform"] == "iOS" and not anchor["simulator"] and
          re.fullmatch(r"iPhone\d+,\d+", anchor["hardware"]), "Physical iPhone required")
    check(anchor.get("transferHash"), "Use a verified comparison transfer")
    if rill_only:
        check(anchor["build"].get("tensorLibrarySHA256") and not anchor["build"].get("debugLibrarySHA256"),
              "Use a Release build with the TensorOps library")
    timed = {"timing" in r for r in rows if r["profile"] in LAB_RILL}
    check(len(timed) <= 1, "Mixed Rill reply clocks")
    traced = projection and ("source" in anchor["build"] or any("targetTraceHash" in r for r in rows))
    traces = {}
    output = {}
    conditions = set()
    for r in rows:
        check(("projectedCacheMisses" in r) == projection, "Mixed cache replay and timing rows")
        if projection:
            if traced:
                check("targetTraceHash" in r, "Missing target score digest")
                hashes = traces.setdefault(r["profile"], {})
                check(hashes.setdefault(r["name"], r["targetTraceHash"]) == r["targetTraceHash"],
                      "Target logits, sampled tokens or RNG changed with prediction")
            values = r["projectedCacheMisses"]
            budget = anchor["cacheMiB"]
            sizes = {str(budget)} | {str(n) for n in (2304, 3072, 4096, 4608, 5120, 6144, 8192) if n > budget}
            check(isinstance(values, dict) and set(values) == sizes and
                  all(type(v) is int and 0 <= v <= r["rill"]["cacheHits"]+r["rill"]["cacheMisses"] for v in values.values())
                  and values[str(budget)] == r["rill"]["cacheMisses"] and not r["rill"].get("cacheReductions"),
                  "Invalid projected misses or mismatched replay control")
        for key in ("hardware", "platform", "simulator", "operatingSystem", "build", "transferHash",
                    "cacheMiB", "task"):
            check(r.get(key) == anchor[key], "Mixed "+key)
        check(not r["lowPower"] and r["thermalStart"] == r["thermalEnd"] == "nominal",
              "Thermal or Low Power Mode confounder")
        key = r["name"], r["profile"]
        signature = r["outputHash"], r.get("prefillLogitsHash")
        if rill_only and r["task"] == "prefill":
            check(re.fullmatch(r"[a-f0-9]{64}", signature[1] or ""), "Missing prompt logits digest")
        check(output.setdefault(key, signature) == signature,
              "Output changed between repeats or prediction modes")
        conditions.add((r["profile"], r["prediction"]))
    check(len({r.get("baselinePredictorHash") for r in rows
               if r["prediction"] and r["profile"].startswith("TensorFold")}) <= 1,
          "Mixed TensorFold prediction formats")
    check_precisions({profile for profile, _ in conditions})
    modes = sorted(conditions, key=lambda mode: (PROFILES.index(mode[0]), mode[1]))
    if rill_only:
        check(all(p.startswith(("Rill", "iEXL3")) for p, _ in modes), "Use an iEXL3-only transfer")
    else:
        check(any(p.startswith(("Rill", "iEXL3")) for p, _ in modes) and any(p.startswith("TensorFold") for p, _ in modes),
              "Include both engines")
    check(all((p, False) in conditions for p, _ in modes), "Missing serial controls")
    languages = anchor["task"] == "languages"
    check(not languages or rill_only, "Language trials require a Rill-only transfer")
    names = LANGUAGES if languages else TASKS[anchor["task"]]
    rounds, extra = divmod(len(rows), len(modes)*len(names))
    check((rounds == 1 if projection else rounds >= minimum) and not extra, "Incomplete rounds")
    by_mode = {mode: [[] for _ in range(rounds)] for mode in modes}
    for i, (row, metric) in enumerate(zip(rows, records)):
        turn, slot = divmod(i, len(modes))
        repeat, part = divmod(turn, len(names))
        mode = modes[(repeat+part+slot) % len(modes)]
        check(row["round"] == repeat and row["name"] == names[part] and
              (row["profile"], row["prediction"]) == mode, "Missing or out-of-order trial")
        by_mode[mode][repeat].append(metric)
    summary = {}
    if projection:
        for row, metric in zip(rows, records):
            mode = summary.setdefault(metric["mode"], {})
            for size, misses in row["projectedCacheMisses"].items():
                mode[size] = mode.get(size, 0) + misses
        return dict(**timing, task="cache", hardware=anchor["hardware"], cache_mib=anchor["cacheMiB"],
                    os=anchor["operatingSystem"], build=anchor["build"], transfer_hash=anchor["transferHash"],
                    rounds=rounds, projected_misses=summary, **({"target_trace_sha256": traces} if traced else {}))
    for groups in by_mode.values():
        rates = [sum(m["units"] for m in g)/math.fsum(m["seconds"] for m in g) for g in groups]
        reply = rill_only and anchor["task"] != "prefill"
        clocks = reply_times([m for g in groups for m in g]) if reply and "timing" in groups[0][0] else {}
        summary[groups[0][0]["mode"]] = dict(median_tokens_s=median(rates), rounds=rates, **clocks,
            prompts={name: dict(median_tokens_s=median(g[i]["tokens_s"] for g in groups),
                                median_prefill_s=median(g[i]["prefill_s"] for g in groups),
                                median_load_s=median(g[i]["load_s"] for g in groups),
                                **(reply_times([g[i] for g in groups]) if reply else {}),
                                output_sha256=groups[0][i]["output_sha256"],
                                **({"prefill_logits_sha256": groups[0][i]["prefill_logits_sha256"]}
                                   if "prefill_logits_sha256" in groups[0][i] else {}))
                     for i, name in enumerate(names)})
    cold = [i+1 for i,r in enumerate(rows) if r.get("rill", {}).get("reusedWeights") is False]
    return dict(**timing, task=anchor["task"], hardware=anchor["hardware"], os=anchor["operatingSystem"],
                **({"cold_weight_trials": cold} if rill_only else {}),
                build=anchor["build"], transfer_hash=anchor["transferHash"], cache_mib=anchor["cacheMiB"],
                rounds=rounds, summary=summary)


STARTUP_PROMPTS = ("code", "writing", "corpus-6")
STARTUP_MODES = ("serial", "automatic", "prepared")


def startup_mode(row, name, sequence):
    trial, arm = divmod(sequence, len(STARTUP_MODES))
    repeat, prompt = divmod(trial, len(STARTUP_PROMPTS))
    mode = STARTUP_MODES[(arm + repeat + prompt) % len(STARTUP_MODES)]
    v = row.get("startup")
    check(isinstance(v, dict) and v.get("mode") == mode and row["prediction"] is (mode != "serial")
          and row["shared"] is False and row["index"] == arm and row["round"] == repeat and row["name"] == name,
          "Unexpected startup order")
    counts(v, "earlyExperts", "earlyReadBytes", "panels", "residencyRequests", "compactDrafts",
           "context", "requestedCacheMiB", "requestedBits", "width", "batch")
    check(v["context"] == 8192 and v["batch"] == 1024 and not v["requestedBits"] and not v["requestedCacheMiB"]
          and v["width"] == (1 if mode == "serial" else 4) and row["residentBits"] == 6,
          "Unexpected automatic memory tier")
    budget = v.get("cacheBudgetBytes", 4096 << 20)
    check(type(budget) is int and budget == row["cacheMiB"] << 20 and row["cacheMiB"] in (4096, 4352, 4608),
          "Unexpected automatic cache budget")
    visible = v.get("visibleSeconds")
    check(type(visible) in (float, int) and row["firstSeconds"] <= visible <= row["totalSeconds"],
          "Invalid first text timestamp")
    lead = v["preparationSeconds"]
    check(type(lead) in (float, int) and math.isfinite(lead) and
          (2 <= lead <= 2.5 if mode == "prepared" else lead == v["earlyExperts"] == v["earlyReadBytes"] == 0)
          and bool(v["earlyExperts"]) == bool(v["earlyReadBytes"])
          and v["earlyReadBytes"] >= v["earlyExperts"] and v["residencyRequests"] <= 1
          and (mode != "serial" or not v["residencyRequests"] and not v["compactDrafts"]),
          "Invalid startup preparation")
    return mode


def reuse(rows, minimum=3):
    timing = windows(rows)
    startup = rows[0].get("task") == "startup"
    names = STARTUP_PROMPTS if startup else TASKS["chat"]
    rounds, extra = divmod(len(rows), len(names)*(len(STARTUP_MODES) if startup else 2))
    check(rounds >= max(3, minimum) and not extra, "Incomplete session blocks")
    anchor = rows[0]
    check(anchor["platform"] == "iOS" and anchor["hardware"] == "iPhone19,4" and not anchor["simulator"]
          and anchor["profile"] in ("Rill 2.65 Q4", "Rill 2.65 Q6", "iEXL3 2.65 Q4", "iEXL3 2.65 Q6") and anchor["build"].get("tensorLibrarySHA256")
          and not anchor["build"].get("debugLibrarySHA256") and re.fullmatch(r"[a-f0-9]{64}", anchor["transferHash"]),
          "Expected a verified Release build and the physical Duo")
    if startup:
        check(timing and rounds <= 8 and "residentBits" in anchor and anchor["build"].get("source"),
              "Missing startup queue or source information")
    replies = {}
    samples = ({name: {mode: [] for mode in STARTUP_MODES} for name in names} if startup
               else {"fresh": [], "reset": [], "opening": []})
    for i, row in enumerate(rows):
        check("error" not in row and "study" not in row, "Invalid session record")
        check_build(row)
        bits = row.get("residentBits", 4)
        check(("residentBits" in row) == ("residentBits" in anchor) and type(bits) is int and
              bits == LAB_RILL[anchor["profile"]][1], "Wrong session precision")
        for field in ("hardware", "platform", "simulator", "operatingSystem", "build", "transferHash",
                      "profile", "cacheMiB", "actualCacheBytes", "restSeconds"):
            check(row[field] == anchor[field], "Mixed "+field)
        counts(row, "round", "index", "restSeconds", "tokens", "generated", "misses", "readBytes", "footprintBytes",
               "actualCacheBytes", "cacheMiB", "reductions")
        check(row["restSeconds"] in REST_INTERVALS and row["task"] == ("startup" if startup else "reuse"),
              "Mixed session trials")
        if startup:
            name = names[i // len(STARTUP_MODES) % len(names)]
            mode = startup_mode(row, name, i)
            check(("cacheBudgetBytes" in row["startup"]) == ("cacheBudgetBytes" in anchor["startup"]),
                  "Mixed automatic cache reporting")
        else:
            block, index = divmod(i, len(names))
            repeat, phase = divmod(block, 2)
            name = names[(repeat+index) % len(names)]
            check("startup" not in row and row["prediction"] is True and row["round"] == repeat and row["index"] == index
                  and row["shared"] is bool((repeat+phase)%2) and row["name"] == name, "Unexpected session order")
        check(row["tokens"] == PROMPT_IDS[name]["tokens"] and row["textHash"] == PROMPT_IDS[name]["text_sha256"]
              and row["generated"] == (24 if name == "corpus-6" else 128) and re.fullmatch(r"[a-f0-9]{64}", row["replyHash"])
              and replies.setdefault(name, row["replyHash"]) == row["replyHash"], "Different prompt or reply")
        check(row["actualCacheBytes"] and 0 <= (row["cacheMiB"] << 20)-row["actualCacheBytes"] < 2 << 20
              and not row["reductions"] and not row["lowPower"] and
              {row["thermalStart"], row["thermalEnd"]} <= ({"nominal"} if timing or row["restSeconds"] else {"nominal","fair"}),
              "Invalid cache or device state")
        check(all(type(row[k]) in (float,int) and math.isfinite(row[k]) and row[k] > 0
                  for k in ("loadSeconds", "firstSeconds", "totalSeconds", "decodeRate")) and
              row["loadSeconds"] < row["firstSeconds"] < row["totalSeconds"], "Invalid session timing")
        if startup:
            samples[name][mode].append(row)
        else:
            samples["opening" if not index else "reset" if row["shared"] else "fresh"].append(row)

    def report(group):
        metrics = {k: median(r[k] for r in group)
                   for k in ("loadSeconds", "firstSeconds", "totalSeconds", "decodeRate", "misses", "readBytes")}
        if startup:
            metrics.update({k: median(r["startup"][k] for r in group)
                            for k in ("preparationSeconds", "visibleSeconds", "earlyExperts", "earlyReadBytes", "panels",
                                      "residencyRequests", "compactDrafts")})
            metrics["includingPreparation"] = median(r["firstSeconds"] + r["startup"]["preparationSeconds"] for r in group)
            metrics["allReadBytes"] = median(r["readBytes"] + r["startup"]["earlyReadBytes"] for r in group)
        return metrics

    summary = {key: ({mode: report(group) for mode, group in item.items()} if startup else report(item))
               for key, item in samples.items()}
    return dict(task=anchor["task"], hardware=anchor["hardware"], cache_mib=anchor["cacheMiB"], rounds=rounds,
                **(timing or {"rest_seconds": anchor["restSeconds"]}),
                transfer_hash=anchor["transferHash"], build=anchor["build"], os=anchor["operatingSystem"],
                fair_trials=sum("fair" in (r["thermalStart"],r["thermalEnd"]) for r in rows),
                summary={anchor["profile"]: summary})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path, help="Results-*.jsonl exported by Rill Lab")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--matched", action="store_true", help="Require a complete physical phone comparison")
    mode.add_argument("--iexl3-only", "--rill-only", dest="rill_only", action="store_true", help="Verify a complete iEXL3-only physical phone run")
    parser.add_argument("--manifest", type=Path, help="Check a standalone transfer against the pinned model files")
    parser.add_argument("--minimum", type=int, default=3, help="Minimum complete timing rounds")
    args = parser.parse_args()
    if args.manifest and not args.rill_only:
        parser.error("--manifest requires --rill-only")
    import verify_duo
    rows, _ = verify_duo.read_export(args.file)
    check(rows and all(isinstance(r, dict) for r in rows), "Expected trial records")
    if args.rill_only and rows[0].get("task") in ("reuse", "startup"):
        result = reuse(rows, args.minimum)
    else:
        result = (matched(rows, args.minimum, rill_only=args.rill_only)
                  if args.matched or args.rill_only else [verify(r) for r in rows])
    if args.manifest:
        verify_duo.check_transfer(args.manifest, result, rows, rill_only=True)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        sys.exit(f"Verification failed: {exc}")
