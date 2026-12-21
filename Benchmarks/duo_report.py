from html import escape
from pathlib import Path
from statistics import median
from string import Template
import math

from verify_phone import check

NAMES = {"iEXL3 2.17": "Compact", "iEXL3 K2": "Compact Plus",
         "iEXL3 2.65": "Balanced", "iEXL3 2.65 Q6": "Balanced · 6-bit resident",
         "iEXL3 2.65 Q4": "Balanced · 4-bit resident", "iEXL3 4.17": "Precision"}


def title(key):
    base, _, suffix = key.partition(" + ")
    name = NAMES.get(base, base)
    if suffix:
        name += " + " + ("BF16" if base.startswith("TensorFold") and suffix == "MTP"
                         else "NVFP4" if suffix == "MTP NVFP4" else suffix)
    return escape(name)


def family(key):
    return "iexl3" if key.startswith("iEXL3 ") else "tf"


def table(headers, rows, caption):
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = []
    for key, cells in rows:
        values = "".join(f'<td>{escape(str(v))}</td>' for v in cells)
        body.append(f'<tr class="{family(key)}"><th scope="row">{title(key)}</th>{values}</tr>')
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="{escape(caption)}">'
            f'<table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def chart(result):
    rates, scores = result["decode_tps"], result["scores"]
    fastest = max(max(run) for run in rates.values())
    highest = max(max(0, score["mean_kl"]) for score in scores.values()) or 1

    def bar(value, high, digits, runs=()):
        check(math.isfinite(value) and math.isfinite(high), "Invalid chart value")
        points = "".join(f'<i style="left:{100*x/high:.4f}%" title="Round {i} · {x:.2f}"></i>'
                         for i, x in enumerate(runs, 1))
        return (f'<span class="track" aria-hidden="true"><em style="width:{100*max(0,value)/high:.4f}%"></em>'
                f'{points}</span><b>{value:.{digits}f}</b>')

    return "".join(f'<div class="plot {family(k)}"><span>{title(k)}</span>'
                   + bar(s["median_tps"], fastest, 2, rates[k]) + bar(s["mean_kl"], highest, 5)
                   + "</div>" for k, s in scores.items())


def pairs(result):
    rows = []
    for item in result["pairs"]:
        a, b = item["candidate"], item["control"]
        first, second = (result["decode_tps"][k] for k in (a, b))
        leave_out = [median(first[:i]+first[i+1:])/median(second[:i]+second[i+1:])
                     for i in range(result["rounds"])]
        ratio, delta = item["speed_ratio"], item["kl_delta"]
        check(all(map(math.isfinite, [ratio, delta, *leave_out])), "Invalid comparison ratio")
        cells = [b.removeprefix("TensorFold "), "Yes" if item["faster_and_lower_kl"] else "No",
                 f"{ratio:.3f}×", f"{delta:+.5f}", f'{item["rounds_faster"]}/{len(first)}',
                 f"{min(leave_out):.3f}–{max(leave_out):.3f}×"]
        rows.append((a, cells))
    return table(["iEXL3", "TensorFold", "Both", "Speed", "Δ mean KL", "Wins", "Drop one round"],
                 rows, "Each iEXL3 profile against each TensorFold control")


def conversations(result):
    if "chat" not in result:
        return ""
    sections = []
    prediction = any(" + " in k for k in result["chat"])
    for phase, name, headers, note in [
        ("prefill", "Reading prompts", ["627 tokens", "3,652 tokens"],
         "Both engines receive identical tokens. Rates exclude loading and generation."),
        ("chat", "Generating answers", ["Code", "Writing", "List", "Proof"],
         "Greedy replies stop at the end marker or 128 samples. The initial token belongs to prompt processing. "
         "Different models can choose different answers.")]:
        if phase not in result:
            continue
        group = result[phase]

        keys = ("corpus-1", "corpus-6") if phase == "prefill" else ("code", "writing", "list", "proof")
        rows = []
        for profile, scores in group.items():
            pooled = scores["median_tokens_s"]
            speeds = [scores["prompts"][key]["median_tokens_s"] for key in keys]
            check(all(map(math.isfinite, [pooled, *speeds])), "Invalid prompt rates")
            rows.append((profile, [f"{value:.2f}" for value in (pooled, *speeds)]))
        grid = table(["Profile", "Pooled", *headers], rows, name)
        if phase == "chat" and prediction:
            note += " Each tested prediction mode reproduced its serial output."
        sections.append(f"<section><h2>{name}</h2><p>{note}</p>{grid}</section>")
    if "prefill" not in result:
        return "".join(sections)
    return ('<h2 class="group">Prompt and reply tests</h2><p>Median tokens per second. Each round’s pooled '
            'rate divides the total steps by total time. The other columns show each prompt separately.</p>'
            + "".join(sections))


def reply_chart(result):
    rows = result["chat"]
    maximum = max(max(row["rounds"]) for row in rows.values())
    check(math.isfinite(maximum) and maximum > 0, "Invalid reply rates")
    plots = []
    for key, row in rows.items():
        rate = row["median_tokens_s"]
        points = "".join(f'<i style="left:{100*x/maximum:.4f}%" title="Round {i} · {x:.2f}"></i>'
                         for i, x in enumerate(row["rounds"], 1))
        plots.append(f'<div class="plot {family(key)}" style="grid-template-columns:37% 1fr 54px">'
                     f'<span>{title(key)}</span><span class="track" aria-hidden="true">'
                     f'<em style="width:{100*rate/maximum:.4f}%"></em>{points}</span><b>{rate:.2f}</b></div>')
    rates = table(["Profile"]+[f"Round {i+1}" for i in range(result["rounds"])],
                  [(k, [f"{value:.2f}" for value in v["rounds"]]) for k, v in rows.items()], "Generation rates")
    return ('<section><h2>Reply speed · tokens per second</h2>'
            '<p>Each dot represents one round of four prompts. The bar shows the median across rounds. '
            'Each round divides total generated steps by total decode time. Opening, prompt processing and '
            'one warm-up per mode are excluded.</p>' + "".join(plots) + '</section>'
            '<details><summary>All reply rates · tokens per second</summary>' + rates + '</details>')


def render(result, entries, checksum):
    replies = result.get("suite") == "replies"
    check(result.get("diagnostic") is False and (result.get("chat") if replies else result.get("pairs")),
          "A physical comparison is required")
    quality = {e["record"]["profile"]: e["record"] for e in entries if e["phase"] == "quality"}
    rows, timings = [], []
    for k in ([] if replies else result["profiles"]):
        record = quality[k]
        stats = record["quality"]
        rows.append((k, [f'{stats["median"]:.5f}', f'{stats["p95"]:.5f}', f'{max(stats["perPosition"]):.5f}',
                         f'{record["agreement"]:.2%}', f'{result["actual_cache_bytes"][k]/2**20:,.1f}']))
        timings.append((k, [f"{rate:.2f}" for rate in result["decode_tps"][k]]))

    fingerprints = [("Session", result["session"]), ("JSONL file", checksum),
                    ("Model transfer", result["transfer_hash"])]
    if replies:
        fingerprints.extend(dict((e["record"]["name"], e["record"]["tokenHash"]) for e in entries).items())
    else:
        fingerprints.extend([("BF16 reference", entries[0]["record"]["referenceHash"]),
                             ("Token trace", entries[0]["record"]["tokenHash"])])
    fingerprints += [(key, value) for key, value in result["build"].items()
                     if key in ("executableSHA256", "shadersSHA256", "tensorLibrarySHA256")]
    hashes = "".join(f"<dt>{escape(label)}</dt><dd>{escape(value)}</dd>" for label, value in fingerprints)
    fp = Path(__file__).with_name("duo_report.html")
    source = fp.read_text(encoding="utf-8")
    if replies:
        head, end, rest = source.partition("</header>")
        _, marker, tail = rest.partition("$conversations")
        check(end and marker, "Incomplete report template")
        source = head + end + "\n$plots\n" + marker + tail
    conditions = f' · {result["rest_seconds"]} s rest per trial' if result.get("rest_seconds") else ""
    if len(result.get("windows", [])) > 1:
        conditions += f' · {len(result["windows"])} separate foreground windows'
    windows = result.get("windows", [])
    if windows and "thermal_retries" in windows[0]:
        conditions += f' · {sum(w["thermal_retries"] for w in windows)} thermal retries'
        conditions += f' · {sum(w["cooling_seconds"] for w in windows)} s cooling'
    if windows and "transfer_retried_trials" in windows[0]:
        conditions += f' · {sum(len(w["transfer_retried_trials"]) for w in windows)} transfer retries'
    if windows and "transfer_rechecks" in windows[0]:
        conditions += f' · {sum(w["transfer_rechecks"] for w in windows)} transfer rechecks'
    return Template(source).substitute(
        os=escape(str(result["os"])), rounds=result["rounds"], count=result["records"],
        rest=conditions,
        cache=f'{result["cache_mib"]:,}', plots=reply_chart(result) if replies else chart(result),
        pairs="" if replies else pairs(result), hashes=hashes,
        quality=table(["Profile", "Median KL", "95th percentile", "Max KL", "Top 1", "Cache MiB"], rows,
                      "Divergence, top-token agreement and actual allocation"),
        rounds_table=table(["Profile"]+[f"Round {i+1}" for i in range(result["rounds"])],
                           timings, "Timed decode rounds"), conversations=conversations(result))


def publish(path, text):
    check(path.suffix.lower() == ".html", "Choose an .html filename")
    data = text.encode("utf-8")
    with path.open("xb") as file:
        try:
            file.write(data)
            file.flush()
        except BaseException:
            path.unlink(missing_ok=True)
            raise
