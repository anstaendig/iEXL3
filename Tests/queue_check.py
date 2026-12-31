from contextlib import redirect_stdout
import io
from pathlib import Path
import importlib
import json
import os
import sys
import runpy
import tempfile
from unittest.mock import patch
import uuid

bench = Path(__file__).resolve().parents[1] / "Benchmarks"
sys.path.insert(0, str(bench))
import duo_report
import duo_run
import verify_duo
import verify_phone
import verify_turns


def identifier():
    return str(uuid.uuid4()).upper()


def queued(file, split):
    rows, _ = verify_duo.read_export(bench / "results" / file)
    ids = [identifier(), identifier()]
    session = rows[0].get("session", identifier())
    for i, row in enumerate(rows):
        row["window"] = dict(id=ids[int(i >= split)], session=session, sequence=i, count=len(rows),
                             minutes=5, restSeconds=row.get("restSeconds", 0))
    return rows


def rejects(fn, rows):
    try:
        fn(rows)
    except ValueError:
        return
    raise AssertionError("Invalid trial queue accepted")


def as_lab(rows):
    return json.loads(json.dumps(rows).replace('"iEXL3 2', '"IEXL3 2'))


def collect(directory, rows, status, option=None):
    session = rows[0]["window"]["session"]
    ticket = identifier()
    data = b"".join(json.dumps(r).encode() + b"\n" for r in rows)
    prefix = "Comparison-" if "record" in rows[0] else "Results-"

    def copy(udid, domain, part, length):
        part.write_bytes(data)
        return verify_duo.read_export(part)

    def progress(udid, domain, key):
        assert key == ticket
        return status

    with patch.object(duo_run, "progress", progress), patch.object(duo_run, "copy_export", copy), \
         patch.object(duo_run, "size", lambda _, __, name: len(data) if name.startswith(prefix) else 0), \
         patch.object(duo_run, "device", side_effect=AssertionError), \
         patch.object(duo_run, "connect", return_value=("phone", "lab")), \
         patch.object(sys, "argv", ["duo_run", str(directory), option, session]), \
         redirect_stdout(io.StringIO()) as output:
        if option:
            duo_run.main()
            return output.getvalue()
        return duo_run.receive(None, None, directory, session, standalone=None, ticket=ticket, minutes=5)


def launch_status(status):
    def copy(*args):
        Path(args[-1]).write_bytes(status)

    with patch.object(duo_run, "size", return_value=len(status)), patch.object(duo_run, "device", copy):
        return duo_run.progress(None, [], identifier())


rejects(launch_status, b"restart 2 0\n")
for state in ({"passcodeRequired": True}, {"passcodeRequired": False}, ValueError("Unavailable")):
    with patch.object(duo_run, "control", side_effect=[ValueError("Launch failed"), state]) as call:
        try:
            duo_run.device("phone", "process", "launch", tail=["test"])
        except ValueError as error:
            locked = state == {"passcodeRequired": True}
            assert ("Duo is locked" in str(error)) if locked else str(error) == "Launch failed"
        else:
            raise AssertionError("Failed launch accepted")
        assert call.call_count == 2 and call.call_args.args[:3] == ("device", "info", "lockState")

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory)/"report.json"
    record = dict(hardware=verify_duo.DUO, memory=1024, maxBuffer=256, cores=6, gpu="GPU", neuralEngineCores=[16, 16])
    length = path.write_text(json.dumps(record))
    assert duo_run.hardware(path, length) == record
    rejects(lambda size: duo_run.hardware(path, size), length - 1)
    for extra in (dict(hardware="other"), dict(neuralEngineCores=[True]), dict(memory=-1)):
        length = path.write_text(json.dumps({**record, **extra}))
        rejects(lambda size: duo_run.hardware(path, size), length)
    checks = ["lexical", "codebook", "projection", "experts"]
    signed = dict(gpu="GPU", source=dict(sha256="b"*64), executableSHA256="1"*64,
                  shadersSHA256="2"*64, tensorLibrarySHA256="3"*64)
    info = dict(**record, build=signed, simulator=False, lowPower=False, operatingSystem="iOS")
    for tested in (checks, checks + ["tensorPanel6", "visionAttention", "foldedExperts", "recurrentUpdates"]):
        valid = dict(**info, kernelChecks=tested)
        length = path.write_text(json.dumps(valid))
        assert duo_run.hardware(path, length, True) == valid
    for extra in (dict(kernelChecks=None), dict(kernelChecks=checks[:-1]), dict(kernelChecks=checks + ["experts"]),
                  dict(kernelChecks=checks + ["unknown"]), dict(simulator=True), dict(hardware="other"),
                  dict(build={**signed, "debugLibrarySHA256": "d"*64}), dict(build={**signed, "source": None}),
                  dict(build={**signed, "tensorLibrarySHA256": ""}), dict(build={**signed, "gpu": "other"})):
        length = path.write_text(json.dumps({**valid, **extra}))
        rejects(lambda size: duo_run.hardware(path, size, True), length)


assert launch_status(b"paused 0 0\n") == "Paused"
assert launch_status(b"paused 3 0\n") == "Paused · window ended"
assert launch_status(b"cooling 0 0\n") == "Waiting for the Duo to cool down."
assert launch_status(b"cooling 2 0\n") == "Cooling down · serious"
comments = runpy.run_path(str(bench.parent / "Tools/check-comments.py"))["check_text"]
for script, lines in (("cat <<'A' <<-\"B C\" # one\ndon't\n# text\nA\n\t# text\n\tB C\n# seven\n", [1, 7]),
                      ("x=$(cat <<END\nit's\n# text\nEND\n)\n# six\n", [6]),
                      ("echo $((1 << 2))\n# two\ncat <<<'word'\n# four\nword\n# six\n", [2, 4, 6])):
    assert [line for line, _ in comments(script, "script.sh", "shell")] == lines
rows = queued("duo-a20-reuse-5120.jsonl", 8)
assert len(verify_turns.reuse(rows)["windows"]) == 2
six_reuse = [dict(row, profile="iEXL3 2.65 Q6", residentBits=6) for row in rows]
assert "iEXL3 2.65 Q6" in verify_turns.reuse(six_reuse)["summary"]
rejects(verify_turns.reuse, [dict(six_reuse[0], residentBits=4)] + six_reuse[1:])
rejects(verify_turns.reuse, [dict(row, profile="iEXL3 2.65 Q6") for row in rows])
rejects(verify_turns.reuse, rows[:24])
rejects(verify_turns.reuse, queued("duo-a20-reuse-5120.jsonl", 6))


def startup_rows():
    session, window = identifier(), identifier()
    for i in range(27):
        trial, arm = divmod(i, 3)
        repeat, prompt = divmod(trial, 3)
        mode = ("serial", "automatic", "prepared")[(repeat+prompt+arm) % 3]
        name = ("code", "writing", "corpus-6")[prompt]
        seed = six_reuse[i % len(six_reuse)]
        build = dict(seed["build"], source=dict(sha256="0"*64, files=90))
        yield dict(seed, task="startup", cacheMiB=4096, actualCacheBytes=4096 << 20, prediction=mode != "serial",
                   round=repeat, index=arm, shared=False, name=name, build=build, generated=24 if prompt == 2 else 128,
                   tokens=verify_turns.PROMPT_IDS[name]["tokens"], textHash=verify_turns.PROMPT_IDS[name]["text_sha256"],
                   replyHash=str(prompt)*64, window=dict(seed["window"], id=window, session=session, sequence=i, count=27),
                   startup=dict(mode=mode, context=8192, requestedBits=0, requestedCacheMiB=0, width=1 if mode == "serial" else 4,
                                batch=1024, cacheBudgetBytes=4096 << 20, earlyExperts=0, earlyReadBytes=0, panels=0,
                                compactDrafts=0, residencyRequests=0,
                                visibleSeconds=seed["firstSeconds"], preparationSeconds=2.0 if mode == "prepared" else 0))


startup = list(startup_rows())
report = verify_turns.reuse(startup)
assert report["rounds"] == 3 and report["summary"]["iEXL3 2.65 Q6"]["code"]["prepared"]["preparationSeconds"] == 2
for field, bad in (("mode", "prepared"), ("context", 4096), ("width", 4), ("requestedBits", 6), ("requestedCacheMiB", 4096),
                   ("earlyExperts", 1), ("visibleSeconds", 0), ("compactDrafts", 1), ("preparationSeconds", 0.1)):
    rejects(verify_turns.reuse, [dict(startup[0], startup=dict(startup[0]["startup"], **{field: bad}))]+startup[1:])
rejects(verify_turns.reuse, [dict(startup[0], replyHash="f"*64)]+startup[1:])
rejects(verify_turns.reuse, [dict(startup[0], prediction=True)]+startup[1:])
for extra in (dict(error="stopped"), dict(study="experimental")):
    rejects(verify_turns.reuse, [dict(startup[0], **extra)]+startup[1:])
for index, extra in ((0, dict(visibleSeconds=startup[0]["loadSeconds"])), (1, dict(residencyRequests=2)),
                     (2, dict(earlyReadBytes=1, earlyExperts=2))):
    row = startup[index]
    changed = dict(row, startup={**row["startup"], **extra})
    rejects(verify_turns.reuse, startup[:index]+[changed]+startup[index+1:])
rejects(verify_turns.reuse, startup[:18])
for budget in (4096, 4352, 4608, 4480, 4864):
    measured = [dict(t, cacheMiB=budget, actualCacheBytes=(budget << 20) - 800000,
                     startup=dict(t["startup"], cacheBudgetBytes=budget << 20)) for t in startup]
    if budget in (4096, 4352, 4608):
        assert verify_turns.reuse(measured)["cache_sizes"] == {str(budget): 27}
        assert verify_turns.reuse(measured[:1]+startup[1:])["cache_mib"] == 4096
        rejects(verify_turns.reuse, [dict(t, startup=dict(t["startup"], cacheBudgetBytes=(budget << 20) + 1))
                                     for t in measured])
    else:
        rejects(verify_turns.reuse, measured)
paired = queued("duo-replies-1536.jsonl", 8)
assert verify_phone.BALANCED[6] == "iEXL3 2.65 Q6"
for bits in (4, 8):
    rejects(verify_phone.check_precisions, ["iEXL3 2.65 Q6", verify_phone.BALANCED[bits]])
source = dict(sha256="2" * 64, baseRevision="1" * 40, modified=True)
for bad in (dict(sha256="abc"), dict(source, modified=1), dict(sha256="3" * 64, modified=False)):
    for row in paired:
        row["record"]["build"]["source"] = bad
    rejects(verify_duo.verify, paired)
for row in paired:
    row["record"]["build"]["source"] = source
report = verify_duo.verify(paired)
assert len(report["windows"]) == 2
assert "2 separate foreground windows" in duo_report.render(report, paired, "test")
for i, row in enumerate(paired):
    row["window"].update(thermalRetries=2 if i == 2 else 0, coolingSeconds=18 if 2 <= i < 8 else 0)
report = verify_duo.verify(paired)
assert report["windows"][0]["retried_trials"] == [3]
assert "2 thermal retries · 18 s cooling" in duo_report.render(report, paired, "test")
for i, row in enumerate(paired):
    row["window"]["transferRetried"] = i in (0, 7)
report = verify_duo.verify(paired)
assert report["windows"][0]["transfer_retried_trials"] == [1, 8]
assert report["windows"][1]["transfer_retried_trials"] == []
assert "2 transfer retries" in duo_report.render(report, paired, "test")
for i, row in enumerate(paired):
    row["window"]["transferRechecks"] = int(2 <= i < 8) * 2
report = verify_duo.verify(paired)
assert [w["transfer_rechecks"] for w in report["windows"]] == [2, 0]
assert "2 transfer rechecks" in duo_report.render(report, paired, "test")
for value in (1, -1, True, 2.0):
    paired[3]["window"]["transferRechecks"] = value
    rejects(verify_turns.windows, paired)
del paired[3]["window"]["transferRechecks"]
rejects(verify_turns.windows, paired)
for row in paired:
    row["window"].pop("transferRechecks", None)
del paired[3]["window"]["transferRetried"]
rejects(verify_duo.verify, paired)
paired[3]["window"]["transferRetried"] = 1
rejects(verify_duo.verify, paired)
paired[3]["window"]["transferRetried"] = False
for key, value in (("thermalRetries", -1), ("thermalRetries", True), ("coolingSeconds", 17), ("coolingSeconds", 301)):
    paired[3]["window"][key] = value
    rejects(verify_turns.windows, paired)
    paired[3]["window"][key] = 18 if key == "coolingSeconds" else 0
del paired[3]["window"]["thermalRetries"]
rejects(verify_turns.windows, paired)
chat = queued("duo-a20-chat-5120.jsonl", 8)
timing = verify_turns.reply_times([dict(load_s=a, prefill_s=b, seconds=c) for a,b,c in [(4,8,2),(3,2,4),(1,4,8)]])
assert timing == dict(median_load_and_prefill_s=5, median_load_prefill_and_decode_s=13)
first = chat[0]["loadSeconds"]+chat[0]["prefillSeconds"]+0.001
end = first+chat[0]["decodeSeconds"]
clock = dict(setupSeconds=0.001, firstTokenSeconds=first, firstTextSeconds=end, totalSeconds=end)
timed = dict(chat[0], timing=clock)
for predicted in (False, True):
    turn = next(row for row in chat if row["prediction"] == predicted)
    unit = (10 + int(predicted)) * 2048
    for bound in (512, 4096):
        assert verify_turns.verify(dict(turn, iexl3=dict(turn["iexl3"], boundAttentionBytes=bound * unit)))
    for bound in (0, 512 * unit + 1, 768 * unit, 8192 * unit):
        rejects(verify_turns.verify, dict(turn, iexl3=dict(turn["iexl3"], boundAttentionBytes=bound)))
assert verify_turns.reply_times([verify_turns.verify(timed)])["median_first_text_s"] == end
clocks = verify_turns.reply_times([dict(units=n, seconds=d, timing=dict(clock, totalSeconds=d+1))
                                  for n, d in ((6, 2), (10, 6), (8, 1))])
assert clocks["pooled_tokens_s"] == 24/9 and clocks["mean_total_s"] == 4 and clocks["median_total_s"] == 3
rejects(lambda rows: verify_turns.matched(rows, iexl3_only=True), [timed]+chat[1:])
for bad in (None, {}, dict(clock, setupSeconds=True), dict(clock, firstTokenSeconds=first-0.1),
            dict(clock, firstTextSeconds=first-0.1), dict(clock, firstTextSeconds=end+1),
            dict(clock, totalSeconds=end+0.1), dict(clock, totalSeconds=float("nan"))):
    rejects(verify_turns.verify, dict(timed, timing=bad))
replay = queued("duo-a20-cache-2304.jsonl", 3)
assert "target_trace_sha256" not in verify_turns.matched(replay, iexl3_only=True)
scored = [dict(row, targetTraceHash=row["outputHash"]) for row in replay]
traces = verify_turns.matched(scored, iexl3_only=True)["target_trace_sha256"]
assert all(traces[row["profile"]][row["name"]] == row["outputHash"] for row in scored)
for bad in (replay[0], *(dict(scored[0], targetTraceHash=v) for v in (None, 42, "a"*62, "f"*64))):
    rejects(lambda rows: verify_turns.matched(rows, iexl3_only=True), [bad]+scored[1:])
rejects(verify_turns.verify, dict(timed, targetTraceHash="a"*64))
tasks = json.loads((bench/"Phone"/"Workloads.json").read_bytes())
languages = []
for name in verify_turns.LANGUAGES:
    item = tasks[name]
    row = {**chat[0], "task": "languages", "name": name, "tokens": item["tokens"], "tokenHash": item["token_sha256"],
           "textHash": item["text_sha256"], "iexl3": chat[0]["iexl3"].copy()}
    delta = item["tokens"]-chat[0]["tokens"]
    row.pop("window")
    row["iexl3"]["position"] += delta
    row["iexl3"]["cacheHits"] += delta*40*8
    languages.append(row)
assert len(verify_turns.matched(languages, 1, iexl3_only=True)["summary"]) == 1
for bad in (languages[:-1], languages[::-1], languages[:-1]+[languages[0]], [dict(languages[0],task="chat")]+languages[1:]):
    rejects(lambda rows: verify_turns.matched(rows, 1, iexl3_only=True), bad)
assert not verify_turns.matched(chat, iexl3_only=True)["cold_weight_trials"]
assert chat[1]["prediction"]
forecast = chat[1]["iexl3"]
forecast["compactDrafts"] = forecast["proposedTokens"]
rejects(verify_turns.verify, chat[1])
forecast["residencyRequests"] = 1
verify_turns.verify(chat[1])
six = dict(chat[1], profile="iEXL3 2.65 Q6", iexl3=dict(forecast, residentBits=6))
verify_turns.verify(six)
rejects(verify_turns.verify, dict(six, iexl3=dict(six["iexl3"], residentBits=4)))
rejects(verify_turns.verify, dict(six, profile="iEXL3 2.65", iexl3=dict(six["iexl3"], residentBits=8)))
for count in (True, forecast["proposedTokens"] - 1, forecast["proposedTokens"] + 1):
    forecast["compactDrafts"] = count
    rejects(verify_turns.verify, chat[1])
forecast["compactDrafts"] = 0
verify_turns.verify(chat[1])
forecast["reusedWeights"] = False
rejects(verify_turns.verify, chat[1])
forecast["residencyRequests"] = 0
assert verify_turns.matched(chat, iexl3_only=True)["cold_weight_trials"] == [2]
rows = queued("duo-a20-prefill.jsonl", 2)
assert len(verify_turns.matched(rows, iexl3_only=True)["windows"]) == 2
stats = rows[0]["iexl3"]
stats["foldedExpertTiles"] = 0
rejects(verify_turns.verify, rows[0])
stats["tensorPanelDispatches"] = stats["tensorDispatches"] + 1
rejects(verify_turns.verify, rows[0])
stats["tensorPanelDispatches"] = 0
verify_turns.verify(rows[0])
del stats["tensorPanelDispatches"], stats["foldedExpertTiles"]
with tempfile.TemporaryDirectory() as temp:
    folder = Path(temp)
    assert collect(folder, rows[:2], "Paused") is None
    assert collect(folder, rows[:2], "Paused · app inactive") is None
    assert not list(folder.iterdir())
    path, records, _ = collect(folder, rows, "")
    assert path.is_file() and records == rows
    for file in ("duo-a20-chat-5120.jsonl", "duo-a20-reuse-5120.jsonl"):
        assert '"iEXL3 2.65 Q4' in collect(folder, as_lab(queued(file, 8)), "", "--resume-turns")
    collect(folder, as_lab(queued("duo-1536.jsonl", 4)), "", "--resume")
    page = next(folder.glob("*.html")).read_text(encoding="utf-8")
    assert '<tr class="iexl3"><th scope="row">Balanced · 4-bit resident</th><td>Fast</td>' in page
rows[1]["window"]["session"] = identifier()
rejects(verify_turns.windows, rows)
sys.path.insert(0, str(bench.parent / "Tools"))
lab = importlib.import_module("prepare-lab")
imported, = json.loads((lab.RESOURCES / "Imports.json").read_bytes())
parts = imported["files"] + [imported["predictor"]]
with tempfile.TemporaryDirectory() as temp:
    folder = Path(temp) / "exlK2"
    folder.mkdir()
    for part in parts:
        (folder / part["name"]).touch()
        os.truncate(folder / part["name"], part["size"])
    staged = lab.entries(Path(temp), ["K2"], "none", None, prediction=True)
assert {Path(part["path"]).name: part["sha256"] for _, part in staged} == {part["name"]: part["sha256"] for part in parts}
print("Trial window verification passed.")
