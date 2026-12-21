#!/usr/bin/env python3

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import duo_report
import verify_duo
import verify_turns
from verify_phone import BALANCED, check, check_build

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
try:
    from install_phone import phone_list
finally:
    sys.path.pop(0)

CACHES = (512, 768, 1024, 1536, 2048, 2304, 2560, 3008, 3072, 4096, 4608, 5120)
MAX_BYTES = 16 << 20


def control(*args):

    cmd = ["xcrun", "devicectl", *args]
    p = subprocess.run(cmd, capture_output=True, timeout=90)
    if p.returncode:
        raise ValueError(f"Xcode could not complete {' '.join(args[:3])}. "
                         "Check the connection, unlock the Duo and check developer trust.")
    return json.loads(p.stdout)["result"]


def device(udid, *args, tail=()):
    options = ("--device", udid, "--quiet", "--timeout", "80", "--json-output", "-")
    try:
        return control("device", *args, *options, *tail)
    except ValueError:
        if args[:2] == ("process", "launch"):
            try:
                state = control("device", "info", "lockState", *options)
            except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired):
                state = None
            if isinstance(state, dict) and state.get("passcodeRequired") is True:
                raise ValueError("The Duo is locked. Unlock it and retry the iEXL3 Lab launch.") from None
        raise


def connect():
    inventory = control("list", "devices", "--quiet", "--timeout", "30", "--json-output", "-")
    active = {d["hardwareProperties"].get("udid") for d in inventory["devices"]
              if d["hardwareProperties"].get("productType") == verify_duo.DUO and
              d.get("deviceProperties", {}).get("developerModeStatus") == "enabled"}
    phones = [p for p in phone_list({"result": inventory}) if p.udid in active]
    check(len(phones) == 1, "Connect one paired iPhone Duo with Developer Mode enabled.")
    udid = phones[0].udid
    apps = device(udid, "info", "apps", "--require-container-access",
                  "--filter", "bundleIdentifier BEGINSWITH 'app.iexl3.lab'")["apps"]
    bundles = [app["bundleIdentifier"] for app in apps if app.get("builtByDeveloper") is True
               and app.get("containerAccessible") is True
               and re.fullmatch(r"app\.iexl3\.lab[A-Z0-9]{10}", app["bundleIdentifier"])]
    check(len(bundles) == 1, "Expected one accessible developer build of iEXL3 Lab.")
    return udid, bundles[0]


def size(udid, domain, name, directory="Documents", limit=MAX_BYTES):
    files = device(udid, "info", "files", *domain, "--subdirectory", directory,
                   "--no-recurse", "--filter", f"name == '{name}'")["files"]
    if not files:
        return 0
    f = files[0]
    check(len(files) == 1 and f["name"] == f["relativePath"] == name and
          not f["resources"]["isDirectory"] and not f["resources"]["isSymbolicLink"],
          "Unexpected comparison file.")
    length = f["metadata"]["size"]
    check(type(length) is int and 0 < length <= limit, "Invalid comparison size.")
    return length


def hardware(part, length, kernels=False):
    check(not part.is_symlink() and part.is_file() and 0 < part.stat().st_size == length <= 16384,
          "Incomplete hardware report.")
    report = json.loads(part.read_bytes())
    check(isinstance(report, dict) and report.get("hardware", verify_duo.DUO) == verify_duo.DUO and
          all(type(report.get(k)) is int and report[k] > 0 for k in ("memory", "maxBuffer", "cores")) and
          isinstance(report.get("gpu"), str) and report["gpu"], "Unexpected hardware report.")
    if "neuralEngineCores" in report:
        check(report.get("hardware") == verify_duo.DUO and isinstance(report["neuralEngineCores"], list) and
              all(type(n) is int and n >= 0 for n in report["neuralEngineCores"]), "Invalid compute devices.")
    if kernels or "kernelChecks" in report:
        checks = report.get("kernelChecks")
        core = {"lexical", "codebook", "projection", "experts"}
        optional = {"promptAttention", "visionAttention", "foldedExperts", "draftShortlist", "recurrentUpdates"}
        optional.update(f"tensorPanel{bits}" for bits in (4, 5, 6, 8, 16))
        check(isinstance(checks, list) and all(isinstance(k, str) for k in checks)
              and len(checks) == len(set(checks)) and core <= set(checks) <= core | optional, "Invalid kernel coverage.")
        build = report.get("build")
        check(report.get("hardware") == verify_duo.DUO and report.get("simulator") is False
              and isinstance(report.get("operatingSystem"), str) and report["operatingSystem"]
              and type(report.get("lowPower")) is bool and isinstance(build, dict)
              and build.get("gpu") == report["gpu"] and isinstance(build.get("source"), dict)
              and all(isinstance(build.get(k), str) for k in ("executableSHA256", "shadersSHA256", "tensorLibrarySHA256"))
              and build.get("debugLibrarySHA256") is None, "Missing Release identity for the kernel checks.")
        check_build(report)
    return report


def progress(udid, domain, session):

    name = f"Comparison-{str(uuid.UUID(session)).upper()}.status"
    directory = "Library/Caches"
    try:
        if not size(udid, domain, name, directory, 64):
            return ""
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / name
            device(udid, "copy", "from", *domain, "--source", directory + "/" + name,
                   "--destination", str(path))
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 64:
                return ""
            match = re.fullmatch(rb"([a-z]+) ([0-9]{1,4}) ([0-9]{1,6})\n", path.read_bytes())
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError):
        return ""
    if not match:
        return ""
    state, n, memory = match[1], int(match[2]), int(match[3])
    if state == b"checking" and n <= 100:
        return f"Checking transfer · {n}%"
    if state == b"running" and 1 <= n <= 1024:
        return f"Trial {n} in progress · {memory:,} MiB available to the app before the trial"
    if state == b"rest" and n in verify_duo.REST_INTERVALS:
        return f"Resting between trials ({n} seconds)"
    if state == b"incomplete":
        raise ValueError("Check the transfer on the phone and the assets required for this suite.")
    if state in (b"paused", b"restart"):
        reason = {1: "stop requested", 2: "app inactive", 3: "window ended", 4: "power or temperature changed"}.get(n)
        if state == b"restart":
            raise ValueError(f"No queue was created ({reason or 'interrupted'}). Repeat the original launch.")
        return f"Paused · {reason}" if reason else "Paused"
    if state == b"complete":
        return "Complete"
    if state == b"cooling":
        level = {1: "fair", 2: "serious", 3: "critical"}.get(n)
        return f"Cooling down · {level}" if level else "Waiting for the Duo to cool down."
    if state == b"warming":
        return "Preparing weights and warming the GPU."
    if state == b"settings":
        raise ValueError("iEXL3 Lab could not start this comparison. Check the launch settings and install a queue-capable build.")
    if state == b"stopped":
        raise ValueError("iEXL3 Lab stopped. Check the trial log on the Duo.")
    return {b"power": "Turn off Low Power Mode to continue.",
            b"foreground": "Bring iEXL3 Lab back to the foreground."}.get(state, "")


def inspect(rows, session):
    check(rows and all(isinstance(row, dict) for row in rows), "Missing trial records.")
    if "error" in rows[-1]:
        raise ValueError("iEXL3 Lab stopped. Check the trial log on the Duo.")
    count = rows[0]["count"]
    check(type(count) is int and 1 <= len(rows) <= count <= 1024 and all(
        r["session"] == session and r["count"] == count and r["sequence"] == i
        for i, r in enumerate(rows)), "Unexpected session, count or trial order.")
    print(f"{len(rows)}/{count} trials saved", flush=True)
    return len(rows) == count


def copy_export(udid, domain, part, length):
    device(udid, "copy", "from", *domain, "--source", "Documents/" + part.name,
           "--destination", str(part))

    check(not part.is_symlink() and part.is_file() and length <= part.stat().st_size <= MAX_BYTES,
          "Incomplete copy.")
    return verify_duo.read_export(part)


def snapshot(udid, domain, folder, session):

    name = f"Comparison-{session}.jsonl"
    length = size(udid, domain, name)
    check(length, "No saved trials for this session.")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        part = Path(temp) / name
        rows, _ = copy_export(udid, domain, part, length)
        check(not inspect(rows, session), "This session is complete. Collect it with --resume.")
        result = verify_duo.inspect_replies(rows)
        target = folder / f"Incomplete-{session}-{len(rows)}.jsonl"
        os.link(part, target)
    print("Saved", target)
    print(f"Diagnostic only. {result['complete_rounds']} complete round(s), "
          f"{result['trailing_trials']} additional trial(s).")


def receive(udid, domain, folder, session, *, standalone=False, ticket=None, minutes=None):
    names = {True: f"Results-{session}.jsonl", False: f"Comparison-{session}.jsonl"}
    previous = b""
    timing = {}
    last_message = ""
    next_update = 0
    deadline = time.monotonic() + (minutes * 60 + 30 if minutes else 1200)
    while time.monotonic() < deadline:
        if standalone is None:
            present = [kind for kind, name in names.items() if size(udid, domain, name)]
            check(len(present) <= 1, "Ambiguous queue session.")
            if present:
                standalone = present[0]
        name = names.get(standalone)
        length = size(udid, domain, name) if name else 0
        check(length >= len(previous), "Previously saved trials disappeared.")
        if length > len(previous):
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                part = Path(temp) / name
                rows, checksum = copy_export(udid, domain, part, length)
                raw = part.read_bytes()
                check(raw.startswith(previous), "Previously saved trials changed.")
                check(rows and all(isinstance(r, dict) and "error" not in r for r in rows),
                      "iEXL3 Lab stopped. Check the trial log on the Duo.")
                timing = verify_turns.windows(rows, session=session, partial=True)
                if standalone:
                    count = rows[0]["window"]["count"] if timing else None
                    print(f"{len(rows)}/{count or '?'} trials saved", flush=True)
                    done = len(rows) == count
                else:
                    done = inspect(rows, session)
                    check(not timing or rows[0]["window"]["count"] == rows[0]["count"], "Queue count changed.")
                if done:
                    exported = folder / name
                    os.link(part, exported)
                    return exported, rows, checksum
                previous = raw
                next_update = 0
                if not minutes:
                    deadline = time.monotonic() + 1200
        if time.monotonic() >= next_update:
            message = progress(udid, domain, ticket or session)
            if message == "Paused" or message.startswith("Paused · "):
                print(message, flush=True)
                return None
            closed = (not message or message == last_message) and not device(
                udid, "info", "processes", "--search", "iEXL3Lab")["runningProcesses"]
            if closed or message == "Complete":
                if not name and any(size(udid, domain, n) for n in names.values()):
                    continue
                if name and size(udid, domain, name) > len(previous):
                    continue
                if standalone and previous and not timing:
                    with tempfile.TemporaryDirectory(dir=folder) as temp:
                        part = Path(temp) / name
                        part.write_bytes(previous)
                        if rows[0].get("task") in ("reuse", "startup"):
                            verify_turns.reuse(rows)
                        else:
                            verify_turns.matched(rows, iexl3_only=True)
                        os.link(part, folder / name)
                    return folder / name, rows, checksum
                if closed and (ticket or (previous and timing)):
                    return None
                raise ValueError("No complete export found. Check the session and trial log on the Duo.")
            if message and message != last_message:
                print(message, flush=True)
                last_message = message
            next_update = time.monotonic() + 8
        time.sleep(3)
    raise ValueError("No completion signal. Check the queue on the Duo before continuing.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Local output directory for the raw export and offline report")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--launch", choices=["paired", "full", "replies", "prefill", "chat", "languages", "cache", "reuse", "startup", "hardware", "kernels"],
                      help="Start a new test with iEXL3 Lab closed")
    mode.add_argument("--continue", dest="continuation", type=uuid.UUID, metavar="UUID",
                      help="Continue a saved queue with iEXL3 Lab closed, keeping all original settings")
    parser.add_argument("--minutes", type=int, choices=verify_turns.MINUTES,
                        help="Foreground time budget for a launch or continuation (default 10)")
    mode.add_argument("--resume-turns", type=uuid.UUID, help="Collect a iEXL3-only prefill, chat, languages, cache, reuse or startup session")
    mode.add_argument("--resume", type=uuid.UUID, help="Collect an existing session without launching the app")
    mode.add_argument("--snapshot", type=uuid.UUID,
                      help="Copy an incomplete reply test once for diagnosis without changing the app")
    parser.add_argument("--cache", type=int, choices=CACHES, help="Expert cache in MiB for both engines")
    parser.add_argument("--balanced-bits", type=int, choices=sorted(BALANCED),
                        help="Fix Balanced resident weights to 4, 6 or 8 bits (default 8). Requires Balanced.")
    parser.add_argument("--rounds", type=int, choices=range(3, 9), help="Timing rounds (default 4 for reuse, otherwise 3)")
    parser.add_argument("--rest", type=int, choices=verify_duo.REST_INTERVALS,
                        help="Seconds to rest before every trial, outside the timer (default 0)")
    args = parser.parse_args()
    diagnostic = args.launch in ("hardware", "kernels")
    if (not args.launch or diagnostic) and any(v is not None for v in (args.cache, args.balanced_bits, args.rounds, args.rest)):
        parser.error("Comparison settings apply only to a new launch")
    if args.minutes and not (args.continuation or args.launch and not diagnostic):
        parser.error("--minutes requires a test launch or --continue")
    if args.launch == "startup":
        if args.balanced_bits is not None or args.cache is not None:
            parser.error("Startup uses the Duo automatic memory tier")
        args.cache, args.balanced_bits = 4096, 6
    if args.launch == "cache" and args.rounds:
        parser.error("Cache replay uses one diagnostic round")
    if args.launch == "reuse" and args.balanced_bits not in (4, 6):
        parser.error("Session reuse requires --balanced-bits 4 or 6")
    if args.launch == "reuse" and not args.rounds:
        args.rounds = 4
    standalone = args.launch in ("prefill", "chat", "languages", "cache", "reuse", "startup") or args.resume_turns is not None
    if args.continuation:
        standalone = None
    session = str(args.continuation or args.resume or args.resume_turns or args.snapshot or uuid.uuid4()).upper()
    name = f"Results-{session}.jsonl" if standalone else f"Comparison-{session}.jsonl"
    if diagnostic:
        name = f"Hardware-{session}.json"
    out = args.folder
    out.mkdir(parents=True, exist_ok=True)
    names = [name, f"Results-{session}.jsonl"] if args.continuation else [name]
    for path in (out / n for n in names):
        check(all(not p.exists() and not p.is_symlink() for p in (path, path.with_suffix(".html"))),
              "Output already exists.")
    udid, bundle = connect()
    domain = ["--domain-type", "appDataContainer", "--domain-identifier", bundle]
    print("Session", session, flush=True)
    if args.snapshot:
        return snapshot(udid, domain, out, session)
    minutes = (args.minutes or 10) if args.launch or args.continuation else None
    ticket = str(uuid.uuid4()).upper() if args.continuation else None
    if args.launch or args.continuation:
        if args.launch:
            check(not size(udid, domain, name), "Session already exists on the phone.")
        check(not device(udid, "info", "processes", "--search", "iEXL3Lab")["runningProcesses"],
              "iEXL3 Lab is already open. Finish the current test and close the app first.")
        env = {"IEXL3_LAB_RUN": args.launch if diagnostic else "queue", "IEXL3_LAB_SESSION": session,
               "IEXL3_LAB_SUITE": args.launch or "continue",
               "IEXL3_LAB_MINUTES": str(minutes)}
        if ticket:
            env["IEXL3_LAB_TICKET"] = ticket
        else:
            env["IEXL3_LAB_CACHE"] = str(args.cache or 2560)
        if args.balanced_bits:
            env["IEXL3_LAB_BALANCED_BITS"] = str(args.balanced_bits)
        if args.rounds:
            env["IEXL3_LAB_ROUNDS"] = str(args.rounds)
        if args.rest:
            env["IEXL3_LAB_REST"] = str(args.rest)
        device(udid, "process", "launch", "--environment-variables", json.dumps(env), tail=[bundle])
        if diagnostic:
            for _ in range(120 if args.launch == "kernels" else 20):
                status = progress(udid, domain, session)
                length = size(udid, domain, name, limit=16384) if status == "Complete" else 0
                if length:
                    with tempfile.TemporaryDirectory(dir=out) as tmp:
                        part = Path(tmp)/name
                        device(udid, "copy", "from", *domain, "--source", "Documents/"+name, "--destination", str(part))
                        report = hardware(part, length, args.launch == "kernels")
                        os.link(part, out/name)
                    print(json.dumps(report, indent=2))
                    return
                time.sleep(1)
            raise ValueError("iEXL3 Lab did not return hardware information")
        print("Checking the transfer on the phone. Keep iEXL3 Lab visible and Low Power Mode off.", flush=True)
    received = receive(udid, domain, out, session, standalone=standalone, ticket=ticket, minutes=minutes)
    if received is None:
        print(f"Paused. Resume on the Duo or close iEXL3 Lab and run again with --continue {session} --minutes {minutes or 10}.")
        return
    exported, rows, digest = received
    standalone = exported.name.startswith("Results-")
    html = exported.with_suffix(".html")
    print("Saved", exported, flush=True)
    if standalone:
        if rows[0].get("task") in ("reuse", "startup"):
            result = verify_turns.reuse(rows)
        else:
            result = verify_turns.matched(rows, iexl3_only=True)
        check(result["hardware"] == verify_duo.DUO, "Measurements require iPhone Duo")
        if args.launch:
            check(result["cache_mib"] == (args.cache or 2560) and result["task"] == args.launch
                  and result["rounds"] == (1 if args.launch == "cache" else args.rounds or 3),
                  "The phone used different settings")
            if "rest_seconds" in result:
                check(result["rest_seconds"] == (args.rest or 0), "Session rest interval changed")
            if args.balanced_bits:
                label = BALANCED[args.balanced_bits]
                check(label in result.get("summary", result.get("projected_misses", {})), "Unexpected Balanced precision")
        print(json.dumps(result, indent=2))
        return
    result = verify_duo.verify(rows)
    if args.launch:
        check(result["cache_mib"] == (args.cache or 2560) and
              ("chat" in result) == (args.launch in ("full", "replies")) and
              (result.get("suite") == "replies") == (args.launch == "replies")
              and result["rounds"] == (args.rounds or 3) and result["rest_seconds"] == (args.rest or 0),
              "The phone used different settings.")
        if args.balanced_bits:
            label = BALANCED[args.balanced_bits]
            check(label in result["profiles"], "The phone did not run the requested Balanced precision.")
    duo_report.publish(html, duo_report.render(result, rows, digest))
    print("Verified", html)


if __name__ == "__main__":
    try:
        main()
    except subprocess.TimeoutExpired:
        sys.exit("Xcode timed out. Use --resume-turns for standalone trials or --resume for paired sessions.")
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as e:
        sys.exit(f"Comparison incomplete. {e}")
