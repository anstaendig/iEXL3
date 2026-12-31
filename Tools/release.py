#!/usr/bin/env python3
import argparse
from datetime import date
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from install_phone import signing_teams

project = Path(__file__).resolve().parents[1]
results = project / "Benchmarks/results"
changelog = project / "CHANGELOG.md"
command_line = project / "Sources/iEXL3CLI/iEXL3CLI.swift"
version_files = (command_line, project / "README.md", project / "docs/reference.md")
private_text = re.compile(r"/Users/\w|\b[0-9A-F]{8}-[0-9A-F]{16}\b")
unchanged_line = re.compile(r"^[ -].*\n", re.M)


def read(*command):
    return subprocess.check_output(command, cwd=project, text=True).strip()


def run(*command):
    subprocess.run(command, cwd=project, check=True)


def succeeds(*command):
    return subprocess.run(command, cwd=project, capture_output=True).returncode == 0


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check_phone_run():
    record = results / "duo-a20-release.jsonl"
    require(record.is_file(), "Save a startup run of this engine as Benchmarks/results/duo-a20-release.jsonl first.")
    report = json.loads(read(sys.executable, "-B", "Benchmarks/verify_turns.py", str(record), "--iexl3-only",
                             "--manifest", str(results / "duo-a20-transfer.json")))
    engine = read(sys.executable, "-B", "Tools/benchmark-source.py", "--engine")
    require(report["task"] == "startup" and report["build"]["source"].get("engine") == engine,
            "The saved iPhone Duo run tested a different engine.")


def check_branch():
    require(read("git", "branch", "--show-current") == "experiments", "Release from the experiments branch.")
    require(not read("git", "status", "--porcelain"), "Commit every change first.")
    run("git", "fetch", "origin", "main")
    require(succeeds("git", "merge-base", "--is-ancestor", "origin/main", "HEAD"), "Merge origin/main first.")
    outgoing = unchanged_line.sub("", read("git", "log", "-p", "--format=%B", "origin/main..HEAD"))
    require(not private_text.search(outgoing) and not any(team in outgoing for team in signing_teams()),
            "The new commits contain a home path, a device identifier or a signing team.")


def current_version():
    return re.search(r'static let version = "([^"]+)"', command_line.read_text())[1]


def pending_notes():
    return re.search(r"^## \[Unreleased\]\n(.*?)(?=^## \[)", changelog.read_text(), re.M | re.S)[1].strip()


def next_version(current, notes):
    major, minor, patch = map(int, current.split("."))
    return f"{major}.{minor + 1}.0" if "(breaking)" in notes else f"{major}.{minor}.{patch + 1}"


def stamp(current, version):
    pattern = re.compile(rf"(?<![\d.]){re.escape(current)}(?!\.?\d)")
    for path in version_files:
        text, count = pattern.subn(version, path.read_text())
        require(count, f"{path.name} does not name version {current}.")
        path.write_text(text)
    heading = f"## [Unreleased]\n\n## [{version}] - {date.today()}\n"
    changelog.write_text(changelog.read_text().replace("## [Unreleased]\n", heading, 1))


def wait_for(workflow, *filters):
    for _ in range(40):
        found = json.loads(read("gh", "run", "list", "--workflow", workflow, *filters, "--json", "databaseId"))
        if found:
            run("gh", "run", "watch", str(found[0]["databaseId"]), "--exit-status", "--interval", "15")
            return
        time.sleep(3)
    raise SystemExit(f"GitHub did not start {workflow}.")


def publish(version):
    tag, revision = f"v{version}", read("git", "rev-parse", "HEAD")
    run("git", "push", "origin", f"{revision}:refs/heads/main")
    wait_for("ci.yml", "--commit", revision)
    run("git", "push", "origin", f"{revision}:refs/tags/{tag}")
    wait_for("release.yml", "--branch", tag)
    print(read("gh", "release", "view", tag, "--json", "url", "--jq", ".url"))


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Only check that the saved iPhone Duo run tested this engine")
    mode.add_argument("--dry-run", action="store_true", help="Run every check and print the version without publishing")
    args = parser.parse_args()
    check_phone_run()
    if args.check:
        return
    check_branch()
    current = version = current_version()
    released = json.loads(read("gh", "release", "list", "--limit", "1000", "--json", "tagName"))
    if any(release["tagName"] == f"v{current}" for release in released):
        notes = pending_notes()
        require(notes, "Describe the change under [Unreleased] in CHANGELOG.md first.")
        version = next_version(current, notes)
    run("Tools/verify.sh")
    if args.dry_run:
        print(f"Ready to release iEXL3 {version}")
        return
    if version != current:
        stamp(current, version)
        run("git", "commit", "-am", f"iEXL3 {version}")
    publish(version)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(f"Release stopped at: {' '.join(map(str, error.cmd))}")
