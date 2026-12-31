#!/usr/bin/env python3
import argparse
from pathlib import Path
import re
import subprocess
import sys

REPO = "https://github.com/anstaendig/iEXL3"
SECTION = re.compile(r"^## \[([^\]]+)\]([^\n]*)\n(.*?)(?=^## \[|^\[[^\]]+\]: |\Z)", re.M | re.S)


def curated_notes(changelog: Path, tag: str) -> str:
    if not changelog.is_file():
        return ""
    version = tag.lstrip("v")
    text = changelog.read_text(encoding="utf-8")
    for name, _, body in SECTION.findall(text):
        if name == version:
            return body.strip()
    return ""


def previous_tag(tag: str) -> str | None:
    proc = subprocess.run(
        ["git", "describe", "--tags", "--abbrev=0", "--match", "v*", f"{tag}^"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    found = proc.stdout.strip()
    return found or None


def direct_commits(prev: str | None, tag: str) -> list[str]:
    rev = f"{prev}..{tag}" if prev else tag
    proc = subprocess.run(
        ["git", "log", "--first-parent", "--no-merges", "--pretty=format:- %s (%h)", rev],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return []
    return [line for line in proc.stdout.splitlines() if line.strip()]


def build_notes(tag: str, changelog: Path, github_notes: str) -> str:
    parts = []
    curated = curated_notes(changelog, tag)
    if curated:
        parts.append(curated)
    gh_clean = github_notes.strip()
    prev = previous_tag(tag)
    commits = direct_commits(prev, tag)
    if gh_clean:
        parts.append(gh_clean)
    uncovered = [c for c in commits if not re.search(r"\(#\d+\)", c)]
    if not gh_clean and commits:
        parts.append("### Changes\n" + "\n".join(commits))
    elif uncovered:
        parts.append("### Direct Commits\n" + "\n".join(uncovered))
    if prev and f"{prev}...{tag}" not in "\n".join(parts):
        parts.append(f"**Full Changelog**: {REPO}/compare/{prev}...{tag}")
    if not parts:
        parts.append(f"Release {tag}")
    return "\n\n".join(parts) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--changelog", type=Path, default=Path("CHANGELOG.md"))
    parser.add_argument("--github-notes", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    gh_text = args.github_notes.read_text(encoding="utf-8") if args.github_notes and args.github_notes.is_file() else ""
    notes = build_notes(args.tag, args.changelog, gh_text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(notes, encoding="utf-8")
    else:
        sys.stdout.write(notes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
