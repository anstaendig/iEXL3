import hashlib
import json
from pathlib import Path
import subprocess
import sys

project = Path(__file__).resolve().parents[1]
folders = ["Sources", "Shaders", "Accelerators", "Benchmarks/Phone"]
engine = ["Sources/iEXL3Core", "Sources/iEXL3Kit", "Shaders", "Accelerators"]
inputs = ["Package.swift", "Benchmarks/Lab.yml", "Benchmarks/nv-files.json",
          "Support/ExtraMemory.entitlements", "Tools/benchmark-source.py"]


def source_hash(root, folders=folders, inputs=inputs):
    paths = [p.relative_to(root) for name in folders for p in (root / name).rglob("*")
             if p.is_file() and not p.name.startswith(".")]
    paths.extend(map(Path, inputs))
    hashes = [[p.as_posix(), hashlib.sha256((root / p).read_bytes()).hexdigest()] for p in sorted(paths)]
    return hashlib.sha256(json.dumps(hashes, separators=(",", ":")).encode()).hexdigest()


def engine_hash():
    return source_hash(project, engine, ["Package.swift"])


def stamp():
    digest = source_hash(project)
    result = {"sha256": digest, "engine": engine_hash()}

    def git(*args):
        return subprocess.check_output(["git", "-C", project, *args], stderr=subprocess.DEVNULL, text=True).strip()

    try:
        root = Path(git("rev-parse", "--show-toplevel"))
        if root == project or source_hash(root) == digest:
            head = git("rev-parse", "--verify", "HEAD")
            dirty = bool(git("-C", root, "status", "--porcelain", "--untracked-files=all", "--", *folders, *inputs))
            result.update(baseRevision=head, modified=dirty)
    except (OSError, subprocess.CalledProcessError):
        pass
    return result


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if sys.argv[1] == "--engine":
        print(engine_hash())
    elif len(sys.argv) == 3 and sys.argv[2] == "--verify":
        if json.loads(path.read_text())["sha256"] != source_hash(project):
            raise SystemExit("Benchmark source digest mismatch")
    else:
        path.write_text(json.dumps(stamp(), sort_keys=True) + "\n")
