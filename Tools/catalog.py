#!/usr/bin/env python3
import argparse, hashlib, json, subprocess
from pathlib import Path
from checkpoints import REPOS

VERSIONS = ("2.17", "2.65", "3.17", "4.17", "5.13")
TARGET = Path(__file__).resolve().parents[1] / "Sources/iEXL3Kit/Resources/Models.json"


def fetch(url):
    return subprocess.check_output(["curl", "-fsSL", "--retry", "4", url])


def catalog(cache=None):
    result = []
    for version in VERSIONS:
        key = "exl" + version
        repo, revision = REPOS[key]
        metadata = json.loads(
            (cache / f"{key}.json").read_bytes() if cache else
            fetch(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true")
        )
        if metadata["sha"] != revision or metadata["id"] != repo:
            raise ValueError(f"{key} revision mismatch")
        files, predictor = [], None
        for row in metadata["siblings"]:
            name = row["rfilename"]
            if name == f"mtp{version.split('.')[0]}.safetensors":
                predictor = dict(name=name, size=row["size"], sha256=row["lfs"]["sha256"])
                continue
            if name not in ("config.json", "tiktoken.model", "ngram_embedding.safetensors") and not (
                name.startswith("model-") and name.endswith(".safetensors") and "/" not in name
            ):
                continue
            sha = row.get("lfs", {}).get("sha256")
            if not sha:
                raw = (
                    (cache / "models" / key / name).read_bytes() if cache else
                    fetch(f"https://huggingface.co/{repo}/raw/{revision}/{name}")
                )
                if len(raw) != row["size"] or hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != row["blobId"]:
                    raise ValueError(f"{key} changed configuration")
                sha = hashlib.sha256(raw).hexdigest()
            files.append(dict(name=name, size=row["size"], sha256=sha))
        files.sort(key=lambda f: (f["size"] > 10_000_000, f["name"]))
        if len(files) not in (5, 6) or not predictor:
            raise ValueError(f"{key} missing model parts")
        result.append(dict(id=version, repository=repo, revision=revision, files=files, predictor=predictor))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    p.add_argument("--output", type=Path, default=TARGET)
    args = p.parse_args()
    data = catalog(args.cache)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    for profile in data:
        print(profile["id"], sum(f["size"] for f in profile["files"]))
