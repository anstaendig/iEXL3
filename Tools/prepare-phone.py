#!/usr/bin/env python3
import argparse, json, shutil, subprocess, sys, tempfile
from pathlib import Path
from checkpoints import digest, publish_directory

CATALOG = Path(__file__).resolve().parents[1] / "Sources/iEXL3Kit/Resources/Models.json"
TABLE = "ngram_embedding.safetensors"
SOURCE_SHA = "6250caaf5ddfde094eabcffbf0ae712029b85b2d9a01a951d0ba9c5e9427ee13"
PACKED_SHA = "79a19a641b3c7df1c70455f03334f09e93484a38fde7e18f19d10c4830967d23"


def small_table(source, dest):
    if digest(source, True) != SOURCE_SHA:
        raise ValueError("Unexpected source n-gram table")
    iexl3 = Path(__file__).resolve().parents[1] / ".build/release/iexl3"
    if iexl3.is_file():
        subprocess.run([iexl3, "--pack-ng4", source, dest], check=True)
    else:
        with tempfile.TemporaryDirectory() as work:
            compiler = shutil.which("c++")
            if not compiler:
                raise SystemExit("Build .build/release/iexl3 or install a C++20 compiler for --small")
            tool = Path(work) / "pack-ng4"
            subprocess.run([compiler, "-std=c++20", "-O3", Path(__file__).with_name("pack-ng4.cpp"), "-o", tool], check=True)
            subprocess.run([tool, source, dest], check=True)
    if dest.stat().st_size != 10560240928 or digest(dest, True) != PACKED_SHA:
        raise ValueError("Checksum mismatch after n-gram packing")


def copy(source, target):
    if sys.platform == "darwin":
        subprocess.run(["/bin/cp", "-c", str(source), str(target)], check=True)
    else:
        shutil.copyfile(source, target)


def matches(directory, part):
    path = directory / part["name"]
    return not path.is_symlink() and path.is_file() and path.stat().st_size == part["size"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--small", action="store_true")
    p.add_argument("--prediction", action="store_true")
    args = p.parse_args()
    source = args.source.resolve(strict=True)
    dest = args.destination.resolve(strict=True)
    models = json.loads(CATALOG.read_bytes())
    imports = CATALOG.with_name("Imports.json")
    if imports.is_file():
        models.extend(json.loads(imports.read_bytes()))
    for model in models:
        if all(matches(source, f) for f in model["files"]):
            break
    else:
        raise SystemExit("No complete catalog model found in this directory")
    name = f'Qwen4-{model["id"]}-{model["revision"][:10]}'
    if args.small:
        name += "-NG4"
    if args.prediction:
        if not matches(source, model["predictor"]):
            raise SystemExit(f'Missing or incomplete {model["predictor"]["name"]}. Run checkpoints.py with --prediction.')
        name += "-MTP"
    if (dest / name).exists() or (dest / name).is_symlink():
        raise SystemExit(f"{dest / name} already exists")
    with tempfile.TemporaryDirectory(dir=dest, prefix=".iexl3-phone-") as work:
        tmp = Path(work) / f".{name}.incoming"
        tmp.mkdir()
        for part in model["files"] + ([model["predictor"]] if args.prediction else []):
            if args.small and part["name"] == TABLE:
                small_table(source / TABLE, tmp / "ngram.ng4")
                print("Verified ngram.ng4", flush=True)
                continue
            path = tmp / part["name"]
            copy(source / part["name"], path)
            if digest(path, True) != part["sha256"]:
                raise ValueError(f"{path.name} failed SHA-256 verification")
            print("Verified", path.name, flush=True)
        publish_directory(tmp, dest / name)
    print(dest / name)


if __name__ == "__main__":
    main()
