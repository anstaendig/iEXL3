#!/usr/bin/env python3

import argparse
import ctypes
import json
import os
import re
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from checkpoints import REPOS, digest, publish_directory

BASE = Path(__file__).resolve().parents[1]
RESOURCES = BASE / "Sources/iEXL3Kit/Resources"
TABLE = "ngram_embedding.safetensors"
FOLDER = "IEXL3Comparison"
RATES = ("2.17", "K2", "2.65", "4.17")


CACHES = {
    "fast": [
        ("Qwen4-35B-A3B-NVFP4.experts_q2", 8084537344, b"TFQ4Q2E1", 10280),
        ("tf-resident-q4.bin", 1286914048, b"TFQ8RES1", 425),
    ],
    "exact": [("tf-resident-q8.bin", 2430648320, b"TFQ8RES1", 425)],
}


def entries(models, iexl3, baseline, reference, prediction=False, tf_prediction=False):

    paths, seen = [], {}

    def pinned_part(part, expected):
        return (isinstance(part, dict) and part.get("name") == expected and
                type(part.get("size")) is int and part["size"] > 0 and
                isinstance(part.get("sha256"), str) and re.fullmatch(r"[a-f0-9]{64}", part["sha256"]))

    def add(src, prefix, part):
        if "/" in part["name"] or part["name"] in ("", ".", ".."):
            raise ValueError("Invalid manifest entry")
        name = prefix + part["name"]
        if name in seen:
            if name == TABLE and seen[name] == part["sha256"]:
                return
            raise ValueError(f"Conflicting entry {name}")
        seen[name] = part["sha256"]
        if (src.parent.is_symlink() or src.is_symlink() or not src.is_file()
                or src.stat().st_size != part["size"]):
            raise ValueError(f"Missing, linked or incomplete file: {src}")
        paths.append((src, dict(path=name, size=part["size"], sha256=part["sha256"])))

    if tf_prediction and baseline == "none":
        raise ValueError("TensorFold prediction requires a TensorFold profile")
    if prediction and not iexl3:
        raise ValueError("Prediction requires a iEXL3 profile")
    if len(set(iexl3)) != len(iexl3) or not set(iexl3).issubset(RATES):
        raise ValueError("Select each supported iEXL3 profile at most once")
    catalog = {row["id"]: row for row in json.loads((RESOURCES / "Models.json").read_bytes())}
    if "K2" in iexl3:
        imported, = json.loads((RESOURCES / "Imports.json").read_bytes())
        pin = json.loads((BASE / "Benchmarks/recast-files.json").read_bytes())["2"]["checkpoint"]
        if (imported["id"] != "K2" or imported["files"] != pin["files"] or
                (pin["trunk"], pin["trunk_revision"]) != REPOS["exl2.65"] or
                imported["trunkRevision"] != pin["trunk_revision"] or
                imported["predictor"] != catalog["2.65"]["predictor"]):
            raise ValueError("Unexpected Compact Plus conversion")
        catalog["K2"] = imported
    for rate in iexl3:
        folder = "exl" + rate
        model = catalog[rate]
        source = (pin["experts"], pin["expert_revision"]) if rate == "K2" else REPOS[folder]
        if (model["repository"], model["revision"]) != source:
            raise ValueError(f"Unexpected revision for {folder}")
        if prediction:
            part = model.get("predictor")
            width = "2" if rate == "K2" else rate.split(".")[0]
            if not pinned_part(part, "mtp" + width + ".safetensors"):
                raise ValueError(f"Missing predictor for {folder}")
            add(models / folder / part["name"], folder + "/", part)
        for part in model["files"]:
            name = part["name"]
            add(models / folder / name, "" if name == TABLE else folder + "/", part)

    if baseline != "none":
        nv = json.loads((BASE / "Benchmarks/nv-files.json").read_bytes())
        if (nv["repository"], nv["revision"]) != REPOS["nv"]:
            raise ValueError("Unexpected TensorFold model revision")
        for part in nv["files"]:
            add(models / "nv" / part["name"], "nv/", part)


        template = nv.get("chatTemplate")
        if not pinned_part(template, "chat_template.jinja"):
            raise ValueError("Invalid TensorFold chat template pin")
        add(models / "nv" / "tokenizer-compat" / template["name"], "nv/", template)
        if tf_prediction:
            predictor = nv.get("predictor")
            if not pinned_part(predictor, "mtp_experts_nvfp4.safetensors"):
                raise ValueError("Invalid TensorFold prediction layer")
            add(models / "mtp4" / predictor["name"], "nv/", predictor)
        for tag in CACHES if baseline == "both" else (baseline,):
            for name, size, magic, count in CACHES[tag]:
                src = models / "nv" / name
                add(src, "nv/", dict(name=name, size=size, sha256=None))
                with src.open("rb") as f:
                    header = f.read(24)
                if (header[:8] != magic or struct.unpack_from("<I", header, 8)[0] != 1
                        or struct.unpack_from("<Q", header, 16)[0] != count):
                    raise ValueError(f"Unexpected TensorFold header: {name}")
    if not paths:
        raise ValueError("Select at least one profile")
    if reference is not None:
        trace = json.loads((RESOURCES / "Benchmark.json").read_bytes())
        add(reference, "", dict(name="reference.bf16", size=400*248320*2, sha256=trace["referenceHash"]))
    return paths


def clone(src, dst):
    if sys.platform != "darwin":
        raise ValueError("APFS cloning requires macOS. Pass --copy to make full copies instead.")
    fn = ctypes.CDLL(None, use_errno=True).clonefile
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    if fn(os.fsencode(src), os.fsencode(dst), 1):
        code = ctypes.get_errno()
        raise OSError(code, f"{os.strerror(code)}. Use a destination on the same APFS volume or --copy.")


def stage(paths, parent, copy=False):
    target = parent / FOLDER
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    if copy and shutil.disk_usage(parent).free < sum(p["size"] for _, p in paths) + (1 << 30):
        raise ValueError("Not enough free space for independent copies plus 1 GiB")
    manifest = []
    with tempfile.TemporaryDirectory(dir=parent, prefix=".iexl3-lab-") as work:
        tmp = Path(work) / FOLDER
        tmp.mkdir()
        for src, part in paths:
            dst = tmp / part["path"]
            dst.parent.mkdir(exist_ok=True)
            if copy:
                shutil.copyfile(src, dst)
            else:
                clone(src, dst)
            if dst.is_symlink() or not dst.is_file() or dst.stat().st_size != part["size"]:
                raise ValueError(f"Invalid staged file: {dst.name}")
            actual = digest(dst, True)
            if part["sha256"] is not None and actual != part["sha256"]:
                raise ValueError(f"Source revision or SHA-256 mismatch: {src}")
            manifest.append(dict(part, sha256=actual))
            print("Hashed" if part["sha256"] is None else "Verified", part["path"], flush=True)
        (tmp / "transfer.json").write_text(json.dumps(dict(version=1, files=manifest), indent=2)+"\n")
        publish_directory(tmp,target)
    return target


def install(paths, parent, copy, extra_memory):

    import install_phone as iphone
    phone, team = iphone.select_target(iphone.connected())
    print(f"\n{phone}   ·   Team {team}")
    print("Xcode can register this phone, update signing profiles and install or update iEXL3 Lab.")
    if extra_memory:
        print("Request Apple's Increased Memory Limit capability.")
    print("The installer writes into iEXL3 Lab’s IEXL3Comparison folder. Same-named files can be replaced.")
    print("Keep the phone unlocked and allow additional space for prepared weights.")
    if input("Install iEXL3 Lab and transfer this comparison? [y/N] ").strip().lower() not in ("y", "yes"):
        raise SystemExit("Cancelled.")


    subprocess.run([BASE / "Tools/build-lab.sh", "phone"], cwd=BASE, check=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".iexl3-transfer-") as work:
        snapshot = stage(paths, Path(work), copy)
        bundle = iphone.sign_and_install(phone, team, extra_memory, lab=True)
        print("Copying the verified comparison. Keep the phone connected.", flush=True)
        iphone.copy_folder(phone, bundle, snapshot)
    print("Open iEXL3 Lab and wait for file verification before starting a comparison.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, help="Parent of exl2.17, exl2.65, exl4.17, optional exlK2 and nv")
    parser.add_argument("parent", type=Path, help="Existing destination parent for a new IEXL3Comparison folder")
    parser.add_argument("--iexl3", nargs="*", choices=RATES, default=["2.65"])
    parser.add_argument("--tf-prediction", action="store_true",
                        help="Include the NVFP4 draft expert file for TensorFold chat")
    parser.add_argument("--baseline", choices=("fast", "exact", "both", "none"), default="both")
    parser.add_argument("--reference", type=Path, help="The pinned 400-row BF16 oracle")
    parser.add_argument("--prediction", action="store_true", help="Include the matching iEXL3 chat predictors")
    parser.add_argument("--copy", action="store_true", help="Allow full copies instead of APFS clones")
    parser.add_argument("--dry-run", action="store_true", help="Check presence, sizes and cache headers only")
    parser.add_argument("--install", action="store_true", help="Sign and transfer directly to a paired phone "
                        "after confirmation. Remove the Mac snapshot when done.")
    parser.add_argument("--extra-memory", action="store_true", help="Request Apple's optional Increased Memory "
                        "Limit with --install and a compatible development team.")
    args = parser.parse_args()
    if args.extra_memory and not args.install:
        parser.error("--extra-memory needs --install")
    if args.dry_run and args.install:
        parser.error("Choose either --dry-run or --install")
    paths = entries(args.models.resolve(strict=True), args.iexl3, args.baseline, args.reference,
                    args.prediction, args.tf_prediction)
    print(f'{len(paths)} files · {sum(p["size"] for _, p in paths)/1e9:.2f} GB on the phone')
    if args.dry_run:
        return
    parent = args.parent.resolve(strict=True)
    if args.install:
        install(paths, parent, args.copy, args.extra_memory)
    else:
        print(stage(paths, parent, args.copy))


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nCancelled.")
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
