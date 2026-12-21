#!/usr/bin/env python3
import argparse, concurrent.futures, ctypes, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

REPOS = {
    "bf16": ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8"),
    "nv": ("RadixArk/Qwen4-35B-A3B-NVFP4", "7d83fac3c8f038eebf69d6373e332853fb5001a7"),
    **{f"exl{bpw}": ("turboderp/Qwen4-35B-A3B-exl3", rev) for bpw, rev in {
        "2.17": "0fcc8bf5c263e5f2aceaee4057814d970ea4914f",
        "2.65": "3ab35cc37ccfbb31ae78d7625b51bef6013c620f",
        "3.17": "ee2ff78cfe159758c40a603f5edb2d072c4288f8",
        "3.65": "7617b0a133ab84a0b96ea77c9d4c3c23305059e7",
        "4.17": "daa9b5fc34816312ed38e4e3602c59fc47a597d7",
        "5.13": "34fe0e015c89c25f80704ef724f48934e90dca70",
        "6.08": "81c3a364019268f0f6f917cae896bbff3550b6e4",
    }.items()},
}
CONFIG = {
    "ngram_embedding.safetensors", "tokenizer.json", "chat_template.jinja", "config.json",
    "generation_config.json", "model.safetensors.index.json", "tokenizer_config.json",
    "tokenizer-compat/chat_template.jinja", "tokenizer-compat/tokenizer.json",
    "tiktoken.model", "hf_quant_config.json",
}


def publish_directory(source, destination):
    if sys.platform == "darwin":
        rename = ctypes.CDLL(None, use_errno=True).renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        if rename(os.fsencode(source), os.fsencode(destination), 0x4):
            number = ctypes.get_errno()
            raise OSError(number, os.strerror(number), str(destination))
    else:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        source.rename(destination)


def digest(path, sha256):
    h = hashlib.sha256() if sha256 else hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def remaining_bytes(dest, item):
    path = dest / item["rfilename"]
    part = path.with_name(path.name + ".part")
    if path.parent.is_symlink() or path.is_symlink() or part.is_symlink():
        raise ValueError(f"Refusing a symbolic link at {item['rfilename']}")
    if path.exists():
        if not path.is_file():
            raise ValueError(f"{path} is not a regular file")
        return 0
    if not part.exists():
        return item["size"]
    info = part.stat()
    if not part.is_file() or info.st_nlink != 1:
        raise ValueError(f"Cannot safely resume {part}")
    return max(0, item["size"] - info.st_size)


def download(name, dest, workers, prediction=False, share=None):
    repo, rev = REPOS[name]
    dest.mkdir(exist_ok=True, parents=True)
    metadata = json.loads(subprocess.check_output([
        "curl", "-fsSL", "--retry", "5",
        f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",
    ]))
    if metadata["sha"] != rev:
        raise ValueError("unrecognized checkpoint revision")
    objects = [
        s for s in metadata["siblings"]
        if s["rfilename"] in CONFIG or (
            s["rfilename"].startswith("model-") and s["rfilename"].endswith(".safetensors") and "/" not in s["rfilename"]
        )
    ]
    if prediction:
        if not name.startswith("exl"):
            raise ValueError("--prediction is for an EXL3 checkpoint")
        filename = f"mtp{name[3]}.safetensors"
        sidecar = [s for s in metadata["siblings"] if s["rfilename"] == filename]
        if len(sidecar) != 1 or not sidecar[0].get("lfs", {}).get("sha256"):
            raise ValueError("Missing or unverifiable prediction layer")
        objects.extend(sidecar)
    if workers < 1:
        raise ValueError("Expected a positive worker count")
    if len({s["rfilename"] for s in objects}) != len(objects):
        raise ValueError("Duplicate checkpoint file")
    if share:
        if dest.resolve() == share.resolve():
            raise ValueError("--share must point to a different verified directory")
        for item in objects:
            file = item["rfilename"]
            if file not in {"ngram_embedding.safetensors", "tiktoken.model"} and not file.startswith("mtp"):
                continue
            src, target = share / file, dest / file
            checksum = item.get("lfs", {}).get("sha256")
            if (not target.exists() and checksum and src.is_file() and not src.is_symlink()
                    and src.stat().st_size == item["size"] and digest(src, True) == checksum):
                try:
                    os.link(src, target)
                    print("Shared verified", file, flush=True)
                except OSError as error:
                    print(f"Cannot link {file} ({error.strerror}). Using a separate download.", flush=True)
    required = sum(remaining_bytes(dest, item) for item in objects)
    if shutil.disk_usage(dest).free < required + (8 << 30):
        raise SystemExit(f"Insufficient space for {required} bytes plus 8 GiB reserve")

    def fetch(s):
        key = s["rfilename"]
        path = dest / key
        path.parent.mkdir(exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        remaining_bytes(dest, s)
        sha256 = s.get("lfs", {}).get("sha256")
        expected = sha256 or s["blobId"]
        size = s["size"]
        if path.exists():
            if path.stat().st_size == size and digest(path, sha256) == expected:
                print("Verified", key, flush=True)
                return
            raise ValueError(f"{path} exists and fails verification")
        for _ in range(4):
            start = time.monotonic()
            if not part.exists() or part.stat().st_size < size:
                subprocess.run([
                    "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "4",
                    "--speed-time", "120", "--speed-limit", "1024", "--continue-at", "-", "--output", str(part),
                    f"https://huggingface.co/{repo}/resolve/{rev}/{key}",
                ], check=True)
            if part.stat().st_size == size and digest(part, sha256) == expected:
                os.replace(part, path)
                print(f"{key} verified {size} bytes in {time.monotonic() - start:.1f}s", flush=True)
                return
            print(f"Mismatch {key} {part.stat().st_size}/{size}", flush=True)
            if part.stat().st_size >= size:
                part.unlink()
        raise ValueError(f"failed to retrieve {key}")

    objects.sort(key=lambda s: (s["size"] > (100 << 20), s["rfilename"]))
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        list(pool.map(fetch, objects))
    compat = dest / "tokenizer-compat/tokenizer.json"
    target = dest / "tokenizer.json"
    if compat.exists() and not target.exists():
        if target.is_symlink() or compat.is_symlink() or compat.parent.is_symlink():
            raise ValueError("Refusing symbolic links in tokenizer paths")
        with compat.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"Complete {repo}@{rev}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", choices=REPOS)
    p.add_argument("destination", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--prediction", action="store_true")
    p.add_argument("--share", type=Path)
    args = p.parse_args()
    download(args.checkpoint, args.destination, args.workers, args.prediction, args.share)
