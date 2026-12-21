#!/usr/bin/env python3


import argparse
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]

APP = ROOT if (ROOT / "iEXL3.xcodeproj").is_dir() else ROOT.parent / "RillApp"
DERIVED = APP / ".derived/install"
PROJECT = APP / "iEXL3.xcodeproj"
CATALOG = ROOT / "Sources/iEXL3Kit/Resources/Models.json"
READY = APP / "Ready for iPhone/Qwen4-2.65-3ab35cc37c-MTP"
PACKED = dict(name="ngram.ng4", size=10560240928,
              sha256="79a19a641b3c7df1c70455f03334f09e93484a38fde7e18f19d10c4830967d23")
NG8 = "ngram_embedding.safetensors"
BENCHMARK = ROOT / "Sources/iEXL3Kit/Resources/Benchmark.json"
TEAM = re.compile("[A-Z0-9]{10}")
IDENTIFIER = re.compile("[0-9a-fA-F-]{16,64}")


def progress(stage):
    if os.environ.get("IEXL3_INSTALLER_PROGRESS") == "1":
        print("IEXL3_STAGE " + stage, flush=True)


@dataclass(frozen=True)
class Phone:
    udid: str
    label: str

    def __str__(self):
        return f"{self.label} (…{self.udid[-4:]})"


def phone_list(result):

    phones = {}
    for device in result["result"]["devices"]:
        hw = device["hardwareProperties"]
        link = device["connectionProperties"]
        if (hw.get("reality") != "physical" or hw.get("deviceType") != "iPhone" or
                hw.get("platform") != "iOS" or link.get("pairingState") != "paired" or
                link.get("tunnelState") not in ("connected", "available")):
            continue
        udid = hw.get("udid", "")
        if IDENTIFIER.fullmatch(udid):
            phones[udid] = Phone(udid, hw.get("marketingName") or "iPhone")
    return sorted(phones.values(), key=lambda p: ("Duo" not in p.label, p.label, p.udid))


def connected():
    raw = subprocess.check_output(["xcrun", "devicectl", "list", "devices", "--quiet", "--json-output", "-"])
    return phone_list(json.loads(raw))


def signing_teams():

    identities = subprocess.check_output(["/usr/bin/security", "find-identity", "-v", "-p", "codesigning"])
    valid = set(re.findall(rb'\b([0-9A-F]{40})\s+"APPLE DEVELOPMENT:', identities.upper()))
    if not valid:
        return []
    public = subprocess.check_output(["/usr/bin/security", "find-certificate", "-a", "-p", "-c", "Apple Development"])
    teams = set()
    for pem in re.findall(rb"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----", public, re.S):
        report = subprocess.check_output(["/usr/bin/openssl", "x509", "-noout", "-subject", "-nameopt",
                                          "sep_multiline", "-fingerprint", "-sha1"], input=pem)
        fp = re.search(rb"Fingerprint=([0-9a-fA-F:]+)", report)
        ou = re.search(rb"^\s*OU\s*=\s*([A-Z0-9]{10})\s*$", report, re.M)
        if ou and fp and fp[1].replace(b":", b"").upper() in valid:
            teams.add(ou[1].decode())
    return sorted(teams)


def select(values, what):
    if len(values) == 1:
        return values[0]
    for i, value in enumerate(values, 1):
        print(f"  {i}. {value}")
    raw = input(f"Choose a {what} by number, or press Return to cancel. ").strip()
    if not raw.isdigit() or not 1 <= int(raw) <= len(values):
        raise SystemExit("Cancelled.")
    return values[int(raw)-1]


def transfer_parts(folder):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Choose a local model folder from Ready for iPhone.")
    manifest = CATALOG.with_name("Imports.json") if folder.name.startswith("Qwen4-K2-") else CATALOG
    for model in json.loads(manifest.read_bytes()):
        base = f'Qwen4-{model["id"]}-{model["revision"][:10]}'
        if folder.name not in (base, base+"-NG4", base+"-MTP", base+"-NG4-MTP"):
            continue
        parts = [PACKED if "-NG4" in folder.name and f["name"] == NG8 else f
                 for f in model["files"]]
        if folder.name.endswith("-MTP"):
            parts.append(model["predictor"])
        for f in parts:
            p = folder/f["name"]
            if p.is_symlink() or not p.is_file() or p.stat().st_size != f["size"]:
                raise ValueError(f"Missing, linked or incomplete file: {p.name}")
        return parts
    raise ValueError("Keep the Qwen4 folder name produced by Tools/prepare-phone.py.")


def reference_part(folder):


    record = json.loads(BENCHMARK.read_bytes())
    part = dict(name="reference.bf16", size=record["rows"]*248320*2,
                sha256=record["referenceHash"])
    path = folder.parent/part["name"]
    if path.is_file() and not path.is_symlink() and path.stat().st_size == part["size"]:
        return part
    return None


def verify_parts(folder, parts):
    total = sum(f["size"] for f in parts)
    completed, reported = 0, 0
    for f in parts:
        h = hashlib.sha256()
        with (folder/f["name"]).open("rb") as source:
            for chunk in iter(lambda:source.read(4 << 20), b""):
                h.update(chunk)
                completed += len(chunk)
                percent = min(99, 100*completed//max(1, total))
                if percent > reported:
                    progress("verified " + str(percent))
                    reported = percent
        if h.hexdigest() != f["sha256"]:
            raise ValueError(f'Checksum failed for {f["name"]}')
        print(f'  Verified {f["name"]}', flush=True)
    progress("verified 100")


def snapshot(source, dest):

    libc = ctypes.CDLL(None, use_errno=True)
    if libc.clonefile(os.fsencode(source), os.fsencode(dest), 0):
        raise OSError("Could not stage an APFS clone. Put the model beside the project on the same "
                      "APFS volume, or use Finder file sharing.")


def smaller_inventory(folder, parts):
    if "-NG4" in folder.name or sum(p["name"] == NG8 for p in parts) != 1:
        raise ValueError("Storage saver needs the original n-gram table. This folder may already be packed.")
    suffix = "-MTP" if folder.name.endswith("-MTP") else ""
    name = folder.name.removesuffix(suffix) + "-NG4" + suffix
    return name, [PACKED if p["name"] == NG8 else p for p in parts]


def check_packing_space():
    root = DERIVED
    while not root.exists():
        root = root.parent
    if shutil.disk_usage(root).free < PACKED["size"] + (2 << 30):
        raise ValueError("Storage saver needs 13 GB of temporary space on this Mac.")


def pack_table(source, destination):
    iexl3 = ROOT / ".build/release/iexl3"
    if iexl3.is_file():
        subprocess.run([iexl3, "--pack-ng4", source, destination], check=True)
        return
    tool = destination.parent.parent / "pack-ng4"
    subprocess.run(["xcrun", "--sdk", "macosx", "clang++", "-std=c++20", "-O3",
                    ROOT/"Tools/pack-ng4.cpp", "-o", tool], check=True)
    subprocess.run([tool, source, destination], check=True)


def compact_verified(staged, parts):


    name, expected = smaller_inventory(staged, parts)
    check_packing_space()
    progress("packing")
    print("Compressing the n-gram table on this Mac…", flush=True)
    out = staged / PACKED["name"]
    pack_table(staged/NG8, out)
    if out.is_symlink() or not out.is_file() or out.stat().st_size != PACKED["size"]:
        raise ValueError("Incomplete packed n-gram table")
    digest = hashlib.sha256()
    with out.open("rb") as f:
        for data in iter(lambda: f.read(4 << 20), b""):
            digest.update(data)
    if digest.hexdigest() != PACKED["sha256"]:
        raise ValueError("Checksum failed for packed n-gram table")
    (staged/NG8).unlink()
    staged = staged.rename(staged.with_name(name))
    if transfer_parts(staged) != expected:
        raise ValueError("Unexpected packed model inventory")
    progress("packed 100")
    return staged


def transfer(phone, bundle, folder, parts, small=False, reference=None):


    with tempfile.TemporaryDirectory(dir=DERIVED) as tmp:
        progress("verifying")
        staged = Path(tmp)/folder.name
        staged.mkdir()
        for f in parts:
            snapshot(folder/f["name"], staged/f["name"])
        if transfer_parts(staged) != parts:
            raise ValueError("The model inventory changed")
        if reference is not None:
            if reference != reference_part(folder):
                raise ValueError("The quality reference changed")
            snapshot(folder.parent/reference["name"], staged/reference["name"])
        verify_parts(staged, parts + ([reference] if reference else []))
        if small:
            staged = compact_verified(staged, parts)
        progress("copying")
        print("Copying the verified folder to iEXL3. Keep your phone connected and unlocked.", flush=True)
        copy_folder(phone, bundle, staged)


def remote_bytes(domain, destination, expected):


    raw = subprocess.check_output(["xcrun", "devicectl", "device", "info", "files", *domain,
                                   "--subdirectory", destination, "--recurse", "--quiet",
                                   "--timeout", "5", "--json-output", "-"],
                                  stderr=subprocess.DEVNULL, timeout=8)
    sizes = {}
    for item in json.loads(raw)["result"]["files"]:
        name = item["relativePath"]
        if name not in expected:
            continue
        size = item["metadata"]["size"]
        if (item["resources"]["isSymbolicLink"] or item["resources"]["isDirectory"] or
                type(size) is not int or not 0 <= size <= expected[name] or name in sizes):
            raise ValueError("Unexpected transfer inventory")
        sizes[name] = size
    return sum(sizes.values())


def report_copy(stop, domain, destination, expected):
    total = sum(expected.values())
    first = start = last = None
    while not stop.wait(10):
        try:
            count = remote_bytes(domain, destination, expected)
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):

            continue
        if stop.is_set():
            return
        now = time.monotonic()
        seconds = 0


        if last is None or count <= last:
            first = start = None
        elif first is None:
            first, start = count, now
        elif now - start >= 18:
            seconds = round((total-count) * (now-start) / (count-first))
        last = count
        if os.environ.get("IEXL3_INSTALLER_PROGRESS") == "1":
            progress(f"on-phone {count} {total} {seconds}")
        else:
            eta = f" · about {(seconds+59)//60} min left" if seconds else ""
            print(f"On iPhone  {count/1e9:.1f} of {total/1e9:.1f} GB{eta}", flush=True)


def copy_folder(phone, bundle, staged):

    domain = ["--device", phone.udid, "--domain-type", "appDataContainer", "--domain-identifier", bundle]
    destination = "Documents/"+staged.name
    stop = threading.Event()
    watcher = None
    if os.environ.get("IEXL3_INSTALLER_PROGRESS") == "1" or sys.stdout.isatty():
        expected = {p.relative_to(staged).as_posix(): p.stat().st_size
                    for p in staged.rglob("*") if p.is_file()}
        watcher = threading.Thread(target=report_copy, args=(stop, domain, destination, expected), daemon=True)
        watcher.start()
    try:
        subprocess.run(["xcrun", "devicectl", "device", "copy", "to", *domain,
                        "--source", staged, "--destination", destination,
                        "--remove-existing-content", "false"], check=True)
    finally:
        stop.set()
        if watcher is not None:
            watcher.join(timeout=9)


def build(phone, team, extra_memory=False, first_model=""):
    return sign_and_install(phone, team, extra_memory, first_model, lab=False)


def sign_and_install(phone, team, extra_memory, first_model="", *, lab):


    if first_model and not re.fullmatch(r"Qwen4-(?:[0-9]\.[0-9]{2}|K2)-[0-9a-f]{10}(?:-NG4)?(?:-MTP)?", first_model):
        raise ValueError("Invalid first-launch model name.")
    if not TEAM.fullmatch(team) or not IDENTIFIER.fullmatch(phone.udid):
        raise ValueError("Invalid Team ID or device identifier.")
    if lab and first_model:
        raise ValueError("Use a comparison transfer for iEXL3 Lab.")
    scheme = "iEXL3Lab" if lab else "iEXL3"
    project = ROOT / "Benchmarks/iEXL3Lab.xcodeproj" if lab else PROJECT
    derived = ROOT / ".derived/install-lab" if lab else DERIVED
    expected = ("app.iexl3.lab" if lab else "app.iexl3.local") + team
    progress("building")
    print(f"Signing and building {scheme} in Release mode…", flush=True)
    subprocess.run(["xcodebuild", "-quiet", "-project", project, "-scheme", scheme,
                    "-configuration", "Release", "-destination", f"platform=iOS,id={phone.udid}",
                    "-derivedDataPath", derived, "-allowProvisioningUpdates", "-allowProvisioningDeviceRegistration",
                    "CODE_SIGN_STYLE=Automatic", "DEVELOPMENT_TEAM="+team,
                    *(["IEXL3_FIRST_MODEL="+first_model] if first_model else []),
                    *(["IEXL3_EXTRA_MEMORY=YES"] if extra_memory else []), "build"], check=True, cwd=ROOT if lab else APP)
    app = derived / "Build/Products/Release-iphoneos" / (scheme + ".app")
    subprocess.run([ROOT/"Tools/verify-bundle.sh", app], check=True, cwd=ROOT if lab else APP)
    info = plistlib.loads((app/"Info.plist").read_bytes())
    bundle = info["CFBundleIdentifier"]
    if info.get("RillFirstModel", "") != first_model:
        raise ValueError("The signed app does not match the selected transfer.")
    if bundle != expected:
        raise ValueError("Unexpected signed application identifier.")
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", app], check=True)
    if extra_memory:

        raw = subprocess.check_output(["/usr/bin/codesign", "--display", "--xml", "--entitlements", "-", app])
        if plistlib.loads(raw).get("com.apple.developer.kernel.increased-memory-limit") is not True:
            raise ValueError("The signature lacks the requested Increased Memory Limit capability.")
    progress("installing")
    print(f"Installing {scheme} on {phone}…", flush=True)
    subprocess.run(["xcrun", "devicectl", "device", "install", "app", "--device", phone.udid, app], check=True)
    return bundle


def select_target(phones, team=None):
    if not phones:
        raise ValueError("No matching paired iPhone is available. Connect and unlock your phone, trust this Mac, "
                         "enable Developer Mode and wait for Xcode to recognize the device.")
    phone = select(phones, "phone")
    team = team or os.environ.get("DEVELOPMENT_TEAM")
    if not team:
        teams = signing_teams()
        if teams:
            team = select(teams, "signing team")
        else:
            print("Add your Apple Account in Xcode Settings first. If you have no Team ID handy, "
                  "open iEXL3.xcodeproj and choose your team in Signing & Capabilities.")
            team = input("Team ID (Return to cancel) ").strip().upper()
    if not team or not TEAM.fullmatch(team):
        raise SystemExit("No valid team selected. Nothing installed.")
    return phone, team


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--team", help="Apple Team ID, ten letters or digits")
    parser.add_argument("--device", help="Select one paired iPhone by UDID")
    parser.add_argument("--model", type=Path, help="Also copy one verified Qwen4 folder to iEXL3")
    parser.add_argument("--small", action="store_true",
                        help="Compress the n-gram table on this Mac before transfer. Saves 10.24 GB, lossy.")
    parser.add_argument("--include-reference", action="store_true",
                        help="Also copy the pinned 199 MB BF16 quality check from beside the model folder.")
    parser.add_argument("--check", action="store_true", help="Preflight only. No signing, build, install or transfer.")
    parser.add_argument("--inspect", choices=("devices","teams","model"),
                        help="Return one local inventory as JSON and exit without installing.")
    parser.add_argument("--extra-memory", action="store_true",
                        help="Request Apple's optional Increased Memory Limit with a compatible signing team.")
    parser.add_argument("--yes", action="store_true", help="Explicitly allow the Apple signing and device registration "
                        "steps and installation without a prompt. Requires --team and --device.")
    args = parser.parse_args()
    if args.inspect:
        if args.yes or args.team or args.device or args.check or args.extra_memory or args.small or args.include_reference:
            parser.error("--inspect cannot be combined with install options")
        if (args.inspect == "model") != bool(args.model):
            parser.error("Use --model only with --inspect model when querying the installer")
        if args.inspect == "devices":
            result = [vars(p) for p in connected()]
        elif args.inspect == "teams":
            result = signing_teams()
        else:
            parts = transfer_parts(args.model)
            result = dict(name=args.model.name, size=sum(p["size"] for p in parts), files=len(parts))
            reference = reference_part(args.model)
            if reference:
                result["referenceBytes"] = reference["size"]
        print(json.dumps(result))
        return
    reference = None
    if args.include_reference:
        if not args.model:
            parser.error("--include-reference requires --model")
        reference = reference_part(args.model)
        if not reference:
            raise ValueError("Place the complete reference.bf16 beside the model folder")
    if args.small and not args.model:
        parser.error("--small requires --model with an unpacked Qwen4 folder")
    if args.yes and not (args.team and args.device):
        parser.error("--yes requires --team and --device")
    if args.team and not TEAM.fullmatch(args.team):
        parser.error("Use a ten-character Apple Team ID.")
    if not PROJECT.is_dir():
        raise ValueError("Keep this installer with the included iEXL3.xcodeproj.")
    if args.small:
        smaller_inventory(args.model, transfer_parts(args.model))
        check_packing_space()
    print("\nRill   ·   Local Qwen4 for iPhone\n", flush=True)
    phones = [p for p in connected() if not args.device or args.device == p.udid]
    if args.check:
        print(f"Found {len(phones)} matching physical iPhone(s).")
        if args.model:
            verify_parts(args.model, transfer_parts(args.model))
            if reference:
                verify_parts(args.model.parent, [reference])
        return
    phone, team = select_target(phones, args.team)
    folder = args.model
    if not args.yes and not folder and READY.is_dir():
        print("Balanced is already on this Mac. Allow 40 GB free on the phone for the model and preparation.")
        if input("Also transfer the 34.4 GB model now? [Y/n] ").strip().lower() in ("", "y", "yes"):
            folder = READY
    parts = transfer_parts(folder) if folder else []
    name = ""
    print(f"\n{phone}   ·   Team {team}")
    if args.extra_memory:
        print("Request Apple's Increased Memory Limit capability for this build.")
    if folder:
        name, sent = smaller_inventory(folder, parts) if args.small else (folder.name, parts)
        if args.small:
            print("Storage saver compresses the n-gram table. This can change model answers.")
        if reference:
            print("Include the 199 MB BF16 quality check.")
            sent = sent + [reference]
        print(f"Copy {name} ({sum(p['size'] for p in sent)/1e9:.1f} GB) into iEXL3’s Files folder.")
        print("On first launch with no models, iEXL3 will verify and set up this copy automatically.")
    print("Xcode can register this phone, update signing profiles and install or update iEXL3.")
    if not args.yes and input("Continue? [Y/n] ").strip().lower() not in ("","y","yes"):
        raise SystemExit("Cancelled.")
    bundle = build(phone, team, extra_memory=args.extra_memory, first_model=name)
    print("iEXL3 is installed.")
    if folder:
        transfer(phone, bundle, folder, parts, small=args.small, reference=reference)
        print("\nOpen iEXL3 on your phone. On first launch, wait for verification. "
              "If needed, choose Install local copy.")
    else:
        print("\nOpen iEXL3 on your phone and tap Download model.")
    print("If iOS asks, open Settings → General → VPN & Device Management. Choose your own "
          "account under Developer App, trust it and tap Verify App if needed.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nCancelled.")
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"\n{error}\nFor manual setup, open iEXL3.xcodeproj and follow README.md.")
