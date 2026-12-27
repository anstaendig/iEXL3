from dataclasses import dataclass
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
TEAM = re.compile("[A-Z0-9]{10}")
IDENTIFIER = re.compile("[0-9a-fA-F-]{16,64}")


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
        eta = f" · about {(seconds+59)//60} min left" if seconds else ""
        print(f"On iPhone  {count/1e9:.1f} of {total/1e9:.1f} GB{eta}", flush=True)


def copy_folder(phone, bundle, staged):

    domain = ["--device", phone.udid, "--domain-type", "appDataContainer", "--domain-identifier", bundle]
    destination = "Documents/"+staged.name
    stop = threading.Event()
    watcher = None
    if sys.stdout.isatty():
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


def sign_and_install(phone, team, extra_memory):
    if not TEAM.fullmatch(team) or not IDENTIFIER.fullmatch(phone.udid):
        raise ValueError("Invalid Team ID or device identifier.")
    derived = ROOT / ".derived/install-lab"
    print("Signing and building iEXL3Lab in Release mode…", flush=True)
    subprocess.run(["xcodebuild", "-quiet", "-project", ROOT/"Benchmarks/iEXL3Lab.xcodeproj", "-scheme", "iEXL3Lab",
                    "-configuration", "Release", "-destination", f"platform=iOS,id={phone.udid}",
                    "-derivedDataPath", derived, "-allowProvisioningUpdates", "-allowProvisioningDeviceRegistration",
                    "CODE_SIGN_STYLE=Automatic", "DEVELOPMENT_TEAM="+team,
                    *(["IEXL3_EXTRA_MEMORY=YES"] if extra_memory else []), "build"], check=True, cwd=ROOT)
    app = derived / "Build/Products/Release-iphoneos/iEXL3Lab.app"
    subprocess.run([ROOT/"Tools/verify-bundle.sh", app], check=True, cwd=ROOT)
    info = plistlib.loads((app/"Info.plist").read_bytes())
    bundle = info["CFBundleIdentifier"]
    if bundle != "app.iexl3.lab" + team:
        raise ValueError("Unexpected signed application identifier.")
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", app], check=True)
    if extra_memory:

        raw = subprocess.check_output(["/usr/bin/codesign", "--display", "--xml", "--entitlements", "-", app])
        if plistlib.loads(raw).get("com.apple.developer.kernel.increased-memory-limit") is not True:
            raise ValueError("The signature lacks the requested Increased Memory Limit capability.")
    print(f"Installing iEXL3Lab on {phone}…", flush=True)
    subprocess.run(["xcrun", "devicectl", "device", "install", "app", "--device", phone.udid, app], check=True)
    return bundle


def select_target(phones):
    if not phones:
        raise ValueError("No matching paired iPhone is available. Connect and unlock your phone, trust this Mac, "
                         "enable Developer Mode and wait for Xcode to recognize the device.")
    phone = select(phones, "phone")
    team = os.environ.get("DEVELOPMENT_TEAM")
    if not team:
        teams = signing_teams()
        if teams:
            team = select(teams, "signing team")
        else:
            print("Add your Apple Account in Xcode Settings first. If you have no Team ID handy, run Tools/build-lab.sh, "
                  "open Benchmarks/iEXL3Lab.xcodeproj and choose your team in Signing & Capabilities.")
            team = input("Team ID (Return to cancel) ").strip().upper()
    if not team or not TEAM.fullmatch(team):
        raise SystemExit("No valid team selected. Nothing installed.")
    return phone, team
