---
name: Bug report
about: Report a bug, crash, or numerical parity mismatch in iEXL3
title: "[Bug]: "
labels: bug
---

### Summary
Describe the bug clearly and concisely.

### Environment
- **Hardware:** (e.g. iPhone Duo A20 Pro 256 GB)
- **OS & Xcode:** (e.g. iOS 27.2.1, Xcode version)
- **iEXL3 version / commit:** (`iexl3 --version` or `git rev-parse --short HEAD`)
- **Model profile:** (e.g. `exl2.65`, `exl2.17`, `K2`, `4.17`)

### Reproduction Steps
1. Command or Swift/C snippet:
2. Expected behavior:
3. Actual behavior:

### Verification
- [ ] `Tools/verify.sh` passes locally
- [ ] Reproduced with `IEXL3_MTP=0` (serial) vs `IEXL3_MTP=1` (if parity-related)
