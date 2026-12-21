## Summary

- What changed and why:

## Verification

- [ ] Ran `Tools/verify.sh` locally on Apple Silicon (Metal GPU + Swift + offline verifiers)
  - **Hardware / macOS:** e.g. Apple M2 Max / macOS 15.x
- [ ] Confirmed zero code comments (`python3 Tools/check-comments.py`)
- [ ] Preserved sibling `RillApp` public APIs and shader/header paths (see `AGENTS.md`)
- [ ] Preserved exact numerical parity (1-row serial vs. 4-row MTP, caching, specialization)
