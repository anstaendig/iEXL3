---
name: Feature request
about: Suggest an improvement within iEXL3's Qwen4 EXL3 Apple Metal scope
title: "[Feature]: "
labels: enhancement
---

### Problem or Use Case
What problem does this solve, and why does it fit iEXL3's scope (zero-dependency Apple Metal runtime for Qwen4-family EXL3 MoE checkpoints)?

### Proposed Design
Describe the API, CLI, kernel, or runtime change you have in mind.

### Constraints Check
- [ ] Preserves zero external runtime dependencies
- [ ] Preserves exact 4-row MTP numerical parity vs. 1-row serial decode
- [ ] Preserves the `RillApp` release contract (`iEXL3Kit` public APIs, release archives and installer sources)
