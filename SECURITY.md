# Security Policy

## Scope

iEXL3 is a local-first inference runtime. The only network-facing surface is the optional OpenAI-compatible HTTP server (`iexl3 --serve`), which binds to `127.0.0.1` by default and prints a warning when bound to another interface. The server has no authentication: anyone who can reach the bound address can run inference and read prompts sent to it.

Server defences:

- The `Host` header must be an IP literal or `localhost`, which blocks browser DNS-rebinding requests.
- `POST /v1/chat/completions` requires `Content-Type: application/json`, which blocks cross-origin simple requests.
- Connection count, header size, and request body are bounded; connection reads and each response write carry a 30-second deadline, while generation length is bounded by `max_completion_tokens` and the context window.

Model checkpoints are treated as untrusted input: safetensors headers, tensor descriptors, vision weights, and projection widths are bounds-checked before use. Checkpoint content is parsed, never executed.

## Out of scope

- Denial of service against a loopback-bound server by a process that already has access to the machine.
- Third-party benchmark harnesses and archived result files.

## Reporting a vulnerability

Report suspected vulnerabilities privately through your repository host's security advisory form. Please do not open public issues for unreported vulnerabilities.
