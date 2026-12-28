# Security Policy

## Supported Versions

Security fixes are released on the latest `0.9.x` release line.

| Version | Supported |
| --- | --- |
| `0.9.x` | Yes |
| `< 0.9.0` | No |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately via:
- GitHub Security Advisories (`Security` -> `Advisories` -> `Report a vulnerability` on this repository), or
- Email: **layer8labs8@gmail.com**

Include steps to reproduce, affected version/platform, and any proof-of-concept payload. We aim to acknowledge reports within 72 hours.

## Security Model (`beebit serve` / `beebit app`)

BeeBit's HTTP server is designed for **local loopback use by default** (`127.0.0.1:11434`):

1. **DNS Rebinding Protection (`Host` Header Validation):**
   - Every HTTP/1.1 request must include a single valid `Host` header.
   - Only loopback hosts (`localhost`, `*.localhost` such as `beebit.localhost`, `127.0.0.1`, `[::1]`), the server socket's bound local IP (when explicitly bound to a LAN interface), and hosts explicitly listed via `--allow-origin` / `BEEBIT_ORIGINS` are accepted. All other `Host` values return `403 Forbidden` before any endpoint runs.
2. **Strict `Origin` / CORS Enforcement:**
   - Wildcard `Access-Control-Allow-Origin: *` is never sent. Cross-site browser requests from non-loopback origins are rejected with `403 Forbidden` unless explicitly allowed via `--allow-origin` / `BEEBIT_ORIGINS`.
3. **LAN Admin Route Isolation:**
   - When exposing the server on a LAN (`--host 0.0.0.0`), mutating/admin `/api/beebit/*` routes (`pull`, `pull/status`, `hf`, `select`, `gpu`, `thermal`) are rejected with `403 Forbidden` for non-loopback peers unless `--api-key` (`BEEBIT_API_KEY`) is configured and verified via `Authorization: Bearer <key>`.
   - `/api/beebit/browse` (OS file picker dialog) is strictly restricted to loopback peers even when `--api-key` is set.
   - `/api/beebit/chats` (the saved chats), `/api/beebit/tools` and `/api/beebit/phone` have the same restriction. These four also refuse every page that BeeBit did not serve itself, including those of other local programs and `--allow-origin`.
   - Phone access (`phone` button or `--phone`) is off by default. It listens separately on the computer's private address and needs a random 60-bit code on every request except the page itself. Only the computer can show or change the code. A phone can chat with the running model and nothing more: it cannot change the model, context, power or downloads. Traffic is plain HTTP, so use it on a trusted Wi-Fi.
4. **Limits and the Web Page:**
   - Request line and headers together are limited to 64 KiB and 30 seconds, the body to 8 MiB and 120 seconds. Other devices may have 64 unfinished requests at a time, 16 from one address. A client that does not take its reply for 30 seconds is dropped, so it cannot hold the model.
   - The page is sent with a Content Security Policy: it talks only to BeeBit, loads nothing from elsewhere and cannot be shown inside another page.
5. **Text Is Not Control:**
   - Control tokens (`<|im_end|>`, `[/INST]`, ...) inside user messages, files, tool results and earlier replies are read as plain text, so they cannot end a turn or begin a system one. A model can still choose to follow instructions it reads in such text: check tool calls before you allow them. Raw prompts (`/v1/completions`, `raw`) and the system prompt are passed on as written.
6. **Download & Model Safety:**
   - `beebit pull` enforces HTTPS by default, rejects path-traversal filenames, and verifies SHA-256 digests for all built-in catalog models.
   - The sizes of all matrices are compared with the model's header at loading; a file that does not match is refused.
7. **Release Provenance & Verification:**
   - Official release archives (`v0.9.1+`) are built in GitHub Actions and attested with GitHub Build Provenance (`gh attestation verify <archive> --repo layer8labs8/beebit`) alongside `SHA256SUMS.txt`.
