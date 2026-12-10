# Security & Code Signing Policy

## What SKIVE Is (and Is Not)

SKIVE is a standalone, local-first desktop video editor written in **100% Safe Rust** (`#![forbid(unsafe_code)]` enforced at the crate root in `src/main.rs`) with GPUI.

* **No script, plugin, or cheat injection:** SKIVE does not load untrusted scripts, does not inject DLLs or code into other processes, does not read or patch other process memory, and does not hook games, browsers, or OS input globally.
* **No telemetry, ads, or background services:** SKIVE runs only while open, has no background daemon/service, and collects zero analytics, crash telemetry, or user media data.
* **No obfuscated code or bundled proprietary binaries:** 100% of the source code is public under the OSI-approved [MIT License](LICENSE).

## External Network & Subprocess Transparency

To make code review straightforward, every external network call and OS subprocess in SKIVE is listed below:

| Purpose | Trigger | Target / Tool | Security Controls |
| --- | --- | --- | --- |
| Update check | Optional check on launch | `https://api.github.com/repos/PMiguelP/skive/releases/latest` | Read-only JSON metadata over HTTPS. On Windows, clicking Update opens the official GitHub Release page in your browser (zero `.cmd` / `cmd.exe` self-swapper). |
| Optional FFmpeg helper (Windows) | Only if `ffmpeg.exe` is not already installed on `PATH` and user exports/decodes | `https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip` | Uses built-in Windows `curl.exe` + `tar.exe` (zero PowerShell / `Invoke-WebRequest`) to extract `ffmpeg.exe` into `%LOCALAPPDATA%\Skive\bin`. Users may also install via `winget install Gyan.FFmpeg`. |
| Local media decoding & export | User opens or exports a local video file | Local `ffmpeg`/`ffprobe`/`ffplay` or OS-native media APIs (Windows WPF `MediaPlayer` / Shell metadata, macOS `AVFoundation`) | Static, hardcoded helper invocations; all user file paths are passed strictly via process arguments or environment variables (never interpolated into shell strings). |

## Build Integrity & Verification

Every official SKIVE binary published on [GitHub Releases](https://github.com/PMiguelP/skive/releases) is built directly from this public repository inside GitHub Actions and ships with:

1. **SHA-256 Checksums (`SHA256SUMS.txt`)** attached to every release.
2. **GitHub Artifact Build Provenance Attestations** (SLSA) cryptographically proving the exact commit and GitHub Actions workflow that built the binary. Verify any downloaded executable locally with:

```bash
gh attestation verify skive-v0.2.2-windows-x64.exe --repo PMiguelP/skive
```

## Release Integrity & Verification Policy

Official Windows and macOS releases are built exclusively from this public repository on GitHub-hosted runners (`.github/workflows/release.yml`) with Windows PE hardening (`CFG`, `DEP`, `ASLR`, `CET`), `SHA256SUMS.txt`, and SLSA Build Provenance Attestations.

## Privacy Policy

SKIVE is 100% local-first. All video editing, scrubbing, waveform generation, and exporting happen exclusively on the user's machine. SKIVE does not upload, transmit, or store user videos, file paths, telemetry, or personal data.

## Reporting a Vulnerability

Please open a private Security Advisory on [GitHub Security](https://github.com/PMiguelP/skive/security/advisories) or contact the repository owner.
