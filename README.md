# SKIVE

**Instant 120Hz GPU-accelerated video editor built 100% in Safe Rust with GPUI for Windows & macOS.**

SKIVE is a local-first desktop video editor that combines Avidemux-style zero-reencode lossless stream cutting with a clean Clipchamp-style filmstrip timeline, real audio waveforms, and bounded GPU memory usage.

## Key Features
* **120Hz Native GPU UI:** Built with Zed's `gpui` (DirectX 11 on Windows, Metal on macOS) — zero Electron or WebView bloat.
* **Instant Lossless Cutting:** Trim and export MP4/MOV/MKV files without re-encoding (`-c copy`), plus GPU H.264 & Studio HEVC export presets.
* **Pure-Rust MP4 Keyframe Index & Audio Engine:** Parses MP4 `stss`/`stts` boxes in pure Rust (`< 2 ms`) for instant I-frame snapping, paired with an in-process `cpal` + `symphonia` audio engine and real RMS waveforms.
* **Complete Preview Controls:** `-30s`, `-10s`, Play/Pause, `+10s`, `+30s`, frame stepping, keyframe jump, 1-click A–B trim, Mute/Unmute, interactive Volume slider, and `0.5x / 1x / 2x` playback speed.
* **Memory-Safe Rust Architecture:** Enforces `#![forbid(unsafe_code)]`, dual-budget 20 MiB LRU GPU frame cache (`cx.drop_image`), 2-frame playback ring, capped filmstrip thumbnails, zero-copy `Arc<[f32]>` waveforms, and `Drop`-safe media workers.
* **Optional Auto-Updater:** Checks GitHub Releases over HTTPS and only downloads official release binaries from `https://github.com/PMiguelP/skive/releases`.

## Building from Source

```bash
cargo run --release
```

*(On Windows, you can pre-install FFmpeg via `winget install Gyan.FFmpeg`; if missing, SKIVE can fetch the official Gyan.dev `ffmpeg.exe` release into `%LOCALAPPDATA%\Skive\bin` for lossless cutting and export.)*

## Security, Privacy & Code Signing
* **100% Safe Rust & Local-First:** `#![forbid(unsafe_code)]`, no script/plugin/DLL injection, no process hooking, no background services, and zero telemetry or analytics.
* **Verifiable Builds:** Every release is compiled directly on GitHub Actions and includes `SHA256SUMS.txt` plus cryptographic **GitHub Build Provenance Attestations** (SLSA).
* **Code Signing:** Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).
* See [SECURITY.md](SECURITY.md) for our full Code Signing Policy, Privacy Policy, and external network/subprocess disclosure.

## License
MIT — see [LICENSE](LICENSE).
