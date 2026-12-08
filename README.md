# SKIVE

**Instant 120Hz GPU-accelerated video editor built 100% in Rust with GPUI for Windows & macOS.**

SKIVE combines Avidemux-grade zero-reencode lossless stream cutting with a clean, icon-driven Clipchamp-style timeline, multi-section grouping, and bounded memory usage.

## Key Features
* **120Hz Native GPU UI:** Built with Zed's `gpui` (DirectX 11 on Windows, Metal on macOS) — zero Electron or WebView bloat.
* **Instant Lossless Cutting:** Trim and export MP4/MOV/MKV files without re-encoding, plus GPU H.264 & Studio HEVC export presets.
* **Complete Preview Controls:** `-30s`, `-10s`, Play/Pause, `+10s`, `+30s`, Mute/Unmute, interactive Volume slider, and `0.5x / 1x / 2x` playback speed.
* **Single-Track or Grouped Multi-Sections:** Keep one clean track, or add overlay sections and group/ungroup them with `Ctrl+G` (`⌘G` on macOS).
* **Built-In Auto-Updater:** Automatically detects new GitHub Releases and surfaces a one-click Update button inside the app.
* **Memory-Safe Rust Architecture:** Strictly bounded 16-frame LRU GPU texture cache (`Image::remove_asset`), zero-copy `Arc<[f32]>` waveforms, and `Drop`-safe media workers.

## Building from Source

```bash
cargo run --release
```

*(On Windows, install FFmpeg once via `winget install Gyan.FFmpeg` for full MP4/MKV/audio stream support.)*

## Security & Code Signing
* Every release includes `SHA256SUMS.txt` and cryptographic **GitHub Build Provenance Attestations**.
* Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/). See [SECURITY.md](SECURITY.md) for our Code Signing Policy.

## License
MIT — see [LICENSE](LICENSE).
