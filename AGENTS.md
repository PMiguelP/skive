# SKIVE — Engineering & Safe Rust Guidelines (`AGENTS.md`)

SKIVE is a zero-copy, GPU-accelerated native video editor built in **100% Safe Rust + GPUI**.
Every contribution (human or agent) must uphold these invariants.

---

## 1. Safe Rust & Soundness Rules

- **`#![forbid(unsafe_code)]` is mandatory** at the crate root (`src/main.rs`). Do not introduce `unsafe`, raw pointer dereferences, `transmute`, or manual FFI blocks in application code.
- **No panics on untrusted media or user input.** Never `.unwrap()` or `.expect()` on file I/O, MP4 atom sizes, codec headers, or external tool output. Use `Result`, `Option`, checked/saturating arithmetic (`checked_add`, `saturating_sub`), and explicit bounds clamping.
- **Cap untrusted container allocations.** When parsing MP4/MOV boxes (`moov`, `stss`, `stts`, `mvhd`, `tkhd`), validate `box_size >= header_len`, verify `pos.checked_add(box_size) <= Some(file_len)`, and clamp table reads to a strict byte/entry ceiling so malformed files can never trigger OOM.
- **Deterministic resource cleanup via `Drop`.** Every spawned subprocess (`Child`), background thread (`AtomicBool` stop flag), and audio stream (`cpal::Stream`) must terminate cleanly in `Drop`.

---

## 2. Rust & GPUI Memory Optimization Rules

### GPU VRAM & `RenderImage` Lifecycle (Critical)
- **Always call `cx.drop_image(old_img, window)`** whenever replacing, evicting, or clearing an `Arc<RenderImage>` that may have been uploaded to GPUI's GPU sprite atlas. Dropping `Arc<RenderImage>` alone does **not** immediately evict its atlas tile.
- **Dual-budget frame caching:** Bound `BoundedFrameCache` by **both** frame count (`MAX_CACHED_FRAMES`) and total decoded bytes (`MAX_FRAME_CACHE_BYTES`, e.g., 48 MiB). Evict LRU entries before inserting new frames.
- **Lightweight filmstrip thumbnails:** Keep timeline filmstrip thumbnails strictly capped (`MAX_STRIP_THUMBS`, ~160×90 BGRA, < 2 MiB total VRAM) and call `cx.drop_image` on media reload.

### Heap Allocation & Real-Time Hot Paths
- **Zero per-frame / per-packet heap churn on hot loops:**
  - In `src/audio.rs` (`NativeAudioEngine`), hoist scratch buffers (`resampled: Vec<f32>`, `SampleBuffer`) outside the decode loop and call `.clear()` to reuse capacity. Never allocate inside the `cpal` real-time audio callback.
  - In `src/timeline.rs`, share immutable bulk data via `Arc<[f32]>` (waveforms), `Arc<[f64]>` (keyframes), and `SharedString` (labels) so 120 Hz renders and Undo snapshots do zero deep copies.
  - Use `VecDeque` for FIFO queues and bounded undo stacks (`O(1)` front eviction) and `SmallVec` for tiny fixed-upper-bound collections (ruler labels, selection lists).
- **Bounded playback ring buffer with backpressure:** `LiveVideoStream` must use a strictly bounded frame queue (e.g., 4 frames max) with producer backpressure so background decoders never race ahead and waste RAM/CPU decoding dropped frames.

---

## 3. Avidemux + Clipchamp Architecture Invariants

- **Audio as Master Clock:** During playback, `NativeAudioEngine::elapsed_secs()` drives the timeline playhead so video chases audio without drift or audio stutter.
- **Pure-Rust Keyframe Index (Avidemux pattern):** Parse MP4/MOV `stss` + `stts` + `mdhd` boxes in pure Rust on load (< 2 ms) to enable I-frame markers on the ruler, keyframe jump (`[` / `]`), frame-stepping (`,` / `.`), and lossless cut snapping.
- **Instant Scrubbing (Clipchamp + Avidemux pattern):**
  1. Check exact bucket in `BoundedFrameCache` (O(1) hit).
  2. While decoding the exact target in a single coalesced background worker, immediately display the nearest cached frame or matching filmstrip thumbnail (zero black flash, zero lag).
  3. Never spawn more than one concurrent scrub-decode worker; coalesce intermediate drags to the latest cursor position.
- **Zero-copy lossless export first:** Preserve `ExportPreset::LosslessFast` (`-c copy`) as the default export path.
- **Windows-First All-in-One Capture & Replay Buffer (`src/capture/`):**
  - `GopReplayBuffer` enforces **dual budgets** (`max_duration_secs` up to 900s+ AND `max_ram_mb` ceiling) with O(1) `VecDeque` eviction, optional NVMe spill ring (`< 64 MiB` RAM), and crash-safe Hybrid MP4 (`fMP4` + `-c copy -movflags +faststart`).
  - Video capture uses Windows DXGI (`ddagrab`, zero DLL injection, anti-cheat safe) with automatic GPU hardware encoder fallback (`h264_amf` → `h264_nvenc` → `h264_qsv` → `libx264`) and a self-healing watchdog that preserves buffered GOPs across alt-tab/driver resets.
  - Per-app audio isolation uses Windows `wasapi::AudioClient::new_application_loopback_client` (100% Safe Rust) with hoisted scratch buffers, lock-free `AtomicU32` VU meters, and multi-track AAC muxing (Track 1 Master Mix + Tracks 2–6 isolated stems).
  - Preview is disabled by default in Capture mode for 0% UI GPU overhead while gaming.

---

## 4. Verification Before Completion

- Run `cargo test` and ensure all unit tests pass with zero warnings.
- Keep `AGENTS.md` and `.projectmem/` updated when adding new memory budgets, caches, or architectural invariants.
