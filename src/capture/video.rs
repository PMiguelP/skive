use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

#[cfg(target_os = "windows")]
use crate::capture::config::CaptureTarget;
use crate::capture::config::{CaptureConfig, RateControl, VideoEncoderChoice};
use crate::capture::replay_buffer::{
    unix_timestamp_label, Fmp4StreamSplitter, GopReplayBuffer, ReplaySnapshot,
};
use crate::media::find_tool;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureSessionState {
    Idle,
    ReplayActive,
    Recording,
    Recovering,
}

impl CaptureSessionState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::ReplayActive => "Replay Buffer Active",
            Self::Recording => "Recording",
            Self::Recovering => "Recovering…",
        }
    }
}

/// Shared atomic telemetry updated by background capture threads with zero lock contention on UI.
pub struct CaptureTelemetryAtomics {
    pub buffered_ms: AtomicU64,
    pub buffered_bytes: AtomicU64,
    pub ram_bytes: AtomicU64,
    pub recoveries: AtomicU64,
    pub active_fps_x10: AtomicU64,
    pub active_encoder: Mutex<String>,
    pub last_error: Mutex<Option<String>>,
    pub state: Mutex<CaptureSessionState>,
}

impl CaptureTelemetryAtomics {
    pub fn new() -> Self {
        Self {
            buffered_ms: AtomicU64::new(0),
            buffered_bytes: AtomicU64::new(0),
            ram_bytes: AtomicU64::new(0),
            recoveries: AtomicU64::new(0),
            active_fps_x10: AtomicU64::new(0),
            active_encoder: Mutex::new("Auto (GPU HW)".into()),
            last_error: Mutex::new(None),
            state: Mutex::new(CaptureSessionState::Idle),
        }
    }
}

/// Zero-copy Windows GPU capture worker (DXGI `ddagrab` -> AMD AMF / NVIDIA NVENC / Intel QSV ->
/// fragmented MP4 pipe -> Pure-Rust `GopReplayBuffer`) with automatic crash/alt-tab recovery.
pub struct VideoCaptureWorker {
    stop_flag: Arc<AtomicBool>,
    buffer: Arc<Mutex<GopReplayBuffer>>,
    telemetry: Arc<CaptureTelemetryAtomics>,
    worker: Option<JoinHandle<()>>,
}

impl VideoCaptureWorker {
    pub fn new(telemetry: Arc<CaptureTelemetryAtomics>) -> Self {
        Self {
            stop_flag: Arc::new(AtomicBool::new(false)),
            buffer: Arc::new(Mutex::new(GopReplayBuffer::new(900, 3072, false))),
            telemetry,
            worker: None,
        }
    }

    pub fn is_running(&self) -> bool {
        self.worker.is_some()
    }

    pub fn start(&mut self, cfg: CaptureConfig, mode: CaptureSessionState) -> Result<()> {
        self.stop();

        let Some(ffmpeg) = find_tool("ffmpeg") else {
            bail!("FFmpeg engine is still initializing — please wait a few seconds and retry.");
        };

        {
            if let Ok(mut buf) = self.buffer.lock() {
                *buf = GopReplayBuffer::new(
                    cfg.replay.duration_secs,
                    cfg.replay.max_ram_mb,
                    cfg.replay.nvme_spill,
                );
            }
            if let Ok(mut st) = self.telemetry.state.lock() {
                *st = mode;
            }
            if let Ok(mut err) = self.telemetry.last_error.lock() {
                *err = None;
            }
        }

        self.stop_flag.store(false, Ordering::SeqCst);
        let stop = Arc::clone(&self.stop_flag);
        let buffer = Arc::clone(&self.buffer);
        let telemetry = Arc::clone(&self.telemetry);

        let handle = thread::spawn(move || {
            run_capture_watchdog_loop(ffmpeg, cfg, mode, stop, buffer, telemetry);
        });
        self.worker = Some(handle);
        Ok(())
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        if let Ok(mut st) = self.telemetry.state.lock() {
            *st = CaptureSessionState::Idle;
        }
        self.telemetry.active_fps_x10.store(0, Ordering::Relaxed);
    }

    pub fn snapshot(&self, last_secs: Option<u32>) -> Result<ReplaySnapshot> {
        let guard = self
            .buffer
            .lock()
            .map_err(|_| anyhow::anyhow!("Replay buffer lock poisoned"))?;
        guard.snapshot(last_secs)
    }
}

impl Drop for VideoCaptureWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Detects the best available hardware H.264 encoder on Windows (AMF -> NVENC -> QSV -> CPU fallback).
pub fn detect_best_hw_encoder(ffmpeg: &Path, choice: VideoEncoderChoice) -> (&'static str, &'static str) {
    match choice {
        VideoEncoderChoice::AmdAmf => return ("h264_amf", "AMD HW H.264 (AMF)"),
        VideoEncoderChoice::NvidiaNvenc => return ("h264_nvenc", "NVIDIA NVENC H.264"),
        VideoEncoderChoice::IntelQsv => return ("h264_qsv", "Intel QuickSync H.264"),
        VideoEncoderChoice::CpuUltrafast => return ("libx264", "CPU x264 Ultrafast"),
        VideoEncoderChoice::Auto => {}
    }

    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-hide_banner", "-encoders"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }

    let text = cmd
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();

    #[cfg(target_os = "windows")]
    {
        for (enc, label) in [
            ("h264_amf", "AMD HW H.264 (AMF)"),
            ("h264_nvenc", "NVIDIA NVENC H.264"),
            ("h264_qsv", "Intel QuickSync H.264"),
        ] {
            if text.contains(enc) {
                return (enc, label);
            }
        }
    }

    let _ = text;
    ("libx264", "CPU x264 Ultrafast")
}

/// Self-healing capture watchdog: if DXGI resets on alt-tab/fullscreen switch or GPU reset,
/// seamlessly restarts the hardware encoder while keeping all prior GOP chunks intact in RAM.
fn run_capture_watchdog_loop(
    ffmpeg: PathBuf,
    cfg: CaptureConfig,
    target_mode: CaptureSessionState,
    stop: Arc<AtomicBool>,
    buffer: Arc<Mutex<GopReplayBuffer>>,
    telemetry: Arc<CaptureTelemetryAtomics>,
) {
    let mut encoder_chain: Vec<(&'static str, &'static str)> = Vec::new();
    let primary = detect_best_hw_encoder(&ffmpeg, cfg.video.encoder);
    encoder_chain.push(primary);
    if primary.0 != "libx264" {
        encoder_chain.push(("libx264", "CPU x264 Fallback"));
    }

    let mut chain_idx = 0usize;
    let frag_ms = (cfg.video.keyframe_interval_secs.max(1) as u64).saturating_mul(1000);
    let mut read_buf = vec![0u8; 64 * 1024];

    while !stop.load(Ordering::Relaxed) {
        let (enc_name, enc_label) = encoder_chain[chain_idx.min(encoder_chain.len() - 1)];
        if let Ok(mut e) = telemetry.active_encoder.lock() {
            *e = enc_label.to_string();
        }
        if let Ok(mut st) = telemetry.state.lock() {
            *st = target_mode;
        }
        telemetry
            .active_fps_x10
            .store((cfg.video.fps as u64).saturating_mul(10), Ordering::Relaxed);

        let mut child = match spawn_windows_capture_child(&ffmpeg, &cfg, enc_name) {
            Ok(c) => c,
            Err(err) => {
                if let Ok(mut e) = telemetry.last_error.lock() {
                    *e = Some(format!("{err}"));
                }
                if chain_idx + 1 < encoder_chain.len() {
                    chain_idx += 1;
                    continue;
                }
                thread::sleep(Duration::from_millis(500));
                continue;
            }
        };

        let mut splitter = Fmp4StreamSplitter::new(frag_ms);
        let started_at = Instant::now();
        let mut received_any_fragment = false;

        if let Some(mut stdout) = child.stdout.take() {
            while !stop.load(Ordering::Relaxed) {
                match stdout.read(&mut read_buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if let Ok(frags) = splitter.push_bytes(&read_buf[..n]) {
                            if let Ok(mut ring) = buffer.lock() {
                                if !ring.has_init_segment() {
                                    if let Some(init) = splitter.init_segment() {
                                        ring.set_init_segment(init.to_vec());
                                    }
                                }
                                for (seq, dur_ms, bytes) in frags {
                                    received_any_fragment = true;
                                    ring.push_fragment(seq, dur_ms, bytes);
                                }
                                telemetry.buffered_ms.store(
                                    (ring.total_duration_secs() * 1000.0) as u64,
                                    Ordering::Relaxed,
                                );
                                telemetry
                                    .buffered_bytes
                                    .store(ring.total_bytes() as u64, Ordering::Relaxed);
                                telemetry
                                    .ram_bytes
                                    .store(ring.total_ram_bytes() as u64, Ordering::Relaxed);
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
        }

        let _ = child.kill();
        let _ = child.wait();

        if stop.load(Ordering::Relaxed) {
            break;
        }

        // If the hardware encoder exited immediately without producing a single fragment,
        // silently fall back to the next encoder in the chain so capture NEVER fails.
        if !received_any_fragment && started_at.elapsed() < Duration::from_secs(3) {
            if chain_idx + 1 < encoder_chain.len() {
                chain_idx += 1;
                continue;
            }
        }

        telemetry.recoveries.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut st) = telemetry.state.lock() {
            *st = CaptureSessionState::Recovering;
        }
        thread::sleep(Duration::from_millis(350));
    }
}

fn spawn_windows_capture_child(
    ffmpeg: &Path,
    cfg: &CaptureConfig,
    encoder: &str,
) -> Result<Child> {
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);

    let fps = cfg.video.fps.clamp(15, 240);
    let gop = fps.saturating_mul(cfg.video.keyframe_interval_secs.max(1));
    let draw_mouse = if cfg.video.draw_cursor { 1 } else { 0 };

    #[cfg(target_os = "windows")]
    {
        let output_idx = match cfg.video.target {
            CaptureTarget::MonitorIndex(i) => i,
            _ => 0,
        };
        let mut filter = format!(
            "ddagrab=output_idx={output_idx}:framerate={fps}:draw_mouse={draw_mouse}"
        );
        // Zero-copy D3D11 path for NVENC/QSV; safe fast download for AMF/CPU (avoids AMF BGRA mismatch).
        match encoder {
            "h264_nvenc" => {
                cmd.args(["-init_hw_device", "d3d11va"]);
            }
            "h264_qsv" => {
                cmd.args(["-init_hw_device", "d3d11va"]);
                filter.push_str(",hwmap=derive_device=qsv,format=qsv");
            }
            _ => {
                filter.push_str(",hwdownload,format=bgra,format=nv12");
            }
        }
        cmd.args(["-f", "lavfi", "-i", &filter]);
    }

    #[cfg(not(target_os = "windows"))]
    {
        // Dev-host fallback only so unit/smoke flows never panic on non-Windows machines.
        let _ = draw_mouse;
        let _ = &cfg.video.target;
        cmd.args([
            "-f",
            "lavfi",
            "-i",
            &format!("color=c=0x111210:s={}x{}:r={fps}", cfg.video.width, cfg.video.height),
        ]);
    }

    let bitrate = format!("{}k", cfg.video.bitrate_kbps);
    cmd.args(["-c:v", encoder]);

    match encoder {
        "h264_amf" => {
            cmd.args(["-quality", "balanced", "-profile:v", "high"]);
            match cfg.video.rate_control {
                RateControl::Cbr => {
                    cmd.args(["-rc", "cbr", "-b:v", &bitrate, "-maxrate", &bitrate, "-bufsize", &bitrate]);
                }
                RateControl::Cqp => {
                    cmd.args(["-rc", "cqp", "-qp_i", "20", "-qp_p", "20"]);
                }
            }
        }
        "h264_nvenc" => {
            cmd.args(["-preset", "p4", "-tune", "ll", "-profile:v", "high"]);
            match cfg.video.rate_control {
                RateControl::Cbr => {
                    cmd.args(["-rc", "cbr", "-b:v", &bitrate, "-maxrate", &bitrate, "-bufsize", &bitrate]);
                }
                RateControl::Cqp => {
                    cmd.args(["-rc", "constqp", "-qp", "20"]);
                }
            }
        }
        "h264_qsv" => {
            cmd.args(["-preset", "medium", "-profile:v", "high"]);
            cmd.args(["-b:v", &bitrate, "-maxrate", &bitrate]);
        }
        _ => {
            cmd.args([
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-pix_fmt",
                "yuv420p",
                "-b:v",
                &bitrate,
            ]);
        }
    }

    cmd.args([
        "-bf",
        &cfg.video.max_b_frames.to_string(),
        "-g",
        &gop.to_string(),
        "-keyint_min",
        &gop.to_string(),
        "-sc_threshold",
        "0",
        "-f",
        "mp4",
        "-movflags",
        "frag_keyframe+empty_moov+default_base_moof",
        "pipe:1",
    ])
    .stdout(Stdio::piped())
    .stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }

    cmd.spawn()
        .with_context(|| format!("Failed to launch video capture worker ({encoder})"))
}

/// Instant one-shot Screenshot (`F7`) saved to `<output_dir>/Screenshots/SKIVE_Shot_YYYYMMDD_HHMMSS.png`.
pub fn capture_instant_screenshot(cfg: &CaptureConfig) -> Result<PathBuf> {
    let (_, shots_dir) = cfg.ensure_output_dirs()?;
    let out_path = shots_dir.join(format!("SKIVE_Shot_{}.png", unix_timestamp_label()));

    let Some(ffmpeg) = find_tool("ffmpeg") else {
        bail!("FFmpeg engine not ready yet");
    };

    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);

    #[cfg(target_os = "windows")]
    {
        let output_idx = match cfg.video.target {
            CaptureTarget::MonitorIndex(i) => i,
            _ => 0,
        };
        let draw_mouse = if cfg.video.draw_cursor { 1 } else { 0 };
        cmd.args([
            "-f",
            "lavfi",
            "-i",
            &format!("ddagrab=output_idx={output_idx}:framerate=30:draw_mouse={draw_mouse},hwdownload,format=bgra"),
            "-frames:v",
            "1",
        ]);
    }

    #[cfg(not(target_os = "windows"))]
    {
        cmd.args([
            "-f",
            "lavfi",
            "-i",
            &format!("color=c=0x111210:s={}x{}:d=0.1", cfg.video.width, cfg.video.height),
            "-frames:v",
            "1",
        ]);
    }

    cmd.arg(&out_path);

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }

    let status = cmd.status()?;
    if !status.success() || !out_path.exists() {
        let _ = fs::remove_file(&out_path);
        bail!("Screenshot capture failed");
    }
    Ok(out_path)
}
