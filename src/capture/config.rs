use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Hardware encoder selection (Windows GPU-first with automatic fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VideoEncoderChoice {
    Auto,
    AmdAmf,
    NvidiaNvenc,
    IntelQsv,
    CpuUltrafast,
}

impl VideoEncoderChoice {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (GPU HW)",
            Self::AmdAmf => "AMD HW H.264 (AMF)",
            Self::NvidiaNvenc => "NVIDIA NVENC H.264",
            Self::IntelQsv => "Intel QuickSync H.264",
            Self::CpuUltrafast => "CPU x264 Ultrafast",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Auto => Self::AmdAmf,
            Self::AmdAmf => Self::NvidiaNvenc,
            Self::NvidiaNvenc => Self::IntelQsv,
            Self::IntelQsv => Self::CpuUltrafast,
            Self::CpuUltrafast => Self::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RateControl {
    Cbr,
    Cqp,
}

impl RateControl {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cbr => "CBR",
            Self::Cqp => "CQP",
        }
    }

    pub fn toggle(self) -> Self {
        match self {
            Self::Cbr => Self::Cqp,
            Self::Cqp => Self::Cbr,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptureTarget {
    PrimaryMonitor,
    MonitorIndex(u32),
    ActiveGame,
    WindowTitle(String),
}

impl CaptureTarget {
    pub fn label(&self) -> String {
        match self {
            Self::PrimaryMonitor => "Monitor 1 (DXGI Zero-Copy)".into(),
            Self::MonitorIndex(i) => format!("Monitor {} (DXGI)", i + 1),
            Self::ActiveGame => "Active Game (Auto-Detect)".into(),
            Self::WindowTitle(title) => format!("Window: {title}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AudioSourceKind {
    /// Global desktop / system output loopback (muted by default like OBS "Geral").
    DesktopLoopback,
    /// Primary microphone / auxiliary input.
    MicInput,
    /// Per-application isolated audio via Windows WASAPI Process Loopback (e.g. Spotify.exe, chrome.exe, FiveM.exe).
    AppLoopback { exe_name: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioSourceConfig {
    pub id: String,
    pub label: String,
    pub kind: AudioSourceKind,
    pub muted: bool,
    /// Gain in decibels (-60.0 to +12.0 dB).
    pub gain_db: f32,
    /// Isolated MP4 audio track index (2..=6). Track 1 is always the combined master mix.
    pub track_index: u8,
    pub enabled: bool,
}

impl AudioSourceConfig {
    /// Converts `gain_db` to linear amplitude multiplier (0.0 when muted or <= -60 dB).
    pub fn linear_gain(&self) -> f32 {
        if self.muted || !self.enabled || self.gain_db <= -59.5 {
            0.0
        } else {
            10.0_f32.powf(self.gain_db.clamp(-60.0, 12.0) / 20.0)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoCaptureConfig {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub bitrate_kbps: u32,
    pub keyframe_interval_secs: u32,
    pub max_b_frames: u32,
    pub encoder: VideoEncoderChoice,
    pub rate_control: RateControl,
    pub target: CaptureTarget,
    pub draw_cursor: bool,
}

impl Default for VideoCaptureConfig {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            fps: 60,
            bitrate_kbps: 24_000,
            keyframe_interval_secs: 2,
            max_b_frames: 0,
            encoder: VideoEncoderChoice::Auto,
            rate_control: RateControl::Cbr,
            target: CaptureTarget::PrimaryMonitor,
            draw_cursor: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayBufferConfig {
    /// Auto-start the rolling replay buffer immediately when SKIVE opens.
    pub auto_start_on_launch: bool,
    /// Total rolling window kept in the buffer (default 900s = 15 min, matching OBS).
    pub duration_secs: u32,
    /// Duration saved when pressing the primary Save Replay hotkey (`0` = save full buffer).
    pub quick_clip_secs: u32,
    /// Hard RAM ceiling in MiB so long sessions can never leak or OOM.
    pub max_ram_mb: u32,
    /// When true, spill older fragments to NVMe temp ring to keep RAM < 64 MiB.
    pub nvme_spill: bool,
    /// Crash-safe fragmented MP4 finalized with instant soft-remux (Hybrid MP4).
    pub hybrid_mp4: bool,
}

impl Default for ReplayBufferConfig {
    fn default() -> Self {
        Self {
            auto_start_on_launch: false,
            duration_secs: 900,
            quick_clip_secs: 0, // 0 = full buffer like OBS; user can set 30/60/120/300s
            max_ram_mb: 3072,
            nvme_spill: false,
            hybrid_mp4: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HotkeyConfig {
    /// Save replay clip (default `F9`, customizable).
    pub save_replay: String,
    /// Save full buffer when quick_clip_secs > 0 (default `Shift+F9`).
    pub save_full_replay: String,
    /// Capture instant screenshot (default `F7`, customizable).
    pub screenshot: String,
    /// Toggle manual recording (default `F8`, customizable).
    pub toggle_recording: String,
    /// Optional hotkey to start/stop replay buffer.
    pub toggle_replay_buffer: String,
}

impl Default for HotkeyConfig {
    fn default() -> Self {
        Self {
            save_replay: "F9".into(),
            save_full_replay: "Shift+F9".into(),
            screenshot: "F7".into(),
            toggle_recording: "F8".into(),
            toggle_replay_buffer: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureConfig {
    pub output_dir: PathBuf,
    /// Preview is OFF by default so Capture mode uses 0% UI GPU overhead while gaming.
    pub preview_enabled: bool,
    /// Minimize to system tray instead of closing when Replay Buffer is active.
    pub minimize_to_tray: bool,
    /// Record Track 1 (Full Mix) + Tracks 2..6 (isolated per-app/mic stems) in MP4.
    pub multitrack_audio: bool,
    pub video: VideoCaptureConfig,
    pub replay: ReplayBufferConfig,
    pub audio_sources: Vec<AudioSourceConfig>,
    pub hotkeys: HotkeyConfig,
}

impl Default for CaptureConfig {
    fn default() -> Self {
        Self {
            output_dir: default_clips_dir(),
            preview_enabled: false,
            minimize_to_tray: true,
            multitrack_audio: true,
            video: VideoCaptureConfig::default(),
            replay: ReplayBufferConfig::default(),
            audio_sources: default_audio_sources(),
            hotkeys: HotkeyConfig::default(),
        }
    }
}

impl CaptureConfig {
    /// Estimated RAM usage in MiB matching OBS's replay buffer calculation.
    /// At 24,000 Kbps for 900s: ~2,637 MiB video + ~22 MiB audio.
    pub fn estimated_ram_mb(&self) -> u64 {
        if self.replay.nvme_spill {
            return 48;
        }
        let video_bytes_per_sec = (self.video.bitrate_kbps as u64).saturating_mul(1000) / 8;
        let audio_tracks = if self.multitrack_audio {
            1 + self
                .audio_sources
                .iter()
                .filter(|s| s.enabled && !s.muted)
                .count() as u64
        } else {
            1
        };
        let audio_bytes_per_sec = audio_tracks.saturating_mul(24_000); // ~192 kbps AAC per track
        let total_bytes = (video_bytes_per_sec + audio_bytes_per_sec)
            .saturating_mul(self.replay.duration_secs as u64);
        let mb = total_bytes / (1024 * 1024);
        mb.min(self.replay.max_ram_mb as u64)
    }

    pub fn config_path() -> PathBuf {
        #[cfg(target_os = "windows")]
        {
            if let Some(appdata) = std::env::var_os("APPDATA") {
                return PathBuf::from(appdata)
                    .join("Skive")
                    .join("capture_config.json");
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            if let Some(home) = std::env::var_os("HOME") {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("Skive")
                    .join("capture_config.json");
            }
        }
        std::env::temp_dir().join("skive_capture_config.json")
    }

    pub fn load_or_default() -> Self {
        let path = Self::config_path();
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(mut cfg) = serde_json::from_str::<Self>(&raw) {
                cfg.sanitize();
                return cfg;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> Result<()> {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create config dir {}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(&path, json)
            .with_context(|| format!("Failed to write capture config {}", path.display()))?;
        Ok(())
    }

    /// Clamp untrusted JSON values to safe runtime bounds (no panic / no OOM).
    pub fn sanitize(&mut self) {
        self.video.width = self.video.width.clamp(640, 7680);
        self.video.height = self.video.height.clamp(360, 4320);
        self.video.fps = self.video.fps.clamp(15, 240);
        self.video.bitrate_kbps = self.video.bitrate_kbps.clamp(1_000, 150_000);
        self.video.keyframe_interval_secs = self.video.keyframe_interval_secs.clamp(1, 10);
        self.video.max_b_frames = self.video.max_b_frames.min(4);
        self.replay.duration_secs = self.replay.duration_secs.clamp(15, 3600);
        if self.replay.quick_clip_secs > self.replay.duration_secs {
            self.replay.quick_clip_secs = self.replay.duration_secs;
        }
        self.replay.max_ram_mb = self.replay.max_ram_mb.clamp(64, 16_384);
        if self.audio_sources.is_empty() {
            self.audio_sources = default_audio_sources();
        }
        for src in &mut self.audio_sources {
            src.gain_db = src.gain_db.clamp(-60.0, 12.0);
            src.track_index = src.track_index.clamp(2, 6);
        }
    }

    pub fn ensure_output_dirs(&self) -> Result<(PathBuf, PathBuf)> {
        fs::create_dir_all(&self.output_dir).with_context(|| {
            format!("Failed to create clips folder {}", self.output_dir.display())
        })?;
        let shots = self.output_dir.join("Screenshots");
        fs::create_dir_all(&shots)?;
        Ok((self.output_dir.clone(), shots))
    }

    pub fn add_app_audio_source(&mut self, label: impl Into<String>, exe_name: impl Into<String>) {
        let exe = exe_name.into();
        if self.audio_sources.iter().any(|s| match &s.kind {
            AudioSourceKind::AppLoopback { exe_name } => exe_name.eq_ignore_ascii_case(&exe),
            _ => false,
        }) {
            return;
        }
        let next_track = (self.audio_sources.len() as u8 + 2).min(6);
        let id = format!(
            "app_{}",
            exe.to_ascii_lowercase()
                .replace(|c: char| !c.is_ascii_alphanumeric(), "_")
        );
        self.audio_sources.push(AudioSourceConfig {
            id,
            label: label.into(),
            kind: AudioSourceKind::AppLoopback { exe_name: exe },
            muted: false,
            gain_db: 0.0,
            track_index: next_track,
            enabled: true,
        });
    }
}

pub fn default_clips_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(profile) = std::env::var_os("USERPROFILE") {
            return PathBuf::from(profile).join("Videos").join("SkiveClips");
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join("Movies").join("SkiveClips");
        }
    }
    Path::new("SkiveClips").to_path_buf()
}

pub fn default_audio_sources() -> Vec<AudioSourceConfig> {
    vec![
        AudioSourceConfig {
            id: "desktop_geral".into(),
            label: "Geral (Desktop)".into(),
            kind: AudioSourceKind::DesktopLoopback,
            muted: true, // Muted by default so Discord/alerts don't leak (matches user's OBS)
            gain_db: 0.0,
            track_index: 2,
            enabled: true,
        },
        AudioSourceConfig {
            id: "mic_aux".into(),
            label: "Microfone / Aux".into(),
            kind: AudioSourceKind::MicInput,
            muted: false,
            gain_db: -20.0, // Matches user's OBS -20.0 dB mic level
            track_index: 3,
            enabled: true,
        },
        AudioSourceConfig {
            id: "app_game".into(),
            label: "Game (FiveM)".into(),
            kind: AudioSourceKind::AppLoopback {
                exe_name: "FiveM.exe".into(),
            },
            muted: false,
            gain_db: 0.0,
            track_index: 4,
            enabled: true,
        },
        AudioSourceConfig {
            id: "app_spotify".into(),
            label: "Spotify".into(),
            kind: AudioSourceKind::AppLoopback {
                exe_name: "Spotify.exe".into(),
            },
            muted: false,
            gain_db: 0.0,
            track_index: 5,
            enabled: true,
        },
        AudioSourceConfig {
            id: "app_youtube".into(),
            label: "YouTube (Browser)".into(),
            kind: AudioSourceKind::AppLoopback {
                exe_name: "chrome.exe".into(),
            },
            muted: false,
            gain_db: 0.0,
            track_index: 6,
            enabled: true,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_estimated_ram_matches_obs_900s_24mbps() {
        let cfg = CaptureConfig::default();
        let mb = cfg.estimated_ram_mb();
        // 24 Mbps * 900s = ~2574 MiB video + audio overhead -> within expected OBS ~2592-2700 MiB band
        assert!(
            (2500..=2800).contains(&mb),
            "expected ~2600 MiB for 900s @ 24Mbps, got {mb}"
        );
    }

    #[test]
    fn test_nvme_spill_caps_estimated_ram() {
        let mut cfg = CaptureConfig::default();
        cfg.replay.nvme_spill = true;
        assert_eq!(cfg.estimated_ram_mb(), 48);
    }

    #[test]
    fn test_audio_linear_gain_and_mute() {
        let mut src = default_audio_sources()[1].clone(); // Mic at -20 dB
        assert!((src.linear_gain() - 0.1).abs() < 0.001);
        src.muted = true;
        assert_eq!(src.linear_gain(), 0.0);
    }
}
