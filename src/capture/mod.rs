pub mod audio_mixer;
pub mod config;
pub mod hotkeys;
pub mod replay_buffer;
pub mod video;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::SystemTime;

use anyhow::Result;

use crate::capture::audio_mixer::AudioMixerEngine;
use crate::capture::config::CaptureConfig;
use crate::capture::hotkeys::{HotkeyAction, SystemHotkeyTrayBridge};
use crate::capture::replay_buffer::{unix_timestamp_label, write_hybrid_mp4};
use crate::capture::video::{
    capture_instant_screenshot, CaptureSessionState, CaptureTelemetryAtomics, VideoCaptureWorker,
};

#[derive(Debug, Clone)]
pub struct SavedClipEntry {
    pub path: PathBuf,
    pub file_name: String,
    pub size_bytes: u64,
    pub modified: SystemTime,
}

#[derive(Debug, Clone)]
pub struct CaptureTelemetrySnapshot {
    pub state: CaptureSessionState,
    pub active_encoder: String,
    pub buffered_secs: f64,
    pub ram_mb: f64,
    pub fps: f64,
    pub recoveries: u64,
    pub last_error: Option<String>,
    pub audio_meters: HashMap<String, (f32, bool)>,
}

/// Top-level facade owning SKIVE's Windows Capture Engine, Replay Buffer, Multi-Track Audio Mixer,
/// Global Hotkeys (`F9`/`F7`), and System Tray.
pub struct CaptureController {
    pub config: CaptureConfig,
    telemetry: Arc<CaptureTelemetryAtomics>,
    video: VideoCaptureWorker,
    audio: AudioMixerEngine,
    hotkeys: SystemHotkeyTrayBridge,
}

impl CaptureController {
    pub fn new() -> Self {
        let config = CaptureConfig::load_or_default();
        let telemetry = Arc::new(CaptureTelemetryAtomics::new());
        let video = VideoCaptureWorker::new(Arc::clone(&telemetry));
        let audio = AudioMixerEngine::new(&config.audio_sources, config.replay.duration_secs);
        let hotkeys = SystemHotkeyTrayBridge::new(&config.hotkeys);
        Self {
            config,
            telemetry,
            video,
            audio,
            hotkeys,
        }
    }

    pub fn persist_config(&self) {
        let _ = self.config.save();
        self.audio
            .sync_sources(&self.config.audio_sources, self.config.replay.duration_secs);
    }

    pub fn rebind_hotkeys(&mut self) {
        self.hotkeys.rebind(&self.config.hotkeys);
        let _ = self.config.save();
    }

    pub fn poll_hotkeys(&self) -> Vec<HotkeyAction> {
        self.hotkeys.poll_actions()
    }

    pub fn is_running(&self) -> bool {
        self.video.is_running()
    }

    pub fn start_replay_buffer(&mut self) -> Result<()> {
        let _ = self.config.ensure_output_dirs();
        self.audio
            .sync_sources(&self.config.audio_sources, self.config.replay.duration_secs);
        self.audio.clear_rings();
        self.audio.start();
        self.video
            .start(self.config.clone(), CaptureSessionState::ReplayActive)
    }

    pub fn stop_capture(&mut self) {
        self.video.stop();
        self.audio.stop();
    }

    pub fn start_recording(&mut self) -> Result<()> {
        let _ = self.config.ensure_output_dirs();
        self.audio
            .sync_sources(&self.config.audio_sources, self.config.replay.duration_secs);
        self.audio.clear_rings();
        self.audio.start();
        self.video
            .start(self.config.clone(), CaptureSessionState::Recording)
    }

    /// Saves a Hybrid MP4 clip from the live Replay Buffer (`override_secs = None` uses config's
    /// `quick_clip_secs`, where `0` saves the full rolling buffer).
    pub fn save_replay_clip(&self, override_secs: Option<u32>) -> Result<PathBuf> {
        let target_secs = match override_secs {
            Some(s) => Some(s),
            None if self.config.replay.quick_clip_secs > 0 => {
                Some(self.config.replay.quick_clip_secs)
            }
            None => None,
        };
        let snapshot = self.video.snapshot(target_secs)?;
        let temp_audio_dir = std::env::temp_dir().join(format!(
            "skive_stems_{}",
            unix_timestamp_label()
        ));
        let wav_stems = self
            .audio
            .export_wav_stems(&temp_audio_dir, target_secs, self.config.multitrack_audio)
            .unwrap_or_default();

        let saved = write_hybrid_mp4(
            &snapshot,
            &self.config.output_dir,
            "SKIVE_Replay",
            self.config.replay.hybrid_mp4,
            &wav_stems,
        );

        let _ = fs::remove_dir_all(&temp_audio_dir);
        saved
    }

    pub fn stop_and_save_recording(&mut self) -> Result<PathBuf> {
        let res = self.save_replay_clip(Some(0));
        self.stop_capture();
        res
    }

    pub fn take_screenshot(&self) -> Result<PathBuf> {
        capture_instant_screenshot(&self.config)
    }

    pub fn telemetry(&self) -> CaptureTelemetrySnapshot {
        let state = self
            .telemetry
            .state
            .lock()
            .map(|s| *s)
            .unwrap_or(CaptureSessionState::Idle);
        let active_encoder = self
            .telemetry
            .active_encoder
            .lock()
            .map(|s| s.clone())
            .unwrap_or_else(|_| self.config.video.encoder.label().to_string());
        let last_error = self
            .telemetry
            .last_error
            .lock()
            .ok()
            .and_then(|e| e.clone());

        CaptureTelemetrySnapshot {
            state,
            active_encoder,
            buffered_secs: self.telemetry.buffered_ms.load(Ordering::Relaxed) as f64 / 1000.0,
            ram_mb: self.telemetry.ram_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
            fps: self.telemetry.active_fps_x10.load(Ordering::Relaxed) as f64 / 10.0,
            recoveries: self.telemetry.recoveries.load(Ordering::Relaxed),
            last_error,
            audio_meters: self.audio.meter_snapshot(),
        }
    }
}

/// Lists saved video clips in `dir`, newest first (capped at 100 entries for instant UI render).
pub fn scan_clips_dir(dir: &Path) -> Vec<SavedClipEntry> {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut clips = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if !matches!(
            ext.to_ascii_lowercase().as_str(),
            "mp4" | "mov" | "mkv" | "webm"
        ) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if file_name.starts_with('.') {
            continue;
        }
        clips.push(SavedClipEntry {
            path,
            file_name,
            size_bytes: meta.len(),
            modified: meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
        });
    }
    clips.sort_by(|a, b| b.modified.cmp(&a.modified));
    clips.truncate(100);
    clips
}
