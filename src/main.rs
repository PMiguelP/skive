#![forbid(unsafe_code)]
#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

mod audio;
mod capture;
mod media;
mod timeline;
mod updater;

use std::borrow::Cow;
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use gpui::{
    actions, canvas, div, fill, img, point, prelude::*, px, quad, rgb, rgba, size, svg, App,
    Application, AssetSource, Bounds, Context, Corners, ExternalPaths, FocusHandle, KeyBinding,
    Menu, MenuItem, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit,
    PathPromptOptions, Pixels, RenderImage, ScrollWheelEvent, SharedString, TitlebarOptions,
    Window, WindowBounds, WindowOptions,
};

use crate::audio::{extract_real_waveform_peaks, NativeAudioEngine};
use crate::capture::config::CaptureTarget;
use crate::capture::hotkeys::{next_hotkey_preset, HotkeyAction};
use crate::capture::video::CaptureSessionState;
use crate::capture::{scan_clips_dir, CaptureController, CaptureTelemetrySnapshot, SavedClipEntry};
use crate::media::{
    cleanup_cache_dir, decode_bytes_to_render_image, ensure_ffmpeg_installed,
    ensure_macos_exporter, export_timeline_clips, extract_filmstrip_thumbs, extract_frame_bytes,
    find_tool, format_bytes, format_clock, format_timecode, generate_demo_mov, gpu_backend_label,
    probe_video, AudioPreviewPlayer, BoundedFrameCache, BoundedThumbnailStrip, ExportPreset,
    ExportReceipt, LiveVideoStream, MediaProbe, MAX_FRAME_CACHE_BYTES, MAX_STRIP_THUMBS,
};
use crate::timeline::TimelineState;
use crate::updater::{
    check_for_update, download_and_apply_update, ApplyOutcome, AvailableUpdate, BAKED_GITHUB_REPO,
};

actions!(
    skive,
    [
        Quit,
        OpenMedia,
        GenerateDemoMedia,
        ExportCut,
        TogglePlay,
        SkipBack30,
        SkipBack10,
        SkipForward10,
        SkipForward30,
        StepFrameBack,
        StepFrameForward,
        PrevKeyframe,
        NextKeyframe,
        ToggleSnap,
        ToggleMute,
        SkiveSplit,
        GroupSections,
        UngroupSections,
        RippleDelete,
        UndoEdit,
        CheckUpdates,
        ZoomIn,
        ZoomOut,
        ZoomReset,
    ]
);

/// Single-binary embedded SVG assets: works portably as a standalone `skive.exe` on Windows or `.app` on macOS
/// with zero filesystem reads and zero heap allocations (`Cow::Borrowed`).
struct EmbeddedAssets;

impl AssetSource for EmbeddedAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        let bytes: &'static [u8] = match path {
            "skive-logo.svg" => include_bytes!("../assets/skive-logo.svg"),
            "icons/play.svg" => include_bytes!("../assets/icons/play.svg"),
            "icons/pause.svg" => include_bytes!("../assets/icons/pause.svg"),
            "icons/rewind.svg" => include_bytes!("../assets/icons/rewind.svg"),
            "icons/forward.svg" => include_bytes!("../assets/icons/forward.svg"),
            "icons/volume-on.svg" => include_bytes!("../assets/icons/volume-on.svg"),
            "icons/volume-mute.svg" => include_bytes!("../assets/icons/volume-mute.svg"),
            "icons/scissors.svg" => include_bytes!("../assets/icons/scissors.svg"),
            "icons/trash.svg" => include_bytes!("../assets/icons/trash.svg"),
            "icons/undo.svg" => include_bytes!("../assets/icons/undo.svg"),
            "icons/group.svg" => include_bytes!("../assets/icons/group.svg"),
            "icons/ungroup.svg" => include_bytes!("../assets/icons/ungroup.svg"),
            "icons/folder.svg" => include_bytes!("../assets/icons/folder.svg"),
            "icons/export.svg" => include_bytes!("../assets/icons/export.svg"),
            "icons/film.svg" => include_bytes!("../assets/icons/film.svg"),
            "icons/layers.svg" => include_bytes!("../assets/icons/layers.svg"),
            "icons/plus.svg" => include_bytes!("../assets/icons/plus.svg"),
            "icons/sidebar.svg" => include_bytes!("../assets/icons/sidebar.svg"),
            "icons/update.svg" => include_bytes!("../assets/icons/update.svg"),
            "icons/zoom-in.svg" => include_bytes!("../assets/icons/zoom-in.svg"),
            "icons/zoom-out.svg" => include_bytes!("../assets/icons/zoom-out.svg"),
            _ => return Ok(None),
        };
        Ok(Some(Cow::Borrowed(bytes)))
    }

    fn list(&self, _path: &str) -> Result<Vec<SharedString>> {
        Ok(Vec::new())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DrawerTab {
    Media,
    Sections,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkspaceMode {
    Edit,
    Capture,
    Clips,
}

struct SkiveEditor {
    focus_handle: FocusHandle,
    workspace_mode: WorkspaceMode,
    drawer_open: bool,
    drawer_tab: DrawerTab,

    // All-in-one Windows Capture + Replay Buffer + Multi-Track Per-App Audio + Hotkeys/Tray
    capture: CaptureController,
    capture_telemetry: CaptureTelemetrySnapshot,
    saved_clips: Vec<SavedClipEntry>,
    capture_busy: bool,

    timeline: TimelineState,
    loaded_media: Option<MediaProbe>,

    // Bounded GPU/RAM frame cache + Clipchamp filmstrip + continuous live video ring buffer (strict zero-leak VRAM cap)
    frame_cache: BoundedFrameCache,
    thumbnail_strip: BoundedThumbnailStrip,
    current_frame_image: Option<Arc<RenderImage>>,
    live_render_image: Option<Arc<RenderImage>>,
    video_stream: LiveVideoStream,
    last_requested_bucket: Option<i64>,
    frame_extract_in_flight: bool,
    queued_scrub_bucket: Option<(i64, f64)>,

    // Transport & In-Process Native Audio (`cpal` + `symphonia` primary, subprocess fallback)
    is_playing: bool,
    playback_rate: f64,
    muted: bool,
    volume: f32,
    native_audio: NativeAudioEngine,
    audio_player: AudioPreviewPlayer,
    audio_sync_timeline_t: f64,
    playing_clip_id: Option<u64>,
    playing_clip_source_end: f64,
    volume_bar_bounds: Rc<Cell<Bounds<Pixels>>>,
    dragging_volume: bool,

    // Timeline Canvas Interaction (Playhead Scrubbing + Hover Ghost + Magnetic Snap + Clip Drag-and-Drop Reordering)
    scrubbing_timeline: bool,
    hover_timeline_secs: Option<f64>,
    active_snap_secs: Option<f64>,
    dragging_clip_idx: Option<usize>,
    drag_start_x: Pixels,
    drag_hover_target_idx: Option<usize>,
    timeline_bounds: Rc<Cell<Bounds<Pixels>>>,

    export_preset: ExportPreset,
    is_busy: bool,
    status_text: SharedString,
    last_export: Option<ExportReceipt>,

    // Live Auto-Updater State
    available_update: Option<AvailableUpdate>,
    is_updating: bool,

    last_tick: Instant,
    measured_fps: f64,
}

impl SkiveEditor {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle);

        let mut capture = CaptureController::new();
        let auto_start_replay = capture.config.replay.auto_start_on_launch;
        let saved_clips = scan_clips_dir(&capture.config.output_dir);
        let capture_telemetry = capture.telemetry();

        if auto_start_replay && find_tool("ffmpeg").is_some() {
            let _ = capture.start_replay_buffer();
        }

        let editor = Self {
            focus_handle,
            workspace_mode: WorkspaceMode::Edit,
            drawer_open: false,
            drawer_tab: DrawerTab::Media,
            capture,
            capture_telemetry,
            saved_clips,
            capture_busy: false,
            timeline: TimelineState::new_empty(),
            loaded_media: None,
            frame_cache: BoundedFrameCache::new(),
            thumbnail_strip: BoundedThumbnailStrip::new(),
            current_frame_image: None,
            live_render_image: None,
            video_stream: LiveVideoStream::new(),
            last_requested_bucket: None,
            frame_extract_in_flight: false,
            queued_scrub_bucket: None,
            is_playing: false,
            playback_rate: 1.0,
            muted: false,
            volume: 0.85,
            native_audio: NativeAudioEngine::new(),
            audio_player: AudioPreviewPlayer::new(),
            audio_sync_timeline_t: 0.0,
            playing_clip_id: None,
            playing_clip_source_end: 0.0,
            volume_bar_bounds: Rc::new(Cell::new(Bounds::default())),
            dragging_volume: false,
            scrubbing_timeline: false,
            hover_timeline_secs: None,
            active_snap_secs: None,
            dragging_clip_idx: None,
            drag_start_x: px(0.),
            drag_hover_target_idx: None,
            timeline_bounds: Rc::new(Cell::new(Bounds::default())),
            export_preset: ExportPreset::LosslessFast,
            is_busy: false,
            status_text: "Drop a video file anywhere to start editing".into(),
            last_export: None,
            available_update: None,
            is_updating: false,
            last_tick: Instant::now(),
            measured_fps: 120.0,
        };
        Self::spawn_update_watcher(cx);
        Self::spawn_ffmpeg_bootstrap(cx);
        Self::spawn_macos_exporter_warmup(cx);
        Self::spawn_capture_poller(cx);
        editor
    }

    fn spawn_capture_poller(cx: &mut Context<Self>) {
        let bg = cx.background_executor().clone();
        cx.spawn(async move |this, cx| loop {
            bg.timer(Duration::from_millis(65)).await;
            let keep_running = this
                .update(cx, |editor, cx| {
                    let actions = editor.capture.poll_hotkeys();
                    for action in actions {
                        editor.handle_hotkey_action(action, cx);
                    }
                    let running = editor.capture.is_running();
                    if running || editor.workspace_mode == WorkspaceMode::Capture {
                        editor.capture_telemetry = editor.capture.telemetry();
                        cx.notify();
                    }
                })
                .is_ok();
            if !keep_running {
                break;
            }
        })
        .detach();
    }

    fn handle_hotkey_action(&mut self, action: HotkeyAction, cx: &mut Context<Self>) {
        match action {
            HotkeyAction::SaveReplay => self.trigger_save_replay(None, cx),
            HotkeyAction::SaveFullReplay => self.trigger_save_replay(Some(0), cx),
            HotkeyAction::Screenshot => self.trigger_screenshot(cx),
            HotkeyAction::ToggleRecording => self.toggle_recording(cx),
            HotkeyAction::ToggleReplayBuffer => self.toggle_replay_buffer(cx),
        }
    }

    fn toggle_replay_buffer(&mut self, cx: &mut Context<Self>) {
        if self.capture.is_running()
            && self.capture_telemetry.state == CaptureSessionState::ReplayActive
        {
            self.capture.stop_capture();
            self.capture_telemetry = self.capture.telemetry();
            self.status_text = "Replay Buffer stopped".into();
        } else {
            match self.capture.start_replay_buffer() {
                Ok(()) => {
                    self.capture_telemetry = self.capture.telemetry();
                    self.status_text = format!(
                        "Replay Buffer active ({}s rolling) • Press {} to clip",
                        self.capture.config.replay.duration_secs,
                        self.capture.config.hotkeys.save_replay
                    )
                    .into();
                }
                Err(err) => {
                    self.status_text = format!("Replay Buffer error: {err}").into();
                }
            }
        }
        cx.notify();
    }

    fn toggle_recording(&mut self, cx: &mut Context<Self>) {
        if self.capture.is_running()
            && self.capture_telemetry.state == CaptureSessionState::Recording
        {
            match self.capture.stop_and_save_recording() {
                Ok(path) => {
                    self.capture_telemetry = self.capture.telemetry();
                    self.refresh_saved_clips();
                    let name = path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| path.display().to_string());
                    self.status_text = format!("Saved recording: {name}").into();
                }
                Err(err) => {
                    self.status_text = format!("Stop recording failed: {err}").into();
                }
            }
        } else {
            match self.capture.start_recording() {
                Ok(()) => {
                    self.capture_telemetry = self.capture.telemetry();
                    self.status_text = "Recording started (Hybrid MP4)".into();
                }
                Err(err) => {
                    self.status_text = format!("Recording error: {err}").into();
                }
            }
        }
        cx.notify();
    }

    fn trigger_save_replay(&mut self, override_secs: Option<u32>, cx: &mut Context<Self>) {
        if self.capture_busy {
            return;
        }
        if !self.capture.is_running() {
            self.status_text = "Start Replay Buffer first before saving a clip".into();
            cx.notify();
            return;
        }
        self.capture_busy = true;
        match self.capture.save_replay_clip(override_secs) {
            Ok(path) => {
                self.refresh_saved_clips();
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                self.status_text = format!("Clip saved: {name}").into();
            }
            Err(err) => {
                self.status_text = format!("Save clip failed: {err}").into();
            }
        }
        self.capture_busy = false;
        cx.notify();
    }

    fn trigger_screenshot(&mut self, cx: &mut Context<Self>) {
        match self.capture.take_screenshot() {
            Ok(path) => {
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                self.status_text = format!("Screenshot saved: {name}").into();
            }
            Err(err) => {
                self.status_text = format!("Screenshot failed: {err}").into();
            }
        }
        cx.notify();
    }

    fn prompt_choose_clips_dir(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Select SKIVE Clips Output Folder".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(dir) = paths.into_iter().next() {
                    let _ = this.update(cx, |editor, cx| {
                        editor.capture.config.output_dir = dir;
                        editor.capture.persist_config();
                        editor.refresh_saved_clips();
                        editor.status_text = format!(
                            "Clips folder set: {}",
                            editor.capture.config.output_dir.display()
                        )
                        .into();
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    fn refresh_saved_clips(&mut self) {
        self.saved_clips = scan_clips_dir(&self.capture.config.output_dir);
    }

    fn spawn_macos_exporter_warmup(cx: &mut Context<Self>) {
        if !cfg!(target_os = "macos") || find_tool("ffmpeg").is_some() {
            return;
        }
        let bg = cx.background_executor().clone();
        cx.spawn(async move |_, _| {
            bg.spawn(async move {
                let _ = ensure_macos_exporter();
            })
            .await;
        })
        .detach();
    }

    fn spawn_ffmpeg_bootstrap(cx: &mut Context<Self>) {
        if !cfg!(target_os = "windows") || find_tool("ffmpeg").is_some() {
            return;
        }
        let bg = cx.background_executor().clone();
        cx.spawn(async move |this, cx| {
            let _ = this.update(cx, |editor, cx| {
                if editor.loaded_media.is_none() {
                    editor.status_text =
                        "Setting up fast video engine (one-time background setup)…".into();
                    cx.notify();
                }
            });
            let ok = bg
                .spawn(async move { ensure_ffmpeg_installed().is_ok() })
                .await;
            if ok {
                let _ = this.update(cx, |editor, cx| {
                    if editor.capture.config.replay.auto_start_on_launch
                        && !editor.capture.is_running()
                    {
                        let _ = editor.capture.start_replay_buffer();
                        editor.capture_telemetry = editor.capture.telemetry();
                    }
                    if editor.is_playing {
                        editor.sync_video_stream();
                    } else if editor.loaded_media.is_none() {
                        editor.status_text =
                            "Video engine ready • Drop a video file anywhere to start editing"
                                .into();
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    /// Background watcher: checks GitHub Releases / Pages (or local `version.json`) on startup and periodically
    /// without ever touching or blocking the 120Hz UI thread.
    fn spawn_update_watcher(cx: &mut Context<Self>) {
        let bg = cx.background_executor().clone();
        let poll_interval = if BAKED_GITHUB_REPO.is_some() {
            Duration::from_secs(300) // Every 5 minutes in production
        } else {
            Duration::from_secs(10) // Every 10 seconds in dev mode for instant live testing
        };

        cx.spawn(async move |this, cx| loop {
            let found = bg.spawn(async move { check_for_update() }).await;
            let keep_running = this
                .update(cx, |editor, cx| {
                    if editor.available_update != found {
                        if let Some(ref upd) = found {
                            editor.status_text =
                                format!("New release {} is available!", upd.tag).into();
                        }
                        editor.available_update = found;
                        cx.notify();
                    }
                })
                .is_ok();
            if !keep_running {
                break;
            }
            bg.timer(poll_interval).await;
        })
        .detach();
    }

    fn trigger_manual_update_check(&mut self, cx: &mut Context<Self>) {
        self.status_text = "Checking for updates…".into();
        cx.notify();
        let bg = cx.background_executor().clone();
        cx.spawn(async move |this, cx| {
            let found = bg.spawn(async move { check_for_update() }).await;
            let _ = this.update(cx, |editor, cx| {
                if let Some(ref upd) = found {
                    editor.status_text = format!("Update {} ready to install!", upd.tag).into();
                } else {
                    editor.status_text =
                        format!("SKIVE v{} is up to date", env!("CARGO_PKG_VERSION")).into();
                }
                editor.available_update = found;
                cx.notify();
            });
        })
        .detach();
    }

    fn install_available_update(&mut self, cx: &mut Context<Self>) {
        if self.is_updating {
            return;
        }
        let Some(upd) = self.available_update.clone() else {
            return;
        };
        self.is_updating = true;
        self.is_playing = false;
        self.audio_player.stop();
        self.status_text = format!("Downloading SKIVE {}…", upd.tag).into();
        cx.notify();

        let bg = cx.background_executor().clone();
        cx.spawn(async move |this, cx| {
            let tag_copy = upd.tag.clone();
            let res = bg
                .spawn(async move { download_and_apply_update(&upd) })
                .await;

            let _ = this.update(cx, |editor, cx| {
                editor.is_updating = false;
                match res {
                    Ok(ApplyOutcome::Relaunching) => {
                        cleanup_cache_dir();
                        cx.quit();
                    }
                    Ok(ApplyOutcome::OpenBrowser(url)) => {
                        editor.status_text =
                            format!("Opened SKIVE {tag_copy} download in browser").into();
                        cx.open_url(&url);
                    }
                    Err(err) => {
                        editor.status_text = format!("Update error: {err}").into();
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn stop_all_audio(&mut self) {
        self.native_audio.stop();
        self.audio_player.stop();
    }

    fn sync_audio_playback(&mut self) {
        self.native_audio.set_volume(self.volume);
        self.native_audio.set_muted(self.muted);
        if !self.is_playing {
            self.stop_all_audio();
            self.playing_clip_id = None;
            return;
        }
        if let Some(media) = &self.loaded_media {
            self.audio_sync_timeline_t = self.timeline.playhead_secs;
            let src_t = if let Some((_, clip, t)) =
                self.timeline.timeline_to_source(self.timeline.playhead_secs)
            {
                self.playing_clip_id = Some(clip.id);
                self.playing_clip_source_end = clip.source_end;
                t
            } else {
                self.playing_clip_id = None;
                self.timeline.playhead_secs
            };
            self.audio_player.stop();
            // Primary: 100% pure-Rust in-process hardware audio (`cpal` WASAPI/CoreAudio + `symphonia`)
            if self
                .native_audio
                .start(&media.path, src_t, self.playback_rate)
                .is_err()
            {
                // Fallback for uncommon audio codecs
                self.audio_player
                    .start(&media.path, src_t, self.volume, self.muted);
            }
        }
    }

    fn show_instant_preview_at_playhead(&mut self, window: Option<&mut Window>, cx: &mut Context<Self>) {
        if let Some(old_ri) = self.live_render_image.take() {
            cx.drop_image(old_ri, window);
        }
        let source_t = self
            .timeline
            .timeline_to_source(self.timeline.playhead_secs)
            .map(|(_, _, src_t)| src_t)
            .unwrap_or(self.timeline.playhead_secs);
        let bucket = (source_t * 4.0).round() as i64;
        if let Some(instant) = self
            .frame_cache
            .get(bucket)
            .or_else(|| self.frame_cache.get_nearest(bucket, 6))
            .or_else(|| self.thumbnail_strip.nearest_for_time(source_t))
        {
            self.current_frame_image = Some(instant);
        }
    }

    fn on_timeline_edited(&mut self, cx: &mut Context<Self>) {
        self.playing_clip_id = None;
        self.show_instant_preview_at_playhead(None, cx);
        if self.is_playing {
            self.sync_audio_playback();
            self.sync_video_stream();
        } else {
            self.last_requested_bucket = None;
            self.request_frame_if_needed(cx);
        }
    }

    fn sync_video_stream(&mut self) {
        if !self.is_playing {
            self.video_stream.stop();
            return;
        }
        if let Some(media) = &self.loaded_media {
            let src_t = self
                .timeline
                .timeline_to_source(self.timeline.playhead_secs)
                .map(|(_, _, t)| t)
                .unwrap_or(self.timeline.playhead_secs);
            self.video_stream.start(
                &media.path,
                src_t,
                self.playback_rate,
                media.width,
                media.height,
            );
        }
    }

    fn toggle_playback(&mut self, cx: &mut Context<Self>) {
        if self.timeline.is_empty() {
            self.status_text = "Drop or open a video first to play".into();
            cx.notify();
            return;
        }
        self.is_playing = !self.is_playing;
        self.last_tick = Instant::now();
        if self.is_playing && self.timeline.playhead_secs >= self.timeline.total_duration() - 0.05 {
            self.timeline.playhead_secs = 0.0;
        }
        self.sync_audio_playback();
        self.sync_video_stream();
        if !self.is_playing {
            self.request_frame_if_needed(cx);
        }
        cx.notify();
    }

    fn step_frames(&mut self, delta: i32, cx: &mut Context<Self>) {
        if self.timeline.is_empty() {
            return;
        }
        if self.is_playing {
            self.is_playing = false;
            self.stop_all_audio();
            self.video_stream.stop();
        }
        self.timeline.step_frames(delta);
        self.request_frame_if_needed(cx);
        let sign = if delta > 0 { "+" } else { "" };
        self.status_text = format!(
            "Step {sign}{delta}f → {}",
            format_timecode(self.timeline.playhead_secs, self.timeline.source_fps)
        )
        .into();
        cx.notify();
    }

    fn jump_keyframe(&mut self, forward: bool, cx: &mut Context<Self>) {
        if self.timeline.is_empty() {
            return;
        }
        if let Some(target) = self.timeline.jump_keyframe(forward) {
            if self.is_playing {
                self.sync_audio_playback();
                self.sync_video_stream();
            } else {
                self.request_frame_if_needed(cx);
            }
            let dir = if forward { "Next" } else { "Prev" };
            self.status_text = format!(
                "{dir} I-Frame → {}",
                format_timecode(target, self.timeline.source_fps)
            )
            .into();
        } else {
            self.status_text = "No further keyframes indexed in this stream".into();
        }
        cx.notify();
    }

    fn skip_seconds(&mut self, delta: f64, cx: &mut Context<Self>) {
        if self.timeline.is_empty() {
            return;
        }
        self.timeline.seek_relative(delta);
        self.timeline.ensure_playhead_visible();
        if self.is_playing {
            self.sync_audio_playback();
            self.sync_video_stream();
        } else {
            self.request_frame_if_needed(cx);
        }
        let sign = if delta > 0.0 { "+" } else { "" };
        self.status_text = format!(
            "Jumped {sign}{delta:.0}s → {}",
            format_clock(self.timeline.playhead_secs)
        )
        .into();
        cx.notify();
    }

    fn toggle_mute(&mut self, cx: &mut Context<Self>) {
        self.muted = !self.muted;
        self.native_audio.set_muted(self.muted);
        if !self.native_audio.is_active() {
            self.sync_audio_playback();
        }
        self.status_text = if self.muted {
            "Audio muted".into()
        } else {
            format!("Audio unmuted ({}%)", (self.volume * 100.0).round() as u32).into()
        };
        cx.notify();
    }

    fn set_volume_from_window_x(&mut self, window_x: Pixels, cx: &mut Context<Self>) {
        let bounds = self.volume_bar_bounds.get();
        let w = f32::from(bounds.size.width);
        if w <= 2.0 {
            return;
        }
        let ratio = ((f32::from(window_x) - f32::from(bounds.origin.x)) / w).clamp(0.0, 1.0);
        self.volume = ratio;
        self.muted = ratio <= 0.01;
        // Lock-free instant gain adjustment in cpal audio callback (zero restart!)
        self.native_audio.set_volume(self.volume);
        self.native_audio.set_muted(self.muted);
        if self.is_playing && !self.native_audio.is_active() {
            self.sync_audio_playback();
        }
        cx.notify();
    }

    fn prompt_open_video(&mut self, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Open Video".into()),
        });

        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await {
                if let Some(first) = paths.into_iter().next() {
                    let _ = this.update(cx, |editor, cx| {
                        editor.load_video_path(first, cx);
                    });
                }
            }
        })
        .detach();
    }

    fn load_video_path(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.is_playing = false;
        self.stop_all_audio();
        self.video_stream.stop();
        self.is_busy = true;
        self.status_text = "Opening video…".into();
        cx.notify();

        let bg = cx.background_executor().clone();
        cx.spawn(async move |this, cx| {
            // Stage 1 (<2ms): Pure-Rust MP4/MOV header + keyframe probe opens timeline immediately!
            let probe_res = bg.spawn(async move { probe_video(&path) }).await;

            let _ = this.update(cx, |editor, cx| {
                editor.is_busy = false;
                editor.frame_cache.clear(cx);
                editor.thumbnail_strip.clear(cx);
                if let Some(old_ri) = editor.live_render_image.take() {
                    cx.drop_image(old_ri, None);
                }
                editor.current_frame_image = None;
                editor.last_requested_bucket = None;
                editor.queued_scrub_bucket = None;
                editor.playing_clip_id = None;
                editor.active_snap_secs = None;

                match probe_res {
                    Ok(info) => {
                        let kf_count = info.keyframes.len();
                        let media_path = info.path.clone();
                        let media_dur = info.duration_secs;
                        editor.timeline.load_single_source(
                            &info.file_name,
                            info.duration_secs,
                            None,
                            info.keyframes.clone(),
                            info.fps,
                        );
                        editor.last_export = None;
                        editor.status_text = format!(
                            "{}  •  {}×{} ({})  •  {}{}",
                            info.file_name,
                            info.width,
                            info.height,
                            format_clock(info.duration_secs),
                            format_bytes(info.file_size_bytes),
                            if kf_count > 0 {
                                format!("  •  {kf_count} cuts")
                            } else {
                                String::new()
                            },
                        )
                        .into();
                        editor.loaded_media = Some(info);

                        // Stage 2 (Parallel): First frame, real audio waveform, and filmstrip all stream in concurrently!
                        let p_frame = media_path.clone();
                        let bg_frame = cx.background_executor().clone();
                        cx.spawn(async move |this, cx| {
                            let first_frame = bg_frame
                                .spawn(async move {
                                    extract_frame_bytes(&p_frame, 0.2)
                                        .ok()
                                        .and_then(|(_, bytes)| decode_bytes_to_render_image(&bytes).ok())
                                })
                                .await;
                            if let Some((ri, byte_len)) = first_frame {
                                let _ = this.update(cx, |ed, cx| {
                                    if ed.loaded_media.as_ref().map(|m| &m.path) == Some(&media_path) {
                                        let img = ed.frame_cache.insert(0, ri, byte_len, cx);
                                        if ed.current_frame_image.is_none() {
                                            ed.current_frame_image = Some(img);
                                            ed.last_requested_bucket = Some(0);
                                        }
                                        cx.notify();
                                    }
                                });
                            }
                        })
                        .detach();

                        let p_wave = editor.loaded_media.as_ref().map(|m| m.path.clone());
                        if let Some(wave_path) = p_wave {
                            let check_path = wave_path.clone();
                            let bg_wave = cx.background_executor().clone();
                            cx.spawn(async move |this, cx| {
                                let peaks = bg_wave
                                    .spawn(async move {
                                        extract_real_waveform_peaks(&wave_path, 220).ok()
                                    })
                                    .await;
                                if let Some(real_peaks) = peaks {
                                    let _ = this.update(cx, |ed, cx| {
                                        if ed.loaded_media.as_ref().map(|m| &m.path)
                                            == Some(&check_path)
                                        {
                                            ed.timeline.apply_real_peaks(real_peaks, media_dur);
                                            cx.notify();
                                        }
                                    });
                                }
                            })
                            .detach();
                        }

                        if let Some(strip_path) = editor.loaded_media.as_ref().map(|m| m.path.clone()) {
                            let check_path = strip_path.clone();
                            let bg_strip = cx.background_executor().clone();
                            cx.spawn(async move |this, cx| {
                                let thumbs = bg_strip
                                    .spawn(async move {
                                        extract_filmstrip_thumbs(
                                            &strip_path,
                                            media_dur,
                                            MAX_STRIP_THUMBS,
                                        )
                                    })
                                    .await;
                                if !thumbs.is_empty() {
                                    let _ = this.update(cx, |ed, cx| {
                                        if ed.loaded_media.as_ref().map(|m| &m.path)
                                            == Some(&check_path)
                                        {
                                            ed.thumbnail_strip.replace(thumbs, cx);
                                            cx.notify();
                                        }
                                    });
                                }
                            })
                            .detach();
                        }
                    }
                    Err(err) => {
                        editor.status_text = format!("Could not load video: {err}").into();
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn generate_and_load_demo(&mut self, cx: &mut Context<Self>) {
        if self.is_busy {
            return;
        }
        self.is_playing = false;
        self.stop_all_audio();
        self.video_stream.stop();
        self.is_busy = true;
        self.status_text = "Creating 36s HD test video + audio track…".into();
        cx.notify();

        let bg = cx.background_executor().clone();
        cx.spawn(async move |this, cx| {
            let gen_res = bg.spawn(async move { generate_demo_mov() }).await;
            let _ = this.update(cx, |editor, cx| match gen_res {
                Ok(path) => editor.load_video_path(path, cx),
                Err(err) => {
                    editor.is_busy = false;
                    editor.status_text = format!("Test video error: {err}").into();
                    cx.notify();
                }
            });
        })
        .detach();
    }

    /// Coalesced, strictly-bounded async frame loader: never spawns >1 worker and evicts old GPU textures.
    fn request_frame_if_needed(&mut self, cx: &mut Context<Self>) {
        let Some(media) = self.loaded_media.as_ref() else {
            return;
        };
        let source_t = self
            .timeline
            .timeline_to_source(self.timeline.playhead_secs)
            .map(|(_, _, src_t)| src_t)
            .unwrap_or(self.timeline.playhead_secs);

        let bucket = (source_t * 4.0).round() as i64;
        if self.last_requested_bucket == Some(bucket) {
            return;
        }

        // Fast path: O(1) hit in bounded LRU RAM/GPU cache!
        if let Some(cached) = self.frame_cache.get(bucket) {
            self.last_requested_bucket = Some(bucket);
            if let Some(old_ri) = self.live_render_image.take() {
                cx.drop_image(old_ri, None);
            }
            self.current_frame_image = Some(cached);
            return;
        }

        // Instant zero-lag scrub preview: display nearest cached frame or Clipchamp filmstrip frame
        // immediately while the exact high-res frame decodes in the background!
        if let Some(instant_preview) = self
            .frame_cache
            .get_nearest(bucket, 6)
            .or_else(|| self.thumbnail_strip.nearest_for_time(source_t))
        {
            if let Some(old_ri) = self.live_render_image.take() {
                cx.drop_image(old_ri, None);
            }
            self.current_frame_image = Some(instant_preview);
        }

        // If an extraction is already running, coalesce only the newest scrub position!
        if self.frame_extract_in_flight {
            self.queued_scrub_bucket = Some((bucket, source_t));
            return;
        }

        self.start_frame_extraction(media.path.clone(), bucket, source_t, cx);
    }

    fn start_frame_extraction(
        &mut self,
        path: PathBuf,
        bucket: i64,
        source_t: f64,
        cx: &mut Context<Self>,
    ) {
        self.frame_extract_in_flight = true;
        self.last_requested_bucket = Some(bucket);
        let bg = cx.background_executor().clone();

        cx.spawn(async move |this, cx| {
            let res = bg
                .spawn(async move {
                    let (_, bytes) = extract_frame_bytes(&path, source_t)?;
                    decode_bytes_to_render_image(&bytes)
                })
                .await;

            let _ = this.update(cx, |editor, cx| {
                editor.frame_extract_in_flight = false;
                match res {
                    Ok((ri, byte_len)) => {
                        let img = editor.frame_cache.insert(bucket, ri, byte_len, cx);
                        if !editor.is_playing {
                            if let Some(old_ri) = editor.live_render_image.take() {
                                cx.drop_image(old_ri, None);
                            }
                        }
                        editor.current_frame_image = Some(img);
                    }
                    Err(err) => {
                        editor.status_text = format!("Preview note: {err}").into();
                    }
                }
                // Drain coalesced latest scrub target if user kept dragging
                if let Some((next_bucket, next_t)) = editor.queued_scrub_bucket.take() {
                    if let Some(m) = editor.loaded_media.as_ref() {
                        let p = m.path.clone();
                        editor.start_frame_extraction(p, next_bucket, next_t, cx);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn trigger_export(&mut self, cx: &mut Context<Self>) {
        if self.is_busy {
            return;
        }
        let Some(media) = self.loaded_media.clone() else {
            self.status_text = "Open a video or click 'Load Test Video' on the left first.".into();
            cx.notify();
            return;
        };

        let segments = self.timeline.export_segments();
        if segments.is_empty() {
            self.status_text = "No clips on timeline to export.".into();
            cx.notify();
            return;
        }
        let seg_count = segments.len();
        let preset = self.export_preset;
        let muted = self.muted;
        let volume = self.volume;
        let src_ext = media
            .path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("mp4");
        let ext = preset.default_extension(src_ext);
        let stem = media
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("video");
        let suggested = format!("{}_skive.{}", stem, ext);
        let parent_dir = media
            .path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(media::cache_dir);

        let save_rx = cx.prompt_for_new_path(&parent_dir, Some(&suggested));
        let bg = cx.background_executor().clone();

        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(out_path))) = save_rx.await else {
                return;
            };
            let _ = this.update(cx, |editor, cx| {
                editor.is_busy = true;
                editor.is_playing = false;
                editor.stop_all_audio();
                editor.video_stream.stop();
                let needs_engine = cfg!(target_os = "windows") && find_tool("ffmpeg").is_none();
                editor.status_text = if needs_engine {
                    "Setting up video engine (one-time) & exporting…".into()
                } else {
                    format!(
                        "Exporting {} clip(s) via {}…",
                        seg_count,
                        preset.short_label()
                    )
                    .into()
                };
                cx.notify();
            });

            let src_path = media.path.clone();
            let res = bg
                .spawn(async move {
                    export_timeline_clips(
                        &src_path, &out_path, &segments, preset, muted, volume,
                    )
                })
                .await;

            let _ = this.update(cx, |editor, cx| {
                editor.is_busy = false;
                match res {
                    Ok(receipt) => {
                        editor.status_text = format!(
                            "Done in {} ms ({})",
                            receipt.elapsed_ms,
                            format_bytes(receipt.output_bytes)
                        )
                        .into();
                        editor.last_export = Some(receipt);
                    }
                    Err(err) => {
                        editor.status_text = format!("Export error: {err}").into();
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn window_x_to_timeline_time(&self, window_x: Pixels) -> Option<f64> {
        let bounds = self.timeline_bounds.get();
        let width = f32::from(bounds.size.width);
        if width <= 1.0 {
            return None;
        }
        let rel = ((f32::from(window_x) - f32::from(bounds.origin.x)) / width).clamp(0.0, 1.0);
        Some(self.timeline.viewport_frac_to_time(rel))
    }

    fn handle_timeline_mouse_down(&mut self, ev: &MouseDownEvent, cx: &mut Context<Self>) {
        if self.timeline.is_empty() {
            return;
        }
        if self.is_playing {
            self.is_playing = false;
            self.stop_all_audio();
            self.video_stream.stop();
        }
        let bounds = self.timeline_bounds.get();
        let Some(raw_t) = self.window_x_to_timeline_time(ev.position.x) else {
            return;
        };
        let (target_t, snap_guide) = self.timeline.snap_time(raw_t);
        self.active_snap_secs = snap_guide;

        let local_y = f32::from(ev.position.y - bounds.origin.y);
        let in_ruler = local_y <= 24.0;

        self.timeline.playhead_secs = target_t;
        if let Some(idx) = self.timeline.clip_index_at_time(target_t) {
            self.timeline.select_clip_at_index(idx, ev.modifiers.shift);
            if !in_ruler && self.timeline.clips.len() > 1 && !ev.modifiers.shift {
                // Start potential clip drag-and-drop reorder!
                self.dragging_clip_idx = Some(idx);
                self.drag_start_x = ev.position.x;
                self.drag_hover_target_idx = None;
                self.scrubbing_timeline = false;
            } else {
                self.scrubbing_timeline = true;
            }
        } else {
            self.scrubbing_timeline = true;
        }

        self.request_frame_if_needed(cx);
        cx.notify();
    }

    fn handle_timeline_mouse_move(&mut self, ev: &MouseMoveEvent, cx: &mut Context<Self>) {
        if let Some(hover_t) = self.window_x_to_timeline_time(ev.position.x) {
            self.hover_timeline_secs = Some(hover_t);
        }
        if let Some(from_idx) = self.dragging_clip_idx {
            let moved_px = (f32::from(ev.position.x) - f32::from(self.drag_start_x)).abs();
            if moved_px > 8.0 {
                if let Some(t) = self.window_x_to_timeline_time(ev.position.x) {
                    let target = self.timeline.clip_index_at_time(t).unwrap_or(from_idx);
                    self.drag_hover_target_idx = Some(target);
                    self.status_text = format!(
                        "Drag clip #{} → position #{} (release to drop)",
                        from_idx + 1,
                        target + 1
                    )
                    .into();
                    cx.notify();
                }
            }
            return;
        }

        if self.scrubbing_timeline {
            if let Some(raw_t) = self.window_x_to_timeline_time(ev.position.x) {
                let (target_t, snap_guide) = self.timeline.snap_time(raw_t);
                self.active_snap_secs = snap_guide;
                self.timeline.playhead_secs = target_t;
                self.request_frame_if_needed(cx);
                cx.notify();
            }
        } else if !self.timeline.is_empty() {
            cx.notify();
        }
    }

    fn handle_timeline_mouse_up(&mut self, cx: &mut Context<Self>) {
        if let (Some(from_idx), Some(to_idx)) =
            (self.dragging_clip_idx.take(), self.drag_hover_target_idx.take())
        {
            if from_idx != to_idx && self.timeline.move_clip(from_idx, to_idx) {
                self.status_text =
                    format!("Moved clip #{} → position #{}", from_idx + 1, to_idx + 1).into();
                self.on_timeline_edited(cx);
                cx.notify();
            }
        }
        self.dragging_clip_idx = None;
        self.drag_hover_target_idx = None;
        self.scrubbing_timeline = false;
        self.active_snap_secs = None;
    }

    fn handle_timeline_scroll(&mut self, ev: &ScrollWheelEvent, cx: &mut Context<Self>) {
        let px_delta = ev.delta.pixel_delta(px(24.));
        let dx = f32::from(px_delta.x) as f64;
        let dy = f32::from(px_delta.y) as f64;

        // Horizontal scroll or Shift+Scroll pans the zoomed timeline; vertical scroll zooms in/out!
        if ev.modifiers.shift || (dx.abs() > dy.abs() && dx.abs() > 0.5) {
            let pan_val = if dx.abs() > 0.5 { -dx } else { -dy };
            self.timeline.pan_by_fraction(pan_val / 420.0);
        } else if dy.abs() > 0.5 {
            let factor = if dy > 0.0 { 1.18 } else { 1.0 / 1.18 };
            self.timeline.zoom_by(factor);
            self.status_text = format!("Timeline zoom: {:.1}x", self.timeline.zoom).into();
        }
        cx.notify();
    }

    fn do_split(&mut self, cx: &mut Context<Self>) {
        if self.timeline.split_at_playhead() {
            if self.is_playing {
                if let Some((_, clip, _)) =
                    self.timeline.timeline_to_source(self.timeline.playhead_secs)
                {
                    self.playing_clip_id = Some(clip.id);
                    self.playing_clip_source_end = clip.source_end;
                }
            }
            self.status_text =
                format!("Split into {} sections", self.timeline.clips.len()).into();
        } else {
            self.status_text = "Move playhead inside a clip to split".into();
        }
        cx.notify();
    }

    fn do_group_or_ungroup(&mut self, force_ungroup: bool, cx: &mut Context<Self>) {
        if force_ungroup || self.timeline.active_selection_group().is_some() {
            if self.timeline.ungroup_selection() {
                self.status_text = "Ungrouped sections".into();
            }
        } else if let Some(gid) = self.timeline.group_selection() {
            self.status_text = format!("Grouped selected sections (Group #{gid})").into();
        } else {
            self.status_text = "Split or add a section first to group them".into();
        }
        cx.notify();
    }

    fn set_trim_start(&mut self, cx: &mut Context<Self>) {
        if self.timeline.is_empty() {
            return;
        }
        let t = self.timeline.playhead_secs;
        self.timeline.in_point = t;
        if self.timeline.out_point <= t + 0.2 {
            self.timeline.out_point = self.timeline.total_duration();
        }
        self.status_text = format!("Start marked at {} — now mark End & click Keep A–B", format_clock(t)).into();
        cx.notify();
    }

    fn set_trim_end(&mut self, cx: &mut Context<Self>) {
        if self.timeline.is_empty() {
            return;
        }
        let t = self.timeline.playhead_secs;
        self.timeline.out_point = t;
        if self.timeline.in_point >= t - 0.2 {
            self.timeline.in_point = 0.0;
        }
        self.status_text = format!(
            "Selection ready ({} → {}) — click Keep A–B to trim",
            format_clock(self.timeline.in_point),
            format_clock(self.timeline.out_point)
        )
        .into();
        cx.notify();
    }

    fn apply_trim_ab(&mut self, cx: &mut Context<Self>) {
        if self.timeline.trim_to_in_out() {
            self.on_timeline_edited(cx);
            self.status_text = format!(
                "Trimmed cleanly to {}! Click Save Video when ready.",
                format_clock(self.timeline.total_duration())
            )
            .into();
        } else {
            self.status_text = "Set Start (A) and End (B) points first to trim".into();
        }
        cx.notify();
    }

    fn render_header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let left_pad = if cfg!(target_os = "macos") {
            px(80.)
        } else {
            px(14.)
        };

        let title = self
            .loaded_media
            .as_ref()
            .map(|m| m.file_name.clone())
            .unwrap_or_else(|| "Untitled".to_string());
        let media_dim = self
            .loaded_media
            .as_ref()
            .map(|m| format!("{}×{}  {:.0} fps", m.width, m.height, m.fps));

        div()
            .h(px(46.))
            .w_full()
            .pl(left_pad)
            .pr_4()
            .bg(rgb(0x171815))
            .border_b_1()
            .border_color(rgb(0x2A2D26))
            .flex()
            .items_center()
            .justify_between()
            // Left: Brand + Sidebar Toggle + Quiet Project Title
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2p5()
                    .child(img("skive-logo.svg").size(px(22.)))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(0xE5E5DF))
                            .child("SKIVE"),
                    )
                    .child(icon_only_btn(
                        "btn-toggle-drawer",
                        "icons/sidebar.svg",
                        self.drawer_open,
                        cx.listener(|this, _, _, cx| {
                            this.drawer_open = !this.drawer_open;
                            cx.notify();
                        }),
                    ))
                    .child(
                        div()
                            .h(px(16.))
                            .w(px(1.))
                            .bg(rgb(0x2E312A)),
                    )
                    // Workspace Mode Switcher: Edit | Capture | Clips
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .p(px(2.))
                            .rounded(px(6.))
                            .bg(rgb(0x111210))
                            .border_1()
                            .border_color(rgb(0x2A2D26))
                            .child(self.mode_tab_btn("tab-edit", "Edit", WorkspaceMode::Edit, cx))
                            .child(self.mode_tab_btn(
                                "tab-capture",
                                if self.capture.is_running() {
                                    "Capture ●"
                                } else {
                                    "Capture"
                                },
                                WorkspaceMode::Capture,
                                cx,
                            ))
                            .child(self.mode_tab_btn(
                                "tab-clips",
                                &format!("Clips ({})", self.saved_clips.len()),
                                WorkspaceMode::Clips,
                                cx,
                            )),
                    )
                    .child(
                        div()
                            .h(px(16.))
                            .w(px(1.))
                            .bg(rgb(0x2E312A)),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(rgb(0xD6D7CF))
                            .child(title),
                    )
                    .when_some(media_dim, |el, dim| {
                        el.child(
                            div()
                                .text_xs()
                                .text_color(rgb(0x83867C))
                                .child(dim),
                        )
                    }),
            )
            // Right Actions: Conditional Update + Open + Olive Save Video CTA
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .when_some(self.available_update.clone(), |el, upd| {
                        let label = if self.is_updating {
                            "Updating…".to_string()
                        } else {
                            format!("Update {}", upd.tag)
                        };
                        el.child(
                            div()
                                .id("btn-in-app-update")
                                .px_2p5()
                                .py_1()
                                .rounded(px(5.))
                                .bg(rgb(0x3D4226))
                                .border_1()
                                .border_color(rgb(0x6D7545))
                                .cursor_pointer()
                                .hover(|s| s.bg(rgb(0x4D5330)))
                                .flex()
                                .items_center()
                                .gap_1p5()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.install_available_update(cx);
                                }))
                                .child(
                                    svg()
                                        .path("icons/update.svg")
                                        .size(px(13.))
                                        .text_color(rgb(0xE5E5DF)),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::MEDIUM)
                                        .text_color(rgb(0xE5E5DF))
                                        .child(label),
                                ),
                        )
                    })
                    .child(icon_label_btn(
                        "btn-open",
                        "icons/folder.svg",
                        "Open",
                        false,
                        cx.listener(|this, _, _, cx| this.prompt_open_video(cx)),
                    ))
                    .child(
                        div()
                            .id("btn-export")
                            .px_3()
                            .py_1p5()
                            .rounded(px(5.))
                            .bg(rgb(0x5A6037))
                            .border_1()
                            .border_color(rgb(0x767E4A))
                            .flex()
                            .items_center()
                            .gap_1p5()
                            .cursor_pointer()
                            .hover(|s| s.bg(rgb(0x6A7142)))
                            .on_click(cx.listener(|this, _, _, cx| this.trigger_export(cx)))
                            .child(
                                svg()
                                    .path("icons/export.svg")
                                    .size(px(13.))
                                    .text_color(rgb(0xF3F4EC)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xF3F4EC))
                                    .child(if self.is_busy { "Saving…" } else { "Save Video" }),
                            ),
                    ),
            )
    }

    fn render_left_rail_and_drawer(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let active_group = self.timeline.active_selection_group();
        let has_overlays = !self.timeline.overlays.is_empty();

        div()
            .h_full()
            .flex()
            .flex_row()
            // Slim Olive Hardware 46px Icon Rail
            .child(
                div()
                    .w(px(46.))
                    .h_full()
                    .bg(rgb(0x171815))
                    .border_r_1()
                    .border_color(rgb(0x2A2D26))
                    .py_3()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap_2()
                    .child(rail_tab_btn(
                        "rail-media",
                        "icons/film.svg",
                        self.drawer_open && self.drawer_tab == DrawerTab::Media,
                        cx.listener(|this, _, _, cx| {
                            if this.drawer_open && this.drawer_tab == DrawerTab::Media {
                                this.drawer_open = false;
                            } else {
                                this.drawer_open = true;
                                this.drawer_tab = DrawerTab::Media;
                            }
                            cx.notify();
                        }),
                    ))
                    .child(rail_tab_btn(
                        "rail-sections",
                        "icons/layers.svg",
                        self.drawer_open && self.drawer_tab == DrawerTab::Sections,
                        cx.listener(|this, _, _, cx| {
                            if this.drawer_open && this.drawer_tab == DrawerTab::Sections {
                                this.drawer_open = false;
                            } else {
                                this.drawer_open = true;
                                this.drawer_tab = DrawerTab::Sections;
                            }
                            cx.notify();
                        }),
                    )),
            )
            // Collapsible Clean Drawer (240px)
            .when(self.drawer_open, |el| {
                let fps = self.measured_fps.round() as u32;
                let total_cache_kb =
                    self.frame_cache.memory_kb() + self.thumbnail_strip.memory_kb();
                let cache_mb = (total_cache_kb as f64) / 1024.0;
                let max_mb = (MAX_FRAME_CACHE_BYTES as f64) / (1024.0 * 1024.0);
                let budget_pct = self.frame_cache.budget_ratio();
                el.child(
                    div()
                        .w(px(240.))
                        .h_full()
                        .bg(rgb(0x1B1D19))
                        .border_r_1()
                        .border_color(rgb(0x2A2D26))
                        .p_3p5()
                        .flex()
                        .flex_col()
                        .gap_3()
                        .child(match self.drawer_tab {
                            DrawerTab::Media => div()
                                .flex()
                                .flex_col()
                                .gap_3()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(rgb(0x8F9187))
                                        .child("MEDIA"),
                                )
                                .child(
                                    div()
                                        .id("btn-drop-import")
                                        .p_3()
                                        .rounded(px(6.))
                                        .bg(rgb(0x22241F))
                                        .border_1()
                                        .border_color(rgb(0x32352D))
                                        .cursor_pointer()
                                        .hover(|s| s.border_color(rgb(0x767E4A)))
                                        .on_click(
                                            cx.listener(|this, _, _, cx| this.prompt_open_video(cx)),
                                        )
                                        .flex()
                                        .flex_col()
                                        .items_center()
                                        .gap_1p5()
                                        .child(
                                            svg()
                                                .path("icons/folder.svg")
                                                .size(px(18.))
                                                .text_color(rgb(0xA4AD70)),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::MEDIUM)
                                                .text_color(rgb(0xE5E5DF))
                                                .child("Open Video File"),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(0x83867C))
                                                .child("MP4, MOV, MKV"),
                                        ),
                                )
                                .child(
                                    div()
                                        .id("btn-load-demo")
                                        .py_1p5()
                                        .px_3()
                                        .rounded(px(5.))
                                        .bg(rgb(0x22241F))
                                        .border_1()
                                        .border_color(rgb(0x32352D))
                                        .cursor_pointer()
                                        .hover(|s| s.bg(rgb(0x2B2E27)))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.generate_and_load_demo(cx)
                                        }))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .gap_1p5()
                                        .child(
                                            svg()
                                                .path("icons/film.svg")
                                                .size(px(13.))
                                                .text_color(rgb(0xA4AD70)),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(0xD6D7CF))
                                                .child("Load 36s Demo"),
                                        ),
                                )
                                .when_some(self.loaded_media.as_ref(), |el, media| {
                                    el.child(
                                        div()
                                            .p_2p5()
                                            .rounded(px(6.))
                                            .bg(rgb(0x22241F))
                                            .border_1()
                                            .border_color(rgb(0x30332C))
                                            .flex()
                                            .flex_col()
                                            .gap_1p5()
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .justify_between()
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                                            .text_color(rgb(0x8F9187))
                                                            .child("CLIP INFO"),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .text_color(rgb(0xA4AD70))
                                                            .child(format!(
                                                                "{}  {} FPS",
                                                                gpu_backend_label(),
                                                                fps
                                                            )),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(rgb(0xE5E5DF))
                                                    .child(format!(
                                                        "{}×{}  {:.0} fps  {}",
                                                        media.width,
                                                        media.height,
                                                        media.fps,
                                                        format_bytes(media.file_size_bytes)
                                                    )),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(rgb(0x8F9187))
                                                    .child(format!(
                                                        "{} cuts  {:.1}/{:.0} MB RAM",
                                                        media.keyframes.len(),
                                                        cache_mb,
                                                        max_mb
                                                    )),
                                            )
                                            .child(
                                                div()
                                                    .w_full()
                                                    .h(px(3.))
                                                    .rounded(px(2.))
                                                    .bg(rgb(0x2F322B))
                                                    .overflow_hidden()
                                                    .child(
                                                        div()
                                                            .h_full()
                                                            .w(px((192.0 * budget_pct).max(6.0)))
                                                            .rounded(px(2.))
                                                            .bg(rgb(0x5A6037)),
                                                    ),
                                            ),
                                    )
                                })
                                // Clean Save Format selector
                                .child(
                                    div()
                                        .pt_1()
                                        .flex()
                                        .flex_col()
                                        .gap_1p5()
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x8F9187))
                                                .child("SAVE FORMAT"),
                                        )
                                        .children(
                                            [
                                                ExportPreset::LosslessFast,
                                                ExportPreset::UniversalMp4,
                                                ExportPreset::StudioHq,
                                            ]
                                            .into_iter()
                                            .enumerate()
                                            .map(|(ix, preset)| {
                                                let active = self.export_preset == preset;
                                                div()
                                                    .id(("exp-mode", ix))
                                                    .px_2p5()
                                                    .py_2()
                                                    .rounded(px(5.))
                                                    .border_1()
                                                    .cursor_pointer()
                                                    .bg(if active {
                                                        rgba(0x5A603744)
                                                    } else {
                                                        rgb(0x22241F)
                                                    })
                                                    .border_color(if active {
                                                        rgb(0x767E4A)
                                                    } else {
                                                        rgb(0x30332C)
                                                    })
                                                    .on_click(cx.listener(move |this, _, _, cx| {
                                                        this.export_preset = preset;
                                                        cx.notify();
                                                    }))
                                                    .flex()
                                                    .flex_col()
                                                    .gap_0p5()
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .font_weight(gpui::FontWeight::MEDIUM)
                                                            .text_color(if active {
                                                                rgb(0xF3F4EC)
                                                            } else {
                                                                rgb(0xD6D7CF)
                                                            })
                                                            .child(preset.short_label()),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .text_color(if active {
                                                                rgb(0xC2CA96)
                                                            } else {
                                                                rgb(0x83867C)
                                                            })
                                                            .child(preset.tag()),
                                                    )
                                            }),
                                        ),
                                )
                                .when_some(self.last_export.clone(), |el, rec| {
                                    let out = rec.output_path.clone();
                                    el.child(
                                        div()
                                            .p_2p5()
                                            .rounded(px(5.))
                                            .bg(rgba(0x5A603730))
                                            .border_1()
                                            .border_color(rgb(0x767E4A))
                                            .flex()
                                            .flex_col()
                                            .gap_1p5()
                                            .text_xs()
                                            .child(
                                                div()
                                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                                    .text_color(rgb(0xD4DBB2))
                                                    .child(format!(
                                                        "Saved in {} ms",
                                                        rec.elapsed_ms
                                                    )),
                                            )
                                            .child(
                                                div()
                                                    .text_color(rgb(0x8F9187))
                                                    .truncate()
                                                    .child(rec.engine_used),
                                            )
                                            .child(
                                                div()
                                                    .id("btn-reveal")
                                                    .py_1()
                                                    .rounded(px(4.))
                                                    .bg(rgb(0x5A6037))
                                                    .text_color(rgb(0xF3F4EC))
                                                    .font_weight(gpui::FontWeight::MEDIUM)
                                                    .text_center()
                                                    .cursor_pointer()
                                                    .hover(|s| s.bg(rgb(0x6A7142)))
                                                    .on_click(cx.listener(move |_, _, _, cx| {
                                                        cx.reveal_path(&out);
                                                    }))
                                                    .child("Show File"),
                                            ),
                                    )
                                }),
                            DrawerTab::Sections => div()
                                .flex()
                                .flex_col()
                                .gap_3()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(rgb(0x8F9187))
                                        .child("LAYERS & GROUPS"),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(0x8F9187))
                                        .child("Keep one simple track, or add an overlay layer and group clips together."),
                                )
                                .child(icon_label_btn(
                                    "btn-add-overlay-sec",
                                    "icons/plus.svg",
                                    "Add Overlay Layer",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.timeline.add_overlay_section();
                                        this.status_text = "Added overlay layer".into();
                                        cx.notify();
                                    }),
                                ))
                                .when(has_overlays, |el| {
                                    el.child(icon_label_btn(
                                        "btn-single-track",
                                        "icons/trash.svg",
                                        "Remove Overlay",
                                        false,
                                        cx.listener(|this, _, _, cx| {
                                            this.timeline.clear_extra_sections();
                                            this.status_text = "Switched to single track".into();
                                            cx.notify();
                                        }),
                                    ))
                                })
                                .child(icon_label_btn(
                                    "btn-drawer-group",
                                    if active_group.is_some() {
                                        "icons/ungroup.svg"
                                    } else {
                                        "icons/group.svg"
                                    },
                                    if active_group.is_some() {
                                        "Ungroup Selected"
                                    } else {
                                        "Group Clips"
                                    },
                                    active_group.is_some(),
                                    cx.listener(|this, _, _, cx| {
                                        this.do_group_or_ungroup(false, cx)
                                    }),
                                ))
                                .child(
                                    div()
                                        .p_2p5()
                                        .rounded(px(5.))
                                        .bg(rgb(0x22241F))
                                        .text_xs()
                                        .text_color(rgb(0x8F9187))
                                        .child("Shift+Click clips on the timeline to select multiple."),
                                ),
                        }),
                )
            })
    }

    /// Cinema video monitor with Avidemux Frame Telemetry HUD + Pro Transport Deck
    fn render_preview_and_player(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let total = self.timeline.total_duration();
        let playhead = self.timeline.playhead_secs;
        let fps = self.timeline.source_fps;
        let on_kf = self.timeline.is_playhead_on_keyframe();
        let has_keyframes = !self.timeline.keyframes.is_empty();
        let active_frame = self
            .live_render_image
            .clone()
            .or_else(|| self.current_frame_image.clone());
        let has_any_frame = active_frame.is_some();

        let vol_bounds_cell = self.volume_bar_bounds.clone();
        let eff_vol = if self.muted { 0.0 } else { self.volume };

        div()
            .flex_1()
            .h_full()
            .bg(rgb(0x111210))
            .px_4()
            .pt_3()
            .pb_3()
            .flex()
            .flex_col()
            .gap_2p5()
            // 1. Matte Charcoal Cinema Monitor + Quiet Hardware HUD
            .child(
                div()
                    .id("video-preview-stage")
                    .flex_1()
                    .w_full()
                    .rounded(px(6.))
                    .bg(rgb(0x161714))
                    .border_1()
                    .border_color(if self.is_playing {
                        rgb(0x5A6037)
                    } else {
                        rgb(0x2A2D26)
                    })
                    .drag_over::<ExternalPaths>(|style, _, _, _| {
                        style
                            .border_2()
                            .border_color(rgb(0x767E4A))
                            .bg(rgba(0x5A603724))
                    })
                    .on_drop(cx.listener(|this, external: &ExternalPaths, _, cx| {
                        if let Some(first) = external.paths().first() {
                            this.load_video_path(first.clone(), cx);
                        }
                    }))
                    .overflow_hidden()
                    .relative()
                    .flex()
                    .items_center()
                    .justify_center()
                    .when_some(active_frame, |el, ri| {
                        el.child(img(ri).size_full().object_fit(ObjectFit::Contain))
                    })
                    .when(!has_any_frame && self.loaded_media.is_none(), |el| {
                        el.child(
                            div()
                                .flex()
                                .flex_col()
                                .items_center()
                                .gap_3p5()
                                .child(img("skive-logo.svg").size(px(36.)))
                                .child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .items_center()
                                        .gap_1()
                                        .child(
                                            div()
                                                .text_sm()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0xE5E5DF))
                                                .child("Drop a video file to start"),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(0x83867C))
                                                .child("MP4, MOV, MKV, WMV  —  lossless cut & trim"),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap_2p5()
                                        .child(
                                            div()
                                                .id("hero-choose-video")
                                                .px_3p5()
                                                .py_1p5()
                                                .rounded(px(5.))
                                                .bg(rgb(0x5A6037))
                                                .border_1()
                                                .border_color(rgb(0x767E4A))
                                                .cursor_pointer()
                                                .hover(|s| s.bg(rgb(0x6A7142)))
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.prompt_open_video(cx)
                                                }))
                                                .flex()
                                                .items_center()
                                                .gap_1p5()
                                                .child(
                                                    svg()
                                                        .path("icons/folder.svg")
                                                        .size(px(14.))
                                                        .text_color(rgb(0xF3F4EC)),
                                                )
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                                        .text_color(rgb(0xF3F4EC))
                                                        .child("Open Video"),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .id("hero-try-demo")
                                                .px_3p5()
                                                .py_1p5()
                                                .rounded(px(5.))
                                                .bg(rgb(0x22241F))
                                                .border_1()
                                                .border_color(rgb(0x34382F))
                                                .cursor_pointer()
                                                .hover(|s| s.bg(rgb(0x2B2E27)))
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.generate_and_load_demo(cx)
                                                }))
                                                .flex()
                                                .items_center()
                                                .gap_1p5()
                                                .child(
                                                    svg()
                                                        .path("icons/film.svg")
                                                        .size(px(14.))
                                                        .text_color(rgb(0xA4AD70)),
                                                )
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .font_weight(gpui::FontWeight::MEDIUM)
                                                        .text_color(rgb(0xD6D7CF))
                                                        .child("Load 36s Demo"),
                                                ),
                                        ),
                                ),
                        )
                    })
                    .when(!has_any_frame && self.loaded_media.is_some(), |el| {
                        el.child(
                            div()
                                .flex()
                                .flex_col()
                                .items_center()
                                .gap_2()
                                .child(
                                    svg()
                                        .path("icons/film.svg")
                                        .size(px(24.))
                                        .text_color(rgb(0x8E975B)),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(0x8F9187))
                                        .child("Loading frame…"),
                                ),
                        )
                    })
                    // Quiet top-left monitor readout (hardware camera OSD style)
                    .when_some(self.loaded_media.as_ref(), |el, media| {
                        el.child(
                            div()
                                .absolute()
                                .top_2p5()
                                .left_2p5()
                                .px_2()
                                .py_1()
                                .rounded(px(4.))
                                .bg(rgba(0x111210CC))
                                .border_1()
                                .border_color(rgba(0x2F322BCC))
                                .flex()
                                .items_center()
                                .gap_2()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(if on_kf {
                                            rgb(0xC2CA96)
                                        } else if has_keyframes {
                                            rgb(0x8F9187)
                                        } else {
                                            rgb(0xA4AD70)
                                        })
                                        .child(if on_kf {
                                            "KEYFRAME"
                                        } else if has_keyframes {
                                            "FRAME"
                                        } else {
                                            "READY"
                                        }),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::MEDIUM)
                                        .text_color(rgb(0xE5E5DF))
                                        .child(format_timecode(playhead, fps)),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(0x83867C))
                                        .child(format!("{}×{}", media.width, media.height)),
                                ),
                        )
                    })
                    // Quiet top-right Muted indicator
                    .when(self.muted, |el| {
                        el.child(
                            div()
                                .absolute()
                                .top_2p5()
                                .right_2p5()
                                .px_2()
                                .py_1()
                                .rounded(px(4.))
                                .bg(rgba(0x111210CC))
                                .border_1()
                                .border_color(rgba(0xB85A4A88))
                                .flex()
                                .items_center()
                                .gap_1p5()
                                .child(
                                    svg()
                                        .path("icons/volume-mute.svg")
                                        .size(px(13.))
                                        .text_color(rgb(0xC86B5B)),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(0xDF9E93))
                                        .child("Muted"),
                                ),
                        )
                    }),
            )
            // 2. Tactile Matte Transport Bar (Simple by default; Pro reveals frame-step & keyframe jump)
            .child(
                div()
                    .h(px(44.))
                    .w_full()
                    .px_3p5()
                    .rounded(px(6.))
                    .bg(rgb(0x1B1D19))
                    .border_1()
                    .border_color(rgb(0x2A2D26))
                    .flex()
                    .items_center()
                    .justify_between()
                    // Left: Mute / Unmute Icon + Interactive Volume Slider
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2p5()
                            .w(px(184.))
                            .child(icon_only_btn(
                                "btn-mute",
                                if self.muted || self.volume <= 0.01 {
                                    "icons/volume-mute.svg"
                                } else {
                                    "icons/volume-on.svg"
                                },
                                self.muted,
                                cx.listener(|this, _, _, cx| this.toggle_mute(cx)),
                            ))
                            .child(
                                div()
                                    .id("volume-slider")
                                    .w(px(86.))
                                    .h(px(18.))
                                    .cursor_pointer()
                                    .flex()
                                    .items_center()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                            this.dragging_volume = true;
                                            this.set_volume_from_window_x(ev.position.x, cx);
                                        }),
                                    )
                                    .on_mouse_move(cx.listener(
                                        |this, ev: &MouseMoveEvent, _, cx| {
                                            if this.dragging_volume {
                                                this.set_volume_from_window_x(ev.position.x, cx);
                                            }
                                        },
                                    ))
                                    .on_mouse_up(
                                        MouseButton::Left,
                                        cx.listener(|this, _: &MouseUpEvent, _, _| {
                                            this.dragging_volume = false;
                                        }),
                                    )
                                    .child(
                                        canvas(
                                            move |bounds, _, _| {
                                                vol_bounds_cell.set(bounds);
                                            },
                                            move |bounds, _, window, _| {
                                                let track_y =
                                                    bounds.origin.y + bounds.size.height * 0.5 - px(2.);
                                                window.paint_quad(quad(
                                                    Bounds {
                                                        origin: point(bounds.origin.x, track_y),
                                                        size: size(bounds.size.width, px(4.)),
                                                    },
                                                    px(2.),
                                                    rgb(0x2F322B),
                                                    px(0.),
                                                    gpui::transparent_black(),
                                                    Default::default(),
                                                ));
                                                let fill_w = bounds.size.width * eff_vol;
                                                if f32::from(fill_w) > 1.0 {
                                                    window.paint_quad(quad(
                                                        Bounds {
                                                            origin: point(bounds.origin.x, track_y),
                                                            size: size(fill_w, px(4.)),
                                                        },
                                                        px(2.),
                                                        rgb(0x6D7545),
                                                        px(0.),
                                                        gpui::transparent_black(),
                                                        Default::default(),
                                                    ));
                                                }
                                                let knob_x = (bounds.origin.x + fill_w - px(4.5))
                                                    .max(bounds.origin.x);
                                                window.paint_quad(quad(
                                                    Bounds {
                                                        origin: point(
                                                            knob_x,
                                                            bounds.origin.y
                                                                + bounds.size.height * 0.5
                                                                - px(4.5),
                                                        ),
                                                        size: size(px(9.), px(9.)),
                                                    },
                                                    px(4.5),
                                                    rgb(0xE5E5DF),
                                                    px(0.),
                                                    gpui::transparent_black(),
                                                    Default::default(),
                                                ));
                                            },
                                        )
                                        .size_full(),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x8F9187))
                                    .child(format!("{}%", (eff_vol * 100.0).round() as u32)),
                            ),
                    )
                    // Center: Full Precision Transport Controls (always visible)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1p5()
                            .child(compact_transport_btn(
                                "btn-prev-kf",
                                "Prev Cut",
                                false,
                                cx.listener(|this, _, _, cx| this.jump_keyframe(false, cx)),
                            ))
                            .child(compact_transport_btn(
                                "btn-step-back",
                                "-1f",
                                false,
                                cx.listener(|this, _, _, cx| this.step_frames(-1, cx)),
                            ))
                            .child(skip_pill_btn(
                                "btn-back-10",
                                "icons/rewind.svg",
                                "10s",
                                true,
                                cx.listener(|this, _, _, cx| this.skip_seconds(-10.0, cx)),
                            ))
                            .child(
                                div()
                                    .id("btn-play-main")
                                    .w(px(40.))
                                    .h(px(30.))
                                    .rounded(px(5.))
                                    .bg(rgb(0x5A6037))
                                    .border_1()
                                    .border_color(rgb(0x767E4A))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(rgb(0x6A7142)))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .on_click(
                                        cx.listener(|this, _, _, cx| this.toggle_playback(cx)),
                                    )
                                    .child(
                                        svg()
                                            .path(if self.is_playing {
                                                "icons/pause.svg"
                                            } else {
                                                "icons/play.svg"
                                            })
                                            .size(px(14.))
                                            .text_color(rgb(0xF3F4EC)),
                                    ),
                            )
                            .child(skip_pill_btn(
                                "btn-fwd-10",
                                "icons/forward.svg",
                                "10s",
                                false,
                                cx.listener(|this, _, _, cx| this.skip_seconds(10.0, cx)),
                            ))
                            .child(compact_transport_btn(
                                "btn-step-fwd",
                                "+1f",
                                false,
                                cx.listener(|this, _, _, cx| this.step_frames(1, cx)),
                            ))
                            .child(compact_transport_btn(
                                "btn-next-kf",
                                "Next Cut",
                                false,
                                cx.listener(|this, _, _, cx| this.jump_keyframe(true, cx)),
                            )),
                    )
                    // Right: Frame-Accurate Timecode + Speed
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_end()
                            .gap_2()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(rgb(0xE5E5DF))
                                    .child(format!(
                                        "{} / {}",
                                        format_timecode(playhead, fps),
                                        format_clock(total)
                                    )),
                            )
                            .child(
                                div()
                                    .id("btn-speed")
                                    .px_2()
                                    .py(px(3.))
                                    .rounded(px(4.))
                                    .bg(rgb(0x242621))
                                    .border_1()
                                    .border_color(rgb(0x34382F))
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(rgb(0xC9A45C))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(rgb(0x2D3029)))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.playback_rate = if this.playback_rate < 0.9 {
                                            1.0
                                        } else if this.playback_rate < 1.4 {
                                            1.5
                                        } else if this.playback_rate < 1.9 {
                                            2.0
                                        } else {
                                            0.5
                                        };
                                        if this.is_playing {
                                            this.sync_audio_playback();
                                            this.sync_video_stream();
                                        }
                                        cx.notify();
                                    }))
                                    .child(format!("{}x", self.playback_rate)),
                            ),
                    ),
            )
    }

    fn render_timeline_area(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let clips = self.timeline.clips.clone();
        let overlays = self.timeline.overlays.clone();
        let selected_ids = self.timeline.selected_ids.clone();
        let active_group = self.timeline.active_selection_group();
        let can_undo = self.timeline.can_undo();
        let total_dur = self.timeline.total_duration();
        let view_start = self.timeline.view_start_secs;
        let vis_dur = self.timeline.visible_duration();
        let zoom_level = self.timeline.zoom;
        let playhead = self.timeline.playhead_secs;
        let hover_t = self.hover_timeline_secs;
        let snap_guide_t = self.active_snap_secs;
        let snap_enabled = self.timeline.snap_enabled;
        let tl_keyframes = self.timeline.timeline_keyframes();
        let strip_thumbs = self.thumbnail_strip.snapshot();
        let drag_from = self.dragging_clip_idx;
        let drag_to = self.drag_hover_target_idx;
        let bounds_cell = self.timeline_bounds.clone();
        let has_overlays = !overlays.is_empty();
        let in_pt = self.timeline.in_point;
        let out_pt = self.timeline.out_point;
        let has_ab_range =
            !self.timeline.is_empty() && (in_pt > 0.05 || out_pt < total_dur - 0.05);

        div()
            .h(px(230.))
            .w_full()
            .bg(rgb(0x171815))
            .border_t_1()
            .border_color(rgb(0x2A2D26))
            .flex()
            .flex_col()
            // 1. Matte Timeline Action Strip (Split, A-B Trim, Delete, Undo, Magnet, Zoom)
            .child(
                div()
                    .h(px(40.))
                    .w_full()
                    .px_4()
                    .border_b_1()
                    .border_color(rgb(0x252822))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1p5()
                            .child(icon_label_btn(
                                "tl-split",
                                "icons/scissors.svg",
                                "Split Here",
                                true,
                                cx.listener(|this, _, _, cx| this.do_split(cx)),
                            ))
                            .child(compact_transport_btn(
                                "tl-mark-a",
                                "[ Start",
                                in_pt > 0.05,
                                cx.listener(|this, _, _, cx| this.set_trim_start(cx)),
                            ))
                            .child(compact_transport_btn(
                                "tl-mark-b",
                                "End ]",
                                !self.timeline.is_empty() && out_pt < total_dur - 0.05,
                                cx.listener(|this, _, _, cx| this.set_trim_end(cx)),
                            ))
                            .when(has_ab_range, |row| {
                                row.child(compact_transport_btn(
                                    "tl-keep-ab",
                                    "Keep A–B",
                                    true,
                                    cx.listener(|this, _, _, cx| this.apply_trim_ab(cx)),
                                ))
                            })
                            .child(icon_label_btn(
                                "tl-delete",
                                "icons/trash.svg",
                                "Remove",
                                false,
                                cx.listener(|this, _, _, cx| {
                                    if this.timeline.ripple_delete_selected() {
                                        this.on_timeline_edited(cx);
                                        this.status_text = "Removed selected clip".into();
                                        cx.notify();
                                    }
                                }),
                            ))
                            .when(can_undo, |el| {
                                el.child(icon_only_btn(
                                    "tl-undo",
                                    "icons/undo.svg",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        if this.timeline.undo() {
                                            this.on_timeline_edited(cx);
                                            cx.notify();
                                        }
                                    }),
                                ))
                            })
                            .child(icon_label_btn(
                                "tl-group",
                                if active_group.is_some() {
                                    "icons/ungroup.svg"
                                } else {
                                    "icons/group.svg"
                                },
                                if active_group.is_some() {
                                    "Ungroup"
                                } else {
                                    "Group"
                                },
                                active_group.is_some(),
                                cx.listener(|this, _, _, cx| {
                                    this.do_group_or_ungroup(false, cx)
                                }),
                            ))
                            .child(icon_label_btn(
                                "tl-add-section",
                                "icons/plus.svg",
                                "Layer",
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.timeline.add_overlay_section();
                                    this.status_text = "Added overlay layer".into();
                                    cx.notify();
                                }),
                            ))
                            .child(compact_transport_btn(
                                "tl-snap-toggle",
                                if snap_enabled { "Magnet ON" } else { "Magnet OFF" },
                                snap_enabled,
                                cx.listener(|this, _, _, cx| {
                                    this.timeline.snap_enabled = !this.timeline.snap_enabled;
                                    this.status_text = if this.timeline.snap_enabled {
                                        "Magnet ON — snaps to clean cut points & clip edges".into()
                                    } else {
                                        "Magnet OFF — free scrubbing".into()
                                    };
                                    cx.notify();
                                }),
                            )),
                    )
                    // Right: Status + Timeline Zoom Controls (- | 1.0x | +)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_3()
                            .child(
                                div()
                                    .max_w(px(340.))
                                    .text_xs()
                                    .text_color(rgb(0x9CA3AF))
                                    .truncate()
                                    .child(self.status_text.clone()),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_1p5()
                                    .child(icon_only_btn(
                                        "tl-zoom-out",
                                        "icons/zoom-out.svg",
                                        false,
                                        cx.listener(|this, _, _, cx| {
                                            this.timeline.zoom_by(1.0 / 1.4);
                                            this.status_text =
                                                format!("Timeline zoom: {:.1}x", this.timeline.zoom)
                                                    .into();
                                            cx.notify();
                                        }),
                                    ))
                                    .child(
                                        div()
                                            .id("tl-zoom-reset")
                                            .px_2()
                                            .py(px(4.))
                                            .rounded(px(4.))
                                            .bg(rgb(0x22241F))
                                            .border_1()
                                            .border_color(rgb(0x32352D))
                                            .text_xs()
                                            .text_color(if zoom_level > 1.05 {
                                                rgb(0xC9A45C)
                                            } else {
                                                rgb(0x8F9187)
                                            })
                                            .cursor_pointer()
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.timeline.zoom_reset();
                                                this.status_text = "Timeline zoom: Fit (1.0x)".into();
                                                cx.notify();
                                            }))
                                            .child(format!("{:.1}x", zoom_level)),
                                    )
                                    .child(icon_only_btn(
                                        "tl-zoom-in",
                                        "icons/zoom-in.svg",
                                        zoom_level > 1.05,
                                        cx.listener(|this, _, _, cx| {
                                            this.timeline.zoom_by(1.4);
                                            this.status_text =
                                                format!("Timeline zoom: {:.1}x", this.timeline.zoom)
                                                    .into();
                                            cx.notify();
                                        }),
                                    )),
                            ),
                    ),
            )
            // 2. Empty GPUI Dropzone OR Clipchamp Track Gutter + Ruler + 120Hz Filmstrip/Waveform GPU Canvas
            .child(if self.timeline.is_empty() {
                div()
                    .flex_1()
                    .w_full()
                    .px_4()
                    .py_3()
                    .child(
                        div()
                            .id("timeline-empty-dropzone")
                            .size_full()
                            .rounded(px(6.))
                            .bg(rgb(0x131411))
                            .border_1()
                            .border_dashed()
                            .border_color(rgb(0x30332C))
                            .cursor_pointer()
                            .hover(|s| s.border_color(rgb(0x767E4A)).bg(rgb(0x191B16)))
                            .drag_over::<ExternalPaths>(|style, _, _, _| {
                                style
                                    .border_color(rgb(0x767E4A))
                                    .bg(rgba(0x5A603722))
                            })
                            .on_drop(cx.listener(|this, external: &ExternalPaths, _, cx| {
                                if let Some(first) = external.paths().first() {
                                    this.load_video_path(first.clone(), cx);
                                }
                            }))
                            .on_click(cx.listener(|this, _, _, cx| this.prompt_open_video(cx)))
                            .flex()
                            .flex_col()
                            .items_center()
                            .justify_center()
                            .gap_1p5()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(rgb(0xC7C9C0))
                                    .child("Drop video clip here or click to open"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x7B7E74))
                                    .child("Timeline ready"),
                            ),
                    )
                    .into_any_element()
            } else {
                let time_labels = self.timeline.ruler_time_labels(9);
                div()
                    .flex_1()
                    .w_full()
                    .px_4()
                    .pt_1p5()
                    .pb_2p5()
                    .flex()
                    .flex_row()
                    .gap_2()
                    // Friendly Track Header Gutter (plain English, zero jargon)
                    .child(
                        div()
                            .w(px(58.))
                            .h_full()
                            .pt(px(20.))
                            .flex()
                            .flex_col()
                            .gap_1p5()
                            .when(has_overlays, |col| {
                                col.child(
                                    div()
                                        .h(px(24.))
                                        .rounded(px(4.))
                                        .bg(rgb(0x20221D))
                                        .border_1()
                                        .border_color(rgb(0x2E312A))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::MEDIUM)
                                        .text_color(rgb(0xA4AD70))
                                        .child("Layer"),
                                )
                            })
                            .child(
                                div()
                                    .flex_1()
                                    .rounded(px(5.))
                                    .bg(rgb(0x20221D))
                                    .border_1()
                                    .border_color(rgb(0x2E312A))
                                    .flex()
                                    .flex_col()
                                    .items_center()
                                    .justify_center()
                                    .gap_0p5()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(0xD4DBB2))
                                            .child("Video"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(0x83867C))
                                            .child("Audio"),
                                    ),
                            ),
                    )
                    // Right: Adaptive Ruler + 120Hz Filmstrip/Keyframe/Waveform GPU Canvas
                    .child(
                        div()
                            .flex_1()
                            .h_full()
                            .flex()
                            .flex_col()
                            .gap_1()
                            // Adaptive Seconds / Minutes Ruler Labels
                            .child(
                                div()
                                    .h(px(16.))
                                    .w_full()
                                    .px_1()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .children(time_labels.into_iter().map(|lbl| {
                                        div()
                                            .text_xs()
                                            .text_color(rgb(0x7C8496))
                                            .child(lbl)
                                    })),
                            )
                            .child(
                                div()
                                    .id("timeline-canvas-wrap")
                                    .flex_1()
                                    .w_full()
                                    .cursor_pointer()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                            this.handle_timeline_mouse_down(ev, cx);
                                        }),
                                    )
                                    .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _, cx| {
                                        this.handle_timeline_mouse_move(ev, cx);
                                    }))
                                    .on_mouse_up(
                                        MouseButton::Left,
                                        cx.listener(|this, _: &MouseUpEvent, _, cx| {
                                            this.handle_timeline_mouse_up(cx);
                                        }),
                                    )
                                    .on_scroll_wheel(cx.listener(|this, ev: &ScrollWheelEvent, _, cx| {
                                        this.handle_timeline_scroll(ev, cx);
                                    }))
                                    .child(
                                        canvas(
                                            move |bounds, _, _| {
                                                bounds_cell.set(bounds);
                                            },
                                            move |bounds, _, window, _| {
                                                let ox = bounds.origin.x;
                                                let oy = bounds.origin.y;
                                                let w = bounds.size.width;
                                                let h = bounds.size.height;

                                                window.paint_quad(quad(
                                                    bounds,
                                                    px(6.),
                                                    rgb(0x121310),
                                                    px(1.),
                                                    rgb(0x2A2D26),
                                                    Default::default(),
                                                ));

                                                let t_to_frac = |t: f64| -> f32 {
                                                    ((t - view_start) / vis_dur) as f32
                                                };

                                                // Avidemux A-B Selection Highlight Band (Warm Olive)
                                                if has_ab_range {
                                                    let af = t_to_frac(in_pt).clamp(0.0, 1.0);
                                                    let bf = t_to_frac(out_pt).clamp(af, 1.0);
                                                    if bf > af + 0.002 {
                                                        window.paint_quad(fill(
                                                            Bounds {
                                                                origin: point(ox + w * af, oy),
                                                                size: size(w * (bf - af), h),
                                                            },
                                                            rgba(0x5A60372A),
                                                        ));
                                                        window.paint_quad(fill(
                                                            Bounds {
                                                                origin: point(ox + w * af, oy),
                                                                size: size(px(2.), h),
                                                            },
                                                            rgb(0x8E975B),
                                                        ));
                                                        window.paint_quad(fill(
                                                            Bounds {
                                                                origin: point(ox + w * bf - px(2.), oy),
                                                                size: size(px(2.), h),
                                                            },
                                                            rgb(0x8E975B),
                                                        ));
                                                    }
                                                }

                                                // Ruler Tick Bar (top 20px)
                                                let ruler_h = px(20.);
                                                window.paint_quad(fill(
                                                    Bounds {
                                                        origin: point(ox, oy + ruler_h),
                                                        size: size(w, px(1.)),
                                                    },
                                                    rgb(0x262923),
                                                ));
                                                let ticks = (36.0 * zoom_level.sqrt()).round() as usize;
                                                let ticks = ticks.clamp(36, 96);
                                                for i in 0..=ticks {
                                                    let frac = (i as f32) / (ticks as f32);
                                                    let tx = ox + w * frac;
                                                    let major = i % 4 == 0;
                                                    let th = if major { px(9.) } else { px(4.) };
                                                    window.paint_quad(fill(
                                                        Bounds {
                                                            origin: point(tx, oy + ruler_h - th),
                                                            size: size(px(1.), th),
                                                        },
                                                        if major { rgb(0x63665E) } else { rgb(0x2D3029) },
                                                    ));
                                                }

                                                // Avidemux Keyframe Markers along the ruler (soft olive ticks)
                                                if !tl_keyframes.is_empty() {
                                                    let mut last_kf_px = f32::NEG_INFINITY;
                                                    for &kf in &tl_keyframes {
                                                        let f = t_to_frac(kf);
                                                        if !(0.0..=1.0).contains(&f) {
                                                            continue;
                                                        }
                                                        let kpx = f32::from(w) * f;
                                                        if kpx - last_kf_px < 8.0 {
                                                            continue;
                                                        }
                                                        last_kf_px = kpx;
                                                        window.paint_quad(quad(
                                                            Bounds {
                                                                origin: point(
                                                                    ox + px(kpx - 1.5),
                                                                    oy + px(3.),
                                                                ),
                                                                size: size(px(3.), px(5.)),
                                                            },
                                                            px(1.),
                                                            rgb(0x9BA468),
                                                            px(0.),
                                                            gpui::transparent_black(),
                                                            Default::default(),
                                                        ));
                                                    }
                                                }

                                                let has_ov = !overlays.is_empty();
                                                let main_top = if has_ov { oy + px(56.) } else { oy + px(28.) };
                                                let main_h = if has_ov {
                                                    (h - px(68.)).max(px(42.))
                                                } else {
                                                    (h - px(40.)).max(px(62.))
                                                };

                                                // Optional Secondary Overlay Section Track
                                                if has_ov {
                                                    let ov_top = oy + px(26.);
                                                    let ov_h = px(22.);
                                                    for ov in &overlays {
                                                        let sf = t_to_frac(ov.start_secs).clamp(0.0, 1.0);
                                                        let ef = t_to_frac(ov.end_secs).clamp(0.0, 1.0);
                                                        if ef <= sf + 0.002 {
                                                            continue;
                                                        }
                                                        let bx = ox + w * sf;
                                                        let bw = (w * (ef - sf)).max(px(10.));
                                                        let mut bg_c = rgb(ov.accent_rgb);
                                                        bg_c.a = 0.28;
                                                        window.paint_quad(quad(
                                                            Bounds {
                                                                origin: point(bx, ov_top),
                                                                size: size(bw, ov_h),
                                                            },
                                                            px(5.),
                                                            bg_c,
                                                            px(1.5),
                                                            if ov.group_id.is_some() {
                                                                rgb(0x9BA468)
                                                            } else {
                                                                rgb(ov.accent_rgb)
                                                            },
                                                            Default::default(),
                                                        ));
                                                    }
                                                }

                                                // Main Video Section Clips (Clipchamp Filmstrip + RMS Waveform)
                                                let mut acc_t = 0.0;
                                                let mut group_spans: Vec<(u32, Pixels, Pixels)> = Vec::new();
                                                let mut drop_indicator_x: Option<Pixels> = None;

                                                for (idx, clip) in clips.iter().enumerate() {
                                                    let dur = clip.duration();
                                                    let clip_t0 = acc_t;
                                                    let clip_t1 = acc_t + dur;
                                                    acc_t = clip_t1;

                                                    let sf_raw = t_to_frac(clip_t0);
                                                    let ef_raw = t_to_frac(clip_t1);
                                                    if ef_raw <= 0.0 || sf_raw >= 1.0 {
                                                        continue;
                                                    }
                                                    let sf = sf_raw.clamp(0.0, 1.0);
                                                    let ef = ef_raw.clamp(0.0, 1.0);

                                                    let cx_start = ox + w * sf + px(2.);
                                                    let cw = (w * (ef - sf) - px(4.)).max(px(6.));
                                                    let is_sel = selected_ids.contains(&clip.id);
                                                    let is_dragged =
                                                        drag_from == Some(idx) && drag_to.is_some();

                                                    if drag_to == Some(idx) && drag_from != Some(idx) {
                                                        drop_indicator_x = Some(cx_start - px(2.));
                                                    }

                                                    if let Some(gid) = clip.group_id {
                                                        if let Some(last) = group_spans
                                                            .iter_mut()
                                                            .find(|(g, _, _)| *g == gid)
                                                        {
                                                            last.2 = cx_start + cw;
                                                        } else {
                                                            group_spans.push((gid, cx_start, cx_start + cw));
                                                        }
                                                    }

                                                    // 1. Base clip card
                                                    let mut fill_col = rgb(clip.accent_rgb);
                                                    fill_col.a = if is_dragged {
                                                        0.40
                                                    } else if is_sel {
                                                        0.20
                                                    } else {
                                                        0.11
                                                    };
                                                    window.paint_quad(quad(
                                                        Bounds {
                                                            origin: point(cx_start, main_top),
                                                            size: size(cw, main_h),
                                                        },
                                                        px(7.),
                                                        fill_col,
                                                        px(0.),
                                                        gpui::transparent_black(),
                                                        Default::default(),
                                                    ));

                                                    // 2. Clipchamp Filmstrip Thumbnail Tiles inside upper 56% of clip
                                                    let clip_w_f = f32::from(cw);
                                                    let strip_h = (main_h * 0.56).max(px(22.));
                                                    if !strip_thumbs.is_empty() && clip_w_f > 28.0 {
                                                        let tile_w = (f32::from(strip_h) * (16.0 / 9.0))
                                                            .clamp(42.0, 96.0);
                                                        let n_tiles = ((clip_w_f - 4.0) / tile_w)
                                                            .ceil()
                                                            .clamp(1.0, 16.0)
                                                            as usize;
                                                        let actual_tile_w = (clip_w_f - 4.0) / (n_tiles as f32);
                                                        let span_raw = (ef_raw - sf_raw).max(1e-5);
                                                        for t_i in 0..n_tiles {
                                                            let frac_in_vis = (t_i as f32 + 0.5) / (n_tiles as f32);
                                                            let vis_pos = sf + frac_in_vis * (ef - sf);
                                                            let clip_frac = ((vis_pos - sf_raw) / span_raw)
                                                                .clamp(0.0, 1.0) as f64;
                                                            let src_t = clip.source_start + clip_frac * dur;

                                                            let idx_th = strip_thumbs
                                                                .partition_point(|(ts, _)| *ts < src_t);
                                                            let chosen = if idx_th == 0 {
                                                                &strip_thumbs[0].1
                                                            } else if idx_th >= strip_thumbs.len() {
                                                                &strip_thumbs[strip_thumbs.len() - 1].1
                                                            } else if (src_t - strip_thumbs[idx_th - 1].0).abs()
                                                                <= (strip_thumbs[idx_th].0 - src_t).abs()
                                                            {
                                                                &strip_thumbs[idx_th - 1].1
                                                            } else {
                                                                &strip_thumbs[idx_th].1
                                                            };

                                                            let tx = cx_start + px(2.0 + t_i as f32 * actual_tile_w);
                                                            let tw = px((actual_tile_w - 1.0).max(2.0));
                                                            let _ = window.paint_image(
                                                                Bounds {
                                                                    origin: point(tx, main_top + px(2.)),
                                                                    size: size(tw, strip_h - px(2.)),
                                                                },
                                                                Corners::all(px(3.)),
                                                                chosen.clone(),
                                                                0,
                                                                false,
                                                            );
                                                        }
                                                        window.paint_quad(fill(
                                                            Bounds {
                                                                origin: point(cx_start + px(2.), main_top + px(2.)),
                                                                size: size(cw - px(4.), strip_h - px(2.)),
                                                            },
                                                            rgba(0x090B1048),
                                                        ));
                                                    }

                                                    // 3. Precision RMS Audio Waveform in lower band
                                                    let n_peaks = clip.peaks.len().max(1);
                                                    let avail_w = f32::from(cw) - 10.0;
                                                    if avail_w > 8.0 {
                                                        let span_raw = (ef_raw - sf_raw).max(1e-5);
                                                        let vis_p0 = ((sf - sf_raw) / span_raw).clamp(0.0, 1.0);
                                                        let vis_p1 = ((ef - sf_raw) / span_raw).clamp(vis_p0, 1.0);
                                                        let p_start =
                                                            ((vis_p0 * n_peaks as f32).floor() as usize)
                                                                .min(n_peaks.saturating_sub(1));
                                                        let p_end =
                                                            ((vis_p1 * n_peaks as f32).ceil() as usize)
                                                                .clamp(p_start + 1, n_peaks);
                                                        let vis_peaks = p_end - p_start;

                                                        let step_px =
                                                            (avail_w / (vis_peaks as f32)).max(3.0);
                                                        let bars = ((avail_w / step_px).floor() as usize)
                                                            .clamp(1, vis_peaks);
                                                        let has_strip = !strip_thumbs.is_empty();
                                                        let mid_y = if has_strip {
                                                            main_top + main_h * 0.78
                                                        } else {
                                                            main_top + main_h * 0.55
                                                        };
                                                        let max_amp = if has_strip {
                                                            main_h * 0.34
                                                        } else {
                                                            main_h * 0.64
                                                        };
                                                        let mut w_col = rgb(clip.accent_rgb);
                                                        w_col.a = if is_sel { 0.92 } else { 0.58 };

                                                        for b in 0..bars {
                                                            let idx_p = p_start + (b * vis_peaks) / bars;
                                                            let amp = clip.peaks[idx_p];
                                                            let bh = (max_amp * amp).max(px(2.));
                                                            let bx = cx_start
                                                                + px(5.0 + (b as f32) * step_px);
                                                            window.paint_quad(fill(
                                                                Bounds {
                                                                    origin: point(bx, mid_y - bh * 0.5),
                                                                    size: size(px(1.8), bh),
                                                                },
                                                                w_col,
                                                            ));
                                                        }
                                                    }

                                                    // 4. Crisp outer clip selection border (painted over filmstrip)
                                                    let border_col = if is_dragged {
                                                        rgb(0xFFFFFF)
                                                    } else if is_sel {
                                                        rgb(clip.accent_rgb)
                                                    } else {
                                                        rgb(0x2B3245)
                                                    };
                                                    window.paint_quad(quad(
                                                        Bounds {
                                                            origin: point(cx_start, main_top),
                                                            size: size(cw, main_h),
                                                        },
                                                        px(7.),
                                                        gpui::transparent_black(),
                                                        px(if is_sel || is_dragged { 2.0 } else { 1.0 }),
                                                        border_col,
                                                        Default::default(),
                                                    ));
                                                }

                                                // Group bracket highlights
                                                for (_gid, gx_start, gx_end) in group_spans {
                                                    let gw = (gx_end - gx_start).max(px(8.));
                                                    window.paint_quad(quad(
                                                        Bounds {
                                                            origin: point(gx_start, main_top - px(6.)),
                                                            size: size(gw, px(4.)),
                                                        },
                                                        px(2.),
                                                        rgb(0x9BA468),
                                                        px(0.),
                                                        gpui::transparent_black(),
                                                        Default::default(),
                                                    ));
                                                }

                                                if let Some(dx) = drop_indicator_x {
                                                    window.paint_quad(fill(
                                                        Bounds {
                                                            origin: point(dx, main_top - px(4.)),
                                                            size: size(px(3.5), main_h + px(8.)),
                                                        },
                                                        rgb(0xFFFFFF),
                                                    ));
                                                }

                                                // Clipchamp Hover Ghost Scrubber Line
                                                if let Some(ht) = hover_t {
                                                    let hf = t_to_frac(ht);
                                                    if (0.0..=1.0).contains(&hf) {
                                                        let hx = ox + w * hf;
                                                        window.paint_quad(fill(
                                                            Bounds {
                                                                origin: point(hx, oy),
                                                                size: size(px(1.), h),
                                                            },
                                                            rgba(0xFFFFFF44),
                                                        ));
                                                    }
                                                }

                                                // Magnetic Snap Guide Beam (Soft Olive-Gold)
                                                if let Some(st) = snap_guide_t {
                                                    let sf_snap = t_to_frac(st);
                                                    if (0.0..=1.0).contains(&sf_snap) {
                                                        let sx = ox + w * sf_snap;
                                                        window.paint_quad(fill(
                                                            Bounds {
                                                                origin: point(sx - px(1.), oy),
                                                                size: size(px(2.), h),
                                                            },
                                                            rgb(0x9BA468),
                                                        ));
                                                    }
                                                }

                                                if zoom_level > 1.02 && total_dur > 0.0 {
                                                    let sb_left =
                                                        (view_start / total_dur).clamp(0.0, 1.0) as f32;
                                                    let sb_width =
                                                        (vis_dur / total_dur).clamp(0.04, 1.0) as f32;
                                                    window.paint_quad(quad(
                                                        Bounds {
                                                            origin: point(
                                                                ox + w * sb_left,
                                                                oy + h - px(6.),
                                                            ),
                                                            size: size(w * sb_width, px(4.)),
                                                        },
                                                        px(2.),
                                                        rgb(0x474B41),
                                                        px(0.),
                                                        gpui::transparent_black(),
                                                        Default::default(),
                                                    ));
                                                }

                                                // Brushed Brass Playhead Beam + Hardware Cap
                                                let ph_frac = t_to_frac(playhead);
                                                if (-0.01..=1.01).contains(&ph_frac) {
                                                    let ph_x = ox + w * ph_frac.clamp(0.0, 1.0);
                                                    window.paint_quad(fill(
                                                        Bounds {
                                                            origin: point(ph_x - px(1.), oy),
                                                            size: size(px(2.), h),
                                                        },
                                                        rgb(0xC9A45C),
                                                    ));
                                                    window.paint_quad(quad(
                                                        Bounds {
                                                            origin: point(ph_x - px(5.), oy),
                                                            size: size(px(10.), px(9.)),
                                                        },
                                                        px(2.),
                                                        rgb(0xC9A45C),
                                                        px(1.),
                                                        rgb(0xE2C483),
                                                        Default::default(),
                                                    ));
                                                }
                                            },
                                        )
                                        .size_full(),
                                    ),
                            ),
                    )
                    .into_any_element()
            })
    }
}

fn icon_only_btn(
    id: &'static str,
    icon_path: &'static str,
    active: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .w(px(28.))
        .h(px(28.))
        .rounded(px(4.))
        .cursor_pointer()
        .bg(if active {
            rgba(0x5A603744)
        } else {
            rgb(0x22241F)
        })
        .border_1()
        .border_color(if active {
            rgb(0x767E4A)
        } else {
            rgb(0x30332C)
        })
        .hover(|s| s.bg(rgb(0x2B2E27)))
        .flex()
        .items_center()
        .justify_center()
        .on_click(on_click)
        .child(svg().path(icon_path).size(px(14.)).text_color(if active {
            rgb(0xD4DBB2)
        } else {
            rgb(0xC7C9C0)
        }))
}

fn icon_label_btn(
    id: &'static str,
    icon_path: &'static str,
    label: &'static str,
    accent: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .px_2p5()
        .py_1()
        .rounded(px(4.))
        .cursor_pointer()
        .bg(if accent {
            rgba(0x5A603744)
        } else {
            rgb(0x22241F)
        })
        .border_1()
        .border_color(if accent {
            rgb(0x767E4A)
        } else {
            rgb(0x30332C)
        })
        .hover(|s| s.bg(rgb(0x2B2E27)))
        .flex()
        .items_center()
        .gap_1p5()
        .on_click(on_click)
        .child(svg().path(icon_path).size(px(13.)).text_color(if accent {
            rgb(0xD4DBB2)
        } else {
            rgb(0xC7C9C0)
        }))
        .child(
            div()
                .text_xs()
                .font_weight(gpui::FontWeight::MEDIUM)
                .text_color(if accent {
                    rgb(0xF3F4EC)
                } else {
                    rgb(0xD6D7CF)
                })
                .child(label),
        )
}

fn compact_transport_btn(
    id: &'static str,
    label: &'static str,
    active: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .px_2()
        .h(px(26.))
        .rounded(px(4.))
        .cursor_pointer()
        .bg(if active {
            rgba(0x5A603748)
        } else {
            rgb(0x22241F)
        })
        .border_1()
        .border_color(if active {
            rgb(0x767E4A)
        } else {
            rgb(0x30332C)
        })
        .hover(|s| s.bg(rgb(0x2B2E27)))
        .flex()
        .items_center()
        .justify_center()
        .on_click(on_click)
        .child(
            div()
                .text_xs()
                .font_weight(gpui::FontWeight::MEDIUM)
                .text_color(if active {
                    rgb(0xD4DBB2)
                } else {
                    rgb(0xC7C9C0)
                })
                .child(label),
        )
}

fn skip_pill_btn(
    id: &'static str,
    icon_path: &'static str,
    label: &'static str,
    icon_first: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .px_2()
        .h(px(28.))
        .rounded(px(4.))
        .bg(rgb(0x242621))
        .border_1()
        .border_color(rgb(0x32352D))
        .cursor_pointer()
        .hover(|s| s.bg(rgb(0x2D3029)))
        .flex()
        .items_center()
        .gap_1()
        .on_click(on_click)
        .when(icon_first, |el| {
            el.child(
                svg()
                    .path(icon_path)
                    .size(px(12.))
                    .text_color(rgb(0xC7C9C0)),
            )
            .child(div().text_xs().text_color(rgb(0xE5E5DF)).child(label))
        })
        .when(!icon_first, |el| {
            el.child(div().text_xs().text_color(rgb(0xE5E5DF)).child(label))
                .child(
                    svg()
                        .path(icon_path)
                        .size(px(12.))
                        .text_color(rgb(0xC7C9C0)),
                )
        })
}

fn rail_tab_btn(
    id: &'static str,
    icon_path: &'static str,
    active: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .w(px(32.))
        .h(px(32.))
        .rounded(px(5.))
        .cursor_pointer()
        .bg(if active {
            rgba(0x5A603744)
        } else {
            gpui::transparent_black().into()
        })
        .hover(|s| s.bg(rgb(0x22241F)))
        .flex()
        .items_center()
        .justify_center()
        .on_click(on_click)
        .child(svg().path(icon_path).size(px(16.)).text_color(if active {
            rgb(0xD4DBB2)
        } else {
            rgb(0x83867C)
        }))
}

impl SkiveEditor {
    fn mode_tab_btn(
        &self,
        id: &'static str,
        label: &str,
        mode: WorkspaceMode,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let active = self.workspace_mode == mode;
        let label_owned = label.to_string();
        div()
            .id(id)
            .px_2p5()
            .py_1()
            .rounded(px(4.))
            .cursor_pointer()
            .bg(if active { rgb(0x5A6037) } else { rgb(0x111210) })
            .hover(|s| s.bg(if active { rgb(0x686F40) } else { rgb(0x21231E) }))
            .text_xs()
            .font_weight(if active {
                gpui::FontWeight::SEMIBOLD
            } else {
                gpui::FontWeight::MEDIUM
            })
            .text_color(if active { rgb(0xF3F4EC) } else { rgb(0x9FA398) })
            .on_click(cx.listener(move |this, _, _, cx| {
                this.workspace_mode = mode;
                if mode == WorkspaceMode::Clips {
                    this.refresh_saved_clips();
                } else if mode == WorkspaceMode::Capture {
                    this.capture_telemetry = this.capture.telemetry();
                }
                cx.notify();
            }))
            .child(label_owned)
    }

    fn render_capture_workspace(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let cfg = &self.capture.config;
        let tel = &self.capture_telemetry;
        let replay_active =
            self.capture.is_running() && tel.state == CaptureSessionState::ReplayActive;
        let rec_active = self.capture.is_running() && tel.state == CaptureSessionState::Recording;
        let est_ram = cfg.estimated_ram_mb();

        let quick_label = if cfg.replay.quick_clip_secs == 0 {
            format!("Full ({}s)", cfg.replay.duration_secs)
        } else {
            format!("Last {}s", cfg.replay.quick_clip_secs)
        };

        div()
            .flex_1()
            .w_full()
            .min_h_0()
            .flex()
            .flex_col()
            .bg(rgb(0x111210))
            // Main 3-column Capture Studio Deck
            .child(
                div()
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .p_3()
                    .gap_3()
                    .flex()
                    .flex_row()
                    // LEFT: Video & Encoder Settings (OBS Output + Video reverse-engineered)
                    .child(
                        div()
                            .w(px(300.))
                            .h_full()
                            .rounded(px(8.))
                            .bg(rgb(0x171815))
                            .border_1()
                            .border_color(rgb(0x2A2D26))
                            .p_3()
                            .flex()
                            .flex_col()
                            .gap_2p5()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xC9A45C))
                                    .child("VIDEO & HARDWARE ENCODER"),
                            )
                            // Target
                            .child(self.capture_setting_row(
                                "cap-target",
                                "Source",
                                cfg.video.target.label(),
                                cx.listener(|this, _, _, cx| {
                                    this.capture.config.video.target = match &this.capture.config.video.target {
                                        CaptureTarget::PrimaryMonitor => CaptureTarget::MonitorIndex(1),
                                        CaptureTarget::MonitorIndex(_) => CaptureTarget::ActiveGame,
                                        _ => CaptureTarget::PrimaryMonitor,
                                    };
                                    this.capture.persist_config();
                                    cx.notify();
                                }),
                            ))
                            // Encoder
                            .child(self.capture_setting_row(
                                "cap-encoder",
                                "Encoder",
                                cfg.video.encoder.label().into(),
                                cx.listener(|this, _, _, cx| {
                                    this.capture.config.video.encoder =
                                        this.capture.config.video.encoder.next();
                                    this.capture.persist_config();
                                    cx.notify();
                                }),
                            ))
                            // Resolution & FPS
                            .child(self.capture_setting_row(
                                "cap-res-fps",
                                "Canvas / FPS",
                                format!("{}×{} @ {} FPS", cfg.video.width, cfg.video.height, cfg.video.fps),
                                cx.listener(|this, _, _, cx| {
                                    let (w, h, fps) = match (this.capture.config.video.height, this.capture.config.video.fps) {
                                        (1080, 60) => (1920, 1080, 120),
                                        (1080, 120) => (2560, 1440, 60),
                                        (1440, 60) => (1920, 1080, 30),
                                        _ => (1920, 1080, 60),
                                    };
                                    this.capture.config.video.width = w;
                                    this.capture.config.video.height = h;
                                    this.capture.config.video.fps = fps;
                                    this.capture.persist_config();
                                    cx.notify();
                                }),
                            ))
                            // Rate Control & Bitrate
                            .child(self.capture_setting_row(
                                "cap-rc",
                                "Rate Control",
                                cfg.video.rate_control.label().into(),
                                cx.listener(|this, _, _, cx| {
                                    this.capture.config.video.rate_control =
                                        this.capture.config.video.rate_control.toggle();
                                    this.capture.persist_config();
                                    cx.notify();
                                }),
                            ))
                            .child(self.capture_setting_row(
                                "cap-bitrate",
                                "Bitrate",
                                format!("{} Kbps", cfg.video.bitrate_kbps),
                                cx.listener(|this, _, _, cx| {
                                    this.capture.config.video.bitrate_kbps = match this.capture.config.video.bitrate_kbps {
                                        12_000 => 18_000,
                                        18_000 => 24_000,
                                        24_000 => 35_000,
                                        35_000 => 50_000,
                                        _ => 12_000,
                                    };
                                    this.capture.persist_config();
                                    cx.notify();
                                }),
                            ))
                            // Container / GOP / B-Frames summary
                            .child(
                                div()
                                    .px_2p5()
                                    .py_1p5()
                                    .rounded(px(5.))
                                    .bg(rgb(0x1E201C))
                                    .border_1()
                                    .border_color(rgb(0x2D3028))
                                    .text_xs()
                                    .text_color(rgb(0x9FA398))
                                    .child(format!(
                                        "Hybrid MP4 • GOP {}s • {} B-frames • High",
                                        cfg.video.keyframe_interval_secs, cfg.video.max_b_frames
                                    )),
                            )
                            // Clips Output Folder
                            .child(
                                div()
                                    .mt_1()
                                    .pt_2()
                                    .border_t_1()
                                    .border_color(rgb(0x2A2D26))
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(0x83867C))
                                            .child("Output Folder"),
                                    )
                                    .child(
                                        div()
                                            .id("btn-choose-clips-dir")
                                            .px_2p5()
                                            .py_1p5()
                                            .rounded(px(5.))
                                            .bg(rgb(0x1E201C))
                                            .border_1()
                                            .border_color(rgb(0x34382F))
                                            .cursor_pointer()
                                            .hover(|s| s.bg(rgb(0x272A24)))
                                            .text_xs()
                                            .text_color(rgb(0xD6D7CF))
                                            .truncate()
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.prompt_choose_clips_dir(cx);
                                            }))
                                            .child(cfg.output_dir.display().to_string()),
                                    ),
                            ),
                    )
                    // CENTER: Zero-Overhead Preview Card + Replay Buffer ("Memória de Repetição")
                    .child(
                        div()
                            .flex_1()
                            .h_full()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap_3()
                            // Preview Card (Disabled by default for 0% GPU overhead)
                            .child(
                                div()
                                    .flex_1()
                                    .w_full()
                                    .rounded(px(8.))
                                    .bg(rgb(0x141512))
                                    .border_1()
                                    .border_color(rgb(0x2A2D26))
                                    .flex()
                                    .flex_col()
                                    .items_center()
                                    .justify_center()
                                    .gap_2()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(gpui::FontWeight::MEDIUM)
                                            .text_color(rgb(0xB8BCB0))
                                            .child(if cfg.preview_enabled {
                                                "Live Capture Preview Active"
                                            } else {
                                                "Preview Disabled (0% UI GPU Overhead)"
                                            }),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(0x787C72))
                                            .child(if self.capture.is_running() {
                                                format!(
                                                    "{} • {} • {:.0}s buffered ({:.1} MiB RAM)",
                                                    tel.state.label(),
                                                    tel.active_encoder,
                                                    tel.buffered_secs,
                                                    tel.ram_mb
                                                )
                                            } else {
                                                "Windows DXGI zero-copy capture ready — no DLL hooks, anti-cheat safe".into()
                                            }),
                                    )
                                    .child(
                                        div()
                                            .id("btn-toggle-cap-preview")
                                            .px_3()
                                            .py_1()
                                            .rounded(px(5.))
                                            .bg(rgb(0x232620))
                                            .border_1()
                                            .border_color(rgb(0x363A30))
                                            .cursor_pointer()
                                            .hover(|s| s.bg(rgb(0x2E322A)))
                                            .text_xs()
                                            .text_color(rgb(0xD6D7CF))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.capture.config.preview_enabled =
                                                    !this.capture.config.preview_enabled;
                                                this.capture.persist_config();
                                                cx.notify();
                                            }))
                                            .child(if cfg.preview_enabled {
                                                "Disable Preview"
                                            } else {
                                                "Enable Preview"
                                            }),
                                    ),
                            )
                            // Replay Buffer ("Memória de Repetição") Card
                            .child(
                                div()
                                    .w_full()
                                    .rounded(px(8.))
                                    .bg(rgb(0x171815))
                                    .border_1()
                                    .border_color(rgb(0x2A2D26))
                                    .p_3()
                                    .flex()
                                    .flex_col()
                                    .gap_2()
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                                    .text_color(rgb(0xC9A45C))
                                                    .child("REPLAY BUFFER (MEMÓRIA DE REPETIÇÃO)"),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(rgb(0x9FA398))
                                                    .child(format!("Est. RAM: ~{est_ram} MB")),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap_2()
                                            .flex_wrap()
                                            .child(self.capture_toggle_pill(
                                                "btn-autostart-replay",
                                                "Auto-start on launch",
                                                cfg.replay.auto_start_on_launch,
                                                cx.listener(|this, _, _, cx| {
                                                    this.capture.config.replay.auto_start_on_launch =
                                                        !this.capture.config.replay.auto_start_on_launch;
                                                    this.capture.persist_config();
                                                    cx.notify();
                                                }),
                                            ))
                                            .child(self.capture_toggle_pill(
                                                "btn-multitrack-audio",
                                                "Multi-Track Audio (Mute Stems Later)",
                                                cfg.multitrack_audio,
                                                cx.listener(|this, _, _, cx| {
                                                    this.capture.config.multitrack_audio =
                                                        !this.capture.config.multitrack_audio;
                                                    this.capture.persist_config();
                                                    cx.notify();
                                                }),
                                            ))
                                            .child(self.capture_toggle_pill(
                                                "btn-nvme-spill",
                                                "NVMe Spill (<64MB RAM)",
                                                cfg.replay.nvme_spill,
                                                cx.listener(|this, _, _, cx| {
                                                    this.capture.config.replay.nvme_spill =
                                                        !this.capture.config.replay.nvme_spill;
                                                    this.capture.persist_config();
                                                    cx.notify();
                                                }),
                                            )),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap_3()
                                            .child(self.capture_setting_row(
                                                "btn-replay-dur",
                                                "Buffer Window",
                                                format!("{} s ({} min)", cfg.replay.duration_secs, cfg.replay.duration_secs / 60),
                                                cx.listener(|this, _, _, cx| {
                                                    this.capture.config.replay.duration_secs = match this.capture.config.replay.duration_secs {
                                                        60 => 300,
                                                        300 => 600,
                                                        600 => 900,
                                                        900 => 1800,
                                                        _ => 60,
                                                    };
                                                    this.capture.persist_config();
                                                    cx.notify();
                                                }),
                                            ))
                                            .child(self.capture_setting_row(
                                                "btn-quick-clip-dur",
                                                "F9 Clip Length",
                                                quick_label,
                                                cx.listener(|this, _, _, cx| {
                                                    this.capture.config.replay.quick_clip_secs = match this.capture.config.replay.quick_clip_secs {
                                                        0 => 30,
                                                        30 => 60,
                                                        60 => 120,
                                                        120 => 300,
                                                        _ => 0,
                                                    };
                                                    this.capture.persist_config();
                                                    cx.notify();
                                                }),
                                            )),
                                    ),
                            ),
                    )
                    // RIGHT: Controls & Customizable Global Hotkeys
                    .child(
                        div()
                            .w(px(280.))
                            .h_full()
                            .rounded(px(8.))
                            .bg(rgb(0x171815))
                            .border_1()
                            .border_color(rgb(0x2A2D26))
                            .p_3()
                            .flex()
                            .flex_col()
                            .gap_2p5()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xC9A45C))
                                    .child("CONTROLS"),
                            )
                            // Start/Stop Replay Buffer + Save Clip button
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_1p5()
                                    .child(
                                        div()
                                            .id("btn-start-stop-replay")
                                            .flex_1()
                                            .py_2()
                                            .px_3()
                                            .rounded(px(6.))
                                            .bg(if replay_active {
                                                rgb(0x5A6037)
                                            } else {
                                                rgb(0x232620)
                                            })
                                            .border_1()
                                            .border_color(if replay_active {
                                                rgb(0x8A9454)
                                            } else {
                                                rgb(0x383C33)
                                            })
                                            .cursor_pointer()
                                            .hover(|s| s.bg(rgb(0x697042)))
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(0xF3F4EC))
                                            .text_center()
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.toggle_replay_buffer(cx);
                                            }))
                                            .child(if replay_active {
                                                "Stop Replay Buffer"
                                            } else {
                                                "Start Replay Buffer"
                                            }),
                                    )
                                    .child(
                                        div()
                                            .id("btn-save-replay-now")
                                            .py_2()
                                            .px_2p5()
                                            .rounded(px(6.))
                                            .bg(rgb(0x3D4226))
                                            .border_1()
                                            .border_color(rgb(0x6D7545))
                                            .cursor_pointer()
                                            .hover(|s| s.bg(rgb(0x4F5631)))
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::BOLD)
                                            .text_color(rgb(0xF3F4EC))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.trigger_save_replay(None, cx);
                                            }))
                                            .child("Save"),
                                    ),
                            )
                            // Start/Stop Recording
                            .child(
                                div()
                                    .id("btn-toggle-recording")
                                    .w_full()
                                    .py_2()
                                    .px_3()
                                    .rounded(px(6.))
                                    .bg(if rec_active {
                                        rgb(0x7A2E2E)
                                    } else {
                                        rgb(0x232620)
                                    })
                                    .border_1()
                                    .border_color(if rec_active {
                                        rgb(0xB84A4A)
                                    } else {
                                        rgb(0x383C33)
                                    })
                                    .cursor_pointer()
                                    .hover(|s| s.bg(rgb(0x32362E)))
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(rgb(0xE5E5DF))
                                    .text_center()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.toggle_recording(cx);
                                    }))
                                    .child(if rec_active {
                                        "Stop & Save Recording"
                                    } else {
                                        "Start Recording"
                                    }),
                            )
                            // Instant Screenshot
                            .child(
                                div()
                                    .id("btn-take-screenshot")
                                    .w_full()
                                    .py_1p5()
                                    .px_3()
                                    .rounded(px(6.))
                                    .bg(rgb(0x1E201C))
                                    .border_1()
                                    .border_color(rgb(0x32362D))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(rgb(0x292C26)))
                                    .text_xs()
                                    .text_color(rgb(0xD6D7CF))
                                    .text_center()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.trigger_screenshot(cx);
                                    }))
                                    .child(format!("Take Screenshot ({})", cfg.hotkeys.screenshot)),
                            )
                            // Customizable Global Hotkeys
                            .child(
                                div()
                                    .mt_1()
                                    .pt_2()
                                    .border_t_1()
                                    .border_color(rgb(0x2A2D26))
                                    .flex()
                                    .flex_col()
                                    .gap_1p5()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(0xC9A45C))
                                            .child("GLOBAL HOTKEYS (CLICK TO CHANGE)"),
                                    )
                                    .child(self.capture_setting_row(
                                        "hk-save-replay",
                                        "Save Replay",
                                        display_hk(&cfg.hotkeys.save_replay),
                                        cx.listener(|this, _, _, cx| {
                                            this.capture.config.hotkeys.save_replay =
                                                next_hotkey_preset(&this.capture.config.hotkeys.save_replay);
                                            this.capture.rebind_hotkeys();
                                            cx.notify();
                                        }),
                                    ))
                                    .child(self.capture_setting_row(
                                        "hk-save-full",
                                        "Save Full Buffer",
                                        display_hk(&cfg.hotkeys.save_full_replay),
                                        cx.listener(|this, _, _, cx| {
                                            this.capture.config.hotkeys.save_full_replay =
                                                next_hotkey_preset(&this.capture.config.hotkeys.save_full_replay);
                                            this.capture.rebind_hotkeys();
                                            cx.notify();
                                        }),
                                    ))
                                    .child(self.capture_setting_row(
                                        "hk-screenshot",
                                        "Screenshot",
                                        display_hk(&cfg.hotkeys.screenshot),
                                        cx.listener(|this, _, _, cx| {
                                            this.capture.config.hotkeys.screenshot =
                                                next_hotkey_preset(&this.capture.config.hotkeys.screenshot);
                                            this.capture.rebind_hotkeys();
                                            cx.notify();
                                        }),
                                    ))
                                    .child(self.capture_setting_row(
                                        "hk-recording",
                                        "Toggle Record",
                                        display_hk(&cfg.hotkeys.toggle_recording),
                                        cx.listener(|this, _, _, cx| {
                                            this.capture.config.hotkeys.toggle_recording =
                                                next_hotkey_preset(&this.capture.config.hotkeys.toggle_recording);
                                            this.capture.rebind_hotkeys();
                                            cx.notify();
                                        }),
                                    )),
                            ),
                    ),
            )
            // BOTTOM DOCK: Real-Time Per-App Audio Mixer ("Misturador de Áudio")
            .child(self.render_audio_mixer_dock(cx))
            // STATUS BAR
            .child(
                div()
                    .h(px(28.))
                    .w_full()
                    .px_3()
                    .bg(rgb(0x141512))
                    .border_t_1()
                    .border_color(rgb(0x2A2D26))
                    .flex()
                    .items_center()
                    .justify_between()
                    .text_xs()
                    .text_color(rgb(0x8E9287))
                    .child(
                        if let Some(err) = &tel.last_error {
                            format!("Capture notice: {err}")
                        } else {
                            self.status_text.to_string()
                        },
                    )
                    .child(format!(
                        "{}  •  {}  •  {:.0}s / {}s  •  {:.1} MiB  •  {:.1} FPS{}",
                        tel.state.label(),
                        tel.active_encoder,
                        tel.buffered_secs,
                        cfg.replay.duration_secs,
                        tel.ram_mb,
                        tel.fps,
                        if tel.recoveries > 0 {
                            format!("  •  {} recoveries", tel.recoveries)
                        } else {
                            String::new()
                        }
                    )),
            )
    }

    fn render_audio_mixer_dock(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let sources = self.capture.config.audio_sources.clone();
        let meters = self.capture_telemetry.audio_meters.clone();

        div()
            .h(px(210.))
            .w_full()
            .px_3()
            .pb_2()
            .child(
                div()
                    .size_full()
                    .rounded(px(8.))
                    .bg(rgb(0x171815))
                    .border_1()
                    .border_color(rgb(0x2A2D26))
                    .p_3()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xC9A45C))
                                    .child("PER-APP AUDIO MIXER (WASAPI PROCESS LOOPBACK • MULTI-TRACK)"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_1p5()
                                    .child(self.add_app_chip("add-discord", "+ Discord", "Discord", "Discord.exe", cx))
                                    .child(self.add_app_chip("add-edge", "+ Edge", "Edge", "msedge.exe", cx))
                                    .child(self.add_app_chip("add-firefox", "+ Firefox", "Firefox", "firefox.exe", cx)),
                            ),
                    )
                    .child(
                        div()
                            .flex_1()
                            .w_full()
                            .flex()
                            .flex_col()
                            .gap_1p5()
                            .overflow_hidden()
                            .children(sources.into_iter().enumerate().map(|(idx, src)| {
                                let (peak_db, attached) = meters
                                    .get(&src.id)
                                    .copied()
                                    .unwrap_or((-60.0, false));
                                let norm = ((peak_db + 60.0) / 60.0).clamp(0.0, 1.0);
                                let meter_color = if src.muted {
                                    rgb(0x454840)
                                } else if peak_db > -6.0 {
                                    rgb(0xC94A4A)
                                } else if peak_db > -18.0 {
                                    rgb(0xC9A45C)
                                } else {
                                    rgb(0x6A8A4A)
                                };

                                div()
                                    .w_full()
                                    .flex()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        div()
                                            .w(px(155.))
                                            .flex()
                                            .items_center()
                                            .gap_1p5()
                                            .child(
                                                div()
                                                    .size(px(7.))
                                                    .rounded_full()
                                                    .bg(if src.muted {
                                                        rgb(0x555850)
                                                    } else if attached {
                                                        rgb(0x78A852)
                                                    } else {
                                                        rgb(0xC9A45C)
                                                    }),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(if src.muted {
                                                        rgb(0x74786E)
                                                    } else {
                                                        rgb(0xE5E5DF)
                                                    })
                                                    .truncate()
                                                    .child(src.label.clone()),
                                            ),
                                    )
                                    // Mute button
                                    .child(
                                        div()
                                            .id(("mix-mute", idx))
                                            .px_2()
                                            .py(px(2.))
                                            .rounded(px(4.))
                                            .bg(if src.muted {
                                                rgb(0x5A2A2A)
                                            } else {
                                                rgb(0x232620)
                                            })
                                            .cursor_pointer()
                                            .text_xs()
                                            .text_color(if src.muted {
                                                rgb(0xF0A8A8)
                                            } else {
                                                rgb(0xC4C7BC)
                                            })
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                if let Some(s) = this.capture.config.audio_sources.get_mut(idx) {
                                                    s.muted = !s.muted;
                                                    this.capture.persist_config();
                                                    cx.notify();
                                                }
                                            }))
                                            .child(if src.muted { "Muted" } else { "Active" }),
                                    )
                                    // VU Meter Bar (-60 to 0 dB)
                                    .child(
                                        div()
                                            .flex_1()
                                            .h(px(10.))
                                            .rounded(px(3.))
                                            .bg(rgb(0x111210))
                                            .border_1()
                                            .border_color(rgb(0x282B24))
                                            .overflow_hidden()
                                            .child(
                                                div()
                                                    .h_full()
                                                    .w(gpui::relative(norm))
                                                    .bg(meter_color),
                                            ),
                                    )
                                    // Gain -5 / +5 dB controls
                                    .child(
                                        div()
                                            .id(("mix-dn", idx))
                                            .px_1p5()
                                            .py(px(1.))
                                            .rounded(px(3.))
                                            .bg(rgb(0x232620))
                                            .cursor_pointer()
                                            .text_xs()
                                            .text_color(rgb(0xD6D7CF))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                if let Some(s) = this.capture.config.audio_sources.get_mut(idx) {
                                                    s.gain_db = (s.gain_db - 5.0).clamp(-60.0, 12.0);
                                                    this.capture.persist_config();
                                                    cx.notify();
                                                }
                                            }))
                                            .child("-"),
                                    )
                                    .child(
                                        div()
                                            .w(px(56.))
                                            .text_right()
                                            .text_xs()
                                            .text_color(rgb(0xB8BCB0))
                                            .child(format!("{:+.1} dB", src.gain_db)),
                                    )
                                    .child(
                                        div()
                                            .id(("mix-up", idx))
                                            .px_1p5()
                                            .py(px(1.))
                                            .rounded(px(3.))
                                            .bg(rgb(0x232620))
                                            .cursor_pointer()
                                            .text_xs()
                                            .text_color(rgb(0xD6D7CF))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                if let Some(s) = this.capture.config.audio_sources.get_mut(idx) {
                                                    s.gain_db = (s.gain_db + 5.0).clamp(-60.0, 12.0);
                                                    this.capture.persist_config();
                                                    cx.notify();
                                                }
                                            }))
                                            .child("+"),
                                    )
                                    .child(
                                        div()
                                            .px_1p5()
                                            .py(px(1.))
                                            .rounded(px(3.))
                                            .bg(rgb(0x1E201C))
                                            .text_xs()
                                            .text_color(rgb(0x83867C))
                                            .child(format!("T{}", src.track_index)),
                                    )
                            })),
                    ),
            )
    }

    fn render_clips_workspace(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let dir_label = self.capture.config.output_dir.display().to_string();
        let clips = self.saved_clips.clone();

        div()
            .flex_1()
            .w_full()
            .min_h_0()
            .p_4()
            .bg(rgb(0x111210))
            .flex()
            .flex_col()
            .gap_3()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_0p5()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xE5E5DF))
                                    .child("Saved Clips Library"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x83867C))
                                    .child(dir_label),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .id("btn-clips-folder")
                                    .px_2p5()
                                    .py_1()
                                    .rounded(px(5.))
                                    .bg(rgb(0x232620))
                                    .border_1()
                                    .border_color(rgb(0x363A30))
                                    .cursor_pointer()
                                    .text_xs()
                                    .text_color(rgb(0xD6D7CF))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.prompt_choose_clips_dir(cx);
                                    }))
                                    .child("Change Folder"),
                            )
                            .child(
                                div()
                                    .id("btn-clips-refresh")
                                    .px_2p5()
                                    .py_1()
                                    .rounded(px(5.))
                                    .bg(rgb(0x5A6037))
                                    .cursor_pointer()
                                    .text_xs()
                                    .text_color(rgb(0xF3F4EC))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.refresh_saved_clips();
                                        cx.notify();
                                    }))
                                    .child("Refresh"),
                            ),
                    ),
            )
            .child(if clips.is_empty() {
                div()
                    .flex_1()
                    .rounded(px(8.))
                    .bg(rgb(0x171815))
                    .border_1()
                    .border_color(rgb(0x2A2D26))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_xs()
                    .text_color(rgb(0x83867C))
                    .child("No clips in this folder yet. Start Replay Buffer in Capture tab and press F9 to save a clip.")
                    .into_any_element()
            } else {
                div()
                    .flex_1()
                    .rounded(px(8.))
                    .bg(rgb(0x171815))
                    .border_1()
                    .border_color(rgb(0x2A2D26))
                    .p_2()
                    .flex()
                    .flex_col()
                    .gap_1p5()
                    .children(clips.into_iter().enumerate().map(|(idx, clip)| {
                        let path_for_load = clip.path.clone();
                        div()
                            .id(("clip-row", idx))
                            .w_full()
                            .px_3()
                            .py_2()
                            .rounded(px(6.))
                            .bg(rgb(0x1E201C))
                            .border_1()
                            .border_color(rgb(0x2C3028))
                            .hover(|s| s.bg(rgb(0x262923)))
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::MEDIUM)
                                            .text_color(rgb(0xE5E5DF))
                                            .child(clip.file_name),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(0x83867C))
                                            .child(format_bytes(clip.size_bytes)),
                                    ),
                            )
                            .child(
                                div()
                                    .id(("clip-open-btn", idx))
                                    .px_2p5()
                                    .py_1()
                                    .rounded(px(5.))
                                    .bg(rgb(0x5A6037))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(rgb(0x6B7243)))
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xF3F4EC))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.workspace_mode = WorkspaceMode::Edit;
                                        this.load_video_path(path_for_load.clone(), cx);
                                    }))
                                    .child("Open in Editor"),
                            )
                    }))
                    .into_any_element()
            })
    }

    fn capture_setting_row(
        &self,
        id: &'static str,
        label: &'static str,
        value: String,
        on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
    ) -> impl IntoElement {
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(div().text_xs().text_color(rgb(0x9FA398)).child(label))
            .child(
                div()
                    .id(id)
                    .px_2()
                    .py_1()
                    .rounded(px(4.))
                    .bg(rgb(0x232620))
                    .border_1()
                    .border_color(rgb(0x363A30))
                    .cursor_pointer()
                    .hover(|s| s.bg(rgb(0x2F332B)))
                    .text_xs()
                    .text_color(rgb(0xE5E5DF))
                    .on_click(on_click)
                    .child(value),
            )
    }

    fn capture_toggle_pill(
        &self,
        id: &'static str,
        label: &'static str,
        active: bool,
        on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
    ) -> impl IntoElement {
        div()
            .id(id)
            .px_2p5()
            .py_1()
            .rounded(px(5.))
            .bg(if active { rgb(0x3D4226) } else { rgb(0x1E201C) })
            .border_1()
            .border_color(if active { rgb(0x767E4A) } else { rgb(0x32362D) })
            .cursor_pointer()
            .hover(|s| s.bg(if active { rgb(0x4B522F) } else { rgb(0x282B25) }))
            .text_xs()
            .text_color(if active { rgb(0xF3F4EC) } else { rgb(0x9FA398) })
            .on_click(on_click)
            .child(if active {
                format!("✓ {label}")
            } else {
                label.to_string()
            })
    }

    fn add_app_chip(
        &self,
        id: &'static str,
        chip_label: &'static str,
        source_label: &'static str,
        exe_name: &'static str,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id(id)
            .px_2()
            .py(px(2.))
            .rounded(px(4.))
            .bg(rgb(0x232620))
            .border_1()
            .border_color(rgb(0x34382F))
            .cursor_pointer()
            .hover(|s| s.bg(rgb(0x2F332B)))
            .text_xs()
            .text_color(rgb(0xC4C7BC))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.capture
                    .config
                    .add_app_audio_source(source_label, exe_name);
                this.capture.persist_config();
                cx.notify();
            }))
            .child(chip_label)
    }
}

fn display_hk(raw: &str) -> String {
    if raw.trim().is_empty() {
        "Unbound".into()
    } else {
        raw.to_string()
    }
}

impl Render for SkiveEditor {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let now = Instant::now();
        let dt = now.duration_since(self.last_tick).as_secs_f64();
        self.last_tick = now;

        if self.is_playing && !self.timeline.is_empty() {
            if dt > 0.0005 && dt < 0.25 {
                let inst_fps = (1.0 / dt).clamp(15.0, 240.0);
                self.measured_fps = self.measured_fps * 0.88 + inst_fps * 0.12;
                let total = self.timeline.total_duration();
                // Lock playhead to hardware cpal audio elapsed clock when active (works across 1 or N clips & any source_start!)
                if let Some(elapsed) = self.native_audio.elapsed_secs() {
                    self.timeline.playhead_secs =
                        (self.audio_sync_timeline_t + elapsed).clamp(0.0, total);
                } else {
                    self.timeline.playhead_secs += dt * self.playback_rate;
                }
                if self.timeline.playhead_secs >= total {
                    self.timeline.playhead_secs = 0.0;
                    self.playing_clip_id = None;
                    self.sync_audio_playback();
                    self.sync_video_stream();
                } else if let Some((_, clip, _)) =
                    self.timeline.timeline_to_source(self.timeline.playhead_secs)
                {
                    if self.playing_clip_id != Some(clip.id) {
                        let contiguous = self.playing_clip_id.is_some()
                            && (clip.source_start - self.playing_clip_source_end).abs() < 0.05;
                        self.playing_clip_id = Some(clip.id);
                        self.playing_clip_source_end = clip.source_end;
                        if !contiguous {
                            self.show_instant_preview_at_playhead(Some(window), cx);
                            self.sync_audio_playback();
                            self.sync_video_stream();
                        }
                    }
                }
                self.timeline.ensure_playhead_visible();
            }
            // Pull fresh pre-decoded BGRA RenderImage & immediately free old GPU texture (zero async-decode flash!)
            if let Some(ri) = self.video_stream.take_latest_frame() {
                if let Some(prev_ri) = self.live_render_image.replace(ri) {
                    cx.drop_image(prev_ri, Some(window));
                }
            }
            window.request_animation_frame();
        }

        div()
            .id("skive-root")
            .track_focus(&self.focus_handle)
            .key_context("SkiveEditor")
            .on_action(cx.listener(|this, _: &TogglePlay, _, cx| this.toggle_playback(cx)))
            .on_action(cx.listener(|this, _: &SkipBack30, _, cx| this.skip_seconds(-30.0, cx)))
            .on_action(cx.listener(|this, _: &SkipBack10, _, cx| this.skip_seconds(-10.0, cx)))
            .on_action(cx.listener(|this, _: &SkipForward10, _, cx| this.skip_seconds(10.0, cx)))
            .on_action(cx.listener(|this, _: &SkipForward30, _, cx| this.skip_seconds(30.0, cx)))
            .on_action(cx.listener(|this, _: &StepFrameBack, _, cx| this.step_frames(-1, cx)))
            .on_action(cx.listener(|this, _: &StepFrameForward, _, cx| this.step_frames(1, cx)))
            .on_action(cx.listener(|this, _: &PrevKeyframe, _, cx| this.jump_keyframe(false, cx)))
            .on_action(cx.listener(|this, _: &NextKeyframe, _, cx| this.jump_keyframe(true, cx)))
            .on_action(cx.listener(|this, _: &ToggleSnap, _, cx| {
                this.timeline.snap_enabled = !this.timeline.snap_enabled;
                this.status_text = if this.timeline.snap_enabled {
                    "Magnetic snap enabled".into()
                } else {
                    "Magnetic snap disabled".into()
                };
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleMute, _, cx| this.toggle_mute(cx)))
            .on_action(cx.listener(|this, _: &SkiveSplit, _, cx| this.do_split(cx)))
            .on_action(
                cx.listener(|this, _: &GroupSections, _, cx| this.do_group_or_ungroup(false, cx)),
            )
            .on_action(
                cx.listener(|this, _: &UngroupSections, _, cx| this.do_group_or_ungroup(true, cx)),
            )
            .on_action(cx.listener(|this, _: &RippleDelete, _, cx| {
                if this.timeline.ripple_delete_selected() {
                    this.on_timeline_edited(cx);
                    cx.notify();
                }
            }))
            .on_action(cx.listener(|this, _: &UndoEdit, _, cx| {
                if this.timeline.undo() {
                    this.on_timeline_edited(cx);
                    cx.notify();
                }
            }))
            .on_action(cx.listener(|this, _: &OpenMedia, _, cx| this.prompt_open_video(cx)))
            .on_action(
                cx.listener(|this, _: &GenerateDemoMedia, _, cx| this.generate_and_load_demo(cx)),
            )
            .on_action(cx.listener(|this, _: &ExportCut, _, cx| this.trigger_export(cx)))
            .on_action(
                cx.listener(|this, _: &CheckUpdates, _, cx| this.trigger_manual_update_check(cx)),
            )
            .on_action(cx.listener(|this, _: &ZoomIn, _, cx| {
                this.timeline.zoom_by(1.4);
                this.status_text = format!("Timeline zoom: {:.1}x", this.timeline.zoom).into();
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ZoomOut, _, cx| {
                this.timeline.zoom_by(1.0 / 1.4);
                this.status_text = format!("Timeline zoom: {:.1}x", this.timeline.zoom).into();
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ZoomReset, _, cx| {
                this.timeline.zoom_reset();
                this.status_text = "Timeline zoom: Fit (1.0x)".into();
                cx.notify();
            }))
            .on_drop(cx.listener(|this, external: &ExternalPaths, _, cx| {
                if let Some(first) = external.paths().first() {
                    this.load_video_path(first.clone(), cx);
                }
            }))
            .size_full()
            .bg(rgb(0x111210))
            .text_color(rgb(0xE5E5DF))
            .flex()
            .flex_col()
            .child(self.render_header(cx))
            .when(self.workspace_mode == WorkspaceMode::Edit, |el| {
                el.child(
                    div()
                        .flex_1()
                        .w_full()
                        .min_h_0()
                        .flex()
                        .flex_row()
                        .child(self.render_left_rail_and_drawer(cx))
                        .child(self.render_preview_and_player(cx)),
                )
                .child(self.render_timeline_area(cx))
            })
            .when(self.workspace_mode == WorkspaceMode::Capture, |el| {
                el.child(self.render_capture_workspace(cx))
            })
            .when(self.workspace_mode == WorkspaceMode::Clips, |el| {
                el.child(self.render_clips_workspace(cx))
            })
    }
}

fn main() {
    Application::new()
        .with_assets(EmbeddedAssets)
        .run(|cx: &mut App| {
            cx.on_action(|_: &Quit, cx| {
                cleanup_cache_dir();
                cx.quit();
            });

            // Bind BOTH Windows (`ctrl-*`) and macOS (`cmd-*`) shortcuts seamlessly!
            cx.bind_keys([
                KeyBinding::new("cmd-q", Quit, None),
                KeyBinding::new("alt-f4", Quit, None),
                KeyBinding::new("cmd-o", OpenMedia, Some("SkiveEditor")),
                KeyBinding::new("ctrl-o", OpenMedia, Some("SkiveEditor")),
                KeyBinding::new("cmd-e", ExportCut, Some("SkiveEditor")),
                KeyBinding::new("ctrl-e", ExportCut, Some("SkiveEditor")),
                KeyBinding::new("cmd-z", UndoEdit, Some("SkiveEditor")),
                KeyBinding::new("ctrl-z", UndoEdit, Some("SkiveEditor")),
                KeyBinding::new("cmd-g", GroupSections, Some("SkiveEditor")),
                KeyBinding::new("ctrl-g", GroupSections, Some("SkiveEditor")),
                KeyBinding::new("cmd-shift-g", UngroupSections, Some("SkiveEditor")),
                KeyBinding::new("ctrl-shift-g", UngroupSections, Some("SkiveEditor")),
                KeyBinding::new("space", TogglePlay, Some("SkiveEditor")),
                KeyBinding::new("m", ToggleMute, Some("SkiveEditor")),
                KeyBinding::new("s", SkiveSplit, Some("SkiveEditor")),
                KeyBinding::new("j", SkipBack10, Some("SkiveEditor")),
                KeyBinding::new("l", SkipForward10, Some("SkiveEditor")),
                KeyBinding::new("left", SkipBack10, Some("SkiveEditor")),
                KeyBinding::new("right", SkipForward10, Some("SkiveEditor")),
                KeyBinding::new("shift-left", SkipBack30, Some("SkiveEditor")),
                KeyBinding::new("shift-right", SkipForward30, Some("SkiveEditor")),
                KeyBinding::new(",", StepFrameBack, Some("SkiveEditor")),
                KeyBinding::new(".", StepFrameForward, Some("SkiveEditor")),
                KeyBinding::new("[", PrevKeyframe, Some("SkiveEditor")),
                KeyBinding::new("]", NextKeyframe, Some("SkiveEditor")),
                KeyBinding::new("n", ToggleSnap, Some("SkiveEditor")),
                KeyBinding::new("backspace", RippleDelete, Some("SkiveEditor")),
                KeyBinding::new("delete", RippleDelete, Some("SkiveEditor")),
                KeyBinding::new("ctrl-=", ZoomIn, Some("SkiveEditor")),
                KeyBinding::new("cmd-=", ZoomIn, Some("SkiveEditor")),
                KeyBinding::new("ctrl--", ZoomOut, Some("SkiveEditor")),
                KeyBinding::new("cmd--", ZoomOut, Some("SkiveEditor")),
                KeyBinding::new("ctrl-0", ZoomReset, Some("SkiveEditor")),
                KeyBinding::new("cmd-0", ZoomReset, Some("SkiveEditor")),
            ]);

            cx.set_menus(vec![
                Menu {
                    name: "SKIVE".into(),
                    items: vec![
                        MenuItem::action("Check for Updates…", CheckUpdates),
                        MenuItem::action("Quit SKIVE", Quit),
                    ],
                },
                Menu {
                    name: "File".into(),
                    items: vec![
                        MenuItem::action("Open Video…", OpenMedia),
                        MenuItem::action("Load 36s Test Video", GenerateDemoMedia),
                        MenuItem::action("Export Video…", ExportCut),
                    ],
                },
                Menu {
                    name: "Edit".into(),
                    items: vec![
                        MenuItem::action("Split at Playhead", SkiveSplit),
                        MenuItem::action("Group Sections", GroupSections),
                        MenuItem::action("Ungroup Sections", UngroupSections),
                        MenuItem::action("Delete Section", RippleDelete),
                        MenuItem::action("Undo", UndoEdit),
                    ],
                },
            ]);

            let bounds = Bounds::centered(None, size(px(1240.0), px(780.0)), cx);
            let titlebar = if cfg!(target_os = "macos") {
                Some(TitlebarOptions {
                    title: Some("SKIVE".into()),
                    appears_transparent: true,
                    traffic_light_position: Some(point(px(16.0), px(16.0))),
                })
            } else {
                Some(TitlebarOptions {
                    title: Some("SKIVE — Fast Video Editor".into()),
                    appears_transparent: false,
                    traffic_light_position: None,
                })
            };

            cx.open_window(
                WindowOptions {
                    titlebar,
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    focus: true,
                    ..Default::default()
                },
                |window, cx| cx.new(|cx| SkiveEditor::new(window, cx)),
            )
            .expect("Failed to open SKIVE window");

            cx.on_window_closed(|cx| {
                cleanup_cache_dir();
                cx.quit();
            })
            .detach();

            cx.activate(true);
        });
}
