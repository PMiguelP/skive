#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

mod audio;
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
    Application, AssetSource, Bounds, Context, ExternalPaths, FocusHandle, KeyBinding, Menu,
    MenuItem, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit,
    PathPromptOptions, Pixels, RenderImage, ScrollWheelEvent, SharedString, TitlebarOptions,
    Window, WindowBounds, WindowOptions,
};

use crate::audio::{extract_real_waveform_peaks, NativeAudioEngine};
use crate::media::{
    cleanup_cache_dir, decode_bytes_to_render_image, ensure_ffmpeg_installed,
    export_timeline_clips, extract_frame_bytes, find_tool, format_bytes, format_clock,
    generate_demo_mov, gpu_backend_label, probe_video, AudioPreviewPlayer, BoundedFrameCache,
    ExportPreset, ExportReceipt, LiveVideoStream, MediaProbe,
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

struct SkiveEditor {
    focus_handle: FocusHandle,
    drawer_open: bool,
    drawer_tab: DrawerTab,

    timeline: TimelineState,
    loaded_media: Option<MediaProbe>,

    // Bounded GPU/RAM frame cache + continuous live video streamer (strict zero-leak VRAM cap)
    frame_cache: BoundedFrameCache,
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

    // Timeline Canvas Interaction (Playhead Scrubbing + Clip Drag-and-Drop Reordering)
    scrubbing_timeline: bool,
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

        let editor = Self {
            focus_handle,
            drawer_open: true,
            drawer_tab: DrawerTab::Media,
            timeline: TimelineState::new_empty(),
            loaded_media: None,
            frame_cache: BoundedFrameCache::new(),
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
        editor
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

    fn on_timeline_edited(&mut self, cx: &mut Context<Self>) {
        self.playing_clip_id = None;
        if self.is_playing {
            self.sync_audio_playback();
            self.sync_video_stream();
        } else {
            if let Some(old_ri) = self.live_render_image.take() {
                cx.drop_image(old_ri, None);
            }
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
        self.status_text = "Importing video & decoding real audio waveform…".into();
        cx.notify();

        let bg = cx.background_executor().clone();
        cx.spawn(async move |this, cx| {
            let probe_res = bg
                .spawn(async move {
                    let info = probe_video(&path)?;
                    let first_frame = extract_frame_bytes(&info.path, 0.2)
                        .ok()
                        .and_then(|(_, bytes)| decode_bytes_to_render_image(&bytes).ok());
                    let real_peaks = extract_real_waveform_peaks(&info.path, 220).ok();
                    Ok::<
                        (
                            MediaProbe,
                            Option<(Arc<RenderImage>, usize)>,
                            Option<Arc<[f32]>>,
                        ),
                        anyhow::Error,
                    >((info, first_frame, real_peaks))
                })
                .await;

            let _ = this.update(cx, |editor, cx| {
                editor.is_busy = false;
                editor.frame_cache.clear(cx);
                if let Some(old_ri) = editor.live_render_image.take() {
                    cx.drop_image(old_ri, None);
                }
                editor.current_frame_image = None;
                editor.last_requested_bucket = None;
                editor.queued_scrub_bucket = None;
                editor.playing_clip_id = None;

                match probe_res {
                    Ok((info, first_frame, real_peaks)) => {
                        let has_real_wave = real_peaks.is_some();
                        editor.timeline.load_single_source(
                            &info.file_name,
                            info.duration_secs,
                            real_peaks,
                        );
                        if let Some((ri, byte_len)) = first_frame {
                            let img = editor.frame_cache.insert(0, ri, byte_len, cx);
                            editor.current_frame_image = Some(img);
                            editor.last_requested_bucket = Some(0);
                        }
                        editor.last_export = None;
                        editor.status_text = format!(
                            "{} • {}×{} ({}) • {}{}",
                            info.file_name,
                            info.width,
                            info.height,
                            format_clock(info.duration_secs),
                            format_bytes(info.file_size_bytes),
                            if has_real_wave { " • Real Waveform" } else { "" }
                        )
                        .into();
                        editor.loaded_media = Some(info);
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
        let Some(target_t) = self.window_x_to_timeline_time(ev.position.x) else {
            return;
        };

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
            if let Some(target_t) = self.window_x_to_timeline_time(ev.position.x) {
                self.timeline.playhead_secs = target_t;
                self.request_frame_if_needed(cx);
                cx.notify();
            }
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

    fn render_header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let fps = self.measured_fps.round() as u32;
        let cache_kb = self.frame_cache.memory_kb();
        let left_pad = if cfg!(target_os = "macos") {
            px(80.)
        } else {
            px(14.)
        };

        let title = self
            .loaded_media
            .as_ref()
            .map(|m| m.file_name.clone())
            .unwrap_or_else(|| "Untitled Project".to_string());

        div()
            .h(px(48.))
            .w_full()
            .pl(left_pad)
            .pr_4()
            .bg(rgb(0x0D0E12))
            .border_b_1()
            .border_color(rgb(0x1F222B))
            .flex()
            .items_center()
            .justify_between()
            // Brand + Toggle Sidebar + Project Title
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2p5()
                    .child(img("skive-logo.svg").size(px(26.)))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(0xF9FAFB))
                            .child("SKIVE"),
                    )
                    .child(
                        div()
                            .px_1p5()
                            .py(px(1.))
                            .rounded(px(4.))
                            .bg(rgba(0xFF5A1F22))
                            .text_xs()
                            .text_color(rgb(0xFF8A5B))
                            .child(concat!("v", env!("CARGO_PKG_VERSION"))),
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
                            .px_2p5()
                            .py(px(3.))
                            .rounded(px(6.))
                            .bg(rgb(0x161820))
                            .text_xs()
                            .text_color(rgb(0x9CA3AF))
                            .child(title),
                    ),
            )
            // Right Actions: GPU Status + Conditional Update Pill + Open + Export
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2p5()
                    .when_some(self.available_update.clone(), |el, upd| {
                        let label = if self.is_updating {
                            "Updating…".to_string()
                        } else {
                            format!("Update {}", upd.tag)
                        };
                        el.child(
                            div()
                                .id("btn-in-app-update")
                                .px_3()
                                .py_1p5()
                                .rounded(px(7.))
                                .bg(rgb(0x10B981))
                                .cursor_pointer()
                                .hover(|s| s.bg(rgb(0x34D399)))
                                .flex()
                                .items_center()
                                .gap_1p5()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.install_available_update(cx);
                                }))
                                .child(
                                    svg()
                                        .path("icons/update.svg")
                                        .size(px(14.))
                                        .text_color(rgb(0x05120D)),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(0x05120D))
                                        .child(label),
                                ),
                        )
                    })
                    .child(
                        div()
                            .px_2p5()
                            .py(px(4.))
                            .rounded(px(6.))
                            .bg(rgb(0x14171F))
                            .text_xs()
                            .text_color(rgb(0x10B981))
                            .child(format!(
                                "● {} • {} FPS • {} KB RAM",
                                gpu_backend_label(),
                                fps,
                                cache_kb
                            )),
                    )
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
                            .px_3p5()
                            .py_1p5()
                            .rounded(px(7.))
                            .bg(rgb(0xFF5A1F))
                            .flex()
                            .items_center()
                            .gap_1p5()
                            .cursor_pointer()
                            .hover(|s| s.bg(rgb(0xFF6F3B)))
                            .on_click(cx.listener(|this, _, _, cx| this.trigger_export(cx)))
                            .child(
                                svg()
                                    .path("icons/export.svg")
                                    .size(px(14.))
                                    .text_color(rgb(0xFFFFFF)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(0xFFFFFF))
                                    .child(if self.is_busy { "Working…" } else { "Export" }),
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
            // Slim Clipchamp-style 50px Icon Rail
            .child(
                div()
                    .w(px(50.))
                    .h_full()
                    .bg(rgb(0x0D0E12))
                    .border_r_1()
                    .border_color(rgb(0x1D2029))
                    .py_3()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap_2p5()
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
            // Collapsible Clean Drawer (236px)
            .when(self.drawer_open, |el| {
                el.child(
                    div()
                        .w(px(236.))
                        .h_full()
                        .bg(rgb(0x12141B))
                        .border_r_1()
                        .border_color(rgb(0x1F232E))
                        .p_3p5()
                        .flex()
                        .flex_col()
                        .gap_3p5()
                        .child(match self.drawer_tab {
                            DrawerTab::Media => div()
                                .flex()
                                .flex_col()
                                .gap_3()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(0x9CA3AF))
                                        .child("MEDIA"),
                                )
                                .child(
                                    div()
                                        .id("btn-drop-import")
                                        .p_3()
                                        .rounded(px(8.))
                                        .bg(rgb(0x181B24))
                                        .border_1()
                                        .border_color(rgb(0x282D3C))
                                        .cursor_pointer()
                                        .hover(|s| s.border_color(rgb(0xFF5A1F)))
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
                                                .size(px(20.))
                                                .text_color(rgb(0xFF5A1F)),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0xF3F4F6))
                                                .child("Import Video"),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(0x6B7280))
                                                .child("MP4, MOV, MKV"),
                                        ),
                                )
                                .child(
                                    div()
                                        .id("btn-load-demo")
                                        .py_1p5()
                                        .px_3()
                                        .rounded(px(6.))
                                        .bg(rgb(0x1D212C))
                                        .border_1()
                                        .border_color(rgb(0x2D3344))
                                        .cursor_pointer()
                                        .hover(|s| s.bg(rgb(0x262C3A)))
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
                                                .size(px(14.))
                                                .text_color(rgb(0x10B981)),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(0xE5E7EB))
                                                .child("Load 36s Test Video"),
                                        ),
                                )
                                // Clean, spacious Export Quality selector (zero text overlap!)
                                .child(
                                    div()
                                        .pt_2()
                                        .flex()
                                        .flex_col()
                                        .gap_2()
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::BOLD)
                                                .text_color(rgb(0x9CA3AF))
                                                .child("EXPORT FORMAT"),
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
                                                    .rounded(px(7.))
                                                    .border_1()
                                                    .cursor_pointer()
                                                    .bg(if active {
                                                        rgba(0xFF5A1F20)
                                                    } else {
                                                        rgb(0x171A22)
                                                    })
                                                    .border_color(if active {
                                                        rgb(0xFF5A1F)
                                                    } else {
                                                        rgb(0x252A36)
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
                                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                                            .text_color(if active {
                                                                rgb(0xFFFFFF)
                                                            } else {
                                                                rgb(0xD1D5DB)
                                                            })
                                                            .child(preset.short_label()),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .text_color(if active {
                                                                rgb(0xFFB020)
                                                            } else {
                                                                rgb(0x6B7280)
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
                                            .rounded(px(7.))
                                            .bg(rgba(0x10B98118))
                                            .border_1()
                                            .border_color(rgb(0x10B981))
                                            .flex()
                                            .flex_col()
                                            .gap_1p5()
                                            .text_xs()
                                            .child(
                                                div()
                                                    .font_weight(gpui::FontWeight::BOLD)
                                                    .text_color(rgb(0x10B981))
                                                    .child(format!(
                                                        "{} • {} ms",
                                                        rec.preset.tag(),
                                                        rec.elapsed_ms
                                                    )),
                                            )
                                            .child(
                                                div()
                                                    .text_color(rgb(0x9CA3AF))
                                                    .truncate()
                                                    .child(rec.engine_used),
                                            )
                                            .child(
                                                div()
                                                    .id("btn-reveal")
                                                    .py_1()
                                                    .rounded(px(5.))
                                                    .bg(rgb(0x10B981))
                                                    .text_color(rgb(0x06110C))
                                                    .font_weight(gpui::FontWeight::BOLD)
                                                    .text_center()
                                                    .cursor_pointer()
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
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(0x9CA3AF))
                                        .child("SECTIONS & GROUPS"),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(0x9CA3AF))
                                        .child("Keep 1 simple track, or add extra sections and group them together like Clipchamp:"),
                                )
                                .child(icon_label_btn(
                                    "btn-add-overlay-sec",
                                    "icons/plus.svg",
                                    "Add Overlay Section",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.timeline.add_overlay_section();
                                        this.status_text = "Added overlay section track".into();
                                        cx.notify();
                                    }),
                                ))
                                .when(has_overlays, |el| {
                                    el.child(icon_label_btn(
                                        "btn-single-track",
                                        "icons/trash.svg",
                                        "Single-Section Mode",
                                        false,
                                        cx.listener(|this, _, _, cx| {
                                            this.timeline.clear_extra_sections();
                                            this.status_text = "Switched to clean single track".into();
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
                                        "Group Sections"
                                    },
                                    active_group.is_some(),
                                    cx.listener(|this, _, _, cx| {
                                        this.do_group_or_ungroup(false, cx)
                                    }),
                                ))
                                .child(
                                    div()
                                        .p_2p5()
                                        .rounded(px(7.))
                                        .bg(rgb(0x171A22))
                                        .text_xs()
                                        .text_color(rgb(0x9CA3AF))
                                        .child("Tip: Shift+Click clips on the timeline to pick specific sections, then click Group."),
                                ),
                        }),
                )
            })
    }

    /// Clean video monitor + full Player Deck (-30s, -10s, Play/Pause, +10s, +30s, Mute/Unmute, Volume)
    fn render_preview_and_player(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let total = self.timeline.total_duration();
        let playhead = self.timeline.playhead_secs;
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
            .bg(rgb(0x090A0D))
            .px_5()
            .pt_4()
            .pb_3()
            .flex()
            .flex_col()
            .gap_3()
            // 1. Video Monitor + Native GPUI External File Drag-and-Drop Target
            .child(
                div()
                    .id("video-preview-stage")
                    .flex_1()
                    .w_full()
                    .rounded(px(10.))
                    .bg(rgb(0x0F1117))
                    .border_1()
                    .border_color(rgb(0x212530))
                    .drag_over::<ExternalPaths>(|style, _, _, _| {
                        style
                            .border_2()
                            .border_color(rgb(0xFF5A1F))
                            .bg(rgba(0xFF5A1F14))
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
                        el.cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| this.prompt_open_video(cx)))
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .items_center()
                                    .gap_3()
                                    .child(img("skive-logo.svg").size(px(48.)))
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(0xE5E7EB))
                                            .child("Drop a video here to preview & edit"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(0x6B7280))
                                            .child("Supports MP4, MOV, MKV, WMV • Or click anywhere to browse"),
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
                                        .size(px(28.))
                                        .text_color(rgb(0xFF5A1F)),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(0x9CA3AF))
                                        .child("Decoding video frame…"),
                                ),
                        )
                    })
                    .when(self.muted, |el| {
                        el.child(
                            div()
                                .absolute()
                                .top_3()
                                .right_3()
                                .px_2p5()
                                .py_1()
                                .rounded(px(6.))
                                .bg(rgba(0x0D0E12D9))
                                .flex()
                                .items_center()
                                .gap_1p5()
                                .child(
                                    svg()
                                        .path("icons/volume-mute.svg")
                                        .size(px(14.))
                                        .text_color(rgb(0xEF4444)),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(0xFCA5A5))
                                        .child("Muted"),
                                ),
                        )
                    }),
            )
            // 2. Full Preview Player Control Bar (Audio Mute/Volume | -30s -10s Play/Pause +10s +30s | Time & Speed)
            .child(
                div()
                    .h(px(46.))
                    .w_full()
                    .px_4()
                    .rounded(px(9.))
                    .bg(rgb(0x13161E))
                    .border_1()
                    .border_color(rgb(0x212633))
                    .flex()
                    .items_center()
                    .justify_between()
                    // Left: Mute / Unmute Icon + Interactive Volume Slider
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2p5()
                            .w(px(190.))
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
                                    .w(px(88.))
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
                                                    bounds.origin.y + bounds.size.height * 0.5 - px(2.5);
                                                window.paint_quad(quad(
                                                    Bounds {
                                                        origin: point(bounds.origin.x, track_y),
                                                        size: size(bounds.size.width, px(5.)),
                                                    },
                                                    px(2.5),
                                                    rgb(0x272C3A),
                                                    px(0.),
                                                    gpui::transparent_black(),
                                                    Default::default(),
                                                ));
                                                let fill_w = bounds.size.width * eff_vol;
                                                if f32::from(fill_w) > 1.0 {
                                                    window.paint_quad(quad(
                                                        Bounds {
                                                            origin: point(bounds.origin.x, track_y),
                                                            size: size(fill_w, px(5.)),
                                                        },
                                                        px(2.5),
                                                        rgb(0xFF5A1F),
                                                        px(0.),
                                                        gpui::transparent_black(),
                                                        Default::default(),
                                                    ));
                                                }
                                                let knob_x = (bounds.origin.x + fill_w - px(5.))
                                                    .max(bounds.origin.x);
                                                window.paint_quad(quad(
                                                    Bounds {
                                                        origin: point(
                                                            knob_x,
                                                            bounds.origin.y
                                                                + bounds.size.height * 0.5
                                                                - px(5.),
                                                        ),
                                                        size: size(px(10.), px(10.)),
                                                    },
                                                    px(5.),
                                                    rgb(0xFFFFFF),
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
                                    .text_color(rgb(0x9CA3AF))
                                    .child(format!("{}%", (eff_vol * 100.0).round() as u32)),
                            ),
                    )
                    // Center: -30s | -10s | PLAY/PAUSE | +10s | +30s
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(skip_pill_btn(
                                "btn-back-30",
                                "icons/rewind.svg",
                                "30s",
                                true,
                                cx.listener(|this, _, _, cx| this.skip_seconds(-30.0, cx)),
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
                                    .h(px(34.))
                                    .rounded(px(17.))
                                    .bg(rgb(0xFF5A1F))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(rgb(0xFF713D)))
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
                                            .size(px(16.))
                                            .text_color(rgb(0xFFFFFF)),
                                    ),
                            )
                            .child(skip_pill_btn(
                                "btn-fwd-10",
                                "icons/forward.svg",
                                "10s",
                                false,
                                cx.listener(|this, _, _, cx| this.skip_seconds(10.0, cx)),
                            ))
                            .child(skip_pill_btn(
                                "btn-fwd-30",
                                "icons/forward.svg",
                                "30s",
                                false,
                                cx.listener(|this, _, _, cx| this.skip_seconds(30.0, cx)),
                            )),
                    )
                    // Right: Clean Clock + Speed Toggle
                    .child(
                        div()
                            .w(px(190.))
                            .flex()
                            .items_center()
                            .justify_end()
                            .gap_2p5()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xF3F4F6))
                                    .child(format!(
                                        "{} / {}",
                                        format_clock(playhead),
                                        format_clock(total)
                                    )),
                            )
                            .child(
                                div()
                                    .id("btn-speed")
                                    .px_2()
                                    .py(px(3.))
                                    .rounded(px(5.))
                                    .bg(rgb(0x1C202B))
                                    .text_xs()
                                    .text_color(rgb(0xFFB020))
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.playback_rate = if this.playback_rate < 1.0 {
                                            1.0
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
        let drag_from = self.dragging_clip_idx;
        let drag_to = self.drag_hover_target_idx;
        let bounds_cell = self.timeline_bounds.clone();

        div()
            .h(px(216.))
            .w_full()
            .bg(rgb(0x0D0F14))
            .border_t_1()
            .border_color(rgb(0x1E222D))
            .flex()
            .flex_col()
            // 1. Minimal Icon Action Strip + Zoom In / Zoom Out Controls
            .child(
                div()
                    .h(px(40.))
                    .w_full()
                    .px_4()
                    .border_b_1()
                    .border_color(rgb(0x1A1E28))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(icon_label_btn(
                                "tl-split",
                                "icons/scissors.svg",
                                "Split",
                                true,
                                cx.listener(|this, _, _, cx| this.do_split(cx)),
                            ))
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
                                cx.listener(|this, _, _, cx| this.do_group_or_ungroup(false, cx)),
                            ))
                            .child(icon_label_btn(
                                "tl-add-section",
                                "icons/plus.svg",
                                "Section",
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.timeline.add_overlay_section();
                                    this.status_text =
                                        "Added overlay section (click Group to link sections)".into();
                                    cx.notify();
                                }),
                            ))
                            .child(icon_label_btn(
                                "tl-delete",
                                "icons/trash.svg",
                                "Delete",
                                false,
                                cx.listener(|this, _, _, cx| {
                                    if this.timeline.ripple_delete_selected() {
                                        this.on_timeline_edited(cx);
                                        this.status_text = "Deleted selected section(s)".into();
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
                            }),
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
                                            .rounded(px(5.))
                                            .bg(rgb(0x181B24))
                                            .border_1()
                                            .border_color(rgb(0x262B38))
                                            .text_xs()
                                            .text_color(if zoom_level > 1.05 {
                                                rgb(0xFFB020)
                                            } else {
                                                rgb(0x9CA3AF)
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
            // 2. Empty GPUI Drag-and-Drop Timeline Component (when 0 videos loaded) OR Seconds Ruler + 120Hz GPU Canvas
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
                            .rounded(px(9.))
                            .bg(rgb(0x11141C))
                            .border_2()
                            .border_dashed()
                            .border_color(rgb(0x282F40))
                            .cursor_pointer()
                            .hover(|s| s.border_color(rgb(0xFF5A1F)).bg(rgb(0x151923)))
                            .drag_over::<ExternalPaths>(|style, _, _, _| {
                                style
                                    .border_color(rgb(0xFF5A1F))
                                    .bg(rgba(0xFF5A1F1A))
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
                            .gap_2()
                            .child(
                                svg()
                                    .path("icons/folder.svg")
                                    .size(px(22.))
                                    .text_color(rgb(0xFF5A1F)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xE5E7EB))
                                    .child("Timeline is empty — drag & drop a video clip here"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x6B7280))
                                    .child("Or click here to import MP4, MOV, MKV"),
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
                    .flex_col()
                    .gap_1()
                    // Adaptive Seconds / Minutes Ruler Labels (`0s`, `15s`, `01:00`, `15:00`)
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
                                    .text_color(rgb(0x9CA3AF))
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
                                            px(8.),
                                            rgb(0x13161F),
                                            px(1.),
                                            rgb(0x212634),
                                            Default::default(),
                                        ));

                                        let t_to_frac = |t: f64| -> f32 {
                                            ((t - view_start) / vis_dur) as f32
                                        };

                                        // Ruler Tick Bar (top 18px)
                                        let ruler_h = px(18.);
                                        window.paint_quad(fill(
                                            Bounds {
                                                origin: point(ox, oy + ruler_h),
                                                size: size(w, px(1.)),
                                            },
                                            rgb(0x202533),
                                        ));
                                        let ticks = (32.0 * zoom_level.sqrt()).round() as usize;
                                        let ticks = ticks.clamp(32, 96);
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
                                                if major { rgb(0x6B7280) } else { rgb(0x2B3040) },
                                            ));
                                        }

                                        let has_ov = !overlays.is_empty();
                                        let main_top = if has_ov { oy + px(54.) } else { oy + px(28.) };
                                        let main_h = if has_ov {
                                            (h - px(66.)).max(px(40.))
                                        } else {
                                            (h - px(40.)).max(px(56.))
                                        };

                                        // Optional Secondary Overlay Section Track
                                        if has_ov {
                                            let ov_top = oy + px(24.);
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
                                                        rgb(0x10B981)
                                                    } else {
                                                        rgb(ov.accent_rgb)
                                                    },
                                                    Default::default(),
                                                ));
                                            }
                                        }

                                        // Main Video Section Clips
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

                                            let mut fill_col = rgb(clip.accent_rgb);
                                            fill_col.a = if is_dragged {
                                                0.42
                                            } else if is_sel {
                                                0.25
                                            } else {
                                                0.13
                                            };
                                            let border_col = if is_dragged {
                                                rgb(0xFFFFFF)
                                            } else if is_sel {
                                                rgb(clip.accent_rgb)
                                            } else {
                                                rgb(0x2D3343)
                                            };

                                            window.paint_quad(quad(
                                                Bounds {
                                                    origin: point(cx_start, main_top),
                                                    size: size(cw, main_h),
                                                },
                                                px(6.),
                                                fill_col,
                                                px(if is_sel || is_dragged { 2.0 } else { 1.0 }),
                                                border_col,
                                                Default::default(),
                                            ));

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
                                                let mid_y = main_top + main_h * 0.55;
                                                let max_amp = main_h * 0.36;
                                                let mut w_col = rgb(clip.accent_rgb);
                                                w_col.a = if is_sel { 0.85 } else { 0.45 };

                                                for b in 0..bars {
                                                    let idx_p = p_start + (b * vis_peaks) / bars;
                                                    let amp = clip.peaks[idx_p];
                                                    let bh = (max_amp * amp).max(px(2.));
                                                    let bx =
                                                        cx_start + px(5.0 + (b as f32) * step_px);
                                                    window.paint_quad(fill(
                                                        Bounds {
                                                            origin: point(bx, mid_y - bh * 0.5),
                                                            size: size(px(1.8), bh),
                                                        },
                                                        w_col,
                                                    ));
                                                }
                                            }
                                        }

                                        for (_gid, gx_start, gx_end) in group_spans {
                                            let gw = (gx_end - gx_start).max(px(8.));
                                            window.paint_quad(quad(
                                                Bounds {
                                                    origin: point(gx_start, main_top - px(6.)),
                                                    size: size(gw, px(4.)),
                                                },
                                                px(2.),
                                                rgb(0x10B981),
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
                                                rgb(0x3B4256),
                                                px(0.),
                                                gpui::transparent_black(),
                                                Default::default(),
                                            ));
                                        }

                                        let ph_frac = t_to_frac(playhead);
                                        if (-0.01..=1.01).contains(&ph_frac) {
                                            let ph_x = ox + w * ph_frac.clamp(0.0, 1.0);
                                            window.paint_quad(fill(
                                                Bounds {
                                                    origin: point(ph_x - px(1.), oy),
                                                    size: size(px(2.), h),
                                                },
                                                rgb(0xFF5A1F),
                                            ));
                                            window.paint_quad(quad(
                                                Bounds {
                                                    origin: point(ph_x - px(5.), oy),
                                                    size: size(px(10.), px(9.)),
                                                },
                                                px(3.),
                                                rgb(0xFF5A1F),
                                                px(0.),
                                                gpui::transparent_black(),
                                                Default::default(),
                                            ));
                                        }
                                    },
                                )
                                .size_full(),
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
        .w(px(30.))
        .h(px(30.))
        .rounded(px(6.))
        .cursor_pointer()
        .bg(if active {
            rgba(0xFF5A1F26)
        } else {
            rgb(0x181B24)
        })
        .border_1()
        .border_color(if active {
            rgb(0xFF5A1F)
        } else {
            rgb(0x262B38)
        })
        .hover(|s| s.bg(rgb(0x232836)))
        .flex()
        .items_center()
        .justify_center()
        .on_click(on_click)
        .child(svg().path(icon_path).size(px(15.)).text_color(if active {
            rgb(0xFF7A45)
        } else {
            rgb(0xD1D5DB)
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
        .py_1p5()
        .rounded(px(6.))
        .cursor_pointer()
        .bg(if accent {
            rgba(0xFF5A1F24)
        } else {
            rgb(0x181B24)
        })
        .border_1()
        .border_color(if accent {
            rgb(0xFF5A1F)
        } else {
            rgb(0x262B38)
        })
        .hover(|s| s.bg(rgb(0x232836)))
        .flex()
        .items_center()
        .gap_1p5()
        .on_click(on_click)
        .child(svg().path(icon_path).size(px(14.)).text_color(if accent {
            rgb(0xFF7A45)
        } else {
            rgb(0xD1D5DB)
        }))
        .child(
            div()
                .text_xs()
                .font_weight(gpui::FontWeight::MEDIUM)
                .text_color(if accent {
                    rgb(0xFFFFFF)
                } else {
                    rgb(0xE5E7EB)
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
        .px_2p5()
        .h(px(30.))
        .rounded(px(15.))
        .bg(rgb(0x1B1F2A))
        .border_1()
        .border_color(rgb(0x2A3040))
        .cursor_pointer()
        .hover(|s| s.bg(rgb(0x252B3A)))
        .flex()
        .items_center()
        .gap_1()
        .on_click(on_click)
        .when(icon_first, |el| {
            el.child(
                svg()
                    .path(icon_path)
                    .size(px(13.))
                    .text_color(rgb(0xD1D5DB)),
            )
            .child(div().text_xs().text_color(rgb(0xE5E7EB)).child(label))
        })
        .when(!icon_first, |el| {
            el.child(div().text_xs().text_color(rgb(0xE5E7EB)).child(label))
                .child(
                    svg()
                        .path(icon_path)
                        .size(px(13.))
                        .text_color(rgb(0xD1D5DB)),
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
        .w(px(36.))
        .h(px(36.))
        .rounded(px(8.))
        .cursor_pointer()
        .bg(if active {
            rgba(0xFF5A1F26)
        } else {
            gpui::transparent_black().into()
        })
        .hover(|s| s.bg(rgb(0x191D26)))
        .flex()
        .items_center()
        .justify_center()
        .on_click(on_click)
        .child(svg().path(icon_path).size(px(18.)).text_color(if active {
            rgb(0xFF5A1F)
        } else {
            rgb(0x9CA3AF)
        }))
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
            .bg(rgb(0x090A0D))
            .text_color(rgb(0xE5E7EB))
            .flex()
            .flex_col()
            .child(self.render_header(cx))
            .child(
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
