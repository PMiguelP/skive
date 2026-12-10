use gpui::SharedString;
use smallvec::SmallVec;
use std::collections::VecDeque;
use std::sync::Arc;

/// Immutable `Arc<[f32]>` waveform + `SharedString` title so 120Hz renders & Undo snapshots do zero heap copies.
#[derive(Clone, Debug)]
pub struct ClipSegment {
    pub id: u64,
    pub name: SharedString,
    pub source_start: f64,
    pub source_end: f64,
    pub accent_rgb: u32,
    pub group_id: Option<u32>,
    pub muted: bool,
    pub peaks: Arc<[f32]>,
}

impl ClipSegment {
    pub fn duration(&self) -> f64 {
        (self.source_end - self.source_start).max(0.1)
    }
}

/// Optional secondary overlay/title sections (Clipchamp style: 1 clean track by default, or grouped multi-sections).
#[derive(Clone, Debug)]
pub struct OverlaySection {
    pub start_secs: f64,
    pub end_secs: f64,
    pub group_id: Option<u32>,
    pub accent_rgb: u32,
}

#[derive(Clone, Debug)]
struct Snapshot {
    clips: Vec<ClipSegment>,
    overlays: Vec<OverlaySection>,
    selected_ids: Vec<u64>,
    in_point: f64,
    out_point: f64,
}

pub const MAX_UNDO_HISTORY: usize = 24;

#[derive(Clone, Debug)]
pub struct TimelineState {
    pub clips: Vec<ClipSegment>,
    pub overlays: Vec<OverlaySection>,
    pub selected_ids: Vec<u64>,
    pub playhead_secs: f64,
    pub in_point: f64,
    pub out_point: f64,
    pub zoom: f64,
    pub view_start_secs: f64,
    pub snap_enabled: bool,
    pub keyframes: Arc<[f64]>,
    pub source_fps: f64,
    next_id: u64,
    next_group_id: u32,
    undo_stack: VecDeque<Snapshot>,
}

impl TimelineState {
    pub fn new_empty() -> Self {
        Self {
            clips: Vec::new(),
            overlays: Vec::new(),
            selected_ids: Vec::new(),
            playhead_secs: 0.0,
            in_point: 0.0,
            out_point: 0.0,
            zoom: 1.0,
            view_start_secs: 0.0,
            snap_enabled: true,
            keyframes: Arc::from([]),
            source_fps: 30.0,
            next_id: 1,
            next_group_id: 1,
            undo_stack: VecDeque::with_capacity(MAX_UNDO_HISTORY),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }

    #[cfg(test)]
    pub fn new_demo() -> Self {
        // Default 45-second timeline so -30s, -10s, +10s, +30s buttons are immediately testable!
        let clips = vec![
            ClipSegment {
                id: 1,
                name: "Intro.mp4".into(),
                source_start: 0.0,
                source_end: 12.0,
                accent_rgb: 0x5A6037,
                group_id: Some(1),
                muted: false,
                peaks: synth_peaks(11, 72),
            },
            ClipSegment {
                id: 2,
                name: "Main Cut.mp4".into(),
                source_start: 12.0,
                source_end: 31.0,
                accent_rgb: 0x7A824B,
                group_id: Some(1),
                muted: false,
                peaks: synth_peaks(37, 110),
            },
            ClipSegment {
                id: 3,
                name: "Outro.mp4".into(),
                source_start: 31.0,
                source_end: 45.0,
                accent_rgb: 0x8C7A52,
                group_id: None,
                muted: false,
                peaks: synth_peaks(73, 72),
            },
        ];
        Self {
            clips,
            overlays: Vec::new(), // Starts clean as 1 section; user can add & group sections anytime!
            selected_ids: vec![1, 2],
            playhead_secs: 6.0,
            in_point: 0.0,
            out_point: 45.0,
            zoom: 1.0,
            view_start_secs: 0.0,
            snap_enabled: true,
            keyframes: Arc::from([0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0]),
            source_fps: 30.0,
            next_id: 10,
            next_group_id: 2,
            undo_stack: VecDeque::with_capacity(MAX_UNDO_HISTORY),
        }
    }

    pub fn load_single_source(
        &mut self,
        file_name: &str,
        duration_secs: f64,
        real_peaks: Option<Arc<[f32]>>,
        keyframes: Arc<[f64]>,
        fps: f64,
    ) {
        self.undo_stack.clear();
        self.overlays.clear();
        let dur = duration_secs.max(0.5);
        let id = self.next_id;
        self.next_id += 1;
        let peaks = real_peaks.unwrap_or_else(|| synth_peaks(file_name.len() as u64 + 19, 180));
        self.clips = vec![ClipSegment {
            id,
            name: SharedString::from(file_name.to_string()),
            source_start: 0.0,
            source_end: dur,
            accent_rgb: 0x5A6037,
            group_id: None,
            muted: false,
            peaks,
        }];
        self.selected_ids = vec![id];
        self.playhead_secs = 0.0;
        self.in_point = 0.0;
        self.out_point = dur;
        self.zoom = 1.0;
        self.view_start_secs = 0.0;
        self.keyframes = keyframes;
        self.source_fps = fps.clamp(1.0, 240.0);
    }

    /// Streams real decoded RMS waveform peaks into the active clip(s) once background audio analysis completes.
    pub fn apply_real_peaks(&mut self, real_peaks: Arc<[f32]>, source_duration: f64) {
        if self.clips.is_empty() || real_peaks.is_empty() {
            return;
        }
        let src_dur = source_duration.max(0.5);
        let n = real_peaks.len();
        for clip in &mut self.clips {
            let f0 = (clip.source_start / src_dur).clamp(0.0, 1.0);
            let f1 = (clip.source_end / src_dur).clamp(f0, 1.0);
            let p0 = ((f0 * n as f64).floor() as usize).min(n.saturating_sub(1));
            let p1 = ((f1 * n as f64).ceil() as usize).clamp(p0 + 1, n);
            clip.peaks = Arc::from(&real_peaks[p0..p1]);
        }
    }

    /// Returns the ordered list of `(source_start, source_end)` clip segments for multi-clip concat export!
    pub fn export_segments(&self) -> Vec<(f64, f64)> {
        self.clips
            .iter()
            .filter(|c| c.source_end > c.source_start + 0.05)
            .map(|c| (c.source_start, c.source_end))
            .collect()
    }

    pub fn visible_duration(&self) -> f64 {
        (self.total_duration() / self.zoom.clamp(1.0, 16.0)).max(0.25)
    }

    pub fn max_view_start(&self) -> f64 {
        (self.total_duration() - self.visible_duration()).max(0.0)
    }

    pub fn clamp_viewport(&mut self) {
        self.zoom = self.zoom.clamp(1.0, 16.0);
        self.view_start_secs = self.view_start_secs.clamp(0.0, self.max_view_start());
    }

    /// Zooms smoothly centered around the playhead so the active cut stays locked in view.
    pub fn zoom_by(&mut self, factor: f64) {
        let old_vis = self.visible_duration();
        let anchor_frac = ((self.playhead_secs - self.view_start_secs) / old_vis).clamp(0.0, 1.0);
        self.zoom = (self.zoom * factor).clamp(1.0, 16.0);
        let new_vis = self.visible_duration();
        self.view_start_secs = self.playhead_secs - anchor_frac * new_vis;
        self.clamp_viewport();
    }

    pub fn zoom_reset(&mut self) {
        self.zoom = 1.0;
        self.view_start_secs = 0.0;
    }

    pub fn pan_by_fraction(&mut self, delta_frac: f64) {
        let shift = delta_frac * self.visible_duration();
        self.view_start_secs += shift;
        self.clamp_viewport();
    }

    pub fn ensure_playhead_visible(&mut self) {
        let vis = self.visible_duration();
        if self.playhead_secs < self.view_start_secs {
            self.view_start_secs = self.playhead_secs;
        } else if self.playhead_secs > self.view_start_secs + vis {
            self.view_start_secs = self.playhead_secs - vis * 0.85;
        }
        self.clamp_viewport();
    }

    pub fn viewport_frac_to_time(&self, frac: f32) -> f64 {
        (self.view_start_secs + (frac.clamp(0.0, 1.0) as f64) * self.visible_duration())
            .clamp(0.0, self.total_duration())
    }

    pub fn clip_index_at_time(&self, timeline_t: f64) -> Option<usize> {
        self.timeline_to_source(timeline_t).map(|(idx, _, _)| idx)
    }

    /// Drag-and-drop reorder of a clip segment on the magnetic timeline with Undo support.
    pub fn move_clip(&mut self, from_idx: usize, to_idx: usize) -> bool {
        if from_idx >= self.clips.len() || to_idx >= self.clips.len() || from_idx == to_idx {
            return false;
        }
        self.push_undo();
        let clip = self.clips.remove(from_idx);
        let moved_id = clip.id;
        self.clips.insert(to_idx, clip);
        self.selected_ids = vec![moved_id];
        true
    }

    pub fn total_duration(&self) -> f64 {
        if self.clips.is_empty() {
            return 0.0;
        }
        self.clips.iter().map(|c| c.duration()).sum::<f64>().max(0.5)
    }

    /// Generates clean adaptive second / minute labels (`0s`, `15s`, `01:00`, `15:00`) for the timeline ruler.
    /// Uses stack-allocated `SmallVec` so 120Hz renders avoid extra Vec heap churn.
    pub fn ruler_time_labels(&self, count: usize) -> SmallVec<[SharedString; 12]> {
        let vis = self.visible_duration();
        let n = count.clamp(2, 12);
        let mut out = SmallVec::with_capacity(n);
        for i in 0..n {
            let frac = (i as f64) / ((n - 1) as f64);
            let t = (self.view_start_secs + frac * vis).max(0.0);
            out.push(SharedString::from(format_ruler_time(t, vis)));
        }
        out
    }

    /// Maps source-media keyframes onto active timeline coordinates (Avidemux-style I-frame map).
    pub fn timeline_keyframes(&self) -> Vec<f64> {
        if self.keyframes.is_empty() || self.clips.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut cursor = 0.0;
        for clip in &self.clips {
            let start_idx = self
                .keyframes
                .partition_point(|&kf| kf < clip.source_start - 1e-4);
            for &kf in &self.keyframes[start_idx..] {
                if kf > clip.source_end + 1e-4 {
                    break;
                }
                let tl_t = cursor + (kf - clip.source_start).max(0.0);
                if out.last().map(|&prev: &f64| (tl_t - prev).abs() > 0.02).unwrap_or(true) {
                    out.push(tl_t);
                }
            }
            cursor += clip.duration();
        }
        out
    }

    /// Returns `true` when the current source timestamp lands on (or within half a frame of) an I-frame.
    pub fn is_playhead_on_keyframe(&self) -> bool {
        if self.keyframes.is_empty() {
            return false;
        }
        let Some((_, _, src_t)) = self.timeline_to_source(self.playhead_secs) else {
            return false;
        };
        let tol = (0.75 / self.source_fps.max(1.0)).max(0.03);
        let idx = self.keyframes.partition_point(|&kf| kf < src_t);
        if idx < self.keyframes.len() && (self.keyframes[idx] - src_t).abs() <= tol {
            return true;
        }
        if idx > 0 && (src_t - self.keyframes[idx - 1]).abs() <= tol {
            return true;
        }
        false
    }

    /// Avidemux-style jump to previous or next keyframe (I-frame) on the timeline.
    pub fn jump_keyframe(&mut self, forward: bool) -> Option<f64> {
        let kfs = self.timeline_keyframes();
        if kfs.is_empty() {
            return None;
        }
        let cur = self.playhead_secs;
        let target = if forward {
            kfs.iter().copied().find(|&t| t > cur + 0.04)
        } else {
            kfs.iter().rev().copied().find(|&t| t < cur - 0.04)
        }?;
        self.playhead_secs = target.clamp(0.0, self.total_duration());
        self.ensure_playhead_visible();
        Some(self.playhead_secs)
    }

    /// Avidemux-style exact single-frame step (`-1` or `+1` frame based on source FPS).
    pub fn step_frames(&mut self, delta_frames: i32) {
        let step = (delta_frames as f64) / self.source_fps.clamp(1.0, 240.0);
        self.seek_relative(step);
        self.ensure_playhead_visible();
    }

    /// Clipchamp + Avidemux magnetic snapping to clip boundaries and I-frames.
    /// Returns `(final_time, Some(snapped_time))` when snapped, or `(raw_time, None)` otherwise.
    pub fn snap_time(&self, raw_t: f64) -> (f64, Option<f64>) {
        if !self.snap_enabled || self.clips.is_empty() {
            return (raw_t, None);
        }
        let threshold = (self.visible_duration() * 0.014).clamp(0.04, 0.45);
        let mut best_t = raw_t;
        let mut best_dist = threshold;
        let mut snapped = false;

        // 1. Snap to clip cut boundaries
        let mut cursor = 0.0;
        for clip in &self.clips {
            for edge in [cursor, cursor + clip.duration()] {
                let d = (raw_t - edge).abs();
                if d < best_dist {
                    best_dist = d;
                    best_t = edge;
                    snapped = true;
                }
            }
            cursor += clip.duration();
        }

        // 2. Snap to keyframes (ideal for zero-copy lossless cuts!)
        if !self.keyframes.is_empty() {
            let kfs = self.timeline_keyframes();
            let idx = kfs.partition_point(|&kf| kf < raw_t);
            for &cand_idx in &[idx.saturating_sub(1), idx] {
                if let Some(&kf) = kfs.get(cand_idx) {
                    let d = (raw_t - kf).abs();
                    if d < best_dist {
                        best_dist = d;
                        best_t = kf;
                        snapped = true;
                    }
                }
            }
        }

        if snapped {
            (best_t.clamp(0.0, self.total_duration()), Some(best_t))
        } else {
            (raw_t, None)
        }
    }

    fn push_undo(&mut self) {
        if self.undo_stack.len() >= MAX_UNDO_HISTORY {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(Snapshot {
            clips: self.clips.clone(),
            overlays: self.overlays.clone(),
            selected_ids: self.selected_ids.clone(),
            in_point: self.in_point,
            out_point: self.out_point,
        });
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn undo(&mut self) -> bool {
        if let Some(snap) = self.undo_stack.pop_back() {
            self.clips = snap.clips;
            self.overlays = snap.overlays;
            self.selected_ids = snap.selected_ids;
            let total = self.total_duration();
            self.in_point = snap.in_point.min(total);
            self.out_point = snap.out_point.min(total);
            self.playhead_secs = self.playhead_secs.clamp(0.0, total);
            true
        } else {
            false
        }
    }

    /// Selects a clip (and if it belongs to a Group, selects all clips in that Group; `additive` toggles multi-select).
    pub fn select_clip_at_index(&mut self, idx: usize, additive: bool) {
        let Some(clip) = self.clips.get(idx) else {
            return;
        };
        let mut ids_to_add = vec![clip.id];
        if let Some(gid) = clip.group_id {
            for c in &self.clips {
                if c.group_id == Some(gid) && !ids_to_add.contains(&c.id) {
                    ids_to_add.push(c.id);
                }
            }
        }

        if additive {
            for id in ids_to_add {
                if !self.selected_ids.contains(&id) {
                    self.selected_ids.push(id);
                }
            }
        } else {
            self.selected_ids = ids_to_add;
        }
    }

    /// Returns `Some(group_id)` if the current selection already forms an active group.
    pub fn active_selection_group(&self) -> Option<u32> {
        let first_id = *self.selected_ids.first()?;
        let first_clip = self.clips.iter().find(|c| c.id == first_id)?;
        first_clip.group_id
    }

    /// Groups selected sections together (or if only 1 clip is selected, groups it with its neighbor so 1-click Grouping always works!).
    pub fn group_selection(&mut self) -> Option<u32> {
        if self.clips.len() < 2 && self.overlays.is_empty() {
            return None;
        }
        self.push_undo();
        let gid = self.next_group_id;
        self.next_group_id += 1;

        if self.selected_ids.len() >= 2 {
            for clip in &mut self.clips {
                if self.selected_ids.contains(&clip.id) {
                    clip.group_id = Some(gid);
                }
            }
        } else {
            // 1-click intuitive behavior: group the active clip with its neighbor section!
            let primary_idx = self
                .selected_ids
                .first()
                .and_then(|id| self.clips.iter().position(|c| c.id == *id))
                .unwrap_or(0);
            let partner_idx = if primary_idx + 1 < self.clips.len() {
                primary_idx + 1
            } else {
                primary_idx.saturating_sub(1)
            };
            let mut new_sel = Vec::new();
            for idx in [primary_idx, partner_idx] {
                if let Some(c) = self.clips.get_mut(idx) {
                    c.group_id = Some(gid);
                    if !new_sel.contains(&c.id) {
                        new_sel.push(c.id);
                    }
                }
            }
            self.selected_ids = new_sel;
        }

        // Also link any overlapping overlay section at the playhead into this group
        let ph = self.playhead_secs;
        for ov in &mut self.overlays {
            if ph >= ov.start_secs && ph <= ov.end_secs {
                ov.group_id = Some(gid);
            }
        }

        Some(gid)
    }

    /// Ungroups any grouped sections in the current selection.
    pub fn ungroup_selection(&mut self) -> bool {
        let Some(gid) = self.active_selection_group() else {
            return false;
        };
        self.push_undo();
        for clip in &mut self.clips {
            if clip.group_id == Some(gid) {
                clip.group_id = None;
            }
        }
        for ov in &mut self.overlays {
            if ov.group_id == Some(gid) {
                ov.group_id = None;
            }
        }
        if let Some(&first) = self.selected_ids.first() {
            self.selected_ids = vec![first];
        }
        true
    }

    /// Adds a Clipchamp-style secondary Section block above the main track (and auto-groups if overlapping).
    pub fn add_overlay_section(&mut self) {
        self.push_undo();
        let total = self.total_duration();
        let start = self.playhead_secs.min((total - 1.0).max(0.0));
        let end = (start + (total * 0.28).clamp(2.0, 10.0)).min(total);
        let group_id = self.active_selection_group();

        self.overlays.push(OverlaySection {
            start_secs: start,
            end_secs: end,
            group_id,
            accent_rgb: 0x8E9660,
        });
    }

    pub fn clear_extra_sections(&mut self) {
        if !self.overlays.is_empty() {
            self.push_undo();
            self.overlays.clear();
        }
    }

    pub fn seek_relative(&mut self, delta_secs: f64) {
        let total = self.total_duration();
        self.playhead_secs = (self.playhead_secs + delta_secs).clamp(0.0, total);
    }

    pub fn timeline_to_source(&self, timeline_t: f64) -> Option<(usize, &ClipSegment, f64)> {
        let mut cursor = 0.0;
        let clamped = timeline_t.clamp(0.0, self.total_duration());
        for (idx, clip) in self.clips.iter().enumerate() {
            let dur = clip.duration();
            if clamped <= cursor + dur || idx + 1 == self.clips.len() {
                let offset = (clamped - cursor).clamp(0.0, dur);
                return Some((idx, clip, clip.source_start + offset));
            }
            cursor += dur;
        }
        None
    }

    pub fn split_at_playhead(&mut self) -> bool {
        let mut cursor = 0.0;
        let t = self.playhead_secs;
        for idx in 0..self.clips.len() {
            let dur = self.clips[idx].duration();
            let local = t - cursor;
            if local > 0.15 && local < dur - 0.15 {
                self.push_undo();
                let orig = self.clips[idx].clone();
                let split_ratio = (local / dur).clamp(0.1, 0.9);
                let split_peak_idx = ((orig.peaks.len() as f64 * split_ratio).round() as usize)
                    .clamp(1, orig.peaks.len().saturating_sub(1));
                let mid_source = orig.source_start + local;

                let left = ClipSegment {
                    id: orig.id,
                    name: orig.name.clone(),
                    source_start: orig.source_start,
                    source_end: mid_source,
                    accent_rgb: orig.accent_rgb,
                    group_id: orig.group_id,
                    muted: orig.muted,
                    peaks: Arc::from(&orig.peaks[..split_peak_idx]),
                };
                let new_id = self.next_id;
                self.next_id += 1;
                let right = ClipSegment {
                    id: new_id,
                    name: orig.name,
                    source_start: mid_source,
                    source_end: orig.source_end,
                    accent_rgb: next_accent(orig.accent_rgb),
                    group_id: orig.group_id,
                    muted: orig.muted,
                    peaks: Arc::from(&orig.peaks[split_peak_idx..]),
                };
                self.clips[idx] = left;
                self.clips.insert(idx + 1, right);
                self.selected_ids = vec![new_id];
                return true;
            }
            cursor += dur;
        }
        false
    }

    /// Ripple-deletes the selected clip(s) (or entire selected Group if < all clips!).
    pub fn ripple_delete_selected(&mut self) -> bool {
        if self.clips.len() <= 1 || self.selected_ids.is_empty() {
            return false;
        }
        let remaining = self
            .clips
            .iter()
            .filter(|c| !self.selected_ids.contains(&c.id))
            .count();
        if remaining == 0 {
            // Keep at least 1 clip so timeline never goes empty; delete only last selected
            let Some(&drop_id) = self.selected_ids.last() else {
                return false;
            };
            self.push_undo();
            self.clips.retain(|c| c.id != drop_id);
        } else {
            self.push_undo();
            self.clips.retain(|c| !self.selected_ids.contains(&c.id));
        }

        if let Some(first) = self.clips.first() {
            self.selected_ids = vec![first.id];
        }
        let total = self.total_duration();
        self.playhead_secs = self.playhead_secs.clamp(0.0, total);
        self.out_point = total;
        self.in_point = self.in_point.min((total - 0.1).max(0.0));
        true
    }

    /// Avidemux-style 1-click A–B trim: keeps only the timeline range `[in_point, out_point]`.
    /// Beginner-friendly: Mark Start, Mark End, Keep Selection -> instant lossless trim with Undo!
    pub fn trim_to_in_out(&mut self) -> bool {
        if self.clips.is_empty() {
            return false;
        }
        let total = self.total_duration();
        let a = self.in_point.clamp(0.0, total);
        let b = self.out_point.clamp(0.0, total);
        if b - a < 0.25 || (a <= 0.05 && b >= total - 0.05) {
            return false;
        }

        self.push_undo();
        let mut new_clips = Vec::new();
        let mut cursor = 0.0;
        for clip in &self.clips {
            let dur = clip.duration();
            let c0 = cursor;
            let c1 = cursor + dur;
            cursor = c1;

            let keep0 = c0.max(a);
            let keep1 = c1.min(b);
            if keep1 - keep0 <= 0.12 {
                continue;
            }
            let f0 = ((keep0 - c0) / dur).clamp(0.0, 1.0);
            let f1 = ((keep1 - c0) / dur).clamp(f0, 1.0);
            let n_peaks = clip.peaks.len().max(1);
            let p0 = ((f0 * n_peaks as f64).floor() as usize).min(n_peaks.saturating_sub(1));
            let p1 = ((f1 * n_peaks as f64).ceil() as usize).clamp(p0 + 1, n_peaks);

            new_clips.push(ClipSegment {
                id: clip.id,
                name: clip.name.clone(),
                source_start: clip.source_start + (keep0 - c0),
                source_end: clip.source_start + (keep1 - c0),
                accent_rgb: clip.accent_rgb,
                group_id: clip.group_id,
                muted: clip.muted,
                peaks: Arc::from(&clip.peaks[p0..p1]),
            });
        }

        if new_clips.is_empty() {
            self.undo_stack.pop_back();
            return false;
        }

        self.clips = new_clips;
        if let Some(first) = self.clips.first() {
            self.selected_ids = vec![first.id];
        }
        let new_total = self.total_duration();
        self.in_point = 0.0;
        self.out_point = new_total;
        self.playhead_secs = self.playhead_secs.clamp(0.0, new_total);
        self.clamp_viewport();
        true
    }
}

fn format_ruler_time(secs: f64, visible_span: f64) -> String {
    if visible_span < 12.0 {
        format!("{:.1}s", secs)
    } else if secs < 60.0 && visible_span < 90.0 {
        format!("{}s", secs.round() as u64)
    } else {
        let s = secs.round() as u64;
        let hrs = s / 3600;
        let mins = (s / 60) % 60;
        let rem = s % 60;
        if hrs > 0 {
            format!("{:02}:{:02}:{:02}", hrs, mins, rem)
        } else {
            format!("{:02}:{:02}", mins, rem)
        }
    }
}

fn next_accent(prev: u32) -> u32 {
    match prev {
        0x5A6037 => 0x78804A,
        0x78804A => 0x8F7E56,
        0x8F7E56 => 0x5B6E5C,
        _ => 0x5A6037,
    }
}

fn synth_peaks(seed: u64, count: usize) -> Arc<[f32]> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let vec: Vec<f32> = (0..count)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let rand_unit = ((s >> 33) as f32) / (u32::MAX as f32);
            let env = ((i as f32 * 0.23).sin().abs() * 0.55) + 0.2;
            (env + rand_unit * 0.45).clamp(0.12, 0.98)
        })
        .collect();
    Arc::from(vec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sections_group_ungroup_skip_and_undo() {
        let mut tl = TimelineState::new_demo();
        assert_eq!(tl.clips.len(), 3);
        assert_eq!(tl.active_selection_group(), Some(1));

        // Ungroup G1
        assert!(tl.ungroup_selection());
        assert_eq!(tl.active_selection_group(), None);

        // Select clip 2 & 3 and group them
        tl.select_clip_at_index(1, false);
        tl.select_clip_at_index(2, true);
        let new_gid = tl.group_selection().expect("should create group");
        assert_eq!(tl.clips[1].group_id, Some(new_gid));
        assert_eq!(tl.clips[2].group_id, Some(new_gid));

        // Test +/-10s and +/-30s skip clamping
        tl.playhead_secs = 5.0;
        tl.seek_relative(10.0);
        assert!((tl.playhead_secs - 15.0).abs() < 1e-6);
        tl.seek_relative(30.0);
        assert!((tl.playhead_secs - 45.0).abs() < 1e-6);
        tl.seek_relative(-30.0);
        assert!((tl.playhead_secs - 15.0).abs() < 1e-6);
        tl.seek_relative(-30.0);
        assert!((tl.playhead_secs - 0.0).abs() < 1e-6);

        // Split & undo
        tl.playhead_secs = 20.0;
        assert!(tl.split_at_playhead());
        assert_eq!(tl.clips.len(), 4);
        assert!(tl.undo());
        assert_eq!(tl.clips.len(), 3);

        // Zoom in/out & clip drag-drop reorder
        tl.zoom_by(2.0);
        assert!((tl.zoom - 2.0).abs() < 1e-6);
        assert!((tl.visible_duration() - 22.5).abs() < 1e-6);
        let first_id = tl.clips[0].id;
        assert!(tl.move_clip(0, 2));
        assert_eq!(tl.clips[2].id, first_id);
        assert!(tl.undo());
        assert_eq!(tl.clips[0].id, first_id);

        // Avidemux keyframe jump, frame step, and magnetic snap
        tl.playhead_secs = 1.0;
        assert_eq!(tl.jump_keyframe(true), Some(4.0));
        assert!(tl.is_playhead_on_keyframe());
        assert_eq!(tl.jump_keyframe(false), Some(0.0));

        tl.step_frames(1);
        assert!((tl.playhead_secs - (1.0 / 30.0)).abs() < 1e-6);

        let (snapped_t, snap_guide) = tl.snap_time(12.15);
        assert!((snapped_t - 12.0).abs() < 1e-6);
        assert!(snap_guide.is_some());

        // Avidemux-style A-B trim & undo
        tl.in_point = 5.0;
        tl.out_point = 20.0;
        assert!(tl.trim_to_in_out());
        assert!((tl.total_duration() - 15.0).abs() < 0.05);
        assert!(tl.undo());
        assert!((tl.total_duration() - 45.0).abs() < 0.05);
    }
}
