use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};

use crate::media::find_tool;

/// Hard upper bound on a single MP4 box ingested from the encoder pipe (64 MiB)
/// so a malformed stream can never trigger unbounded memory allocation.
const MAX_SINGLE_BOX_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone)]
pub enum FragmentStorage {
    Ram(Arc<[u8]>),
    SpillFile(PathBuf),
}

impl FragmentStorage {
    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        match self {
            Self::Ram(buf) => Ok(buf.to_vec()),
            Self::SpillFile(path) => fs::read(path)
                .with_context(|| format!("Failed to read spilled replay chunk {}", path.display())),
        }
    }

    pub fn is_ram(&self) -> bool {
        matches!(self, Self::Ram(_))
    }
}

#[derive(Clone)]
pub struct Fmp4Fragment {
    pub seq: u64,
    pub duration_ms: u64,
    pub byte_len: usize,
    pub storage: FragmentStorage,
}

/// Incremental, zero-unsafe parser that splits a live fragmented MP4 byte stream
/// (`ftyp` + `moov` init segment, followed by `moof` + `mdat` GOP fragments) into
/// self-contained, keyframe-aligned chunks for the Replay Buffer.
pub struct Fmp4StreamSplitter {
    buf: Vec<u8>,
    init_segment: Vec<u8>,
    init_complete: bool,
    pending_fragment: Vec<u8>,
    has_moof: bool,
    next_seq: u64,
    default_fragment_ms: u64,
}

impl Fmp4StreamSplitter {
    pub fn new(default_fragment_ms: u64) -> Self {
        Self {
            buf: Vec::with_capacity(256 * 1024),
            init_segment: Vec::with_capacity(4096),
            init_complete: false,
            pending_fragment: Vec::with_capacity(512 * 1024),
            has_moof: false,
            next_seq: 0,
            default_fragment_ms: default_fragment_ms.max(250),
        }
    }

    pub fn init_segment(&self) -> Option<&[u8]> {
        if self.init_complete && !self.init_segment.is_empty() {
            Some(&self.init_segment)
        } else {
            None
        }
    }

    /// Feed raw bytes from the hardware encoder stdout pipe and collect any completed GOP fragments.
    pub fn push_bytes(&mut self, incoming: &[u8]) -> Result<Vec<(u64, u64, Vec<u8>)>> {
        self.buf.extend_from_slice(incoming);
        let mut completed = Vec::new();

        loop {
            if self.buf.len() < 8 {
                break;
            }
            let size32 = u32::from_be_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]);
            let fourcc = [self.buf[4], self.buf[5], self.buf[6], self.buf[7]];

            let box_size: usize = if size32 == 1 {
                if self.buf.len() < 16 {
                    break;
                }
                let size64 = u64::from_be_bytes([
                    self.buf[8],
                    self.buf[9],
                    self.buf[10],
                    self.buf[11],
                    self.buf[12],
                    self.buf[13],
                    self.buf[14],
                    self.buf[15],
                ]);
                let Ok(sz) = usize::try_from(size64) else {
                    bail!("fMP4 box size overflow");
                };
                sz
            } else if size32 == 0 {
                // Indeterminate box at EOF; wait for more bytes or flush on close.
                break;
            } else {
                size32 as usize
            };

            if box_size < 8 || box_size > MAX_SINGLE_BOX_BYTES {
                bail!("Invalid fMP4 box size {box_size} for {:?}", fourcc);
            }
            if self.buf.len() < box_size {
                break;
            }

            let box_bytes: Vec<u8> = self.buf.drain(..box_size).collect();
            match &fourcc {
                b"ftyp" | b"styp" => {
                    if !self.init_complete {
                        self.init_segment.extend_from_slice(&box_bytes);
                    }
                }
                b"moov" => {
                    self.init_segment.extend_from_slice(&box_bytes);
                    self.init_complete = true;
                }
                b"moof" => {
                    if self.has_moof && !self.pending_fragment.is_empty() {
                        let frag = std::mem::take(&mut self.pending_fragment);
                        let seq = self.next_seq;
                        self.next_seq = self.next_seq.saturating_add(1);
                        completed.push((seq, self.default_fragment_ms, frag));
                    }
                    self.pending_fragment.extend_from_slice(&box_bytes);
                    self.has_moof = true;
                }
                b"mdat" => {
                    if self.has_moof {
                        self.pending_fragment.extend_from_slice(&box_bytes);
                        let frag = std::mem::take(&mut self.pending_fragment);
                        self.has_moof = false;
                        let seq = self.next_seq;
                        self.next_seq = self.next_seq.saturating_add(1);
                        completed.push((seq, self.default_fragment_ms, frag));
                    }
                }
                _ => {
                    // Ignore auxiliary boxes (`free`, `mfra`, `prft`, `sidx`) safely.
                    if !self.init_complete {
                        self.init_segment.extend_from_slice(&box_bytes);
                    }
                }
            }
        }

        Ok(completed)
    }
}

/// Snapshot of the replay buffer ready to be written to disk without blocking capture.
pub struct ReplaySnapshot {
    pub init_segment: Arc<[u8]>,
    pub fragments: Vec<Fmp4Fragment>,
}

/// Dual-budget, GOP-aligned rolling Replay Buffer ("Memória de Repetição").
///
/// Enforces BOTH `max_duration_ms` (e.g. 900s = 15 min) AND `max_ram_bytes`
/// with O(1) front eviction via `VecDeque`. Supports optional NVMe spill mode
/// so 15-60 min buffers can run in < 64 MiB of RAM.
pub struct GopReplayBuffer {
    init_segment: Option<Arc<[u8]>>,
    fragments: VecDeque<Fmp4Fragment>,
    total_duration_ms: u64,
    total_ram_bytes: usize,
    total_bytes: usize,
    max_duration_ms: u64,
    max_ram_bytes: usize,
    nvme_spill: bool,
    spill_dir: PathBuf,
}

impl GopReplayBuffer {
    pub fn new(max_duration_secs: u32, max_ram_mb: u32, nvme_spill: bool) -> Self {
        let spill_dir = std::env::temp_dir().join("skive_replay_spill");
        Self {
            init_segment: None,
            fragments: VecDeque::new(),
            total_duration_ms: 0,
            total_ram_bytes: 0,
            total_bytes: 0,
            max_duration_ms: (max_duration_secs.max(5) as u64).saturating_mul(1000),
            max_ram_bytes: (max_ram_mb.max(32) as usize).saturating_mul(1024 * 1024),
            nvme_spill,
            spill_dir,
        }
    }

    pub fn set_init_segment(&mut self, bytes: Vec<u8>) {
        self.init_segment = Some(Arc::from(bytes));
    }

    pub fn has_init_segment(&self) -> bool {
        self.init_segment.is_some()
    }

    pub fn total_duration_secs(&self) -> f64 {
        self.total_duration_ms as f64 / 1000.0
    }

    pub fn total_ram_bytes(&self) -> usize {
        self.total_ram_bytes
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn fragment_count(&self) -> usize {
        self.fragments.len()
    }

    pub fn push_fragment(&mut self, seq: u64, duration_ms: u64, data: Vec<u8>) {
        let byte_len = data.len();
        if byte_len == 0 {
            return;
        }

        // Spill to NVMe temp ring if requested and spill dir is writable; otherwise keep in RAM.
        let storage = if self.nvme_spill {
            if fs::create_dir_all(&self.spill_dir).is_ok() {
                let path = self.spill_dir.join(format!("frag_{seq:08}.m4s"));
                if fs::write(&path, &data).is_ok() {
                    FragmentStorage::SpillFile(path)
                } else {
                    FragmentStorage::Ram(Arc::from(data))
                }
            } else {
                FragmentStorage::Ram(Arc::from(data))
            }
        } else {
            FragmentStorage::Ram(Arc::from(data))
        };

        if storage.is_ram() {
            self.total_ram_bytes = self.total_ram_bytes.saturating_add(byte_len);
        }
        self.total_bytes = self.total_bytes.saturating_add(byte_len);
        self.total_duration_ms = self.total_duration_ms.saturating_add(duration_ms);

        self.fragments.push_back(Fmp4Fragment {
            seq,
            duration_ms,
            byte_len,
            storage,
        });

        self.evict_over_budget();
    }

    fn evict_over_budget(&mut self) {
        while self.fragments.len() > 1
            && (self.total_duration_ms > self.max_duration_ms
                || self.total_ram_bytes > self.max_ram_bytes)
        {
            if let Some(oldest) = self.fragments.pop_front() {
                self.total_duration_ms = self
                    .total_duration_ms
                    .saturating_sub(oldest.duration_ms);
                self.total_bytes = self.total_bytes.saturating_sub(oldest.byte_len);
                if oldest.storage.is_ram() {
                    self.total_ram_bytes = self.total_ram_bytes.saturating_sub(oldest.byte_len);
                } else if let FragmentStorage::SpillFile(path) = oldest.storage {
                    let _ = fs::remove_file(path);
                }
            }
        }
    }

    /// Take a zero-copy snapshot of either the full buffer (`last_secs == None` or `Some(0)`)
    /// or the last `N` seconds aligned cleanly to an IDR keyframe boundary.
    pub fn snapshot(&self, last_secs: Option<u32>) -> Result<ReplaySnapshot> {
        let Some(init) = self.init_segment.clone() else {
            bail!("Replay buffer has no video data yet");
        };
        if self.fragments.is_empty() {
            bail!("Replay buffer is empty");
        }

        let target_ms = match last_secs {
            Some(s) if s > 0 => (s as u64).saturating_mul(1000),
            _ => u64::MAX,
        };

        let mut selected = Vec::new();
        let mut acc_ms = 0u64;

        for frag in self.fragments.iter().rev() {
            selected.push(frag.clone());
            acc_ms = acc_ms.saturating_add(frag.duration_ms);
            if acc_ms >= target_ms {
                break;
            }
        }
        selected.reverse();

        Ok(ReplaySnapshot {
            init_segment: init,
            fragments: selected,
        })
    }

    pub fn clear(&mut self) {
        while let Some(frag) = self.fragments.pop_front() {
            if let FragmentStorage::SpillFile(path) = frag.storage {
                let _ = fs::remove_file(path);
            }
        }
        self.init_segment = None;
        self.total_duration_ms = 0;
        self.total_ram_bytes = 0;
        self.total_bytes = 0;
    }
}

impl Drop for GopReplayBuffer {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Write a `ReplaySnapshot` as a crash-safe Hybrid MP4:
/// 1. Writes valid fragmented MP4 (`init` + `moof/mdat` chunks) to a `.frag.mp4` temp file.
/// 2. If `hybrid_finalize` is true and `ffmpeg` is available, performs an instant zero-reencode
///    `-c copy -movflags +faststart` soft-remux so every player, Discord, and SKIVE's pure-Rust
///    `stss`/`stts` keyframe index opens it in < 2 ms.
/// 3. Falls back cleanly to renaming the already-playable fMP4 if `ffmpeg` is unavailable.
pub fn write_hybrid_mp4(
    snapshot: &ReplaySnapshot,
    output_dir: &Path,
    prefix: &str,
    hybrid_finalize: bool,
    extra_audio_wavs: &[(String, PathBuf)],
) -> Result<PathBuf> {
    fs::create_dir_all(output_dir)?;
    let ts = unix_timestamp_label();
    let final_path = output_dir.join(format!("{prefix}_{ts}.mp4"));
    let temp_frag = output_dir.join(format!(".{prefix}_{ts}.frag.mp4"));

    {
        let mut file = File::create(&temp_frag)
            .with_context(|| format!("Failed to create {}", temp_frag.display()))?;
        file.write_all(&snapshot.init_segment)?;
        for frag in &snapshot.fragments {
            let bytes = frag.storage.read_bytes()?;
            file.write_all(&bytes)?;
        }
        file.sync_all()?;
    }

    if hybrid_finalize || !extra_audio_wavs.is_empty() {
        if let Some(ffmpeg) = find_tool("ffmpeg") {
            let mut cmd = Command::new(ffmpeg);
            cmd.arg("-y").arg("-i").arg(&temp_frag);

            // Attach isolated multi-track audio WAV stems if present (Track 1 = Mix, Tracks 2..N = Stems).
            for (_, wav_path) in extra_audio_wavs {
                cmd.arg("-i").arg(wav_path);
            }

            cmd.arg("-map").arg("0:v:0");
            if extra_audio_wavs.is_empty() {
                cmd.arg("-map").arg("0:a?");
                cmd.arg("-c").arg("copy");
            } else {
                cmd.arg("-c:v").arg("copy");
                for (idx, (title, _)) in extra_audio_wavs.iter().enumerate() {
                    let input_idx = idx + 1;
                    cmd.arg("-map").arg(format!("{input_idx}:a:0"));
                    cmd.arg(format!("-metadata:s:a:{idx}"))
                        .arg(format!("title={title}"));
                }
                cmd.arg("-c:a").arg("aac").arg("-b:a").arg("192k");
                cmd.arg("-shortest");
            }

            cmd.arg("-movflags").arg("+faststart").arg(&final_path);

            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }

            let status = cmd.status();
            if let Ok(s) = status {
                if s.success() && final_path.exists() {
                    let _ = fs::remove_file(&temp_frag);
                    return Ok(final_path);
                }
            }
        }
    }

    // Fallback: fragmented MP4 is already 100% playable & crash-safe.
    fs::rename(&temp_frag, &final_path)?;
    Ok(final_path)
}

pub fn unix_timestamp_label() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Compact UTC-ish numeric timestamp (YYYYMMDD_HHMMSS without external chrono dependency).
    let days = secs / 86_400;
    let rem = secs % 86_400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    let (year, month, day) = civil_from_days(days as i64);
    format!("{year:04}{month:02}{day:02}_{hh:02}{mm:02}{ss:02}")
}

/// Howard Hinnant's branchless civil calendar conversion (zero external dependencies).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let len = (8 + payload.len()) as u32;
        let mut out = Vec::with_capacity(len as usize);
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(fourcc);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn test_fmp4_stream_parser_splits_init_and_fragments() {
        let mut stream = Vec::new();
        stream.extend_from_slice(&make_box(b"ftyp", b"isom\0\0\0\x01"));
        stream.extend_from_slice(&make_box(b"moov", b"moov_data"));
        stream.extend_from_slice(&make_box(b"moof", b"moof_0"));
        stream.extend_from_slice(&make_box(b"mdat", b"video_gop_0"));
        stream.extend_from_slice(&make_box(b"moof", b"moof_1"));
        stream.extend_from_slice(&make_box(b"mdat", b"video_gop_1"));

        let mut splitter = Fmp4StreamSplitter::new(2000);
        // Feed in tiny chunks to verify partial box reassembly.
        let mut frags = Vec::new();
        for chunk in stream.chunks(7) {
            frags.extend(splitter.push_bytes(chunk).unwrap());
        }

        assert!(splitter.init_segment().is_some());
        assert_eq!(frags.len(), 2);
        assert_eq!(frags[0].0, 0);
        assert_eq!(frags[1].0, 1);
    }

    #[test]
    fn test_replay_buffer_enforces_duration_and_ram_caps() {
        let mut buf = GopReplayBuffer::new(10, 32, false);
        buf.set_init_segment(vec![0u8; 64]);

        // Push 20 fragments of 2s each (= 40s total). Buffer must cap at 10s (5 fragments).
        for i in 0..20u64 {
            buf.push_fragment(i, 2000, vec![i as u8; 1024]);
        }

        assert_eq!(buf.fragment_count(), 5);
        assert!((buf.total_duration_secs() - 10.0).abs() < 0.01);
        assert_eq!(buf.total_ram_bytes(), 5 * 1024);

        // Slice last 4 seconds -> must return the last 2 fragments (seqs 18 and 19).
        let snap = buf.snapshot(Some(4)).unwrap();
        assert_eq!(snap.fragments.len(), 2);
        assert_eq!(snap.fragments[0].seq, 18);
        assert_eq!(snap.fragments[1].seq, 19);
    }

    #[test]
    fn test_replay_buffer_rejects_oversized_box() {
        let mut splitter = Fmp4StreamSplitter::new(2000);
        let bad = [0xFF, 0xFF, 0xFF, 0xFF, b'm', b'd', b'a', b't'];
        assert!(splitter.push_bytes(&bad).is_err());
    }
}
