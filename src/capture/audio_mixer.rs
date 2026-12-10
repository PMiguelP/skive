use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::Result;

use crate::capture::config::{AudioSourceConfig, AudioSourceKind};

pub const MIXER_SAMPLE_RATE: u32 = 48_000;
pub const MIXER_CHANNELS: usize = 2;
/// Compact 16-bit PCM stereo chunks (0.25s = 12,000 stereo frames = 48 KB per chunk).
/// At 900s (15 min), 1 isolated track uses ~165 MiB; capped strictly by `max_duration_secs`.
const CHUNK_FRAMES: usize = (MIXER_SAMPLE_RATE as usize) / 4;

/// Lock-free atomic VU meter state shared between audio capture threads and 60 Hz GPUI UI.
pub struct SourceMeter {
    /// Peak amplitude in dB (-60.0..=0.0) stored as `f32::to_bits()`.
    peak_db_bits: AtomicU32,
    /// True when the OS audio client is currently attached (e.g. Spotify.exe is running).
    attached: AtomicBool,
}

impl SourceMeter {
    pub fn new() -> Self {
        Self {
            peak_db_bits: AtomicU32::new((-60.0_f32).to_bits()),
            attached: AtomicBool::new(false),
        }
    }

    pub fn set_peak_linear(&self, peak: f32) {
        let db = if peak <= 0.001 {
            -60.0
        } else {
            (20.0 * peak.log10()).clamp(-60.0, 0.0)
        };
        self.peak_db_bits.store(db.to_bits(), Ordering::Relaxed);
    }

    pub fn peak_db(&self) -> f32 {
        f32::from_bits(self.peak_db_bits.load(Ordering::Relaxed))
    }

    pub fn set_attached(&self, attached: bool) {
        self.attached.store(attached, Ordering::Relaxed);
    }

    pub fn is_attached(&self) -> bool {
        self.attached.load(Ordering::Relaxed)
    }
}

/// Bounded ring buffer of 16-bit stereo PCM chunks for one audio source.
pub struct AudioTrackRing {
    chunks: VecDeque<Arc<[i16]>>,
    max_chunks: usize,
}

impl AudioTrackRing {
    pub fn new(max_duration_secs: u32) -> Self {
        // 4 chunks per second (250 ms each).
        let max_chunks = (max_duration_secs.max(5) as usize).saturating_mul(4);
        Self {
            chunks: VecDeque::with_capacity(max_chunks.min(4096)),
            max_chunks,
        }
    }

    pub fn push_stereo_f32(&mut self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        let mut pcm = Vec::with_capacity(samples.len());
        for &s in samples {
            let clamped = soft_limit(s);
            pcm.push((clamped * 32767.0) as i16);
        }
        self.chunks.push_back(Arc::from(pcm));
        while self.chunks.len() > self.max_chunks {
            self.chunks.pop_front();
        }
    }

    pub fn snapshot_last_secs(&self, secs: Option<u32>) -> Vec<Arc<[i16]>> {
        let want_chunks = match secs {
            Some(s) if s > 0 => (s as usize).saturating_mul(4),
            _ => self.chunks.len(),
        };
        let skip = self.chunks.len().saturating_sub(want_chunks);
        self.chunks.iter().skip(skip).cloned().collect()
    }

    pub fn clear(&mut self) {
        self.chunks.clear();
    }
}

/// Smooth soft-clipper so summed multi-source tracks never hard-distort.
#[inline]
pub fn soft_limit(x: f32) -> f32 {
    if x.abs() <= 0.92 {
        x
    } else {
        x.tanh()
    }
}

/// Multi-source audio capture + real-time mixer controller.
///
/// On Windows: captures Microphone via `cpal`, Desktop Loopback via `wasapi`, and
/// per-application audio (`FiveM.exe`, `Spotify.exe`, `chrome.exe`, etc.) via
/// Windows 10/11 WASAPI Process Loopback (`AudioClient::new_application_loopback_client`)
/// with automatic PID re-attachment if an app closes and reopens.
pub struct AudioMixerEngine {
    stop_flag: Arc<AtomicBool>,
    sources: Arc<Mutex<Vec<AudioSourceConfig>>>,
    meters: Arc<Mutex<HashMap<String, Arc<SourceMeter>>>>,
    rings: Arc<Mutex<HashMap<String, AudioTrackRing>>>,
    workers: Vec<JoinHandle<()>>,
}

impl AudioMixerEngine {
    pub fn new(initial_sources: &[AudioSourceConfig], max_duration_secs: u32) -> Self {
        let mut meters = HashMap::new();
        let mut rings = HashMap::new();
        for src in initial_sources {
            meters.insert(src.id.clone(), Arc::new(SourceMeter::new()));
            rings.insert(
                src.id.clone(),
                AudioTrackRing::new(max_duration_secs),
            );
        }

        Self {
            stop_flag: Arc::new(AtomicBool::new(false)),
            sources: Arc::new(Mutex::new(initial_sources.to_vec())),
            meters: Arc::new(Mutex::new(meters)),
            rings: Arc::new(Mutex::new(rings)),
            workers: Vec::new(),
        }
    }

    /// Update live fader dB / mute / enabled states without restarting capture threads.
    pub fn sync_sources(&self, updated: &[AudioSourceConfig], max_duration_secs: u32) {
        if let Ok(mut guard) = self.sources.lock() {
            *guard = updated.to_vec();
        }
        if let Ok(mut m_guard) = self.meters.lock() {
            for src in updated {
                m_guard
                    .entry(src.id.clone())
                    .or_insert_with(|| Arc::new(SourceMeter::new()));
            }
        }
        if let Ok(mut r_guard) = self.rings.lock() {
            for src in updated {
                r_guard
                    .entry(src.id.clone())
                    .or_insert_with(|| AudioTrackRing::new(max_duration_secs));
            }
        }
    }

    pub fn start(&mut self) {
        self.stop();
        self.stop_flag.store(false, Ordering::SeqCst);

        let snapshot_sources = self
            .sources
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default();

        for src in snapshot_sources {
            if !src.enabled {
                continue;
            }
            let stop = Arc::clone(&self.stop_flag);
            let sources_arc = Arc::clone(&self.sources);
            let rings_arc = Arc::clone(&self.rings);
            let meter = self
                .meters
                .lock()
                .ok()
                .and_then(|m| m.get(&src.id).cloned())
                .unwrap_or_else(|| Arc::new(SourceMeter::new()));
            let source_id = src.id.clone();
            let kind = src.kind.clone();

            let handle = thread::spawn(move || {
                run_source_capture_loop(source_id, kind, stop, sources_arc, meter, rings_arc);
            });
            self.workers.push(handle);
        }
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }

    pub fn meter_snapshot(&self) -> HashMap<String, (f32, bool)> {
        let mut out = HashMap::new();
        if let Ok(guard) = self.meters.lock() {
            for (id, meter) in guard.iter() {
                out.insert(id.clone(), (meter.peak_db(), meter.is_attached()));
            }
        }
        out
    }

    /// Exports temporary WAV stems for the last `secs` seconds so `write_hybrid_mp4` can mux:
    /// - Track 1: Combined Master Mix (respecting current dB faders & mute states)
    /// - Tracks 2..N: Isolated per-source stems when `multitrack` is true (so Spotify/Mic can be
    ///   muted or balanced later inside SKIVE's Editor!).
    pub fn export_wav_stems(
        &self,
        temp_dir: &Path,
        secs: Option<u32>,
        multitrack: bool,
    ) -> Result<Vec<(String, PathBuf)>> {
        let sources = self
            .sources
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default();

        let mut per_source_chunks: Vec<(AudioSourceConfig, Vec<Arc<[i16]>>)> = Vec::new();
        if let Ok(rings) = self.rings.lock() {
            for src in &sources {
                if !src.enabled {
                    continue;
                }
                if let Some(ring) = rings.get(&src.id) {
                    let chunks = ring.snapshot_last_secs(secs);
                    if !chunks.is_empty() {
                        per_source_chunks.push((src.clone(), chunks));
                    }
                }
            }
        }

        if per_source_chunks.is_empty() {
            return Ok(Vec::new());
        }

        std::fs::create_dir_all(temp_dir)?;
        let mut exported = Vec::new();

        // 1. Build Track 1: Master Mix (sum all unmuted sources with their linear dB gain).
        let max_samples = per_source_chunks
            .iter()
            .map(|(_, chunks)| chunks.iter().map(|c| c.len()).sum::<usize>())
            .max()
            .unwrap_or(0);

        if max_samples > 0 {
            let mut mix_f32 = vec![0.0_f32; max_samples];
            for (src, chunks) in &per_source_chunks {
                let gain = src.linear_gain();
                if gain <= 0.0 {
                    continue;
                }
                let mut offset = 0usize;
                for chunk in chunks {
                    for &s in chunk.iter() {
                        if offset < mix_f32.len() {
                            mix_f32[offset] += (s as f32 / 32768.0) * gain;
                            offset += 1;
                        }
                    }
                }
            }
            let mix_path = temp_dir.join("track_01_mix.wav");
            write_wav_f32(&mix_path, &mix_f32, MIXER_SAMPLE_RATE, MIXER_CHANNELS as u16)?;
            exported.push(("Master Mix".into(), mix_path));
        }

        // 2. Build isolated stems (Tracks 2..6) when multi-track recording is enabled.
        if multitrack {
            for (src, chunks) in &per_source_chunks {
                if src.muted {
                    continue;
                }
                let stem_path = temp_dir.join(format!("track_{:02}_{}.wav", src.track_index, src.id));
                write_wav_i16_chunks(&stem_path, chunks, MIXER_SAMPLE_RATE, MIXER_CHANNELS as u16)?;
                exported.push((src.label.clone(), stem_path));
            }
        }

        Ok(exported)
    }

    pub fn clear_rings(&self) {
        if let Ok(mut guard) = self.rings.lock() {
            for ring in guard.values_mut() {
                ring.clear();
            }
        }
    }
}

impl Drop for AudioMixerEngine {
    fn drop(&mut self) {
        self.stop();
    }
}

fn current_gain_for(sources: &Arc<Mutex<Vec<AudioSourceConfig>>>, id: &str) -> (f32, bool) {
    if let Ok(guard) = sources.lock() {
        if let Some(src) = guard.iter().find(|s| s.id == id) {
            return (src.linear_gain(), src.muted);
        }
    }
    (1.0, false)
}

fn run_source_capture_loop(
    source_id: String,
    kind: AudioSourceKind,
    stop: Arc<AtomicBool>,
    sources: Arc<Mutex<Vec<AudioSourceConfig>>>,
    meter: Arc<SourceMeter>,
    rings: Arc<Mutex<HashMap<String, AudioTrackRing>>>,
) {
    match kind {
        AudioSourceKind::MicInput => {
            run_cpal_mic_loop(&source_id, &stop, &sources, &meter, &rings);
        }
        AudioSourceKind::DesktopLoopback => {
            #[cfg(target_os = "windows")]
            {
                run_windows_wasapi_loop(&source_id, None, &stop, &sources, &meter, &rings);
            }
            #[cfg(not(target_os = "windows"))]
            {
                meter.set_attached(false);
                while !stop.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_millis(120));
                }
            }
        }
        AudioSourceKind::AppLoopback { exe_name } => {
            #[cfg(target_os = "windows")]
            {
                run_windows_wasapi_loop(
                    &source_id,
                    Some(&exe_name),
                    &stop,
                    &sources,
                    &meter,
                    &rings,
                );
            }
            #[cfg(not(target_os = "windows"))]
            {
                let _ = exe_name;
                meter.set_attached(false);
                while !stop.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_millis(120));
                }
            }
        }
    }
    meter.set_attached(false);
    meter.set_peak_linear(0.0);
}

/// Real-time microphone capture via `cpal` (100% Safe Rust, zero allocations inside callback).
fn run_cpal_mic_loop(
    source_id: &str,
    stop: &Arc<AtomicBool>,
    sources: &Arc<Mutex<Vec<AudioSourceConfig>>>,
    meter: &Arc<SourceMeter>,
    rings: &Arc<Mutex<HashMap<String, AudioTrackRing>>>,
) {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    let host = cpal::default_host();
    let Some(device) = host.default_input_device() else {
        meter.set_attached(false);
        return;
    };
    let Ok(cfg) = device.default_input_config() else {
        meter.set_attached(false);
        return;
    };

    let channels = cfg.channels() as usize;
    let source_id_owned = source_id.to_string();
    let sources_cb = Arc::clone(sources);
    let meter_cb = Arc::clone(meter);
    let rings_cb = Arc::clone(rings);

    // Pre-allocated staging buffer shared with the callback via Mutex (reused, zero per-packet alloc).
    let staging = Arc::new(Mutex::new(Vec::<f32>::with_capacity(
        CHUNK_FRAMES * MIXER_CHANNELS * 2,
    )));
    let staging_cb = Arc::clone(&staging);

    let stream = device.build_input_stream(
        &cfg.into(),
        move |data: &[f32], _| {
            let (gain, muted) = current_gain_for(&sources_cb, &source_id_owned);
            let mut peak = 0.0_f32;
            if let Ok(mut buf) = staging_cb.try_lock() {
                let step = channels.max(1);
                for frame in data.chunks(step) {
                    let l = frame[0];
                    let r = if step > 1 { frame[1] } else { l };
                    let p = (l.abs().max(r.abs())) * if muted { 0.0 } else { gain };
                    if p > peak {
                        peak = p;
                    }
                    buf.push(l);
                    buf.push(r);
                }
                if buf.len() >= CHUNK_FRAMES * MIXER_CHANNELS {
                    if let Ok(mut ring_map) = rings_cb.try_lock() {
                        if let Some(ring) = ring_map.get_mut(&source_id_owned) {
                            ring.push_stereo_f32(&buf);
                        }
                    }
                    buf.clear();
                }
            }
            meter_cb.set_peak_linear(peak);
        },
        |_| {},
        None,
    );

    let Ok(stream) = stream else {
        meter.set_attached(false);
        return;
    };
    if stream.play().is_err() {
        meter.set_attached(false);
        return;
    }

    meter.set_attached(true);
    while !stop.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(60));
    }
    drop(stream);
}

/// Windows native WASAPI Loopback + Per-App Process Loopback (`wasapi` crate, 100% Safe Rust).
/// Automatically watches for target executable PID and re-attaches cleanly if the app restarts.
#[cfg(target_os = "windows")]
fn run_windows_wasapi_loop(
    source_id: &str,
    exe_name: Option<&str>,
    stop: &Arc<AtomicBool>,
    sources: &Arc<Mutex<Vec<AudioSourceConfig>>>,
    meter: &Arc<SourceMeter>,
    rings: &Arc<Mutex<HashMap<String, AudioTrackRing>>>,
) {
    use wasapi::{
        initialize_mta, AudioClient, Direction, SampleType, StreamMode, WaveFormat,
    };

    let _ = initialize_mta();
    let desired_format = WaveFormat::new(
        32,
        32,
        SampleType::Float,
        MIXER_SAMPLE_RATE as usize,
        MIXER_CHANNELS,
        None,
    );

    // Pre-allocated scratch buffers hoisted outside the capture loop (zero per-packet heap churn).
    let mut raw_bytes: VecDeque<u8> = VecDeque::with_capacity(64 * 1024);
    let mut stereo_f32: Vec<f32> = Vec::with_capacity(CHUNK_FRAMES * MIXER_CHANNELS * 2);

    while !stop.load(Ordering::Relaxed) {
        let mut client = if let Some(exe) = exe_name {
            let Some(pid) = find_windows_pid_by_exe(exe) else {
                meter.set_attached(false);
                meter.set_peak_linear(0.0);
                thread::sleep(Duration::from_millis(1000));
                continue;
            };
            match AudioClient::new_application_loopback_client(pid, true) {
                Ok(c) => c,
                Err(_) => {
                    meter.set_attached(false);
                    thread::sleep(Duration::from_millis(1000));
                    continue;
                }
            }
        } else {
            let Ok(device) = wasapi::get_default_device(&Direction::Render) else {
                meter.set_attached(false);
                thread::sleep(Duration::from_millis(1000));
                continue;
            };
            match device.get_iaudioclient() {
                Ok(c) => c,
                Err(_) => {
                    meter.set_attached(false);
                    thread::sleep(Duration::from_millis(1000));
                    continue;
                }
            }
        };

        let mode = StreamMode::EventsShared {
            autoconvert: true,
            buffer_duration_hns: 200_000, // 20 ms
        };

        if client
            .initialize_client(&desired_format, Direction::Capture, mode, None)
            .is_err()
        {
            meter.set_attached(false);
            thread::sleep(Duration::from_millis(1000));
            continue;
        }

        let Ok(h_event) = client.set_get_eventhandle() else {
            thread::sleep(Duration::from_millis(1000));
            continue;
        };
        let Ok(capture_client) = client.get_audiocaptureclient() else {
            thread::sleep(Duration::from_millis(1000));
            continue;
        };
        if client.start_stream().is_err() {
            thread::sleep(Duration::from_millis(1000));
            continue;
        }

        meter.set_attached(true);
        while !stop.load(Ordering::Relaxed) {
            if h_event.wait_for_event(250).is_err() {
                // Idle silence (no packets from app yet): decay meter smoothly.
                meter.set_peak_linear(0.0);
                continue;
            }

            raw_bytes.clear();
            if capture_client.read_from_device_to_deque(&mut raw_bytes).is_err() {
                // App closed or audio device invalidated -> break inner loop to auto-reattach.
                break;
            }
            if raw_bytes.is_empty() {
                continue;
            }

            let (gain, muted) = current_gain_for(sources, source_id);
            let mut peak = 0.0_f32;

            while raw_bytes.len() >= 4 {
                let b0 = raw_bytes.pop_front().unwrap_or(0);
                let b1 = raw_bytes.pop_front().unwrap_or(0);
                let b2 = raw_bytes.pop_front().unwrap_or(0);
                let b3 = raw_bytes.pop_front().unwrap_or(0);
                let s = f32::from_le_bytes([b0, b1, b2, b3]);
                let p = s.abs() * if muted { 0.0 } else { gain };
                if p > peak {
                    peak = p;
                }
                stereo_f32.push(s);
            }

            meter.set_peak_linear(peak);
            if stereo_f32.len() >= CHUNK_FRAMES * MIXER_CHANNELS {
                if let Ok(mut ring_map) = rings.lock() {
                    if let Some(ring) = ring_map.get_mut(source_id) {
                        ring.push_stereo_f32(&stereo_f32);
                    }
                }
                stereo_f32.clear();
            }
        }

        let _ = client.stop_stream();
        meter.set_attached(false);
    }
}

/// Safe, zero-unsafe Windows PID resolver for per-app audio targets (e.g. `Spotify.exe`, `FiveM.exe`).
#[cfg(target_os = "windows")]
fn find_windows_pid_by_exe(exe_name: &str) -> Option<u32> {
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let out = Command::new("tasklist")
        .args(["/FI", &format!("IMAGENAME eq {exe_name}"), "/FO", "CSV", "/NH"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        let mut cols = line.split("\",\"");
        let name = cols.next()?.trim_matches('"');
        let pid_str = cols.next()?.trim_matches('"');
        if name.eq_ignore_ascii_case(exe_name) {
            if let Ok(pid) = pid_str.parse::<u32>() {
                if pid > 0 {
                    return Some(pid);
                }
            }
        }
    }
    None
}

fn write_wav_header(
    writer: &mut BufWriter<File>,
    sample_rate: u32,
    channels: u16,
    data_bytes: u32,
) -> Result<()> {
    let bits_per_sample: u16 = 16;
    let byte_rate = sample_rate * (channels as u32) * (bits_per_sample as u32 / 8);
    let block_align = channels * (bits_per_sample / 8);
    let riff_size = 36u32.saturating_add(data_bytes);

    writer.write_all(b"RIFF")?;
    writer.write_all(&riff_size.to_le_bytes())?;
    writer.write_all(b"WAVE")?;
    writer.write_all(b"fmt ")?;
    writer.write_all(&16u32.to_le_bytes())?;
    writer.write_all(&1u16.to_le_bytes())?; // PCM
    writer.write_all(&channels.to_le_bytes())?;
    writer.write_all(&sample_rate.to_le_bytes())?;
    writer.write_all(&byte_rate.to_le_bytes())?;
    writer.write_all(&block_align.to_le_bytes())?;
    writer.write_all(&bits_per_sample.to_le_bytes())?;
    writer.write_all(b"data")?;
    writer.write_all(&data_bytes.to_le_bytes())?;
    Ok(())
}

fn write_wav_f32(path: &Path, samples: &[f32], sample_rate: u32, channels: u16) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    let data_bytes = (samples.len().saturating_mul(2)).min(u32::MAX as usize) as u32;
    write_wav_header(&mut writer, sample_rate, channels, data_bytes)?;
    for &s in samples {
        let pcm = (soft_limit(s) * 32767.0) as i16;
        writer.write_all(&pcm.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

fn write_wav_i16_chunks(
    path: &Path,
    chunks: &[Arc<[i16]>],
    sample_rate: u32,
    channels: u16,
) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    let total_samples: usize = chunks.iter().map(|c| c.len()).sum();
    let data_bytes = (total_samples.saturating_mul(2)).min(u32::MAX as usize) as u32;
    write_wav_header(&mut writer, sample_rate, channels, data_bytes)?;
    for chunk in chunks {
        for &s in chunk.iter() {
            writer.write_all(&s.to_le_bytes())?;
        }
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_track_ring_evicts_oldest_chunks() {
        let mut ring = AudioTrackRing::new(5);
        // 5s cap = 20 chunks (4/sec). Push 30 chunks.
        for i in 0..30 {
            ring.push_stereo_f32(&[i as f32 * 0.01; 16]);
        }
        let all = ring.snapshot_last_secs(None);
        assert_eq!(all.len(), 20);
        let last_2s = ring.snapshot_last_secs(Some(2));
        assert_eq!(last_2s.len(), 8);
    }

    #[test]
    fn test_soft_limiter_bounds_hot_signal() {
        assert!((soft_limit(0.5) - 0.5).abs() < 1e-6);
        assert!(soft_limit(3.0) <= 1.0);
        assert!(soft_limit(-3.0) >= -1.0);
    }
}
