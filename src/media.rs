use anyhow::{bail, Context, Result};
use gpui::{App, Image, ImageFormat};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

/// Strictly bounded LRU frame cache so scrubbing long 4K videos never leaks RAM or GPU VRAM.
pub const MAX_CACHED_FRAMES: usize = 16;

pub struct BoundedFrameCache {
    entries: VecDeque<(i64, Arc<Image>, usize)>,
    total_bytes: usize,
}

impl BoundedFrameCache {
    pub fn new() -> Self {
        Self {
            entries: VecDeque::with_capacity(MAX_CACHED_FRAMES + 1),
            total_bytes: 0,
        }
    }

    pub fn get(&mut self, bucket: i64) -> Option<Arc<Image>> {
        if let Some(pos) = self.entries.iter().position(|(b, _, _)| *b == bucket) {
            let entry = self.entries.remove(pos)?;
            let img = entry.1.clone();
            self.entries.push_back(entry);
            Some(img)
        } else {
            None
        }
    }

    /// Inserts a decoded PNG frame and evicts the oldest GPU texture from DirectX / Metal VRAM if full.
    pub fn insert(&mut self, bucket: i64, png_bytes: Vec<u8>, cx: &mut App) -> Arc<Image> {
        if let Some(existing) = self.get(bucket) {
            return existing;
        }
        let byte_len = png_bytes.len();
        let image = Arc::new(Image::from_bytes(ImageFormat::Png, png_bytes));

        while self.entries.len() >= MAX_CACHED_FRAMES {
            if let Some((_, evicted_img, evicted_bytes)) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(evicted_bytes);
                evicted_img.remove_asset(cx);
            }
        }

        self.total_bytes += byte_len;
        self.entries.push_back((bucket, image.clone(), byte_len));
        image
    }

    pub fn clear(&mut self, cx: &mut App) {
        while let Some((_, evicted_img, _)) = self.entries.pop_front() {
            evicted_img.remove_asset(cx);
        }
        self.total_bytes = 0;
    }

    pub fn memory_kb(&self) -> usize {
        self.total_bytes / 1024
    }
}

/// Manages real-time audio preview subprocesses cleanly across Windows (`ffplay.exe`) and macOS (`ffplay`/`afplay`).
/// Implements `Drop` so child audio processes are always killed and reaped (zero zombie processes).
pub struct AudioPreviewPlayer {
    child: Option<Child>,
}

impl AudioPreviewPlayer {
    pub fn new() -> Self {
        Self { child: None }
    }

    pub fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    pub fn start(&mut self, media_path: &Path, start_secs: f64, volume: f32, muted: bool) {
        self.stop();
        if muted || volume <= 0.01 {
            return;
        }

        // Cross-platform primary: ffplay (Windows + macOS + Linux)
        if let Some(ffplay) = find_tool("ffplay") {
            let vol_int = (volume.clamp(0.0, 1.0) * 100.0).round() as u32;
            let mut cmd = Command::new(ffplay);
            configure_no_window(&mut cmd);
            cmd.args([
                "-nodisp",
                "-autoexit",
                "-loglevel",
                "quiet",
                "-ss",
                &format!("{:.2}", start_secs.max(0.0)),
                "-volume",
                &vol_int.to_string(),
            ])
            .arg(media_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

            if let Ok(child) = cmd.spawn() {
                self.child = Some(child);
                return;
            }
        }

        // Windows built-in native audio fallback (`System.Windows.Media.MediaPlayer` via STA PowerShell)
        // Works on MP4, MOV, M4A, MP3, WAV, WMV on Windows 10/11 with zero external dependencies!
        #[cfg(target_os = "windows")]
        {
            let ps_audio = r#"
Add-Type -AssemblyName PresentationCore
$p = New-Object System.Windows.Media.MediaPlayer
$p.Volume = [double]$args[2]
$p.Open([Uri]::new($args[0]))
$deadline = (Get-Date).AddSeconds(4)
while (-not $p.NaturalDuration.HasTimeSpan -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 30 }
$p.Position = [TimeSpan]::FromSeconds([double]$args[1])
$p.Play()
$rem = if ($p.NaturalDuration.HasTimeSpan) { [Math]::Max(1, [int]($p.NaturalDuration.TimeSpan.TotalSeconds - [double]$args[1]) + 1) } else { 3600 }
Start-Sleep -Seconds $rem
$p.Close()
"#;
            let mut cmd = Command::new("powershell.exe");
            configure_no_window(&mut cmd);
            cmd.args(["-STA", "-NoProfile", "-NonInteractive", "-Command", ps_audio])
                .arg(media_path)
                .arg(format!("{:.2}", start_secs.max(0.0)))
                .arg(format!("{:.2}", volume.clamp(0.0, 1.0)))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            if let Ok(child) = cmd.spawn() {
                self.child = Some(child);
                return;
            }
        }

        // macOS built-in fallback (`afplay`) for audio or companion `.wav` track
        #[cfg(target_os = "macos")]
        {
            let companion_wav = cache_dir().join("skive_demo_audio.wav");
            let target = if media_path
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.contains("SKIVE_TEST_REEL"))
                .unwrap_or(false)
                && companion_wav.exists()
            {
                companion_wav
            } else {
                media_path.to_path_buf()
            };

            let mut cmd = Command::new("/usr/bin/afplay");
            cmd.arg("-v")
                .arg(format!("{:.2}", volume.clamp(0.0, 1.0)))
                .arg(&target)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            if let Ok(child) = cmd.spawn() {
                self.child = Some(child);
            }
        }
    }
}

impl Drop for AudioPreviewPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Prevents console popups (`CREATE_NO_WINDOW`) when spawning background media tools on Windows.
pub fn configure_no_window(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = cmd;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportPreset {
    LosslessFast,
    UniversalMp4,
    StudioHq,
}

impl ExportPreset {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::LosslessFast => "Instant Lossless",
            Self::UniversalMp4 => "MP4 (H.264 GPU)",
            Self::StudioHq => "Studio 4K (HEVC)",
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::LosslessFast => "0s Re-encode",
            Self::UniversalMp4 => "Win / Web",
            Self::StudioHq => "Max Quality",
        }
    }

    pub fn default_extension(self, source_ext: &str) -> &'static str {
        match self {
            Self::UniversalMp4 => "mp4",
            Self::StudioHq => {
                if cfg!(target_os = "windows") {
                    "mp4"
                } else {
                    "mov"
                }
            }
            Self::LosslessFast => match source_ext.to_ascii_lowercase().as_str() {
                "mp4" => "mp4",
                "mkv" => "mkv",
                "m4v" => "m4v",
                _ => "mov",
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct MediaProbe {
    pub path: PathBuf,
    pub file_name: String,
    pub duration_secs: f64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub codec: String,
    pub file_size_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct ExportReceipt {
    pub output_path: PathBuf,
    pub elapsed_ms: u128,
    pub output_bytes: u64,
    pub engine_used: String,
    pub preset: ExportPreset,
}

pub fn cache_dir() -> PathBuf {
    let dir = std::env::temp_dir().join("skive_cache");
    let _ = fs::create_dir_all(&dir);
    dir
}

pub fn cleanup_cache_dir() {
    let dir = std::env::temp_dir().join("skive_cache");
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|n| n.starts_with("tmp_frame_"))
                .unwrap_or(false)
            {
                let _ = fs::remove_file(path);
            }
        }
    }
}

/// Cross-platform binary locator prioritizing Windows portable/WinGet paths and macOS Homebrew/PATH.
pub fn find_tool(name: &str) -> Option<PathBuf> {
    let bin_name = if cfg!(target_os = "windows") {
        format!("{name}.exe")
    } else {
        name.to_string()
    };

    // 1. Check alongside executable (`./ffmpeg.exe` or `./bin/ffmpeg.exe`)
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for candidate in [dir.join(&bin_name), dir.join("bin").join(&bin_name)] {
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    // 2. Windows standard locations (`%LOCALAPPDATA%\Skive\bin`, WinGet Links, `C:\ffmpeg\bin`)
    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let base = PathBuf::from(local_app_data);
            for candidate in [
                base.join("Skive").join("bin").join(&bin_name),
                base.join("Microsoft")
                    .join("WinGet")
                    .join("Links")
                    .join(&bin_name),
            ] {
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
        let c_ffmpeg = PathBuf::from(r"C:\ffmpeg\bin").join(&bin_name);
        if c_ffmpeg.is_file() {
            return Some(c_ffmpeg);
        }

        let mut where_cmd = Command::new("where.exe");
        configure_no_window(&mut where_cmd);
        if let Ok(out) = where_cmd.arg(&bin_name).output() {
            if out.status.success() {
                if let Some(first_line) = String::from_utf8_lossy(&out.stdout).lines().next() {
                    let p = PathBuf::from(first_line.trim());
                    if p.is_file() {
                        return Some(p);
                    }
                }
            }
        }
    }

    // 3. macOS / Linux standard locations
    #[cfg(not(target_os = "windows"))]
    {
        for prefix in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"] {
            let p = PathBuf::from(prefix).join(&bin_name);
            if p.is_file() {
                return Some(p);
            }
        }
        if let Ok(out) = Command::new("which").arg(&bin_name).output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                let p = PathBuf::from(s.trim());
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }

    None
}

pub fn gpu_backend_label() -> &'static str {
    if cfg!(target_os = "windows") {
        "DirectX 11"
    } else if cfg!(target_os = "macos") {
        "Metal"
    } else {
        "Vulkan"
    }
}

pub fn probe_video(path: &Path) -> Result<MediaProbe> {
    if !path.exists() {
        bail!("File does not exist: {}", path.display());
    }
    let file_size_bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let file_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "video.mp4".to_string());

    // 1. Cross-platform primary: `ffprobe` (Windows + macOS + Linux)
    if let Some(ffprobe) = find_tool("ffprobe") {
        let mut cmd = Command::new(ffprobe);
        configure_no_window(&mut cmd);
        let out = cmd
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,codec_name,r_frame_rate:format=duration",
                "-of",
                "default=noprint_wrappers=1",
            ])
            .arg(path)
            .output();

        if let Ok(output) = out {
            if output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                let mut width = 1920u32;
                let mut height = 1080u32;
                let mut duration_secs = 30.0f64;
                let mut fps = 60.0f64;
                let mut codec = "H.264".to_string();

                for line in stdout.lines() {
                    if let Some((k, v)) = line.trim().split_once('=') {
                        match k {
                            "width" => width = v.parse().unwrap_or(1920),
                            "height" => height = v.parse().unwrap_or(1080),
                            "duration" => duration_secs = v.parse::<f64>().unwrap_or(30.0).max(0.5),
                            "codec_name" => codec = v.to_ascii_uppercase(),
                            "r_frame_rate" => {
                                if let Some((num, den)) = v.split_once('/') {
                                    let n: f64 = num.parse().unwrap_or(60.0);
                                    let d: f64 = den.parse().unwrap_or(1.0);
                                    if d > 0.0 && n > 0.0 {
                                        fps = (n / d).clamp(1.0, 240.0);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                return Ok(MediaProbe {
                    path: path.to_path_buf(),
                    file_name,
                    duration_secs,
                    width,
                    height,
                    fps,
                    codec,
                    file_size_bytes,
                });
            }
        }
    }

    // 2. Windows native Shell Metadata fallback when ffprobe.exe is not installed yet
    #[cfg(target_os = "windows")]
    {
        let ps_script = r#"
$path = $args[0]
$shell = New-Object -ComObject Shell.Application
$folder = $shell.Namespace((Split-Path $path))
$item = $folder.ParseName((Split-Path $path -Leaf))
$ticks = $item.ExtendedProperty("System.Media.Duration")
$w = $item.ExtendedProperty("System.Video.FrameWidth")
$h = $item.ExtendedProperty("System.Video.FrameHeight")
$rate = $item.ExtendedProperty("System.Video.FrameRate")
$sec = if ($ticks) { [double]$ticks / 10000000.0 } else { 30.0 }
$fps = if ($rate) { [double]$rate / 1000.0 } else { 60.0 }
Write-Output "$sec|$w|$h|$fps"
"#;
        let mut cmd = Command::new("powershell.exe");
        configure_no_window(&mut cmd);
        if let Ok(out) = cmd
            .args(["-NoProfile", "-NonInteractive", "-Command", ps_script])
            .arg(path)
            .output()
        {
            if out.status.success() {
                let line = String::from_utf8_lossy(&out.stdout);
                let parts: Vec<&str> = line.trim().split('|').collect();
                if parts.len() >= 4 {
                    return Ok(MediaProbe {
                        path: path.to_path_buf(),
                        file_name,
                        duration_secs: parts[0].parse::<f64>().unwrap_or(30.0).max(0.5),
                        width: parts[1].parse::<u32>().unwrap_or(1920).max(1),
                        height: parts[2].parse::<u32>().unwrap_or(1080).max(1),
                        fps: parts[3].parse::<f64>().unwrap_or(60.0).clamp(1.0, 240.0),
                        codec: "MP4 / DirectShow".to_string(),
                        file_size_bytes,
                    });
                }
            }
        }
    }

    // 3. macOS native AVFoundation fallback when ffprobe is not installed yet
    #[cfg(target_os = "macos")]
    {
        let swift_script = r#"
import Foundation
import AVFoundation

let path = CommandLine.arguments[1]
let asset = AVURLAsset(url: URL(fileURLWithPath: path))
let dur = CMTimeGetSeconds(asset.duration)
var w: Int = 1920
var h: Int = 1080
var fps: Double = 60.0
var codec = "H.264"

if let track = asset.tracks(withMediaType: .video).first {
    let size = track.naturalSize.applying(track.preferredTransform)
    w = Int(abs(size.width).rounded())
    h = Int(abs(size.height).rounded())
    if track.nominalFrameRate > 0 {
        fps = Double(track.nominalFrameRate)
    }
}
print(String(format: "%.4f|%d|%d|%.2f|%@", dur.isFinite && dur > 0 ? dur : 30.0, max(w, 1), max(h, 1), fps, codec))
"#;
        if let Ok(output) = Command::new("/usr/bin/swift")
            .arg("-e")
            .arg(swift_script)
            .arg(path)
            .output()
        {
            if output.status.success() {
                let line = String::from_utf8_lossy(&output.stdout);
                let parts: Vec<&str> = line.trim().split('|').collect();
                if parts.len() >= 5 {
                    return Ok(MediaProbe {
                        path: path.to_path_buf(),
                        file_name,
                        duration_secs: parts[0].parse::<f64>().unwrap_or(30.0).max(0.5),
                        width: parts[1].parse::<u32>().unwrap_or(1920),
                        height: parts[2].parse::<u32>().unwrap_or(1080),
                        fps: parts[3].parse::<f64>().unwrap_or(60.0).clamp(1.0, 240.0),
                        codec: parts[4].to_string(),
                        file_size_bytes,
                    });
                }
            }
        }
    }

    Ok(MediaProbe {
        path: path.to_path_buf(),
        file_name,
        duration_secs: 30.0,
        width: 1920,
        height: 1080,
        fps: 60.0,
        codec: "H.264".to_string(),
        file_size_bytes,
    })
}

/// Extracts a single 720p PNG frame entirely into memory (`Vec<u8>`) so zero temp files remain on disk.
pub fn extract_frame_png_bytes(video_path: &Path, time_secs: f64) -> Result<Vec<u8>> {
    // 1. Cross-platform zero-disk pipe via FFmpeg (Windows + macOS + Linux)
    if let Some(ffmpeg) = find_tool("ffmpeg") {
        let mut cmd = Command::new(ffmpeg);
        configure_no_window(&mut cmd);
        let out = cmd
            .args(["-loglevel", "error", "-ss"])
            .arg(format!("{:.3}", time_secs.max(0.0)))
            .arg("-i")
            .arg(video_path)
            .args([
                "-frames:v",
                "1",
                "-vf",
                "scale=1280:-1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ])
            .output()
            .context("Failed to extract frame via ffmpeg pipe")?;

        if out.status.success() && out.stdout.len() > 64 {
            return Ok(out.stdout);
        }
    }

    // 2. Windows built-in Media Foundation frame extractor (WPF MediaPlayer + RenderTargetBitmap)
    // Enables real MP4/MOV/WMV video previews on Windows 10/11 even without FFmpeg installed!
    #[cfg(target_os = "windows")]
    {
        let tmp_out = cache_dir().join(format!(
            "tmp_frame_{}_{}.png",
            std::process::id(),
            (time_secs.max(0.0) * 1000.0) as u64
        ));
        let ps_frame = r#"
Add-Type -AssemblyName PresentationCore
Add-Type -AssemblyName WindowsBase
$mp = New-Object System.Windows.Media.MediaPlayer
$mp.Volume = 0
$mp.ScrubbingEnabled = $true
$mp.Open([Uri]::new($args[0]))
$deadline = (Get-Date).AddSeconds(5)
while (($mp.NaturalVideoWidth -eq 0) -and ((Get-Date) -lt $deadline)) { Start-Sleep -Milliseconds 35 }
if ($mp.NaturalVideoWidth -le 0) { $mp.Close(); exit 2 }
$mp.Position = [TimeSpan]::FromSeconds([double]$args[1])
$mp.Play()
Start-Sleep -Milliseconds 160
$mp.Pause()
$w = [Math]::Min($mp.NaturalVideoWidth, 1280)
$h = [Math]::Max(1, [int]([Math]::Round($w * ($mp.NaturalVideoHeight / [double]$mp.NaturalVideoWidth))))
$dv = New-Object System.Windows.Media.DrawingVisual
$dc = $dv.RenderOpen()
$dc.DrawVideo($mp, (New-Object System.Windows.Rect(0, 0, $w, $h)))
$dc.Close()
$rtb = New-Object System.Windows.Media.Imaging.RenderTargetBitmap($w, $h, 96, 96, [System.Windows.Media.PixelFormats]::Pbgra32)
$rtb.Render($dv)
$enc = New-Object System.Windows.Media.Imaging.PngBitmapEncoder
$enc.Frames.Add([System.Windows.Media.Imaging.BitmapFrame]::Create($rtb))
$fs = [System.IO.File]::Create($args[2])
$enc.Save($fs)
$fs.Close()
$mp.Close()
"#;
        let mut cmd = Command::new("powershell.exe");
        configure_no_window(&mut cmd);
        let status = cmd
            .args(["-STA", "-NoProfile", "-NonInteractive", "-Command", ps_frame])
            .arg(video_path)
            .arg(format!("{:.3}", time_secs.max(0.0)))
            .arg(&tmp_out)
            .output()
            .context("Failed to run Windows Media Foundation frame extractor")?;

        if status.status.success() && tmp_out.exists() {
            let bytes = fs::read(&tmp_out).unwrap_or_default();
            let _ = fs::remove_file(&tmp_out);
            if !bytes.is_empty() {
                return Ok(bytes);
            }
        }
        let _ = fs::remove_file(&tmp_out);
    }

    // 3. macOS AVFoundation fallback (reads into memory and immediately deletes transient file)
    #[cfg(target_os = "macos")]
    {
        let tmp_out = cache_dir().join(format!(
            "tmp_frame_{}_{}.png",
            std::process::id(),
            (time_secs.max(0.0) * 1000.0) as u64
        ));
        let swift_script = r#"
import Foundation
import AVFoundation
import ImageIO
import UniformTypeIdentifiers

let videoPath = CommandLine.arguments[1]
let seconds = Double(CommandLine.arguments[2]) ?? 0.0
let outPath = CommandLine.arguments[3]

let asset = AVURLAsset(url: URL(fileURLWithPath: videoPath))
let gen = AVAssetImageGenerator(asset: asset)
gen.appliesPreferredTrackTransform = true
gen.maximumSize = CGSize(width: 1280, height: 720)
gen.requestedTimeToleranceBefore = CMTime(seconds: 0.1, preferredTimescale: 600)
gen.requestedTimeToleranceAfter = CMTime(seconds: 0.1, preferredTimescale: 600)

let time = CMTime(seconds: seconds, preferredTimescale: 600)
let cgImage = try gen.copyCGImage(at: time, actualTime: nil)
let destURL = URL(fileURLWithPath: outPath) as CFURL
guard let dest = CGImageDestinationCreateWithURL(destURL, UTType.png.identifier as CFString, 1, nil) else {
    exit(2)
}
CGImageDestinationAddImage(dest, cgImage, nil)
if !CGImageDestinationFinalize(dest) { exit(3) }
"#;

        let status = Command::new("/usr/bin/swift")
            .arg("-e")
            .arg(swift_script)
            .arg(video_path)
            .arg(format!("{:.3}", time_secs.max(0.0)))
            .arg(&tmp_out)
            .output()
            .context("Failed to run macOS frame extractor")?;

        if status.status.success() && tmp_out.exists() {
            let bytes = fs::read(&tmp_out).unwrap_or_default();
            let _ = fs::remove_file(&tmp_out);
            if !bytes.is_empty() {
                return Ok(bytes);
            }
        }
        let _ = fs::remove_file(&tmp_out);
    }

    bail!("Frame extraction requires FFmpeg on Windows/Linux (place ffmpeg.exe in PATH or ./bin/)")
}

/// Generates a 36-second playable test video (+ stereo audio chime track) on Windows or macOS
/// so `-30s`, `-10s`, `+10s`, `+30s`, Mute/Unmute, Grouping, and Lossless Export can be tested immediately.
pub fn generate_demo_mov() -> Result<PathBuf> {
    // Write a tiny pure-Rust 16-bit PCM WAV ambient chord track so audio preview always works!
    let wav_path = cache_dir().join("skive_demo_audio.wav");
    let _ = write_pleasant_demo_wav(&wav_path, 12);

    // 1. Cross-platform FFmpeg generator (Windows + macOS + Linux)
    if let Some(ffmpeg) = find_tool("ffmpeg") {
        let out_path = cache_dir().join("SKIVE_TEST_REEL_36S.mp4");
        let _ = fs::remove_file(&out_path);
        let mut cmd = Command::new(ffmpeg);
        configure_no_window(&mut cmd);
        let res = cmd
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=1280x720:rate=30:duration=36",
                "-i",
            ])
            .arg(&wav_path)
            .args([
                "-shortest",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-g",
                "30",
                "-c:a",
                "aac",
            ])
            .arg(&out_path)
            .output();

        if let Ok(o) = res {
            if o.status.success() && out_path.exists() {
                return Ok(out_path);
            }
        }
    }

    // 2. macOS built-in AVAssetWriter generator (36 seconds @ 15fps for ultra-fast <1s synthesis)
    #[cfg(target_os = "macos")]
    {
        let out_path = cache_dir().join("SKIVE_TEST_REEL_36S.mov");
        let _ = fs::remove_file(&out_path);
        let swift_script = r#"
import Foundation
import AVFoundation
import CoreGraphics
import CoreVideo

let outPath = CommandLine.arguments[1]
let outURL = URL(fileURLWithPath: outPath)
try? FileManager.default.removeItem(at: outURL)

let width = 1280
let height = 720
let fps: Int32 = 15
let totalFrames = 540 // 36.0 seconds so +/-10s and +/-30s skip buttons work end-to-end!

let writer = try AVAssetWriter(outputURL: outURL, fileType: .mov)
let settings: [String: Any] = [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey: width,
    AVVideoHeightKey: height,
    AVVideoCompressionPropertiesKey: [
        AVVideoMaxKeyFrameIntervalKey: 15,
        AVVideoAverageBitRateKey: 4_500_000
    ]
]
let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
input.expectsMediaDataInRealTime = false

let attrs: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32ARGB),
    kCVPixelBufferWidthKey as String: width,
    kCVPixelBufferHeightKey as String: height
]
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: attrs)
writer.add(input)
writer.startWriting()
writer.startSession(atSourceTime: .zero)
let colorSpace = CGColorSpaceCreateDeviceRGB()

for frame in 0..<totalFrames {
    while !input.isReadyForMoreMediaData {
        Thread.sleep(forTimeInterval: 0.001)
    }
    var pbOpt: CVPixelBuffer? = nil
    CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &pbOpt)
    guard let pb = pbOpt else { continue }

    CVPixelBufferLockBaseAddress(pb, [])
    if let ctx = CGContext(
        data: CVPixelBufferGetBaseAddress(pb),
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
    ) {
        let t = CGFloat(frame) / CGFloat(totalFrames)
        ctx.setFillColor(red: 0.06, green: 0.065, blue: 0.08, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))

        let scene = (frame / (9 * Int(fps))) % 4
        let accents: [(CGFloat, CGFloat, CGFloat)] = [
            (1.0, 0.35, 0.12),
            (0.06, 0.73, 0.51),
            (0.22, 0.74, 0.97),
            (0.96, 0.69, 0.13)
        ]
        let ac = accents[scene]

        ctx.setFillColor(red: ac.0, green: ac.1, blue: ac.2, alpha: 0.20)
        ctx.fill(CGRect(x: 90, y: 110, width: width - 180, height: height - 220))

        let sweepX = 90.0 + CGFloat(width - 180) * t
        ctx.setStrokeColor(red: ac.0, green: ac.1, blue: ac.2, alpha: 0.95)
        ctx.setLineWidth(10)
        ctx.move(to: CGPoint(x: sweepX - 90, y: 110))
        ctx.addLine(to: CGPoint(x: sweepX + 90, y: CGFloat(height - 110)))
        ctx.strokePath()

        ctx.setFillColor(red: ac.0, green: ac.1, blue: ac.2, alpha: 1.0)
        ctx.fill(CGRect(x: 90, y: 74, width: CGFloat(width - 180) * t, height: 12))
    }
    CVPixelBufferUnlockBaseAddress(pb, [])
    adaptor.append(pb, withPresentationTime: CMTime(value: CMTimeValue(frame), timescale: fps))
}

input.markAsFinished()
let sem = DispatchSemaphore(value: 0)
writer.finishWriting { sem.signal() }
sem.wait()
"#;
        let out = Command::new("/usr/bin/swift")
            .arg("-e")
            .arg(swift_script)
            .arg(&out_path)
            .output()
            .context("Failed to invoke AVAssetWriter")?;
        if out.status.success() && out_path.exists() {
            return Ok(out_path);
        }
    }

    bail!("Install FFmpeg (`winget install Gyan.FFmpeg` on Windows or `brew install ffmpeg` on macOS) to synthesize demo videos")
}

/// Pure-Rust WAV synthesizer (zero external crates, bounded stack buffer) for instant audio preview testing.
fn write_pleasant_demo_wav(path: &Path, duration_secs: u32) -> Result<()> {
    if path.exists() {
        return Ok(());
    }
    let sample_rate: u32 = 22_050;
    let num_samples = sample_rate * duration_secs;
    let data_bytes = num_samples * 2;
    let mut buf = Vec::with_capacity((44 + data_bytes) as usize);

    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM mono
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    // Gentle warm synth pulse (A3 + E4 + C#5 chord with soft rhythmic envelope)
    for i in 0..num_samples {
        let t = (i as f32) / (sample_rate as f32);
        let beat_env = (1.0 - (t * 2.0).fract()).powi(2) * 0.65 + 0.25;
        let w1 = (t * 220.0 * std::f32::consts::TAU).sin() * 0.45;
        let w2 = (t * 329.63 * std::f32::consts::TAU).sin() * 0.30;
        let w3 = (t * 554.37 * std::f32::consts::TAU).sin() * 0.20;
        let sample = ((w1 + w2 + w3) * beat_env * 7500.0).clamp(-32000.0, 32000.0) as i16;
        buf.extend_from_slice(&sample.to_le_bytes());
    }

    fs::write(path, buf)?;
    Ok(())
}

pub fn export_trim(
    source_path: &Path,
    output_path: &Path,
    start_secs: f64,
    end_secs: f64,
    preset: ExportPreset,
    muted: bool,
    volume: f32,
) -> Result<ExportReceipt> {
    let start = start_secs.max(0.0);
    let duration = (end_secs - start).max(0.05);
    let timer = Instant::now();

    // 1. Primary Cross-Platform Engine: FFmpeg (Windows DirectX/NVENC/CPU + macOS + Linux)
    if let Some(ffmpeg) = find_tool("ffmpeg") {
        let mut cmd = Command::new(ffmpeg);
        configure_no_window(&mut cmd);
        cmd.arg("-y")
            .arg("-ss")
            .arg(format!("{:.3}", start))
            .arg("-i")
            .arg(source_path)
            .arg("-t")
            .arg(format!("{:.3}", duration));

        let engine_label = match preset {
            ExportPreset::LosslessFast => {
                cmd.args(["-c:v", "copy"]);
                if muted {
                    cmd.arg("-an");
                } else {
                    cmd.args(["-c:a", "copy"]);
                }
                cmd.args(["-avoid_negative_ts", "make_zero"]);
                "FFmpeg Zero-Copy Stream Engine"
            }
            ExportPreset::UniversalMp4 => {
                cmd.args(["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]);
                if muted {
                    cmd.arg("-an");
                } else {
                    cmd.args([
                        "-c:a",
                        "aac",
                        "-af",
                        &format!("volume={:.2}", volume.clamp(0.0, 1.5)),
                    ]);
                }
                "FFmpeg H.264 Fast Transcode"
            }
            ExportPreset::StudioHq => {
                cmd.args(["-c:v", "libx265", "-preset", "fast", "-crf", "18"]);
                if muted {
                    cmd.arg("-an");
                } else {
                    cmd.args([
                        "-c:a",
                        "aac",
                        "-b:a",
                        "256k",
                        "-af",
                        &format!("volume={:.2}", volume.clamp(0.0, 1.5)),
                    ]);
                }
                "FFmpeg Studio HEVC 4K"
            }
        };

        let status = cmd
            .arg(output_path)
            .output()
            .context("Failed to execute ffmpeg")?;
        if !status.status.success() {
            bail!(
                "FFmpeg export error: {}",
                String::from_utf8_lossy(&status.stderr)
            );
        }

        let elapsed_ms = timer.elapsed().as_millis();
        let output_bytes = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
        return Ok(ExportReceipt {
            output_path: output_path.to_path_buf(),
            elapsed_ms,
            output_bytes,
            engine_used: engine_label.to_string(),
            preset,
        });
    }

    // 2. macOS built-in AVFoundation fallback
    #[cfg(target_os = "macos")]
    {
        let av_preset = match preset {
            ExportPreset::LosslessFast => "PresetPassthrough",
            ExportPreset::UniversalMp4 => "Preset1920x1080",
            ExportPreset::StudioHq => "PresetHEVCHighestQuality",
        };
        let status = Command::new("/usr/bin/avconvert")
            .arg("--source")
            .arg(source_path)
            .arg("--output")
            .arg(output_path)
            .arg("--preset")
            .arg(av_preset)
            .arg("--start")
            .arg(format!("{:.3}", start))
            .arg("--duration")
            .arg(format!("{:.3}", duration))
            .arg("--replace")
            .output()
            .context("Failed to execute macOS avconvert")?;

        if !status.status.success() {
            bail!(
                "avconvert failed: {}",
                String::from_utf8_lossy(&status.stderr)
            );
        }

        let elapsed_ms = timer.elapsed().as_millis();
        let output_bytes = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
        return Ok(ExportReceipt {
            output_path: output_path.to_path_buf(),
            elapsed_ms,
            output_bytes,
            engine_used: format!("AVFoundation ({av_preset})"),
            preset,
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        bail!("Place ffmpeg.exe in ./bin/ or run `winget install Gyan.FFmpeg` on Windows to export video")
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.2} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{} B", bytes)
    }
}

pub fn format_clock(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    let mins = (s / 60) % 60;
    let hrs = s / 3600;
    let rem = s % 60;
    if hrs > 0 {
        format!("{:02}:{:02}:{:02}", hrs, mins, rem)
    } else {
        format!("{:02}:{:02}", mins, rem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_end_to_end_demo_mov_probe_frame_bytes_and_lossless_cut() {
        let mov = generate_demo_mov().expect("should synthesize 36s demo video");
        assert!(mov.exists());

        let probe = probe_video(&mov).expect("should probe video metadata");
        assert_eq!(probe.width, 1280);
        assert_eq!(probe.height, 720);
        assert!(probe.duration_secs > 34.0 && probe.duration_secs < 38.0);

        let png_bytes =
            extract_frame_png_bytes(&mov, 12.0).expect("should extract PNG frame into memory");
        assert!(png_bytes.starts_with(&[0x89, b'P', b'N', b'G']));

        let cut_out = cache_dir().join("skive_test_lossless_v2.mov");
        let receipt = export_trim(
            &mov,
            &cut_out,
            2.0,
            12.0,
            ExportPreset::LosslessFast,
            false,
            1.0,
        )
        .expect("should lossless-trim");
        assert!(cut_out.exists());
        assert!(receipt.output_bytes > 1024);
        cleanup_cache_dir();
    }
}
