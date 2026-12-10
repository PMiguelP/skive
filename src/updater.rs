use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use crate::media::{cache_dir, configure_no_window};

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default GitHub repository (`PMiguelP/skive`), overridable via `SKIVE_GITHUB_REPO`.
pub const BAKED_GITHUB_REPO: Option<&str> = match option_env!("SKIVE_GITHUB_REPO") {
    Some(repo) => Some(repo),
    None => Some("PMiguelP/skive"),
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AvailableUpdate {
    pub tag: String,
    pub binary_url: Option<String>,
    pub page_url: String,
}

pub enum ApplyOutcome {
    Relaunching,
    OpenBrowser(String),
}

#[derive(Deserialize)]
struct WebsiteVersionJson {
    version: String,
    #[serde(default)]
    repo: String,
    #[serde(default)]
    windows_url: String,
    #[serde(default)]
    macos_url: String,
}

#[derive(Deserialize)]
struct GithubReleaseResponse {
    tag_name: String,
    html_url: String,
    #[serde(default)]
    assets: Vec<GithubReleaseAsset>,
}

#[derive(Deserialize)]
struct GithubReleaseAsset {
    name: String,
    browser_download_url: String,
}

pub fn parse_semver(raw: &str) -> Option<(u32, u32, u32)> {
    let clean = raw.trim().trim_start_matches(['v', 'V']);
    let mut parts = clean.split(['.', '-', '+']);
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    Some((major, minor, patch))
}

pub fn is_newer_version(current: &str, candidate: &str) -> bool {
    match (parse_semver(current), parse_semver(candidate)) {
        (Some(cur), Some(cand)) => cand > cur,
        _ => false,
    }
}

fn http_get_text(url: &str) -> Option<String> {
    let curl_bin = if cfg!(target_os = "windows") {
        "curl.exe"
    } else {
        "curl"
    };
    let mut cmd = Command::new(curl_bin);
    configure_no_window(&mut cmd);
    let out = cmd
        .args([
            "-fsSL",
            "--max-time",
            "5",
            "-H",
            "Accept: application/json",
            "-H",
            "User-Agent: Skive-Updater",
            url,
        ])
        .output()
        .ok()?;
    if out.status.success() {
        String::from_utf8(out.stdout).ok()
    } else {
        None
    }
}

fn is_trusted_download_url(url: &str) -> bool {
    url.starts_with("https://github.com/")
        || url.starts_with("https://objects.githubusercontent.com/")
}

fn parse_website_manifest(json_str: &str, fallback_page: &str) -> Option<AvailableUpdate> {
    let parsed: WebsiteVersionJson = serde_json::from_str(json_str).ok()?;
    if !is_newer_version(CURRENT_VERSION, &parsed.version) {
        return None;
    }

    let raw_bin = if cfg!(target_os = "windows") {
        parsed.windows_url
    } else {
        parsed.macos_url
    };
    let binary_url = if is_trusted_download_url(&raw_bin) {
        Some(raw_bin)
    } else {
        None
    };

    let page_url = if !parsed.repo.is_empty() {
        format!(
            "https://github.com/{}/releases/tag/{}",
            parsed.repo, parsed.version
        )
    } else {
        fallback_page.to_string()
    };

    Some(AvailableUpdate {
        tag: parsed.version,
        binary_url,
        page_url,
    })
}

/// Checks GitHub Releases / Pages (or local `version.json` in dev mode) for a version newer than `CURRENT_VERSION`.
pub fn check_for_update() -> Option<AvailableUpdate> {
    // 1. Explicit override URL (`SKIVE_UPDATE_URL`)
    if let Ok(custom_url) = std::env::var("SKIVE_UPDATE_URL") {
        let trimmed = custom_url.trim();
        if !trimmed.is_empty() {
            if let Some(body) = http_get_text(trimmed) {
                if let Some(upd) = parse_website_manifest(&body, trimmed) {
                    return Some(upd);
                }
            }
        }
    }

    // 2. Production GitHub Releases API & GitHub Pages `version.json`
    let repo = std::env::var("SKIVE_GITHUB_REPO")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| BAKED_GITHUB_REPO.map(str::to_string));

    if let Some(repo_slug) = repo {
        let api_url = format!("https://api.github.com/repos/{repo_slug}/releases/latest");
        if let Some(body) = http_get_text(&api_url) {
            if let Ok(rel) = serde_json::from_str::<GithubReleaseResponse>(&body) {
                if is_newer_version(CURRENT_VERSION, &rel.tag_name) {
                    let asset_needle = if cfg!(target_os = "windows") {
                        "windows"
                    } else {
                        "macos"
                    };
                    let binary_url = rel
                        .assets
                        .into_iter()
                        .find(|a| a.name.to_ascii_lowercase().contains(asset_needle))
                        .map(|a| a.browser_download_url)
                        .filter(|url| is_trusted_download_url(url));

                    return Some(AvailableUpdate {
                        tag: rel.tag_name,
                        binary_url,
                        page_url: rel.html_url,
                    });
                }
            }
        }

        // Fallback to GitHub Pages `version.json` if API rate-limited
        if let Some((owner, name)) = repo_slug.split_once('/') {
            let pages_json = format!("https://{owner}.github.io/{name}/version.json");
            let pages_home = format!("https://{owner}.github.io/{name}/");
            if let Some(body) = http_get_text(&pages_json) {
                if let Some(upd) = parse_website_manifest(&body, &pages_home) {
                    return Some(upd);
                }
            }
        }
    }

    // 3. Local dev server (`http://127.0.0.1:8173/version.json`) or workspace `website/version.json` (debug builds only)
    #[cfg(debug_assertions)]
    {
        if let Some(body) = http_get_text("http://127.0.0.1:8173/version.json") {
            if let Some(upd) = parse_website_manifest(&body, "http://127.0.0.1:8173/") {
                return Some(upd);
            }
        }

        let local_manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("website")
            .join("version.json");
        if let Ok(body) = fs::read_to_string(&local_manifest) {
            if let Some(upd) = parse_website_manifest(&body, "http://127.0.0.1:8173/") {
                return Some(upd);
            }
        }
    }

    None
}

/// Downloads and installs the new release binary in-place (Windows `.exe` self-swap & macOS atomic rename),
/// or opens the release download page if no direct binary URL is attached.
pub fn download_and_apply_update(update: &AvailableUpdate) -> Result<ApplyOutcome> {
    let Some(bin_url) = update
        .binary_url
        .as_deref()
        .filter(|url| is_trusted_download_url(url))
    else {
        return Ok(ApplyOutcome::OpenBrowser(update.page_url.clone()));
    };

    let current_exe = std::env::current_exe().context("Cannot locate running executable")?;
    let curl_bin = if cfg!(target_os = "windows") {
        "curl.exe"
    } else {
        "curl"
    };

    #[cfg(target_os = "windows")]
    {
        let dl_exe = cache_dir().join(format!("skive-{}-update.exe", update.tag));
        let _ = fs::remove_file(&dl_exe);

        let mut cmd = Command::new(curl_bin);
        configure_no_window(&mut cmd);
        let status = cmd
            .args(["-fL", "--max-time", "120", "-o"])
            .arg(&dl_exe)
            .arg(bin_url)
            .status()
            .context("Failed to download Windows update")?;

        if !status.success() || !dl_exe.exists() {
            bail!("Download failed for {bin_url}");
        }

        // Spawn silent self-updater batch script that waits for exit, swaps .exe, and relaunches
        let bat_path = cache_dir().join("skive_apply_update.cmd");
        let script = format!(
            "@echo off\r\nping 127.0.0.1 -n 2 > nul\r\nmove /Y \"{}\" \"{}\" > nul\r\nstart \"\" \"{}\"\r\ndel \"%~f0\"\r\n",
            dl_exe.display(),
            current_exe.display(),
            current_exe.display()
        );
        fs::write(&bat_path, script)?;

        let mut updater_cmd = Command::new("cmd.exe");
        configure_no_window(&mut updater_cmd);
        updater_cmd.args(["/C", &bat_path.to_string_lossy()]).spawn()?;

        return Ok(ApplyOutcome::Relaunching);
    }

    #[cfg(target_os = "macos")]
    {
        let dl_zip = cache_dir().join(format!("skive-{}-macos.zip", update.tag));
        let extract_dir = cache_dir().join(format!("skive_extract_{}", update.tag));
        let _ = fs::remove_file(&dl_zip);
        let _ = fs::remove_dir_all(&extract_dir);
        fs::create_dir_all(&extract_dir)?;

        let status = Command::new(curl_bin)
            .args(["-fL", "--max-time", "120", "-o"])
            .arg(&dl_zip)
            .arg(bin_url)
            .status()
            .context("Failed to download macOS update")?;

        if !status.success() || !dl_zip.exists() {
            bail!("Download failed for {bin_url}");
        }

        let unzip = Command::new("/usr/bin/unzip")
            .args(["-oq"])
            .arg(&dl_zip)
            .arg("-d")
            .arg(&extract_dir)
            .status()?;
        let new_bin = extract_dir.join("skive");
        if !unzip.success() || !new_bin.exists() {
            bail!("Downloaded archive did not contain skive binary");
        }

        let _ = Command::new("/bin/chmod").args(["+x"]).arg(&new_bin).status();
        fs::rename(&new_bin, &current_exe).context("Could not replace executable in place")?;
        let _ = fs::remove_file(&dl_zip);
        let _ = fs::remove_dir_all(&extract_dir);

        Command::new(&current_exe).spawn()?;
        return Ok(ApplyOutcome::Relaunching);
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let _ = (current_exe, curl_bin, bin_url);
        Ok(ApplyOutcome::OpenBrowser(update.page_url.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semver_comparison_and_manifest_parse() {
        assert_eq!(parse_semver("v0.0.1"), Some((0, 0, 1)));
        assert_eq!(parse_semver("0.12.4"), Some((0, 12, 4)));
        assert!(is_newer_version("0.0.1", "v0.0.2"));
        assert!(is_newer_version("v0.0.9", "v0.1.0"));
        assert!(!is_newer_version("0.0.2", "v0.0.2"));
        assert!(!is_newer_version("0.0.3", "v0.0.2"));

        let sample_json = r#"{
            "version": "v99.0.1",
            "repo": "miguel/skive",
            "windows_url": "https://github.com/miguel/skive/releases/download/v99.0.1/skive-v99.0.1-windows-x64.exe",
            "macos_url": "https://github.com/miguel/skive/releases/download/v99.0.1/skive-v99.0.1-macos.zip"
        }"#;
        let upd = parse_website_manifest(sample_json, "http://127.0.0.1:8173/").unwrap();
        assert_eq!(upd.tag, "v99.0.1");
        assert!(upd.binary_url.is_some());

        let untrusted_json = r#"{
            "version": "v99.0.2",
            "repo": "miguel/skive",
            "windows_url": "http://example.com/fake.exe",
            "macos_url": "https://evil.example/fake.zip"
        }"#;
        let untrusted = parse_website_manifest(untrusted_json, "https://github.com/PMiguelP/skive").unwrap();
        assert!(untrusted.binary_url.is_none());
    }
}
