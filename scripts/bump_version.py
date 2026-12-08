#!/usr/bin/env python3
"""
SKIVE Auto-Versioning & Website Sync Tool

Synchronizes the semantic version (`vX.Y.Z`) across:
  1. Cargo.toml (and Cargo.lock if present)
  2. website/version.json (including direct GitHub Release download URLs)
  3. website/index.html (static HTML version badges)

Usage:
  python3 scripts/bump_version.py                       # Auto-bump from latest git tag (or v0.0.1 if first tag)
  python3 scripts/bump_version.py --bump patch          # Force patch bump (e.g. 0.0.1 -> 0.0.2)
  python3 scripts/bump_version.py --bump minor          # Force minor bump (e.g. 0.0.2 -> 0.1.0)
  python3 scripts/bump_version.py --set 0.0.1           # Explicitly set version
"""

import argparse
import datetime
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "Cargo.toml"
CARGO_LOCK = ROOT / "Cargo.lock"
VERSION_JSON = ROOT / "website" / "version.json"
INDEX_HTML = ROOT / "website" / "index.html"


def parse_semver(raw: str) -> tuple[int, int, int]:
    cleaned = raw.strip().lstrip("vV")
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)", cleaned)
    if not m:
        raise ValueError(f"Invalid semantic version: {raw}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def read_cargo_version() -> tuple[int, int, int]:
    text = CARGO_TOML.read_text(encoding="utf-8")
    m = re.search(r'(?m)^version\s*=\s*"(\d+\.\d+\.\d+)"', text)
    if not m:
        return (0, 0, 1)
    return parse_semver(m.group(1))


def latest_git_tag() -> tuple[int, int, int] | None:
    try:
        out = subprocess.check_output(
            ["git", "tag", "--list", "v*.*.*"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return None

    versions: list[tuple[int, int, int]] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            versions.append(parse_semver(line))
        except ValueError:
            continue
    return max(versions) if versions else None


def compute_next_version(bump: str, commit_msg: str, explicit_set: str | None) -> tuple[int, int, int]:
    if explicit_set:
        return parse_semver(explicit_set)

    git_ver = latest_git_tag()
    cargo_ver = read_cargo_version()

    if bump == "auto":
        # Very first release (no v*.*.* tag in git yet): publish current Cargo.toml version (e.g. v0.0.1)
        if git_ver is None:
            return cargo_ver
        base = max(git_ver, cargo_ver)
        msg_lower = commit_msg.lower()
        if "[major]" in msg_lower:
            return (base[0] + 1, 0, 0)
        if "[minor]" in msg_lower:
            return (base[0], base[1] + 1, 0)
        return (base[0], base[1], base[2] + 1)

    base = max(git_ver, cargo_ver) if git_ver else cargo_ver
    if bump == "major":
        return (base[0] + 1, 0, 0)
    if bump == "minor":
        return (base[0], base[1] + 1, 0)
    return (base[0], base[1], base[2] + 1)


def update_files(ver_tuple: tuple[int, int, int], repo: str) -> str:
    bare = f"{ver_tuple[0]}.{ver_tuple[1]}.{ver_tuple[2]}"
    tag = f"v{bare}"

    # 1. Update Cargo.toml
    cargo_text = CARGO_TOML.read_text(encoding="utf-8")
    cargo_text = re.sub(
        r'(?m)^(version\s*=\s*")\d+\.\d+\.\d+(")',
        rf"\g<1>{bare}\g<2>",
        cargo_text,
        count=1,
    )
    CARGO_TOML.write_text(cargo_text, encoding="utf-8")

    # 2. Update Cargo.lock package entry if present
    if CARGO_LOCK.exists():
        lock_text = CARGO_LOCK.read_text(encoding="utf-8")
        lock_text = re.sub(
            r'(name\s*=\s*"skive"\r?\nversion\s*=\s*")\d+\.\d+\.\d+(")',
            rf"\g<1>{bare}\g<2>",
            lock_text,
            count=1,
        )
        CARGO_LOCK.write_text(lock_text, encoding="utf-8")

    # 3. Update website/version.json
    win_url = (
        f"https://github.com/{repo}/releases/download/{tag}/skive-{tag}-windows-x64.exe"
        if repo
        else ""
    )
    mac_url = (
        f"https://github.com/{repo}/releases/download/{tag}/skive-{tag}-macos.zip"
        if repo
        else ""
    )
    meta = {
        "version": tag,
        "repo": repo,
        "windows_url": win_url,
        "macos_url": mac_url,
        "updated_at": datetime.date.today().isoformat(),
    }
    VERSION_JSON.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # 4. Stamp website/index.html static badges & JS default fallback
    html_text = INDEX_HTML.read_text(encoding="utf-8")
    html_text = re.sub(
        r'(<span id="nav-version"[^>]*>)v\d+\.\d+\.\d+(</span>)',
        rf"\g<1>{tag}\g<2>",
        html_text,
    )
    html_text = re.sub(
        r'(<strong id="site-version"[^>]*>)v\d+\.\d+\.\d+(</strong>)',
        rf"\g<1>{tag}\g<2>",
        html_text,
    )
    html_text = re.sub(
        r"(version:\s*')v\d+\.\d+\.\d+(')",
        rf"\g<1>{tag}\g<2>",
        html_text,
    )
    INDEX_HTML.write_text(html_text, encoding="utf-8")

    return tag


def main() -> None:
    parser = argparse.ArgumentParser(description="Bump SKIVE version across app and website.")
    parser.add_argument(
        "--bump",
        choices=["auto", "patch", "minor", "major"],
        default="auto",
        help="Version increment mode (default: auto)",
    )
    parser.add_argument("--set", dest="explicit_set", help="Set exact version (e.g. 0.0.1)")
    parser.add_argument(
        "--repo",
        default="PMiguelP/skive",
        help="GitHub owner/repo for release download URLs (default: PMiguelP/skive)",
    )
    parser.add_argument("--commit-msg", default="", help="Commit message for [minor]/[major] hints")
    args = parser.parse_args()

    next_ver = compute_next_version(args.bump, args.commit_msg, args.explicit_set)
    tag = update_files(next_ver, args.repo.strip())

    # Export outputs when running inside GitHub Actions
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as f:
            f.write(f"tag={tag}\n")
            f.write(f"version={tag.lstrip('v')}\n")

    print(tag)


if __name__ == "__main__":
    main()
