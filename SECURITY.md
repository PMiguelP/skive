# Security & Code Signing Policy

## Build Integrity & Verification

Every official SKIVE binary published on [GitHub Releases](https://github.com/PMiguelP/skive/releases) is built directly from this public repository inside GitHub Actions and ships with:

1. **SHA-256 Checksums (`SHA256SUMS.txt`)** attached to every release.
2. **GitHub Artifact Build Provenance Attestations** (SLSA) cryptographically proving the exact commit and GitHub Actions workflow that built the binary. You can verify any downloaded executable with:

```bash
gh attestation verify skive-v0.0.2-windows-x64.exe --repo PMiguelP/skive
```

## Windows Code Signing Policy

Free code signing is provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

### Roles & Trust Model
* **Committers & Reviewers:** Repository maintainers of `PMiguelP/skive`.
* **Approvers:** Project owner (`PMiguelP`).
* **Build Environment:** Only unmodified builds produced by `.github/workflows/release.yml` on GitHub-hosted runners (`windows-latest`) are submitted for signing.

## Privacy
SKIVE is 100% local-first. It does not upload user videos, telemetry, or analytics. The only optional network request is checking GitHub Releases for newer app versions.

## Reporting a Vulnerability
Please open a private Security Advisory on [GitHub Security](https://github.com/PMiguelP/skive/security/advisories) or contact the repository owner.
