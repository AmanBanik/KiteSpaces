# Security Policy

## Supported Versions

Only the latest published release receives security updates.

| Version | Supported |
| ------- | --------- |
| `v1.0.x` | Yes |
| `< v1.0.0` | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report them privately using one of the following:
1. **GitHub Private Vulnerability Reporting:** Click **Report a vulnerability** under this repository's **Security** tab.
2. **Email:** `amanbanik2023@outlook.com` (include `KiteSpaces Security` in the subject line).

Please include:
- A clear description of the issue and potential impact
- Steps to reproduce or a minimal proof of concept
- The KiteSpaces version, OS, and package format (`.msi`, `.zip`, `.AppImage`, or `.deb`)

I aim to acknowledge reports within **72 hours** and will share a fix timeline once the issue is confirmed.

## Scope & Notes
- KiteSpaces runs **offline with zero telemetry**. Issues involving malformed PDFs, ONNX model/dictionary loading, AppImage/installer integrity, or memory/unsafe-code boundaries are especially welcome.
- Always verify downloads against the attached `.sha256` checksum files.
