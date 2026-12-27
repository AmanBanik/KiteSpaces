# Code signing policy

Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

> **Current status:** Application pending review. Until SignPath Foundation approval is granted, Windows builds are unsigned and may show a SmartScreen warning.

## Scope
Only KiteSpaces' own binaries built from this repository by GitHub Actions on tagged releases (`kitespaces.exe` and the `.msi` installer) will be signed. Unmodified third-party upstream open-source libraries bundled inside the installer (such as PDFium and ONNX Runtime) are not re-signed with KiteSpaces' certificate.

## Team roles
- **Committers and reviewers:** Aman Banik (`@AmanBanik`) — external pull requests require maintainer review prior to merge.
- **Approvers:** Aman Banik (`@AmanBanik`) — each release signing request is approved manually. Multi-factor authentication is enabled on GitHub and SignPath.

## Privacy policy
KiteSpaces runs completely offline. It has no user accounts, no telemetry, no analytics, and no automatic crash reporting, and it does not transmit documents or personal data to external servers.

## Uninstallation & reporting
Windows installs can be removed cleanly via **Settings → Apps → Installed apps → KiteSpaces**. To report suspicious binaries or security concerns, open an issue at https://github.com/AmanBanik/KiteSpaces/issues.