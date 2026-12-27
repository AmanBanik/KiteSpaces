# KiteSpaces (`v1.00`)

[![KiteSpaces CI (Linux & Windows)](https://github.com/AmanBanik/KiteSpaces/actions/workflows/ci.yml/badge.svg?branch=v1.00)](https://github.com/AmanBanik/KiteSpaces/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust 1.95+](https://img.shields.io/badge/rust-1.95%2B-orange.svg)](Cargo.toml)
[![Platforms: Windows 11 & Linux](https://img.shields.io/badge/platforms-Windows%2011%20%7C%20Linux-informational.svg)](#installation)
[![Pure-Rust Safety](https://img.shields.io/badge/unsafe__code-forbid%20(6%2F8%20crates)-success.svg)](#workspace-crates)
[![Curated_With_Compute](https://img.shields.io/badge/Curated__With__Compute-engineered%20with%20care-6f42c1.svg)](#licensing-credits--contributing)

**A low-power, iGPU-first PDF reader, vector sketch studio, offline math recognizer, lazy-loaded OCR viewer, and offline PDF toolkit — built in Rust for Windows 11 and Linux.**

<!-- TODO(v1.0.0): Insert light/dark hero screenshot & short sketch-studio GIF here -->

---

## Why KiteSpaces?

Desktop PDF software has been stuck between two frustrating extremes:

- **Bloated commercial suites** ship 400–770+ MB installers, take 1–2 GB on disk, idle with hundreds of megabytes of RAM, wake power-hungry discrete GPUs on hybrid laptops just to scroll slides, and bury everyday tools behind cloud upsells and telemetry.
- **Minimalist legacy readers** open fast, yet lack expressive diagramming/sketch tools, modern split-pane reading ergonomics, STEM handwriting recognition, OCR, and offline PDF manipulation.

**KiteSpaces** aims straight for the sweet spot: **deterministic Rust memory discipline** and **integrated-GPU efficiency**, paired with a warm, frosted desktop UI, portable **ISO 32000 `/AP` vector annotations**, an embedded **Snappy** STEM recognizer, **lazy-loaded offline OCR**, **AES-256 encryption**, and an **all-local document toolkit** — with zero telemetry and zero cloud daemons.

---

## Key Features (`v1.00`)

### Reading Engine & Workspace Ergonomics
- **Bounded `512×512` Sliding-Window Tiling:** Powered by `PDFium` (`chromium/8179`), pages slice into screen-space `512×512 px` tiles inside a strict FIFO budget (`active viewport ± 2 pages`) with low-res mipmaps for fast tab switches.
- **iGPU-First Surface (`PowerPreference::LowPower`):** Explicitly prefers integrated graphics (DX12 on Windows, Vulkan/Mesa on Linux) with damage-driven rendering so idle pages stay quiet and hybrid laptop dGPUs stay asleep.
- **Built for Study & Research:** Multi-tab drag-reorder, horizontal/vertical split-pane view (`Ctrl+\`), `Continuous` / `Single` / `Two-Page Spread` layouts, interactive outline tree, search highlights with Prev/Next stepping, `Ctrl+C` text copy, `Ctrl+Scroll` cursor-anchored zoom, `Alt+Left`/`Alt+Right` jump history, and `F11` Zen Mode.
- **Exam-Mode Pin Snippets:** Lasso any equation, diagram, or table and float it as a translucent, draggable, resizable card while browsing elsewhere.
- **Safe & Predictable:** Crash-safe atomic session recovery prompts, external hyperlink destination confirmation modals, atomic in-place `Ctrl+S` save / `Ctrl+Shift+S` Save As, and native OS printing.

### Sketch-Vector Studio & Stylus Input
- **Deterministic Hand-Drawn Primitives:** Freehand ink, arrows, lines, rectangles, diamonds, ellipses, speech callouts, and multi-line auto-wrapping `FreeText` notes with hachure/cross-hatch fills and solid/dashed/dotted strokes.
- **Direct Manipulation:** Corner & edge resize handles, top-center rotation handle (`Shift` 15° snap), independent Rectangular Marquee / Freeform Lasso multi-select, partial-stroke Point Eraser, contextual right-click menu, and single-step `Ctrl+Z` / `Ctrl+Y` undo/redo.
- **Portable ISO 32000 `/AP` Exports:** Serializes annotations as pure PDF vector outlines (zero embedded `/Font` dicts inside `/AP` streams) with exact UTF-16BE `/Contents` so markups display cleanly in Adobe Acrobat, browsers, macOS Preview, and mobile viewers.
- **4 Bundled Note & UI Fonts:** `Patrick Hand`, `Virgil`, `Fira Code`, and `Roboto` (`Clean Sans`) with live per-selection scoping and `Ctrl+Shift+>`/`<` size stepping.
- **Stylus & Radial Wheel:** Palm rejection, frosted 10-sector radial wheel (right-click, 2-finger trackpad tap, or plug-and-play Windows `PT_PEN` double barrel click), and auto-eraser tail/button support.

### Offline Edge ML & Pure-Rust CV Filters
- **Snappy STEM Symbol Recognizer (Embedded `47.4 KB` INT8 2D-CNN):** Offline single-thread `tract-onnx` inference with adaptive hand-resting dwell (`750 ms` pen/touch, `1,250 ms` mouse/trackpad), horizontal word-run protection, non-blocking inline ghost suggestion pill (`Tab` accept / `Esc` dismiss / keep drawing to ignore), and lossless `Ctrl+Z` back to raw ink. *(Auto-Snappy defaults OFF on every launch.)*
- **Lazy-Loaded Selection OCR:** Optional `ONNX Runtime v1.20.1` + Apache-2.0 `PP-OCRv4` loaded strictly on demand when invoked, then unloaded after idle timeout (`0 MB` OCR runtime overhead at idle).
- **Pure-Rust Scan & Dark-Mode CV:** Projection-profile deskewing, page whitening/contrast enhancement, and diagram-preserving page dark mode (`PgDark`).

### Security, Offline Toolkit & Personalization
- **ISO 32000-2 AES-256 Encryption (`V=5`, `R=6`):** Quick **6-character permutation passcode** (any ordering of 3 ASCII letters + 3 digits) or full UTF-8 passphrases, constant-time comparison, and `zeroize` key scrubbing.
- **All-Local Document Toolkit:** Merge PDFs, Page Surgery (reorder/rotate/delete/split), Images-to-PDF (`PNG`/`JPEG`/`WebP`), batch Image Export (`150/300/600 DPI`), and two-mode PDF-to-PPTX export (Lossless Visual Slides & Editable Layout Blocks).
- **First-Run Onboarding & Themes:** Light / Auto / Dark modes, 6 adaptive 5-stop accent palettes (`Deep Ocean`, `Aurora Night`, `Matcha Latte`, `Coral Reef`, `Grape Soda`, `Neon Citrus`), custom Welcome backdrop picker (`<= 32 MiB` safe decoding), and zero-admin OS default-viewer integration (`HKLM`/`HKCU` deduplicated on Windows, XDG `.desktop` on Linux).

---

## Benchmarks & Footprint (Honest Comparison)

KiteSpaces does **not** try to beat pure readers like SumatraPDF on raw installer size — it trades ~25 MB of extra bundled runtime (`PDFium`, `ONNX Runtime`, `PP-OCRv4`, 4 fonts, and icons) for a full vector sketch studio, offline math/OCR, and PDF toolkit at a fraction of Adobe/Foxit's footprint.

| Metric | **KiteSpaces v1.0.0** *(MIT / Apache-2.0)* | **Adobe Acrobat Reader** *(Proprietary)* | **Foxit PDF Reader** *(Proprietary Freeware)* | **SumatraPDF** *(GPLv3)* |
| :--- | :--- | :--- | :--- | :--- |
| **Installer Size** | **34.8 MB** (`.msi`) / **36.0 MB** (`.deb`) / **42.2 MB** (`.AppImage`) | ~426 – 771 MB | ~200+ MB | ~6 – 11 MB |
| **Installed Disk Footprint** | **~121 MB** *(Windows, incl. PDFium + ORT + OCR + 4 fonts)* | ~900 MB – 2.0 GB | ~300 – 500+ MB | ~20 MB |
| **Typical / Large-PDF RAM** | *Linux:* See [M6 Baseline](docs/benchmarks/M6_BASELINE_REPORT.md) (preliminary)<br>*Windows:* Expected / Pending formal Windows 11 benchmark | ~350 – 820+ MB *(spikes higher on large docs)* | ~150 – 300+ MB *(higher w/ WebView2 & AI add-in)* | ~30 – 100 MB |
| **Cold Boot Time** | *Linux:* See [V1.00 Report](docs/benchmarks/V1_00_BENCHMARK_REPORT.md)<br>*Windows:* Expected / Pending formal Windows 11 benchmark | ~2 – 5+ s *(background services)* | ~2 – 4+ s *(slower w/ AI Assistant)* | < 0.5 s |
| **Platforms** | **Windows 11 + Linux** (`.deb`, `.AppImage`) | Windows, macOS *(no Linux)* | Windows, macOS *(no active Linux)* | Windows-first *(no native Linux)* |
| **Sketch + Offline Math/OCR + Toolkit** | **Built-in** *(OCR lazy-loaded)* | Basic comments *(paid Pro for full tools)* | Basic comments *(paid upsells)* | **No** *(pure reader)* |
| **Telemetry / Cloud Upsells** | **Zero** *(100% offline)* | Yes *(Cloud, AI upsells, updater)* | Yes *(Connected services, AI upsells)* | **Zero** |

> Full methodology, reproducible commands, and verified M6 automated numbers live in [docs/benchmarks/V1_00_BENCHMARK_REPORT.md](docs/benchmarks/V1_00_BENCHMARK_REPORT.md) and [docs/benchmarks/M6_BASELINE_REPORT.md](docs/benchmarks/M6_BASELINE_REPORT.md).

---

## Installation

<!-- TODO(v1.0.0): Replace pre-release / placeholder install links with final v1.0.0 GitHub Release URLs after G4 -->

- **Windows 11 (`x64`):** `KiteSpaces-1.0.0-windows-x64.msi` — *Download link pending `v1.0.0` (`G4`) tag.* Branded WiX v5 wizard with license, install path picker, optional Desktop shortcut, PDF file association, and launch-on-exit. *(Also available as portable `.zip`.)*
  - Verify integrity: `Get-FileHash .\KiteSpaces-1.0.0-windows-x64.msi -Algorithm SHA256`
  - **SmartScreen note:** The initial `v1.0.0` Windows installer is **unsigned**; Windows SmartScreen may show an unrecognized-publisher prompt until free OSS Authenticode signing via **SignPath Foundation** is enabled in a post-release update.
- **Linux (`amd64` Debian / Ubuntu 22.04+):**
  ```bash
  sudo apt install ./kitespaces_1.0.0_amd64.deb
  ```
  Recommends `xdg-desktop-portal` and `zenity` for native file dialogs.
- **Linux (`x86_64` Portable AppImage):**
  ```bash
  chmod +x KiteSpaces-1.0.0-x86_64.AppImage
  ./KiteSpaces-1.0.0-x86_64.AppImage
  ```

---

## Release & Quality Tracker

- [x] Core reading engine, Sketch-Vector studio, AES-256 crypto, Snappy 2D-CNN, lazy OCR & offline toolkit
- [x] **339 / 339** workspace tests passing (`0` failed, `0` ignored) + `--headless-check` clean
- [x] **`#![forbid(unsafe_code)]`** enforced across all **6 / 8** pure-Rust crates; `0` non-test `.unwrap()` / `.expect()`
- [x] **Supply-chain hardening:** SHA-256 pinned native downloads (`PDFium chromium/8179`, `ONNX Runtime v1.20.1`, `PP-OCRv4`, `appimagetool 1.9.1`), online `cargo deny check` green, least-privilege CI workflow permissions
- [x] **Windows 11 & Linux parity:** Embedded `.ico` + dynamic PE `VERSIONINFO`, deduplicated `HKLM`/`HKCU` Default Apps entries, canonical `kitespaces.desktop` / `kitespaces.png` / `StartupWMClass=kitespaces` across `.deb`, `AppImage`, and `--register-default-viewer`
- [ ] Final creator redistribution clearance / replacement review for `assets/branding/CREDITS.md`
- [ ] Formal Windows 11 cold-boot & active-RAM benchmark pass (`docs/benchmarks/V1_00_BENCHMARK_REPORT.md`)
- [ ] Tag & publish unsigned **`v1.0.0`** GitHub Release (`G4`)
- [ ] Post-release: **SignPath Foundation** Windows Authenticode signing (`v1.0.1`) & static **GitHub Pages** site

---

## Workspace Crates

> Internal `kite-*` crate names remain modular engine components for `v1.00` stability; the public brand and executable binary are **KiteSpaces** (`kitespaces` / `kitespaces.exe`).

| Crate | Role | Safety Policy |
| :--- | :--- | :--- |
| `kite-core-types` | Shared geometry contracts, tile specs, link targets, typed errors | `#![forbid(unsafe_code)]` |
| `kite-tile-cache` | Bounded `512×512` sliding-window FIFO tile manager & mipmap governor | `#![forbid(unsafe_code)]` |
| `kite-pdf-engine` | `PDFium` FFI rasterizer, worker pool, text/search, outlines & links | Serialized FFI boundary |
| `kite-sketch` | Seeded rough-vector geometry, rotation & zero-`/Font` `/AP` PDF export | `#![forbid(unsafe_code)]` |
| `kite-crypto` | ISO 32000-2 AES-256 encryption & 6-char permutation validation | `#![forbid(unsafe_code)]` + `zeroize` |
| `kite-ml` | Classical CV filters, embedded INT8 `tract-onnx` Snappy, lazy `ort` OCR | `#![forbid(unsafe_code)]` |
| `kite-utils` | Merge, page surgery, Images-to-PDF, image export & PDF-to-PPTX | `#![forbid(unsafe_code)]` |
| `kite-ui` | Minimalist Slint desktop shell, `LowPower` WGPU surface & OS bridges | Slint + Rust (audited Win32 hooks) |

---

## Build From Source & CLI Flags

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check
cargo build --release -p kite-ui --bin kitespaces

# Useful CLI flags
cargo run --release --bin kitespaces -- document.pdf
cargo run --release --bin kitespaces -- --preset typed document.pdf
cargo run --release --bin kitespaces -- --setup
cargo run --release --bin kitespaces -- --headless-check
cargo run --release --bin kitespaces -- --print-adapter-info
cargo run --release --bin kitespaces -- --diag-startup
cargo run --release --bin kitespaces -- --register-default-viewer
```

---

## Licensing, Credits & Contributing

- **Contributing:** Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR (includes engineering guardrails and our AI-agent + anti-bloat policy).
- **Source License:** Dual-licensed under **MIT OR Apache-2.0** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
- **Third-Party Attributions:** Full notices for `PDFium`, `ONNX Runtime`, `PP-OCRv4`, all 4 bundled fonts (`Roboto`, `Patrick Hand`, `Virgil`, `Fira Code`), and Snappy training datasets (`HWRT/Detexify` ODbL 1.0, `Google Quick, Draw!` CC BY 4.0) live in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Visual Identity & Palettes:** Provenance and redistribution status live in [assets/branding/CREDITS.md](assets/branding/CREDITS.md).
- **Benchmarks:** [docs/benchmarks/V1_00_BENCHMARK_REPORT.md](docs/benchmarks/V1_00_BENCHMARK_REPORT.md) and [docs/benchmarks/M6_BASELINE_REPORT.md](docs/benchmarks/M6_BASELINE_REPORT.md).

---

*Curated_With_Compute — Copyright © 2026 Aman Banik*
