# KiteSpaces (`v1.00`)

[![KiteSpaces CI (Linux & Windows)](https://github.com/AmanBanik/KiteSpaces/actions/workflows/ci.yml/badge.svg?branch=v1.00)](https://github.com/AmanBanik/KiteSpaces/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust 1.95+](https://img.shields.io/badge/rust-1.95%2B-orange.svg)](Cargo.toml)
[![Platforms: Windows 11 & Linux](https://img.shields.io/badge/platforms-Windows%2011%20%7C%20Linux-informational.svg)](#installation)
[![Pure-Rust Safety](https://img.shields.io/badge/unsafe__code-forbid%20(6%2F8%20crates)-success.svg)](#workspace-crates)
[![Curated_With_Compute](https://img.shields.io/badge/Curated__With__Compute-engineered%20with%20care-6f42c1.svg)](#licensing-credits--contributing)

**A low-power, iGPU-first PDF reader, vector sketch studio, offline math recognizer, lazy-loaded OCR viewer, and offline PDF toolkit — built in Rust for Windows 11 and Linux.**

<p align="center">
  <img src="docs/media/hero_img.png" alt="KiteSpaces v1.0.0 desktop welcome interface with frosted glass card and halftone tram artwork" width="90%" />
</p>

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

| Metric | **KiteSpaces v1.0.0** *(MIT / Apache-2.0)* | **Adobe Acrobat DC** *(Proprietary)* | **Foxit PDF Reader** *(Proprietary Freeware)* | **SumatraPDF** *(GPLv3)* |
| :--- | :--- | :--- | :--- | :--- |
| **Installer Size** | **36.7 MB** (`.msi`) / **41.6 MB** (`.zip`) / **36.0 MB** (`.deb`) / **42.2 MB** (`.AppImage`) | ~426 – 771 MB *(ref.)* | ~200+ MB *(ref.)* | ~6 – 11 MB *(ref.)* |
| **Installed Disk Footprint** | **86.2 MB** *(Windows, `C:\Program Files\KiteSpaces`)* | **1.27 GB** *(`1,268.4 MB` suite root; `1,247.3 MB` `Acrobat` dir)* | ~300 – 500+ MB *(ref.)* | ~20 MB *(ref.)* |
| **Typical / Heavy-PDF RAM** | **70.9 MB** idle / **278.1 MB** heavy PDF *(`WorkingSet`, `260.0 MB` Pvt, `0%` idle CPU, 1 proc)*<br>*Linux:* `115.4–165.9 MiB` `VmHWM` ([M6 Baseline](docs/benchmarks/M6_BASELINE_REPORT.md)) | **402.4 MB** idle / **792.5 MB** heavy PDF *(`WorkingSet`, `610.5 MB` Pvt, `0.61%` idle CPU, 6 procs)* | ~150 – 300+ MB *(ref., higher w/ WebView2)* | ~30 – 100 MB *(ref.)* |
| **Launch-to-Window** | **`31.6 ms`** *(5-run median, warm OS cache, `MainWindowHandle`, no PDF)*<br>*Linux:* `8.45 ms` engine init; `0.71–2.65 ms` vector scroll p50 ([V1.00 Report](docs/benchmarks/V1_00_BENCHMARK_REPORT.md)) | **`103.3 ms`** *(5-run median, warm OS cache, `MainWindowHandle`, no PDF)* | ~2 – 4+ s *(ref., slower w/ AI Assistant)* | < 0.5 s *(ref.)* |
| **Platforms** | **Windows 11 + Linux** (`.deb`, `.AppImage`) | Windows, macOS *(no Linux)* | Windows, macOS *(no active Linux)* | Windows-first *(no native Linux)* |
| **Sketch + Offline Math/OCR + Toolkit** | **Built-in** *(OCR lazy-loaded)* | Basic comments *(paid Pro for full tools)* | Basic comments *(paid upsells)* | **No** *(pure reader)* |
| **Telemetry / Cloud Upsells** | **Zero** *(100% offline)* | Yes *(Cloud, AI upsells, updater)* | Yes *(Connected services, AI upsells)* | **Zero** |

*Same-machine Windows 11 PowerShell harness on a `24.76 MB` scanned PDF against Adobe Acrobat DC `26.3.22210.0` (unsigned `v1.0.0`); Foxit PDF Reader and SumatraPDF remain published reference ranges.*

<details>
<summary>Benchmark methodology</summary>

- **Same-machine Windows 11 PowerShell harness:** Both KiteSpaces `v1.0.0` (`Product=1.0.0`) and Adobe Acrobat DC (`26.3.22210.0`) measured back-to-back on the exact same machine and `test.pdf` (`24.76 MB` scanned PDF).
- **Launch-to-Window timing:** 5 consecutive warm-OS-cache runs (no PDF arg) measuring time to first non-zero `MainWindowHandle`, reporting the median (KiteSpaces: `29.7–78.6 ms`, median `31.6 ms`; Acrobat: `101.3–369.3 ms`, median `103.3 ms`).
- **RAM & Idle CPU:** Total `WorkingSet` and `Private` memory plus 5-second idle CPU% summed across main **and** helper processes (KiteSpaces: 1 process; Acrobat: 4 idle / 6 heavy-PDF processes).
- **Competitor reference ranges:** Foxit PDF Reader and SumatraPDF values reflect published vendor specs/comparisons rather than same-machine PowerShell runs. Full raw 5-run tables and Linux `kite_bench` numbers live in [docs/benchmarks/V1_00_BENCHMARK_REPORT.md](docs/benchmarks/V1_00_BENCHMARK_REPORT.md) and [docs/benchmarks/M6_BASELINE_REPORT.md](docs/benchmarks/M6_BASELINE_REPORT.md).

</details>

### Engine & Local AI Overhead

| Subsystem | Measured Behavior |
| :--- | :--- |
| **Idle CPU / dGPU** | `0%` CPU & `0%` dGPU on `wgpu::PowerPreference::LowPower` (damage-driven render) |
| **Offline Snappy STEM** | `47.4 KB` INT8 model embedded in binary, `< 1 ms` CPU inference *(defaults OFF)* |
| **Offline Selection OCR** | `ONNX Runtime v1.20.1` + `PP-OCRv4` lazy-loaded strictly on demand (`0 MB` idle RAM) |

<p align="center">
  <img src="docs/media/ram_comp_tm.png" alt="Windows 11 Task Manager spot-check: KiteSpaces at 244.8 MB (0% CPU, 0 Mbps network) vs Adobe Acrobat at 890.3 MB (+ 48.9 MB background processes) on the same heavy scanned PDF" width="76%" />
</p>

> *Independent Windows 11 Task Manager spot-check* (`AEC_Endgame` scanned PDF): **KiteSpaces `244.8 MB` (`0%` CPU, `0 Mbps` network)** vs. **Adobe Acrobat `890.3 MB`** app process (+ `48.8 MB` collaboration + `0.1 MB` updater = `939.2 MB` total).

---

## Installation

Latest release: **[KiteSpaces `v1.0.0` Release Page](https://github.com/AmanBanik/KiteSpaces/releases/tag/v1.0.0)**

| Platform | Package | Size | Checksum |
| :--- | :--- | ---: | :--- |
| **Windows 11 (`x64`)** | [KiteSpaces-1.0.0-windows-x64.msi](https://github.com/AmanBanik/KiteSpaces/releases/download/v1.0.0/KiteSpaces-1.0.0-windows-x64.msi) | `36.7 MB` | [`.sha256`](https://github.com/AmanBanik/KiteSpaces/releases/download/v1.0.0/KiteSpaces-1.0.0-windows-x64.msi.sha256) |
| **Windows 11 (`x64`, portable)** | [KiteSpaces-1.0.0-windows-x64.zip](https://github.com/AmanBanik/KiteSpaces/releases/download/v1.0.0/KiteSpaces-1.0.0-windows-x64.zip) | `41.6 MB` | [`.sha256`](https://github.com/AmanBanik/KiteSpaces/releases/download/v1.0.0/KiteSpaces-1.0.0-windows-x64.zip.sha256) |
| **Linux (`amd64`, Debian/Ubuntu 22.04+)** | [kitespaces_1.0.0_amd64.deb](https://github.com/AmanBanik/KiteSpaces/releases/download/v1.0.0/kitespaces_1.0.0_amd64.deb) | `36.0 MB` | [`.sha256`](https://github.com/AmanBanik/KiteSpaces/releases/download/v1.0.0/kitespaces_1.0.0_amd64.deb.sha256) |
| **Linux (`x86_64`, portable)** | [KiteSpaces-1.0.0-x86_64.AppImage](https://github.com/AmanBanik/KiteSpaces/releases/download/v1.0.0/KiteSpaces-1.0.0-x86_64.AppImage) | `42.2 MB` | [`.sha256`](https://github.com/AmanBanik/KiteSpaces/releases/download/v1.0.0/KiteSpaces-1.0.0-x86_64.AppImage.sha256) |

- **Windows 11:** Branded WiX v5 wizard with license, install path picker, optional Desktop shortcut, PDF file association, and launch-on-exit. Verify with `Get-FileHash .\KiteSpaces-1.0.0-windows-x64.msi -Algorithm SHA256`.
  - **Windows SmartScreen note:** `v1.0.0` / `v1.0.1` installers are currently unsigned—code signing is on the roadmap (for now, bear with us 🫠). If Windows flags the `.msi`, click **More info → Run anyway**, and feel free to verify the file against the release SHA-256 checksums first.
- **Linux (Debian / Ubuntu 22.04+):**
  ```bash
  sudo apt install ./kitespaces_1.0.0_amd64.deb
  ```
  Recommends `xdg-desktop-portal` and `zenity` for native file dialogs.
- **Linux (Portable AppImage):**
  ```bash
  chmod +x KiteSpaces-1.0.0-x86_64.AppImage
  ./KiteSpaces-1.0.0-x86_64.AppImage
  ```

See our [Code signing policy](docs/code-signing-policy.md) — planned free code signing provided by SignPath.io, certificate by SignPath Foundation.

---

## Release & Quality Tracker

- [x] Core reading engine, Sketch-Vector studio, AES-256 crypto, Snappy 2D-CNN, lazy OCR & offline toolkit
- [x] **339 / 339** workspace tests passing (`0` failed, `0` ignored) + `--headless-check` clean
- [x] **`#![forbid(unsafe_code)]`** enforced across all **6 / 8** pure-Rust crates; `0` non-test `.unwrap()` / `.expect()`
- [x] **Supply-chain hardening:** SHA-256 pinned native downloads (`PDFium chromium/8179`, `ONNX Runtime v1.20.1`, `PP-OCRv4`, `appimagetool 1.9.1`), online `cargo deny check` green, least-privilege CI workflow permissions
- [x] **Windows 11 & Linux parity:** Embedded `.ico` + dynamic PE `VERSIONINFO`, deduplicated `HKLM`/`HKCU` Default Apps entries, canonical `kitespaces.desktop` / `kitespaces.png` / `StartupWMClass=kitespaces` across `.deb`, `AppImage`, and `--register-default-viewer`
- [x] Final creator redistribution clearance recorded in `assets/branding/CREDITS.md` (written email permission, 2026-12-27)
- [x] Same-machine Windows 11 benchmark vs. Adobe Acrobat DC `26.3.22210.0` (`86.2 MB` vs. `1.27 GB` disk, `31.6 ms` vs. `103.3 ms` launch, `70.9/278.1 MB` vs. `402.4/792.5 MB` RAM)
- [x] Tag & publish unsigned **`v1.0.0`** GitHub Release (`G4`)
- [x] Static **GitHub Pages** site live at [`amanbanik.github.io/KiteSpaces`](https://amanbanik.github.io/KiteSpaces/) (all-100 Lighthouse)
- [x] Tag & ship unsigned **`v1.0.1`** patch (AppImageHub AppStream/desktop metadata fixes, Linux CI validation guard, and `field-offset 0.3.8`)
- [ ] Post-release (`v1.0.2+` / planned): **SignPath Foundation** Windows Authenticode signing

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
