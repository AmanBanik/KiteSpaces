# KiteSpaces (`v1.00`)

[![KiteSpaces CI (Linux & Windows)](https://github.com/AmanBanik/KiteSpaces/actions/workflows/ci.yml/badge.svg?branch=v1.00)](https://github.com/AmanBanik/KiteSpaces/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust 1.95+](https://img.shields.io/badge/rust-1.95%2B-orange.svg)](Cargo.toml)
[![Platforms: Linux & Windows](https://img.shields.io/badge/platforms-Linux%20%7C%20Windows-informational.svg)](MASTER.md)

**A zero-bloat, iGPU-paced open-source PDF reader and hand-drawn Sketch-Vector studio built in Rust for Linux and Windows.**

---

## How the Idea Originated & What KiteSpaces Solves

Desktop PDF software has been stuck between two frustrating extremes:

- **Bloated commercial PDF suites** consume gigabytes of RAM across multi-tab study sessions, wake power-hungry discrete GPUs on hybrid laptops just to scroll static lecture slides, and clutter reading behind upsells, paywalled merge/split tools, and background telemetry.
- **Minimalist legacy readers** start fast, yet offer rigid, dated markup tools that fall short when sketching engineering diagrams, annotating LaTeX derivations on a 2-in-1 stylus, or comparing lecture notes side-by-side.

**KiteSpaces** started with a straightforward goal: combine **deterministic Rust memory discipline** and **integrated-GPU efficiency** with a **warm, minimalist visual workspace**, an expressive hand-drawn **Sketch-Vector annotator**, standard **AES-256 protection**, and a built-in **offline document toolkit** — with zero telemetry, zero subscriptions, and zero unsolicited AI clutter.

---

## Key Capabilities (`v1.00`)

### Reading Engine & Power Discipline
- **Bounded `512×512` Sliding-Window Tiling:** Powered by `PDFium` (`pdfium-render`), pages slice into screen-space `512×512 px` tiles inside a strict FIFO budget (`active viewport ± 2 pages`). Off-screen tiles evict immediately so RAM remains flat on 15-slide decks or 1,000-page textbooks.
- **iGPU-First Surface (`PowerPreference::LowPower`):** Targets integrated graphics (Vulkan/Mesa on Linux, DX12 on Windows) with damage-driven rendering (`0%` GPU idle spin) and smooth dynamic vector re-rasterization across `25%–600%` zoom.
- **Workspace Productivity:** Multi-tab drag-reorder & split-pane badges (`P1`/`P2`/`P1·2`), horizontal/vertical split-pane view, `Continuous`, `Single`, and `Two-Page Spread` modes, interactive outline tree, search match highlights & Prev/Next stepping, keyboard `Ctrl+C` text selection, `Ctrl+Scroll` cursor-anchored zoom, and `Alt+Left`/`Alt+Right` navigation jump history.
- **Exam-Mode Pin Snippets:** Lasso any formula, truth table, or schematic on one page and keep it pinned as a translucent resizable card across panes while browsing elsewhere.
- **Reliability & Safety Prompts:** Crash-safe atomic session checkpoints (`unclean_exit` detection restores tabs, active pages, and zoom via a recovery prompt after forced exits), clickable PDF links with an explicit destination confirmation modal before opening external URIs, and safe `Ctrl+S` in-place save / `Ctrl+Shift+S` Save As.

### Portable Sketch-Vector Studio & 2-in-1 Stylus Ergonomics
- **Seeded Rough-Stroke Engine:** Pure-Rust deterministic perturbation for arrows, boxes, diamonds, ellipses, speech callouts (with inline editor), freehand ink, hachure/cross-hatch fills, dashed/dotted borders, and `FreeText` notes (`Patrick Hand` & `Roboto` embedded via `skrifa` + `subsetter`).
- **ISO 32000 Portable Saves:** Serializes annotations into standard PDF objects with vector `/AP` appearance streams so markups render identically in browsers, macOS Preview, and mobile viewers while staying lossless and re-editable in KiteSpaces.
- **Stylus-First Input & Offline Edge ML:** Automatic palm rejection separating touch pan/pinch from stylus nib ink, a 10-sector barrel radial wheel, offline `< 10 ms` single-thread `tract-onnx` **Snappy** handwriting & STEM math conversion (lossless `Ctrl+Z` / `Ctrl+Y` back to raw ink), and lazy-loaded on-demand **Selection OCR** (`ort`, auto-unloads after idle timeout).
- **Pure-Rust Scan & Dark-Mode CV:** Projection-profile deskewing, page whitening/contrast enhancement, and diagram-preserving page dark mode.

### Security & Offline Document Toolkit
- **ISO 32000-2 AES-256 Encryption (`V=5`, `R=6`):** Fast **6-character permutation passcode** mode (any permutation of 3 ASCII letters + 3 digits, e.g. `9xK2m4`) or full UTF-8 passphrases, with constant-time comparison and `zeroize` key scrubbing.
- **All-Local Document Toolkit:** Merge PDFs, Page Surgery (`reorder`, `rotate`, `delete`, `split`), Images-to-PDF (`PNG`/`JPEG`/`WebP`), tiled batch Image Export (`150/300/600 DPI`), and two-mode PDF-to-PPTX export (Lossless Visual Slides & Editable Layout Blocks).
- **Zero-Admin OS Integration & Themes:** System / Light / Dark modes, 6 adaptive 5-stop accent palettes (`Deep Ocean`, `Aurora Night`, `Matcha Latte`, `Coral Reef`, `Grape Soda`, `Neon Citrus`), native OS printing, Linux XDG `.desktop` + `hicolor` icon install, and Windows `HKCU` user-scoped `ProgID` association.

---

## Development Tracker & Roadmap

| Phase / Milestone | Focus | Status |
| :--- | :--- | :--- |
| **M0** | Repository bootstrap, dual-OS CI (`ubuntu-latest` & `windows-latest`), dependency policy (`deny.toml`) | Complete |
| **M1** | `PDFium` worker pool, text/search/outlines, `512×512` bounded FIFO tile cache (`kite-tile-cache`, `kite-pdf-engine`) | Complete |
| **M2** | Minimalist Slint UI (`kite-ui`), `LowPower` WGPU surface, split-pane/spread compositor, Exam-Mode Pin Snippets, print & OS integration | Complete |
| **M3** | Pure-Rust Sketch-Vector engine (`kite-sketch`), radial stylus menu, ISO 32000 `/AP` roundtrip & embedded font subsetting | Complete |
| **M4** | Pure-Rust AES-256 `V=5 R=6` crypto (`kite-crypto`), 6-char permutation passcodes, offline toolkit (`kite-utils`: Merge/Split/Images/PPTX) | Complete |
| **M5** | Pure-Rust CV filters, `< 10 ms` `tract-onnx` **Snappy** STEM handwriting recognition, lazy-loaded `ort` selection OCR (`kite-ml`) | Complete |
| **Pre-Release Polish** | Cross-crate audit hardening, 2D compositor/rotation parity, PDF link confirmation prompt, jump history, crash-safe session recovery, release LTO/strip & packaging | Complete |
| **M6** | Final cross-platform release benchmarks vs. baseline viewers & `v1.0.0` tagged release | Next |
| **`v1.5pre` / `v2.00`** | Mobile-decoupled UI architecture & tablet/stylus releases (Android / Apple platforms) | Planned |

---

## Workspace Crates

> **Note:** Internal `kite-*` crate names remain modular engine components for `v1.00` stability, while the public project, desktop application brand, and executable binary are **KiteSpaces** (`kitespaces` / `kitespaces.exe`).

| Crate | Role | Safety Policy |
| :--- | :--- | :--- |
| `kite-core-types` | Shared geometry contracts, tile specs, link targets, typed errors | Pure Rust |
| `kite-tile-cache` | Bounded `512×512` sliding-window FIFO tile manager & priority queue | `#![forbid(unsafe_code)]` |
| `kite-pdf-engine` | `PDFium` FFI rasterizer, worker pool, text/search, outlines & links | Localized audited `unsafe` |
| `kite-sketch` | Seeded rough-vector geometry & ISO 32000 `/AP` PDF serializer | `#![forbid(unsafe_code)]` |
| `kite-crypto` | ISO 32000-2 AES-256 encryption & 6-char permutation validation | `#![forbid(unsafe_code)]` + `zeroize` |
| `kite-ml` | Classical CV filters, `tract-onnx` stroke CNN, lazy `ort` selection OCR | `#![forbid(unsafe_code)]` |
| `kite-utils` | Merge, page surgery, Images-to-PDF, image export & PDF-to-PPTX | `#![forbid(unsafe_code)]` |
| `kite-ui` | Minimalist Slint desktop shell, `LowPower` WGPU surface & OS bridges | Declarative Slint + Rust |

---

## Quick Start & CLI Flags

```bash
# Format, clippy pedantic, full test suite, and optimized release build
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release --bin kitespaces

# Useful CLI flags
cargo run --release --bin kitespaces -- document.pdf
cargo run --release --bin kitespaces -- --preset typed document.pdf
cargo run --release --bin kitespaces -- --setup
cargo run --release --bin kitespaces -- --headless-check
cargo run --release --bin kitespaces -- --print-adapter-info
cargo run --release --bin kitespaces -- --register-default-viewer
```

---

## Licensing & Credits

- **Source Code:** Dual-licensed under **MIT OR Apache-2.0** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
- **Bundled Fonts:** `Roboto` (Apache-2.0) and `PatrickHand` (SIL OFL-1.1) in `assets/fonts/`.
- **ML & Branding Attribution:** Local edge ML weights use `tract-onnx` (`stroke_math_snap.onnx`) and optional Apache-2.0 PP-OCRv4 via lazy-loaded `ort`; palette and artwork attributions are listed in [assets/branding/CREDITS.md](assets/branding/CREDITS.md).

---

*CreatedWithCompute*
