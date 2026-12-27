# KiteSpaces `v1.0.0` — Release Benchmark & Footprint Report

> **Honesty & Methodology Note:** Every metric below is strictly separated into **Measured / Verified** versus **`Expected / Pending formal Windows 11 benchmark`**. Zero Windows runtime figures have been extrapolated or invented.

---

## 1. Verified `v1.0.0` Published Artifact Sizes & Footprint

Measured from the published GitHub Release **`v1.0.0`** packages (bundling `PDFium chromium/8179`, `ONNX Runtime v1.20.1`, `PP-OCRv4` weights, embedded `47.4 KB` INT8 Snappy STEM 2D-CNN, 4 bundled fonts, icons, and notices):

| Artifact / Footprint | Size | Platform / Notes |
| :--- | ---: | :--- |
| `KiteSpaces-1.0.0-windows-x64.msi` | **36.7 MB** (`35.0 MiB`, `36,696,064 B`) | Branded WiX v5 installer (per-machine) |
| `KiteSpaces-1.0.0-windows-x64.zip` | **41.6 MB** (`39.7 MiB`, `41,605,644 B`) | Portable Windows bundle |
| `kitespaces_1.0.0_amd64.deb` | **36.0 MB** (`34.4 MiB`, `36,037,000 B`) | Ubuntu 22.04+ (`libc6 >= 2.35`) Debian package |
| `KiteSpaces-1.0.0-x86_64.AppImage` | **42.2 MB** (`40.3 MiB`, `42,207,736 B`) | Portable self-contained Linux AppImage |
| Windows Installed Disk Footprint | **~121 MB** | Includes `kitespaces.exe`, `pdfium.dll`, `onnxruntime.dll`, models, fonts, icons & notices |
| Embedded Snappy 2D-CNN | **47.4 KB** | Compiled into binary (`tract-onnx`, zero external path fragility) |
| Idle OCR Runtime Overhead | **0 MB loaded** | `ONNX Runtime` + `PP-OCRv4` lazy-loaded strictly on demand |

**Verified CI & Headless Sanity Checks (`v1.00`):**
- `cargo test --workspace`: **339 / 339 passed** (`0` failed, `0` ignored)
- `kitespaces --headless-check`: **PASS** (`adapters=2, opened_tabs=0`)
- `cargo deny check` (online): **PASS** (`advisories ok, bans ok, licenses ok, sources ok`)

---

## 2. Runtime Performance Summary

### A. Linux / WSLg — Preliminary Automated Baseline (from [M6_BASELINE_REPORT.md](M6_BASELINE_REPORT.md))

Measured via `cargo bench -p kite-ui --bench kite_bench` (`--release`, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `strip = "symbols"`, `wgpu::PowerPreference::LowPower`, Linux/WSLg `x86_64`):

| Workload | Open | Scroll Compose p50 / p95 | Tile Pool Peak (`48 MiB` Cap) | Reduction vs. Naive `@250%` RGBA | Process `VmRSS` / `VmHWM` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `slides_50p.pdf` (50 pp, synthetic) | `71.35 ms` | `0.71 / 1.50 ms` | `10.89 MiB` | **98.2% smaller** | `115.36 / 115.36 MiB` |
| `textbook_300p.pdf` (300 pp, synthetic) | `14.89 ms` | `0.89 / 1.29 ms` | `28.37 MiB` | **99.2% smaller** | `150.75 / 157.10 MiB` |
| `study_tab_01..05.pdf` (5 tabs + split) | `7.47 ms` | `2.54 / 3.45 ms` | `15.38 MiB` | **98.6% smaller** | `125.95 / 157.10 MiB` |
| `Partial Differential Equations...pdf` (15 pp, real vector) | `23.11 ms` | `2.65 / 3.50 ms` | `24.67 MiB` | **86.2% smaller** | `121.52 / 158.96 MiB` |
| `6_Poisson Distribution...pdf` (8 pp, real mixed) | `11.42 ms` | `9.39 / 15.50 ms` | `24.54 MiB` | **68.1% smaller** | `138.55 / 158.96 MiB` |
| `SIH2026-IDEA-Presentation...pdf` (6 pp, real heavy slides) | `4.87 ms` | `32.27 / 44.95 ms` | `18.63 MiB` | **74.9% smaller** | `156.79 / 158.96 MiB` |
| `SS_asgn2_25UEC0772.pdf` (6 pp, real scan) | `1.97 ms` | `18.96 / 26.42 ms` | `27.57 MiB` | **61.5% smaller** | `165.88 / 165.88 MiB` |
| **Edge ML — `tract-onnx` Snappy** *(M6 38.4 KB baseline)* | — | `p50 0.179 ms / p95 0.217 ms` | `37.5 KiB` | — | — |
| **ISO 32000 `/AP` Export** *(40 annots / 10 pp)* | — | `p50 18.58 ms / p95 22.72 ms` | `143,482 bytes` out | — | — |

> **Note:** On headless cold sweep runs, embedded high-DPI raster images decode synchronously; in interactive viewing, background prefetch and stale-scale preview tiles keep UI scrolling fluid. The current `v1.0.0` `47.4 KB` INT8 `32×32` DS-CNN replaced the M6 `38.4 KB` baseline model; formal `v1.0.0` end-to-end timings will be recorded alongside the Windows 11 pass below.

### B. Windows 11 — Release-Binary Measurements (Partial Snapshot + Pending Timed Pass)

Side-by-side Windows 11 Task Manager comparison opening the exact same heavy scanned **`AEC_Endgame`** PDF in both **KiteSpaces** and **Adobe Acrobat**:

<p align="center">
  <img src="../media/ram_comp_tm.png" alt="Windows 11 Task Manager comparison: KiteSpaces 244.8 MB vs Adobe Acrobat 890.3 MB (+ 48.9 MB background processes)" width="76%" />
</p>

| Metric | Measured Result | Status |
| :--- | :--- | :--- |
| **Heavy Scanned PDF (`AEC_Endgame`) RAM** | **244.8 MB** (`0%` CPU, `0 MB/s` disk, `0 Mbps` network) vs. **Adobe Acrobat `890.3 MB`** (`0.1%` CPU) + `48.8 MB` collaboration + `0.1 MB` updater (`939.2 MB` total) — **72.5% lower** than Acrobat's app process alone (`73.9%` incl. background helpers) | **Verified (Task Manager screenshot)** |
| Cold Boot (`window_shown` / `render: first_after` / `bootstrap_complete`) | *TBD* | `Expected / Pending formal Windows 11 benchmark` |
| Idle 0-Tab Working Set (Welcome screen) | *TBD* | `Expected / Pending formal Windows 11 benchmark` |
| 5-Tab + Split View + `PgDark` Peak Working Set | *TBD* | `Expected / Pending formal Windows 11 benchmark` |
| Idle iGPU / dGPU Utilization | *TBD* | `Expected / Pending formal Windows 11 benchmark` |
| Warm Launch Latency | *TBD* | `Expected / Pending formal Windows 11 benchmark` |

---

## 3. Reproducible Measurement Commands

### Linux / WSLg
```bash
# Headless sanity & GPU adapter probe
./kitespaces --headless-check
./kitespaces --print-adapter-info

# Startup milestone breakdown
./kitespaces --diag-startup

# Automated PDF/scroll/zoom/ML/export benchmark harness
cargo bench -p kite-ui --bench kite_bench
cargo bench -p kite-ui --bench kite_bench -- --pdf /path/to/document.pdf
```

### Windows 11 (PowerShell)
```powershell
# Startup milestone log (written to %TEMP%\kitespaces_startup.log or custom path)
& "C:\Program Files\KiteSpaces\kitespaces.exe" --diag-startup --diag-log "$env:TEMP\kitespaces_startup.log"
Get-Content "$env:TEMP\kitespaces_startup.log"

# Quick installed footprint check
$bytes = (Get-ChildItem "C:\Program Files\KiteSpaces" -Recurse -File | Measure-Object Length -Sum).Sum
"{0:N2} MB installed" -f ($bytes / 1MB)

# Working Set RAM snapshot while running
Get-Process kitespaces | Select-Object Name, Id,
  @{N='WorkingSetMB';E={[math]::Round($_.WorkingSet64 / 1MB, 2)}},
  @{N='PeakWorkingSetMB';E={[math]::Round($_.PeakWorkingSet64 / 1MB, 2)}}
```

---

## 4. Honest Competitor Comparison

Reference figures come from official vendor system requirements, published comparisons, and direct package measurements. Exact RAM and boot latency always vary by hardware, OS caching, Defender/SmartScreen state (unsigned binary), and PDF complexity.

| Metric | **KiteSpaces v1.0.0** *(MIT / Apache-2.0)* | **Adobe Acrobat Reader** *(Proprietary)* | **Foxit PDF Reader** *(Proprietary Freeware)* | **SumatraPDF** *(GPLv3)* |
| :--- | :--- | :--- | :--- | :--- |
| **Installer Size** | **36.7 MB** (`.msi`) / **41.6 MB** (`.zip`) / **36.0 MB** (`.deb`) / **42.2 MB** (`.AppImage`) | ~426 – 771 MB | ~200+ MB | ~6 – 11 MB |
| **Installed Disk Footprint** | **~121 MB** *(Windows, incl. PDFium + ORT + OCR + 4 fonts)* | ~900 MB – 2.0 GB | ~300 – 500+ MB | ~20 MB |
| **Typical / Heavy-PDF RAM** | **244.8 MB** *(Windows 11, heavy scanned PDF — see Section 2B)*<br>*Linux:* See Section 2A | **890.3 MB** *(same PDF, + `48.9 MB` background helpers)* | ~150 – 300+ MB *(higher w/ WebView2 & AI add-in)* | ~30 – 100 MB |
| **Cold Boot Time** | *Linux:* See Section 2A<br>*Windows:* `Expected / Pending formal Windows 11 benchmark` | ~2 – 5+ s *(background services)* | ~2 – 4+ s *(slower w/ AI Assistant)* | < 0.5 s |
| **Platforms** | **Windows 11 + Linux** (`.deb`, `.AppImage`) | Windows, macOS *(no Linux)* | Windows, macOS *(no active Linux)* | Windows-first *(no native Linux)* |
| **Sketch + Offline Math/OCR + Toolkit** | **Built-in** *(OCR lazy-loaded)* | Basic comments *(paid Pro for full tools)* | Basic comments *(paid upsells)* | **No** *(pure reader)* |
| **Telemetry / Cloud Upsells** | **Zero** *(100% offline)* | Yes *(Cloud, AI upsells, updater)* | Yes *(Connected services, AI upsells)* | **Zero** |

---

*Curated_With_Compute*
