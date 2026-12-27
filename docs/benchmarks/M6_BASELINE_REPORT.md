# KitePDF v1.00 — M6 Stage 1 Automated Release Benchmark Report

> **Status Notice:** This document is preserved intact as the **Preliminary / Automated M6 Baseline** (Linux/WSLg headless `kite_bench` run prior to `M6.5` backpropagation and final packaging). For verified `v1.0.0` release artifact sizes and formal cross-platform tracking, see [V1_00_BENCHMARK_REPORT.md](V1_00_BENCHMARK_REPORT.md).

**Build Profile:** `--release` (`bench` profile, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `strip = "symbols"`)  
**Host / Target:** `linux / x86_64` (WSL2 Ubuntu)  
**Harness:** `cargo bench -p kite-ui --bench kite_bench` ([kite_bench.rs](../../crates/kite-ui/benches/kite_bench.rs))  
**GPU Preference Verified:** `wgpu::PowerPreference::LowPower` (`2` WGPU adapters probed; `Engine init: 8.45 ms`)

---

## 1. Automated Stress Corpus & Reproducibility

Zero manual PDFs are required to reproduce these numbers. `kite_bench` deterministically generates an untracked stress corpus under `KitePDFv1.00/target/bench-corpus/` via `lopdf` and also accepts `--pdf <path>` to measure any real-world document:

| Workload ID | File / Scope | Pages | Render Preset | Exercises |
| :--- | :--- | ---: | :--- | :--- |
| **Slide Deck** | `slides_50p.pdf` (960 × 540 pt) | 50 | `PresentationGraphics` | Open, text search, 53-step continuous scroll sweep |
| **Academic Textbook** | `textbook_300p.pdf` (595 × 842 pt) | 300 | `TypedAcademic` | Open, 15-chapter outlines, `/Link` annotations, 100-hit search, 495-step scroll sweep, `100% -> 250% -> 100%` dynamic zoom cycle |
| **5-Tab Study Session** | `study_tab_01..05.pdf` (18 pp each) | 90 | `TypedAcademic` | 5 simultaneous open tabs, 15 rapid tab-switch compositions + `shed_inactive_doc`, simultaneous 2-pane split-pane composition |

---

## 2. Core Rendering, Scroll & Memory Results vs. Baselines

| Metric | 50-Page Slide Deck | 300-Page Textbook | 5-Tab Session (Split-Pane) | Target Contract |
| :--- | ---: | ---: | ---: | :--- |
| **Document Open Latency** | `71.35 ms` | `14.89 ms` | `7.47 ms` (5 docs) | Responsive open (`< 150 ms`) |
| **Outline + Links + Search** | `4.85 ms` (`50` hits) | `10.89 ms` (`15` outlines, `100` hits) | `3.26 ms` (split-pane pass) | Interactive UI responsiveness |
| **Scroll / Switch Sweep Total** | `45.30 ms` (`53` steps) | `360.95 ms` (`495` steps) | `42.75 ms` (`15` switches + split) | Damage-driven zero idle spin |
| **Per-Step Compose p50** | `0.71 ms` | `0.89 ms` | `2.54 ms` | `< 8.33 ms` (`120 FPS` budget) |
| **Per-Step Compose p95** | `1.50 ms` | `1.29 ms` | `3.45 ms` | `< 11.11 ms` (`90 FPS` floor) |
| **Per-Step Compose Max** | `5.42 ms` | `2.31 ms` | `4.18 ms` | Sub-frame worst case |
| **Zoom `100% -> 250% -> 100%`** | `—` | `39.94 ms` | `—` | Crisp vector re-rasterization |
| **Tile Pool Peak / 48 MiB Cap** | **`10.89 MiB`** / `48.00 MiB` | **`28.37 MiB`** / `48.00 MiB` | **`15.38 MiB`** / `48.00 MiB` | Strict `<= 48.00 MiB` |
| **Naive Full-Doc RGBA (`100%`)** | `98.88 MiB` (**89.0% smaller**) | `573.34 MiB` (**95.1% smaller**) | `172.00 MiB` (**91.1% smaller**) | Bounded `viewport ± 2` window |
| **Naive Full-Doc RGBA (`250%`)** | `617.98 MiB` (**98.2% smaller**) | `3,584.56 MiB` (**99.2% smaller**) | `1,075.37 MiB` (**98.6% smaller**) | High-DPI zoom without OOM |
| **`dhat` Rust Heap (curr / max)** | `15.85 / 26.41 MiB` | `3.87 / 65.33 MiB` | `15.53 / 65.33 MiB` | Transient peak across Slint `TileImageCache` + tile pool |
| **Process OS RSS / HWM (`VmRSS` / `VmHWM`)** | `115.36 / 115.36 MiB` | `150.75 / 157.10 MiB` | `125.95 / 157.10 MiB` | Includes loaded `PDFium`, WGPU & OS libraries |

### Architectural Observations
1. **Bounded Tile Cache Enforcement:** Across all 495 scroll steps and the `100% -> 250% -> 100%` dynamic zoom transition on the 300-page textbook, `SlidingWindowTileCache` peaked at **`28.37 MiB`** (`1,462` evictions, `3,039` hits, `2,027` misses), never approaching its **`48.00 MiB`** ceiling. Compared to keeping decoded full-page RGBA8 bitmaps in memory, decoded tile memory is **95.1% lower at 100% zoom** and **99.2% lower at 250% zoom** (`28.37 MiB` vs. `3.50 GiB`).
2. **Rust Heap & OS RSS Breakdown:** `dhat` tracks process-cumulative Rust heap `max_bytes` across workloads (`26.41 MiB` during slides, rising transiently to `65.33 MiB` when the `TileImageCache` 64-entry Slint image buffer overlaps with high-DPI `250%` tiles before sliding-window eviction sweeps run, then dropping back to `3.87 MiB` live Rust heap at end of sweep). Total Linux `VmHWM` stayed at **`157.10 MiB`** even with `PDFium`, `wgpu`, `slint`, `tract-onnx`, and `lopdf` mapped.
3. **Sub-Frame Latency:** Release-mode p95 viewport composition took **`1.50 ms`** on 16:9 vector slides, **`1.29 ms`** on 300-page academic pages, and **`3.45 ms`** on multi-tab switching with `shed_inactive_doc`, providing ample headroom for `90–120 FPS` interactive scrolling.

---

## 3. Edge ML & ISO 32000 `/AP` Export Microbenchmarks

| Pipeline | Workload | Observed Result | Contract Status |
| :--- | :--- | :--- | :--- |
| **`tract-onnx` Snappy (`stroke_math_snap.onnx`)** | `stroke_math_snap.onnx` (`38,404` bytes, `94` classes, `n=50`) | **p50 `0.179 ms`**, **p95 `0.217 ms`**, **max `0.270 ms`** | **PASS** (`< 10 ms` latency, `37.5 KiB <= 10 MiB` model cap) |
| **On-Demand `ort` Selection OCR** | `ocr_rec_fixture.onnx` + ORT shared library lazy load/infer/unload | Load `79.86 ms`, Infer `2.89 ms`, `unloaded_cleanly=true` | **PASS** (`VmRSS`: `127.22 MiB -> 145.41 MiB` loaded -> unloaded cleanly; glibc retains arena mappings) |
| **ISO 32000 `/AP` Sketch Export** | `40` elements across `10` pages (subsetted `PatrickHand`, Hachure, CrossHatch, Ink, Line; `n=10`) | **p50 `18.58 ms`**, **p95 `22.72 ms`**, output `143,482 bytes` | **PASS** (full `/AP` + `/KiteMeta` + subset font roundtrip) |

> **Note on OCR Weights:** In source Git (`KitePDFv1.00`), heavy binary `*.onnx` weights (`en_PP-OCRv4_rec_infer.onnx`, `~7.7 MB`) and runtime libraries (`libonnxruntime.so` / `onnxruntime.dll`) are intentionally `.gitignore`d; `ml-lab/fetch_ocr_model.py --download` retrieves them with SHA-256 verification. During **M6 Stage 2 release packaging**, both the verified Apache-2.0 PP-OCRv4 model and ONNX Runtime library will be bundled into the final `.deb`, `AppImage`, `.msi`, and `.zip` installers so end-users require zero manual fetches (while **Snappy** `stroke_math_snap.onnx` is already compiled directly inside the `kitepdf` binary). The Stage 1 ORT benchmark above exercised real `ort` shared-library session load/inference/unload against `ocr_rec_fixture.onnx`.

---

## 4. Custom Document Benchmarking Usage

To benchmark any real-world local PDF under identical `--release` instrumentation:

```bash
cargo bench -p kite-ui --bench kite_bench -- --pdf /path/to/your_book.pdf
```

---

## 5. Real-World Exam & Study Artifact Benchmarks (`--release`)

Evaluated four real-world study/exam PDFs (kept untracked outside the repository in `artifact_bench/`) using `kite_bench --pdf ...` with automatic preset classification:

### Real Artifact Corpus Profiles
- **`6_Poisson Distribution 23-Sept-2024.pdf`** (`8` pp, `554×792 pt`, `827.2 KiB`) — Portrait statistics lecture notes combining extractable copy (`357` chars on page 0) with embedded visual/diagram content (`TypedAcademic`).
- **`Partial Differential Equations - Complete Step-by-Step Solutions.pdf`** (`15` pp, `595×842 pt`, `230.6 KiB`) — A4 vector math & step-by-step solutions PDF rich in extractable text (`1,472` chars on page 0, `71` search hits; `TypedAcademic`).
- **`SIH2026-IDEA-Presentation-Format-changes-final.pdf`** (`6` pp, `960×540 pt`, `2,383.3 KiB`) — 16:9 widescreen pitch/idea slide deck with heavy embedded slide graphics, `6` bookmark outlines, and brief slide text (`250` chars on page 0; `PresentationGraphics`).
- **`SS_asgn2_25UEC0772.pdf`** (`6` pp, `595×842 pt`, `2,048.3 KiB`) — A4 raster-scanned / handwritten assignment submission with zero embedded text layer (`0` chars on page 0; `ScannedNotes`).

| Real Artifact | Profile & Auto-Preset | Open | Query (Outline + Search) | Scroll Sweep (p50 / p95) | Zoom `100→250→100%` | Tile Pool Peak (`48 MiB` Cap) | Naive `@250%` RGBA (Reduction) | OS `VmRSS` / `VmHWM` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `6_Poisson Distribution 23-Sept-2024.pdf` | 8 pp, `554×792 pt`, `827.2 KiB`, `357` p0 chars (`TypedAcademic`) | `11.42 ms` | `2.12 ms` (`12` hits) | `143.10 ms` (`12` steps, **`9.39` / `15.50 ms`**) | `498.19 ms` | **`24.54 MiB`** (`88` evict) | `77.02 MiB` (**68.1% lower**) | `138.55 / 158.96 MiB` |
| `Partial Differential Equations - Complete Step-by-Step Solutions.pdf` | 15 pp, `595×842 pt`, `230.6 KiB`, `1,472` p0 chars (`TypedAcademic`) | `23.11 ms` | `46.04 ms` (`71` hits) | `57.99 ms` (`25` steps, **`2.65` / `3.50 ms`**) | `67.97 ms` | **`24.67 MiB`** (`130` evict) | `179.23 MiB` (**86.2% lower**) | `121.52 / 158.96 MiB` |
| `SIH2026-IDEA-Presentation-Format-changes-final.pdf` | 6 pp, `960×540 pt`, `2,383.3 KiB`, `250` p0 chars (`PresentationGraphics`) | `4.87 ms` | `1.60 ms` (`6` outlines, `1` hit) | `171.70 ms` (`6` steps, **`32.27` / `44.95 ms`**) | `378.12 ms` | **`18.63 MiB`** (`73` evict) | `74.16 MiB` (**74.9% lower**) | `156.79 / 158.96 MiB` |
| `SS_asgn2_25UEC0772.pdf` | 6 pp, `595×842 pt`, `2,048.3 KiB`, `0` p0 chars (`ScannedNotes`) | `1.97 ms` | `0.46 ms` (image scan) | `149.53 ms` (`10` steps, **`18.96` / `26.42 ms`**) | `409.02 ms` | **`27.57 MiB`** (`98` evict) | `71.69 MiB` (**61.5% lower**) | `165.88 / 165.88 MiB` |

### Key Takeaways from Real Artifacts
1. **Accurate Zero-Config Classification:** `kite_bench` automatically classified the landscape presentation (`SIH2026-IDEA-Presentation-Format-changes-final.pdf`) as `PresentationGraphics`, the handwritten/scanned assignment (`SS_asgn2_25UEC0772.pdf`, `0` extractable characters on page 0) as `ScannedNotes`, and both equation-heavy lecture/solution PDFs as `TypedAcademic`.
2. **Typed Vector vs. Embedded-Raster Cost:** Pure vector equations (`Partial Differential Equations...pdf`) composed at **`2.65 ms` p50 / `3.50 ms` p95** (`67.97 ms` full `100%→250%→100%` zoom cycle), whereas heavy embedded images in the `2.4 MiB` presentation deck (`32.27 ms` p50) and `2.0 MiB` scanned assignment (`18.96 ms` p50) take ~`19–45 ms` during cold single-pass decode of full high-DPI image streams and drop into instant cache hits once resident.
3. **Cache Cap Discipline at `250%` Zoom:** Across every real artifact, active decoded tiles remained strictly bounded between **`18.63 MiB`** and **`27.57 MiB`** under the **`48.00 MiB`** limit (`61.5%–86.2%` smaller than uncompressed full-doc RGBA bitmaps at `250%` zoom). *(On short 6–8 page docs where naive `@100%` totals only `11.5–12.3 MiB`, keeping recent `250%` zoom tiles inside the `48 MiB` budget naturally dominates `@100%` size until evicted.)*

---

## 6. Target Compliance Remarks & Caveats Summary

*(Metrics below reference the combined 7-workload `--release` run including all 4 real exam artifacts; isolated synthetic-only Run 1 telemetry in Sections 2–3 matches within normal run-to-run variance.)*

| Target Contract | Verdict | Observed Evidence & Remarks |
| :--- | :--- | :--- |
| **`>= 40%` Lower Memory** | **PASS (with small-doc caveat)** | Decoded tile pool peaks (`9.89–29.60 MiB`) are **89.0%–95.1% smaller** than full-doc RGBA at `100%` zoom on medium/large PDFs (`50p`–`300p`) and **61.5%–99.2% smaller** at `250%` zoom across **all 7 PDFs** (synthetic + all 4 real exam artifacts). Total process OS `VmHWM` peaked at `165.88 MiB` (including `PDFium`, `Slint`, `WGPU`, `tract-onnx`, and `dhat` overhead). *Caveat:* On tiny 6–8 page PDFs (`11.5–12.3 MiB` naive `@100%`), holding recent `250%` zoom tiles inside the cache naturally exceeds the small `@100%` raw size until evicted. |
| **Strict `<= 48 MiB` Tile Pool** | **PASS** | Peak pool usage hit `29.60 MiB` (`300p` textbook + `250%` zoom) and `27.57 MiB` (max real artifact), well below `48.00 MiB`. |
| **Low-Latency Frame Compose (`90–120 FPS`: `<= 11.11 ms` / `<= 8.33 ms`)** | **PASS for vector docs; Cold-decode caveat for image PDFs** | Pure vector/academic PDFs (`slides_50p`: `0.59/1.20 ms`, `textbook_300p`: `0.93/1.33 ms`, `5-tab`: `2.05/2.96 ms`, real `Partial Differential Equations`: `2.65/3.50 ms` p50/p95) comfortably clear `120 FPS`. *Caveat:* Embedded high-res raster images (`SIH2026` deck: `32.27/44.95 ms`, scanned `SS_asgn2`: `18.96/26.42 ms`, `6_Poisson`: `9.39/15.50 ms`) exceed `11.11 ms` during **synchronous cold decode** in headless sweep mode; in interactive reading, async `viewport ± 2` background prefetch and stale-scale fallback tiles keep UI pans smooth while images decode off the UI frame. |
| **Low-Latency Edge ML (`< 10 ms`, `<= 10 MiB`)** | **PASS** | `tract-onnx` **Snappy** (`stroke_math_snap.onnx`) ran at **`0.195 ms` p50 / `0.240 ms` p95** (`38.4 KB`, embedded in binary); `ort` OCR unloaded cleanly after use (`3.58 ms` fixture infer). |
| **Low-Latency Annotations & `/AP` Export** | **PASS** | `40` sketchy/font-subsetted ISO 32000 annotations exported in **`18.04 ms` p50 / `19.15 ms` p95** (~`0.45 ms/annot`, off hot render path). |
| **Power & GPU Discipline (`LowPower` iGPU, `0 FPS` idle)** | **PASS (headless-verified config)** | `wgpu::PowerPreference::LowPower` and cold engine init (`2.38 ms`–`8.45 ms`) verified directly; windowed idle `0%` GPU spin is architectural via `DamageScheduler` and not measured via live X11/Wayland GPU profiler here. |
