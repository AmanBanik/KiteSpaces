# KiteSpaces — `v1.00` Master Blueprint

> **A zero-bloat, iGPU-paced, open-source PDF reader and hand-drawn visual annotation studio built in Rust for Linux and Windows.**

---

## Why KiteSpaces Exists

Desktop PDF software is currently trapped between two frustrating extremes:
- **Heavy commercial suites** bury reading behind upsell pop-ups, unwanted AI overlays, paywalled utilities, gigabytes of multi-tab RAM overhead, and rendering contexts that wake discrete GPUs on hybrid laptops just to scroll static lecture slides.
- **Barebones lightweight readers** launch instantly but offer rigid, outdated markup tools ill-suited for visual note-taking, engineering diagrams, or 2-in-1 stylus workflows.

**KiteSpaces** bridges that gap: deterministic Rust memory discipline and smooth high-refresh-rate rendering paired with an expressive **Sketch-Vector annotation canvas**, built-in offline utilities, standard AES-256 password protection, and zero telemetry or bloat.

---

## Core Engineering Pillars (`v1.00`)

### 1. Bounded Sliding-Window Rendering (`~40%+` Lower Memory Target)
- Powered by **PDFium** (`pdfium-render`, BSD-licensed) for fast, spec-accurate rendering, search, and text selection.
- Pages are sliced into **`512x512 px` screen-space tiles** managed by a strict bounded FIFO sliding-window cache (`active viewport ± 2 pages`). Off-screen tiles are evicted immediately so RAM stays flat whether reading a 15-slide deck or a 1,000-page textbook.
- Vector text, LaTeX math, and diagrams re-rasterize dynamically on zoom for razor-sharp clarity at any scale.

### 2. iGPU-First Power Discipline (`90–120 FPS`)
- Built with **Rust + Slint (FemtoVG / WGPU)** using a custom macOS-inspired minimalist & vivid design language (layered frosted chrome, pill tabs, crisp `1px` hairline borders, high-contrast accents) unified across Linux and Windows.
- Explicitly selects `PowerPreference::LowPower` (DX12 on Windows, Vulkan/Mesa on Linux) so discrete GPUs remain powered down during reading and sketching.
- Damage-driven rendering repaints strictly on input, scroll, or ink events.

### 3. Portable Hand-Drawn Sketch-Vector Annotator (Zero Lock-In)
- **Deterministic Rough-Stroke Engine:** Pure-Rust seeded cubic Bezier perturbation generates organic double-pass lines, arrows, rectangles, ellipses, diamonds, and hachure fills.
- **Hybrid Note-Taking:** Pressure-sensitive freehand ink alongside crisp bundled hand-lettered and `Roboto` text boxes.
- **2-in-1 Convertible & Stylus Ergonomics:** Automatic separation of touch (kinetic pan/pinch-zoom) from active stylus nib (zero-latency predicted ink), plus a barrel-button radial pie menu and eraser-tail support.
- **ISO 32000 Portability:** Annotations serialize into standard PDF objects (`/Ink`, `/Line`, `/Square`, `/Polygon`, `/FreeText`) with embedded vector **Appearance Streams (`/AP`)** and subsetted fonts via `lopdf`, ensuring identical visuals across browsers, macOS Preview, and mobile viewers while remaining re-editable in KiteSpaces.

### 4. Password Protection, Exam Power Tools & Offline Utilities
- **AES-256 PDF Password Protection (`kite-crypto`):** Standard ISO 32000-2 encryption (`V=5`, `R=6`) featuring:
  - **Quick 6-Character Permutation Passcode:** Any permutation of **3 ASCII letters + 3 ASCII digits** (e.g., `a1b2c3`, `9xK2m4`, `AbC123`) for fast, structured sharing protection.
  - **Strong Passphrase Mode:** Optional full-entropy UTF-8 passphrase toggle, with immediate `zeroize` memory wiping.
- **Exam-Mode Pin Snippet:** Lasso any formula, truth table, or schematic on one page and pin it as a translucent floating card while studying another page.
- **Workspace & Reading Controls:** Multi-tab management, side-by-side split-pane view, continuous/single-page/two-page spread modes, advanced smoothness/rendering presets for LaTeX vs. slides, native OS printing, and default PDF viewer registration.
- **Offline Document Kit:** Merge PDFs, split/reorder/delete pages, compile Images-to-PDF, extract high-DPI page images (`PNG`/`WebP`/`JPEG`), and two-mode PDF-to-PPTX export (Lossless Visual Slides & Editable Text/Image Extraction).

### 5. Pure-Rust Classical CV & Ultra-Lean Edge ML (Optional, Lazy-Loaded)
- **Classical CV (Pure Rust):** Scan deskewing, contrast/gamma enhancement, and diagram-preserving dark-mode inversion.
- **Real-Time Scribble & Math Snap (`tract-onnx`):** Compact (`< 10 MB`) quantized 1D-CNN running on a single CPU thread in `< 10 ms` over live stylus stroke trajectories `(dx, dy, pen_up)` to snap handwritten notes and STEM notation (`∑`, `∫`, piecewise braces, Greek letters) into crisp vector glyphs.
- **On-Demand Selection OCR (`ort`):** Triggered strictly via user lasso selection (zero continuous background Auto-OCR), lazy-loaded and released after inactivity.

---

## Crate Architecture (`v1.00`)

> **Note:** Internal `kite-*` crates remain modular engine components while the public repository and application brand is **KiteSpaces**.

| Crate | Responsibility | Safety Policy |
| :--- | :--- | :--- |
| `kite-pdf-engine` | PDFium FFI rasterizer, text search/outlines, `lopdf` object surgery | Localized audited `unsafe` |
| `kite-tile-cache` | Fixed-budget `512x512` sliding-window FIFO tile manager | `#![forbid(unsafe_code)]` |
| `kite-sketch` | Seeded rough-vector geometry & ISO 32000 `/AP` stream serializer | `#![forbid(unsafe_code)]` |
| `kite-crypto` | ISO 32000-2 AES-256 encryption & 6-char permutation passcode validator | `#![forbid(unsafe_code)]` + `zeroize` |
| `kite-utils` | Merge, split, Images-to-PDF, image export, PDF-to-PPTX, print bridge | `#![forbid(unsafe_code)]` |
| `kite-ml` | Pure-Rust CV filters, `tract` stroke CNN, lazy-loaded `ort` selection OCR | `#![forbid(unsafe_code)]` |
| `kite-ui` | macOS-inspired Slint desktop shell & LowPower WGPU surface | Thin declarative UI |

---

## Branching & Release Roadmap

- **`v1.00` (Current):** Linux & Windows desktop foundation — bounded tile engine, macOS-inspired Slint UI, Sketch-Vector annotator, AES-256 6-char permutation passcode protection, offline utilities, and lightweight edge CV/ML.
- **`v1.5pre` (Next):** Mobile-ready UI decoupling, performance refinements, and expanded layout tools.
- **`v2.00` (Future):** Android tablet/stylus release (Play Store) followed by Apple platforms (macOS / iPadOS).

---

## Contributor Litmus Test

Every PR merged into KiteSpaces must satisfy four invariants:
1. **Power:** Does not wake discrete GPUs or run idle render loops.
2. **Memory:** All decoded page bitmaps flow through the bounded FIFO tile cache.
3. **Portability:** Saved annotations and encrypted PDFs work cleanly in external ISO 32000 viewers.
4. **Clutter:** Zero telemetry, zero upsell pop-ups, zero unsolicited AI overlays.
