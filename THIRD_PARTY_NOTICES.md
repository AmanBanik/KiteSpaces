# Third-Party Notices & Attributions

KiteSpaces bundles the following open-source libraries, runtime weights, fonts, and community artwork:

## Native Rendering & ML Runtimes
- **PDFium** (Chromium `8179`, via `bblanchon/pdfium-binaries` — `https://github.com/bblanchon/pdfium-binaries`) — Licensed under the **BSD 3-Clause License**. Used for standards-compliant PDF rendering and text extraction (`libpdfium.so` / `pdfium.dll`).
- **ONNX Runtime** (`v1.20.1`, `https://github.com/microsoft/onnxruntime`) — Licensed under the **MIT License**. Loaded lazily strictly on demand for optional selection OCR (`libonnxruntime.so` / `onnxruntime.dll`).
- **PP-OCRv4 English Recognition Weights** (`en_PP-OCRv4_rec_infer.onnx`, `https://huggingface.co/breezedeus/cnocr-ppocr-en_PP-OCRv4`) — Licensed under the **Apache License 2.0**.

## Bundled Fonts
- **Roboto** (`assets/fonts/Roboto-Regular.ttf`) — Apache License 2.0 (`assets/fonts/Roboto-LICENSE.txt`).
- **Patrick Hand** (`assets/fonts/PatrickHand-Regular.ttf`) — SIL Open Font License 1.1 (`assets/fonts/PatrickHand-OFL.txt`).
- **Virgil** (`assets/fonts/Virgil-Regular.otf`) — Created by Ellinor Rapp, licensed under SIL Open Font License 1.1 (`assets/fonts/Virgil-OFL.txt`).
- **Fira Code** (`assets/fonts/FiraCode-Regular.ttf`) — Created by Nikita Prokopov, licensed under SIL Open Font License 1.1 (`assets/fonts/FiraCode-OFL.txt`). Ligatures are disabled in exported ISO 32000 PDF `/AP` streams for reliable text extraction.

## Visual Identity & Palettes
- Adaptive 5-stop accent palettes inspired by `@yahyavision` (X).
- `v1.00` Welcome halftone background artwork inspired by `@imsethidev` (X).
- See `assets/branding/CREDITS.md` for full provenance and redistribution status.

## Snappy Handwriting Recognition Training Data (`M6.5-D`)
Production Snappy symbol recognition weights are trained exclusively on commercial-clean datasets (zero `CC BY-NC-SA` or academic/non-commercial datasets):
- **Detexify / HWRT Raw Online Strokes** (`https://github.com/kirel/detexify-data`, `https://zenodo.org/records/50022`) — Licensed under the **Open Database License (ODbL) 1.0**. Trained neural network weights distributed with KiteSpaces constitute a Produced Work under ODbL 1.0.
- **Google Quick, Draw! Simplified Vector Dataset** (`https://github.com/googlecreativelab/quickdraw-dataset`) — Licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**, used strictly for negative/OOD (`__reject__`) doodle and scribble samples.
- **Synthetic PDF-Annotation Hard Negatives** — Generated locally via deterministic procedural rules (dedicated to the public domain, **CC0 1.0**).
