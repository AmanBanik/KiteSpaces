# Third-Party Notices & Attributions

KiteSpaces bundles the following open-source fonts and community artwork:

## Bundled Fonts
- **Roboto** (`assets/fonts/Roboto-Regular.ttf`) — Apache License 2.0 (`assets/fonts/Roboto-LICENSE.txt`).
- **Patrick Hand** (`assets/fonts/PatrickHand-Regular.ttf`) — SIL Open Font License 1.1 (`assets/fonts/PatrickHand-OFL.txt`).
- **Virgil** (`assets/fonts/Virgil-Regular.otf`) — Created by Ellinor Rapp, licensed under SIL Open Font License 1.1 (`assets/fonts/Virgil-OFL.txt`).
- **Fira Code** (`assets/fonts/FiraCode-Regular.ttf`) — Created by Nikita Prokopov, licensed under SIL Open Font License 1.1 (`assets/fonts/FiraCode-OFL.txt`). Ligatures are disabled in exported ISO 32000 PDF `/AP` streams for reliable text extraction.

## Visual Identity & Palettes
- Adaptive 5-stop accent palettes inspired by `@yahyavision` (X).
- `v1.00` Welcome halftone background artwork inspired by `@imsethidev` (X).

## Snappy Handwriting Recognition Training Data (`M6.5-D`)
Production Snappy symbol recognition weights are trained exclusively on commercial-clean datasets (zero `CC BY-NC-SA` or academic/non-commercial datasets):
- **Detexify / HWRT Raw Online Strokes** (`https://github.com/kirel/detexify-data`, `https://zenodo.org/records/50022`) — Licensed under the **Open Database License (ODbL) 1.0**. Trained neural network weights distributed with KiteSpaces constitute a Produced Work under ODbL 1.0.
- **Google Quick, Draw! Simplified Vector Dataset** (`https://github.com/googlecreativelab/quickdraw-dataset`) — Licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**, used strictly for negative/OOD (`__reject__`) doodle and scribble samples.
- **Synthetic PDF-Annotation Hard Negatives** — Generated locally via deterministic procedural rules (dedicated to the public domain, **CC0 1.0**).
