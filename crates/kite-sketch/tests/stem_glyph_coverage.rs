//! Automated glyph-coverage guard for all 44 STEM symbols in `snappy_2d_classes.json`.
//!
//! Because Slint runs with `system_fonts: false`, every symbol rendered in `ghost_pill.slint`
//! must exist in `FiraCode-Regular.ttf` (43/44 STEM symbols) or have an explicit vector path
//! fallback (`∝`, `U+221D`, absent from all 4 bundled fonts).

use std::path::PathBuf;

use kite_sketch::fonts::font_bytes;
use kite_sketch::SketchFontFamily;
use serde::Deserialize;
use skrifa::FontRef;
use skrifa::MetadataProvider;

#[derive(Deserialize)]
struct ClassesFile {
    reject_index: usize,
    classes: Vec<ClassEntry>,
}

#[derive(Deserialize)]
struct ClassEntry {
    index: usize,
    id: String,
    symbol: String,
}

/// Symbols explicitly rendered via inline vector `Path` fallback in `ghost_pill.slint`.
const VECTOR_FALLBACK_SYMBOLS: &[char] = &['∝'];

#[test]
fn all_44_snappy_stem_symbols_covered_by_firacode_or_vector_fallback() {
    let manifest_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/models/snappy_2d_classes.json");
    let raw = std::fs::read_to_string(&manifest_path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", manifest_path.display()));
    let parsed: ClassesFile = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed parsing snappy_2d_classes.json: {e}"));

    let fira = FontRef::new(font_bytes(SketchFontFamily::FiraCode))
        .expect("bundled FiraCode-Regular.ttf must parse");
    let charmap = fira.charmap();

    let mut checked = 0_usize;
    let mut missing: Vec<String> = Vec::new();
    let mut fallback_used: Vec<char> = Vec::new();

    for entry in &parsed.classes {
        if entry.index == parsed.reject_index {
            continue;
        }
        let ch = entry
            .symbol
            .chars()
            .next()
            .unwrap_or_else(|| panic!("empty symbol for class {}", entry.id));
        checked += 1;
        if charmap.map(ch).is_none() {
            if VECTOR_FALLBACK_SYMBOLS.contains(&ch) {
                fallback_used.push(ch);
            } else {
                missing.push(format!("{} ({} U+{:04X})", entry.id, ch, u32::from(ch)));
            }
        }
    }

    assert_eq!(checked, 44, "expected exactly 44 STEM classes");
    assert!(
        missing.is_empty(),
        "STEM symbols missing from FiraCode and vector fallback: {missing:?}"
    );
    assert_eq!(
        fallback_used,
        vec!['∝'],
        "vector fallback list drifted from actual FiraCode coverage"
    );
}
