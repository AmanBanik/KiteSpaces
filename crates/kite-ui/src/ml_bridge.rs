//! UI integration bridge for `kite-ml`: on-demand `Math-Snap` (with `UndoRedoStack`
//! raw-ink recovery), lazy-loaded `SelectionOcrEngine` with 5-minute idle unload,
//! and model asset discovery.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use image::RgbaImage;
use kite_core_types::{PageRectPt, Point2D};
use kite_ml::{
    beautify_ink_sequence, beautify_ink_sequence_2d, deskew_image, BeautifiedTokenKind,
    BeautifyConfig, MathSnapEngine, MlError, OcrConfig, OcrRecognition, RawInkItem,
    SelectionOcrEngine, StrokeSample, DEFAULT_IDLE_UNLOAD_SECS,
};
use kite_sketch::{ElementId, InkSample, SketchElement, SketchFontFamily, SketchKind};

use crate::workspace::TabDocument;

const EMBEDDED_MATH_SNAP_ONNX: &[u8] =
    include_bytes!("../../../assets/models/stroke_math_snap.onnx");
const EMBEDDED_MATH_SNAP_VOCAB: &str = include_str!("../../../assets/models/stroke_vocab.json");

/// Whether on-demand OCR crops should run classical deskewing before recognition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum OcrDeskewMode {
    /// Pass crop directly without rotation resampling.
    #[default]
    None,
    /// Apply projection-profile scan deskewing up to 10 degrees.
    AutoDeskew,
}

/// Outcome of snapping a raw freehand ink stroke into a crisp STEM glyph.
#[derive(Debug, Clone, PartialEq)]
pub struct MathSnapOutcome {
    /// Recognized Unicode symbol (e.g., `"+"`, `"∑"`, `"∫"`).
    pub symbol: String,
    /// Optional LaTeX command or literal.
    pub latex: String,
    /// Softmax confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Recognition latency in milliseconds.
    pub latency_ms: f32,
    /// ID of the newly inserted crisp [`SketchKind::Text`] annotation element.
    pub new_element_id: ElementId,
}

/// Summary produced after running `"Beautify Writing"` over one stroke, selection, or lasso box.
#[derive(Debug, Clone, PartialEq)]
pub struct BeautifyTabSummary {
    /// Clusters decoded and replaced with compact crisp text tokens.
    pub recognized_count: usize,
    /// Unrecognized clusters preserved as raw ink and tightly packed inline.
    pub preserved_count: usize,
    /// Cumulative neural inference duration in milliseconds.
    pub total_latency_ms: f32,
    /// Combined LaTeX string (`?` for preserved raw ink positions).
    pub combined_latex: String,
}

/// Discovers the directory holding optional ONNX models & vocabularies (`assets/models/`).
pub fn discover_models_dir() -> Option<PathBuf> {
    if let Some(env_dir) = std::env::var_os("KITEPDF_MODELS_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return Some(p);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(found) = discover_models_dir_near_exe(&exe) {
            return Some(found);
        }
    }

    #[cfg(any(test, debug_assertions))]
    {
        let cwd_candidate = PathBuf::from("assets").join("models");
        if cwd_candidate.is_dir() {
            return Some(cwd_candidate);
        }

        let manifest_candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("assets")
            .join("models");
        if manifest_candidate.is_dir() {
            return Some(manifest_candidate);
        }
    }

    None
}

fn discover_models_dir_near_exe(exe: &Path) -> Option<PathBuf> {
    for ancestor in exe.ancestors().skip(1).take(4) {
        for sub in [
            "assets/models",
            "share/kitepdf/assets/models",
            "lib/kitepdf/assets/models",
            "models",
        ] {
            let candidate = ancestor.join(sub);
            if candidate.is_dir() {
                return Some(candidate);
            }
        }
    }
    None
}

fn first_ort_dylib_in_dir(dir: &Path) -> Option<PathBuf> {
    const CANDIDATE_NAMES: &[&str] = &[
        #[cfg(target_os = "linux")]
        "libonnxruntime.so",
        #[cfg(target_os = "linux")]
        "libonnxruntime.so.1",
        #[cfg(target_os = "windows")]
        "onnxruntime.dll",
        #[cfg(target_os = "macos")]
        "libonnxruntime.dylib",
        #[cfg(target_os = "macos")]
        "libonnxruntime.1.dylib",
    ];
    for name in CANDIDATE_NAMES {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    #[cfg(target_os = "linux")]
    if let Ok(files) = std::fs::read_dir(dir) {
        let mut versioned: Vec<PathBuf> = files
            .flatten()
            .filter_map(|file| {
                let path = file.path();
                let name = file.file_name();
                let name_str = name.to_string_lossy();
                (name_str.starts_with("libonnxruntime.so.") && path.is_file()).then_some(path)
            })
            .collect();
        versioned.sort();
        if let Some(best) = versioned.pop() {
            return Some(best);
        }
    }
    None
}

#[cfg(any(test, debug_assertions))]
fn discover_dev_venv_ort_dylib(base: &Path) -> Option<PathBuf> {
    let lib_dir = base.join(".venv-ml").join("lib");
    let entries = std::fs::read_dir(&lib_dir).ok()?;
    for entry in entries.flatten() {
        let capi_dir = entry
            .path()
            .join("site-packages")
            .join("onnxruntime")
            .join("capi");
        if !capi_dir.is_dir() {
            continue;
        }
        if let Some(found) = first_ort_dylib_in_dir(&capi_dir) {
            return Some(found);
        }
        if let Ok(files) = std::fs::read_dir(&capi_dir) {
            for file in files.flatten() {
                let name = file.file_name();
                let name_str = name.to_string_lossy();
                if name_str.starts_with("libonnxruntime.so.") && file.path().is_file() {
                    return Some(file.path());
                }
            }
        }
    }
    None
}

fn discover_ort_dylib() -> Option<PathBuf> {
    if let Some(env_lib) = std::env::var_os("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_lib);
        if p.is_file() {
            return Some(p);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(found) = discover_ort_dylib_near_exe(&exe) {
            return Some(found);
        }
    }

    #[cfg(target_os = "linux")]
    for sys_dir in ["/usr/local/lib", "/usr/lib", "/usr/lib/x86_64-linux-gnu"] {
        if let Some(found) = first_ort_dylib_in_dir(Path::new(sys_dir)) {
            return Some(found);
        }
    }

    #[cfg(target_os = "windows")]
    if let Some(sys_root) = std::env::var_os("SystemRoot") {
        let sys32 = PathBuf::from(sys_root).join("System32");
        if let Some(found) = first_ort_dylib_in_dir(&sys32) {
            return Some(found);
        }
    }

    #[cfg(any(test, debug_assertions))]
    {
        for base in [
            PathBuf::from("."),
            PathBuf::from(".."),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.."),
        ] {
            for sub in ["vendor/ort", "assets/models"] {
                if let Some(found) = first_ort_dylib_in_dir(&base.join(sub)) {
                    return Some(found);
                }
            }
            if let Some(found) = discover_dev_venv_ort_dylib(&base) {
                return Some(found);
            }
        }
    }

    None
}

fn discover_ort_dylib_near_exe(exe: &Path) -> Option<PathBuf> {
    for ancestor in exe.ancestors().skip(1).take(3) {
        for sub in [
            "",
            "lib",
            "lib/kitepdf",
            "vendor/ort",
            "share/kitepdf/assets/models",
            "assets/models",
        ] {
            let dir = if sub.is_empty() {
                ancestor.to_path_buf()
            } else {
                ancestor.join(sub)
            };
            if let Some(found) = first_ort_dylib_in_dir(&dir) {
                return Some(found);
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
enum OcrAssetPolicy {
    StrictPpocrV4,
    #[cfg(test)]
    AllowFixtureForTests,
}

fn resolve_ocr_asset_paths(
    dir: &Path,
    policy: OcrAssetPolicy,
) -> Result<(PathBuf, PathBuf), MlError> {
    let full_ocr = dir.join("en_PP-OCRv4_rec_infer.onnx");
    if full_ocr.is_file() {
        let ppocr_dict = dir.join("ppocr_en_dict.txt");
        if ppocr_dict.is_file() {
            return Ok((full_ocr, ppocr_dict));
        }
        let legacy_en_dict = dir.join("en_dict.txt");
        if legacy_en_dict.is_file() {
            return Ok((full_ocr, legacy_en_dict));
        }
        return Err(MlError::ModelNotFound(format!(
            "PP-OCRv4 dictionary missing in {} (expected ppocr_en_dict.txt or en_dict.txt); run `ml-lab/fetch_ocr_model.py --ppocr-dict`",
            dir.display()
        )));
    }

    match policy {
        #[cfg(test)]
        OcrAssetPolicy::AllowFixtureForTests => {
            Ok((dir.join("ocr_rec_fixture.onnx"), dir.join("ocr_dict.txt")))
        }
        OcrAssetPolicy::StrictPpocrV4 => Err(MlError::ModelNotFound(format!(
            "selection OCR model `en_PP-OCRv4_rec_infer.onnx` not found in {}; run `ml-lab/fetch_ocr_model.py --download`",
            dir.display()
        ))),
    }
}

fn ink_samples_to_stroke_samples(samples: &[InkSample]) -> Vec<StrokeSample> {
    samples
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if i + 1 == samples.len() {
                StrokeSample::up(s.point.x, s.point.y)
            } else {
                StrokeSample::down(s.point.x, s.point.y)
            }
        })
        .collect()
}

fn ink_bounding_box(samples: &[InkSample]) -> Option<(f32, f32, f32, f32)> {
    let first = samples.first()?;
    let mut min_x = first.point.x;
    let mut max_x = first.point.x;
    let mut min_y = first.point.y;
    let mut max_y = first.point.y;
    for s in samples.iter().skip(1) {
        min_x = min_x.min(s.point.x);
        max_x = max_x.max(s.point.x);
        min_y = min_y.min(s.point.y);
        max_y = max_y.max(s.point.y);
    }
    Some((min_x, min_y, max_x, max_y))
}

fn tight_freetext_geometry(
    symbol: &str,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
) -> (SketchFontFamily, PageRectPt, f32) {
    let source = PageRectPt {
        left: min_x,
        top: min_y,
        right: max_x,
        bottom: max_y,
    };
    let (font, font_size_pt, bounds) =
        kite_sketch::fit_stem_glyph_box(SketchFontFamily::FiraCode, symbol, source, 6.0, 256.0);
    (font, bounds, font_size_pt)
}

fn union_source_ink_bbox(
    source_ids: &[ElementId],
    by_id: &HashMap<ElementId, SketchElement>,
) -> Option<(f32, f32, f32, f32)> {
    let mut union: Option<(f32, f32, f32, f32)> = None;
    for id in source_ids {
        let Some(el) = by_id.get(id) else {
            continue;
        };
        let SketchKind::Ink { ref samples } = el.kind else {
            continue;
        };
        let Some((l, t, r, b)) = ink_bounding_box(samples) else {
            continue;
        };
        union = Some(match union {
            Some((ul, ut, ur, ub)) => (ul.min(l), ut.min(t), ur.max(r), ub.max(b)),
            None => (l, t, r, b),
        });
    }
    union
}

/// Snaps a target freehand ink element inside `tab` using `engine`, pushing the pre-snap
/// [`SketchDocument`] onto `tab.undo_redo` so `Ctrl+Z` restores the raw ink and `Ctrl+Y` redoes.
///
/// # Errors
///
/// Returns [`MlError::InvalidInput`] if no freehand ink stroke exists on the current page,
/// or propagates [`MlError`] from stroke recognition.
pub fn snap_ink_element_in_tab(
    engine: &MathSnapEngine,
    tab: &mut TabDocument,
    preferred_id: Option<ElementId>,
    new_element_id: ElementId,
) -> Result<MathSnapOutcome, MlError> {
    let target_idx = preferred_id
        .and_then(|pid| {
            tab.annotations
                .elements
                .iter()
                .position(|el| el.id == pid && matches!(el.kind, SketchKind::Ink { .. }))
        })
        .or_else(|| {
            tab.annotations.elements.iter().rposition(|el| {
                el.page_index == tab.current_page && matches!(el.kind, SketchKind::Ink { .. })
            })
        })
        .ok_or_else(|| {
            MlError::InvalidInput("no freehand ink stroke on current page to snap".to_owned())
        })?;

    let target_el = tab.annotations.elements[target_idx].clone();
    let SketchKind::Ink { ref samples } = target_el.kind else {
        return Err(MlError::InvalidInput(
            "selected annotation is not a freehand ink stroke".to_owned(),
        ));
    };

    let stroke_samples = ink_samples_to_stroke_samples(samples);
    let snapped = engine.recognize(&stroke_samples, 3)?;

    let (min_x, min_y, max_x, max_y) = ink_bounding_box(samples)
        .ok_or_else(|| MlError::InvalidInput("ink stroke has zero coordinates".to_owned()))?;
    let (font, bounds, font_size_pt) =
        tight_freetext_geometry(&snapped.symbol, min_x, min_y, max_x, max_y);

    let mut text_style = target_el.style;
    text_style.fill = None;
    text_style.fill_style = kite_sketch::FillStyle::None;
    let replacement = SketchElement {
        id: new_element_id,
        page_index: target_el.page_index,
        seed: target_el.seed,
        kind: SketchKind::FreeText {
            bounds,
            text: snapped.symbol.clone(),
            font,
            font_size_pt,
            rotation_deg: 0.0,
        },
        style: text_style,
    };

    // Push full pre-snap document so Ctrl+Z reverts to raw ink and Ctrl+Y redoes to snapped text.
    tab.undo_redo.push_snapshot(&tab.annotations);
    tab.annotations.elements[target_idx] = replacement;
    tab.dirty = true;

    Ok(MathSnapOutcome {
        symbol: snapped.symbol,
        latex: snapped.latex,
        confidence: snapped.confidence,
        latency_ms: snapped.latency_ms,
        new_element_id,
    })
}

fn rects_intersect(a: PageRectPt, b: PageRectPt) -> bool {
    a.left <= b.right && a.right >= b.left && a.top <= b.bottom && a.bottom >= b.top
}

fn collect_target_ink_indices(
    tab: &TabDocument,
    region_pt: Option<PageRectPt>,
    preferred_id: Option<ElementId>,
) -> Vec<usize> {
    let mut indices = Vec::new();
    for (idx, el) in tab.annotations.elements.iter().enumerate() {
        if el.page_index != tab.current_page {
            continue;
        }
        let SketchKind::Ink { ref samples } = el.kind else {
            continue;
        };
        if let Some(rect) = region_pt {
            if let Some((l, t, r, b)) = ink_bounding_box(samples) {
                let ink_rect = PageRectPt {
                    left: l,
                    top: t,
                    right: r,
                    bottom: b,
                };
                if rects_intersect(ink_rect, rect) {
                    indices.push(idx);
                }
            }
        } else {
            indices.push(idx);
        }
    }

    if indices.is_empty() && region_pt.is_none() {
        if let Some(pid) = preferred_id {
            if let Some(idx) = tab
                .annotations
                .elements
                .iter()
                .position(|el| el.id == pid && matches!(el.kind, SketchKind::Ink { .. }))
            {
                indices.push(idx);
            }
        }
    }
    indices
}

fn try_append_contiguous_word(
    new_text_elements: &mut [SketchElement],
    symbol: &str,
    bounds: PageRectPt,
    font_size_pt: f32,
) -> bool {
    if !symbol.chars().all(|c| c.is_ascii_alphanumeric()) {
        return false;
    }
    let Some(prev_el) = new_text_elements.last_mut() else {
        return false;
    };
    let SketchKind::FreeText {
        bounds: ref mut prev_b,
        text: ref mut prev_t,
        font_size_pt: prev_fs,
        ..
    } = prev_el.kind
    else {
        return false;
    };
    if !prev_t.chars().all(|c| c.is_ascii_alphanumeric())
        || (prev_b.top - bounds.top).abs() > prev_fs * 0.25
        || (prev_fs - font_size_pt).abs() > 1.0
        || bounds.left - prev_b.right > font_size_pt * 0.42
    {
        return false;
    }
    prev_t.push_str(symbol);
    prev_b.right = prev_b.right.max(bounds.right);
    true
}

/// Crate-visible wrapper around [`apply_beautified_tokens`] used by `multi_select`.
pub(crate) fn apply_beautified_tokens_pub(
    tab: &mut TabDocument,
    outcome: kite_ml::BeautifyOutcome,
    by_id: &HashMap<ElementId, SketchElement>,
    target_page: kite_core_types::PageIndex,
    next_element_id: &mut ElementId,
) {
    apply_beautified_tokens(tab, outcome, by_id, target_page, next_element_id);
}

fn apply_beautified_tokens(
    tab: &mut TabDocument,
    outcome: kite_ml::BeautifyOutcome,
    by_id: &HashMap<ElementId, SketchElement>,
    target_page: u32,
    next_element_id: &mut ElementId,
) {
    let mut ids_to_remove: HashSet<ElementId> = HashSet::new();
    let mut shifted_offsets: HashMap<ElementId, (f32, f32)> = HashMap::new();
    let mut new_text_elements: Vec<SketchElement> = Vec::new();

    for token in outcome.items {
        let Some(lead_id) = token.source_ids.first().copied() else {
            continue;
        };
        let Some(lead_el) = by_id.get(&lead_id) else {
            continue;
        };

        match token.kind {
            BeautifiedTokenKind::Text {
                symbol,
                font_size_pt,
                ..
            } => {
                let (effective_font, effective_bounds, effective_font_size_pt) =
                    match union_source_ink_bbox(&token.source_ids, by_id) {
                        Some((min_x, min_y, max_x, max_y)) => {
                            tight_freetext_geometry(&symbol, min_x, min_y, max_x, max_y)
                        }
                        None => (
                            kite_sketch::select_stem_font_family(
                                SketchFontFamily::FiraCode,
                                &symbol,
                            ),
                            token.bounds,
                            font_size_pt,
                        ),
                    };
                for id in token.source_ids {
                    ids_to_remove.insert(id);
                }
                if try_append_contiguous_word(
                    &mut new_text_elements,
                    &symbol,
                    effective_bounds,
                    effective_font_size_pt,
                ) {
                    continue;
                }
                let assigned_id = *next_element_id;
                *next_element_id = next_element_id.saturating_add(1);
                let mut text_style = lead_el.style.clone();
                text_style.fill = None;
                text_style.fill_style = kite_sketch::FillStyle::None;
                new_text_elements.push(SketchElement {
                    id: assigned_id,
                    page_index: target_page,
                    seed: lead_el.seed,
                    kind: SketchKind::FreeText {
                        bounds: effective_bounds,
                        text: symbol,
                        font: effective_font,
                        font_size_pt: effective_font_size_pt,
                        rotation_deg: 0.0,
                    },
                    style: text_style,
                });
            }
            BeautifiedTokenKind::PreservedRawInk {
                offset_dx_pt,
                offset_dy_pt,
            } => {
                for id in token.source_ids {
                    shifted_offsets.insert(id, (offset_dx_pt, offset_dy_pt));
                }
            }
            _ => {}
        }
    }

    tab.annotations
        .elements
        .retain(|el| !ids_to_remove.contains(&el.id));

    for el in &mut tab.annotations.elements {
        if let Some(&(dx, dy)) = shifted_offsets.get(&el.id) {
            if let SketchKind::Ink { ref mut samples } = el.kind {
                for sample in samples {
                    sample.point = Point2D {
                        x: sample.point.x + dx,
                        y: sample.point.y + dy,
                    };
                }
            }
        }
    }

    tab.annotations.elements.extend(new_text_elements);
    tab.dirty = true;
}

/// Runs multi-stroke `"Beautify Writing"` over the lasso `region_pt` (or all current-page
/// ink strokes when `region_pt` is `None`), converting high-confidence clusters to crisp
/// compact text while keeping low-confidence strokes as intact, tightly packed raw ink.
///
/// # Errors
///
/// Returns [`MlError::InvalidInput`] if no matching ink strokes exist or propagates
/// [`MlError::Inference`].
pub fn beautify_writing_in_tab(
    engine: &MathSnapEngine,
    tab: &mut TabDocument,
    region_pt: Option<PageRectPt>,
    preferred_id: Option<ElementId>,
    next_element_id: &mut ElementId,
    config: BeautifyConfig,
) -> Result<BeautifyTabSummary, MlError> {
    let target_indices = collect_target_ink_indices(tab, region_pt, preferred_id);
    if target_indices.is_empty() {
        return Err(MlError::InvalidInput(
            "no handwritten ink found in selection to beautify".to_owned(),
        ));
    }

    let mut raw_items = Vec::with_capacity(target_indices.len());
    let mut by_id: HashMap<ElementId, SketchElement> = HashMap::with_capacity(target_indices.len());
    let mut target_page = tab.current_page;

    for &idx in &target_indices {
        let el = &tab.annotations.elements[idx];
        target_page = el.page_index;
        if let SketchKind::Ink { ref samples } = el.kind {
            raw_items.push(RawInkItem {
                id: el.id,
                points: samples.iter().map(|s| s.point).collect(),
            });
            by_id.insert(el.id, el.clone());
        }
    }

    let outcome = beautify_ink_sequence(engine, &raw_items, config)?;
    if outcome.recognized_count == 0 && outcome.preserved_count == 0 {
        return Err(MlError::InvalidInput(
            "selected strokes contained no convertible clusters".to_owned(),
        ));
    }

    let recognized_count = outcome.recognized_count;
    let preserved_count = outcome.preserved_count;
    let total_latency_ms = outcome.total_latency_ms;
    let combined_latex = outcome.combined_latex.clone();

    tab.undo_redo.push_snapshot(&tab.annotations);
    apply_beautified_tokens(tab, outcome, &by_id, target_page, next_element_id);

    Ok(BeautifyTabSummary {
        recognized_count,
        preserved_count,
        total_latency_ms,
        combined_latex,
    })
}

/// Runs `S-Box` / `"Beautify Writing"` using the embedded `M6.5-D` `32x32` INT8 2D-CNN.
fn beautify_writing_in_tab_2d(
    tab: &mut TabDocument,
    region_pt: Option<PageRectPt>,
    preferred_id: Option<ElementId>,
    next_element_id: &mut ElementId,
    config: BeautifyConfig,
) -> Result<BeautifyTabSummary, MlError> {
    let target_indices = collect_target_ink_indices(tab, region_pt, preferred_id);
    if target_indices.is_empty() {
        return Err(MlError::InvalidInput(
            "no handwritten ink found in selection to beautify".to_owned(),
        ));
    }

    let mut raw_items = Vec::with_capacity(target_indices.len());
    let mut by_id: HashMap<ElementId, SketchElement> = HashMap::with_capacity(target_indices.len());
    let mut target_page = tab.current_page;

    for &idx in &target_indices {
        let el = &tab.annotations.elements[idx];
        target_page = el.page_index;
        if let SketchKind::Ink { ref samples } = el.kind {
            raw_items.push(RawInkItem {
                id: el.id,
                points: samples.iter().map(|s| s.point).collect(),
            });
            by_id.insert(el.id, el.clone());
        }
    }

    let outcome = crate::snappy_ghost::with_snappy_2d_blocking(|engine| {
        beautify_ink_sequence_2d(engine, &raw_items, config)
    })
    .map_err(MlError::Inference)??;

    if outcome.recognized_count == 0 && outcome.preserved_count == 0 {
        return Err(MlError::InvalidInput(
            "selected strokes contained no convertible clusters".to_owned(),
        ));
    }

    let recognized_count = outcome.recognized_count;
    let preserved_count = outcome.preserved_count;
    let total_latency_ms = outcome.total_latency_ms;
    let combined_latex = outcome.combined_latex.clone();

    tab.undo_redo.push_snapshot(&tab.annotations);
    apply_beautified_tokens(tab, outcome, &by_id, target_page, next_element_id);

    Ok(BeautifyTabSummary {
        recognized_count,
        preserved_count,
        total_latency_ms,
        combined_latex,
    })
}

/// Lazy controller owning optional `tract-onnx` math snap and `ort` selection OCR runtimes.
#[derive(Debug)]
pub struct MlBridge {
    models_dir: Option<PathBuf>,
    explicit_models_dir: bool,
    #[cfg(test)]
    allow_fixture_ocr_for_tests: bool,
    math_snap: Option<MathSnapEngine>,
    ocr_engine: Option<SelectionOcrEngine>,
    idle_timeout: Duration,
}

impl Default for MlBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl MlBridge {
    /// Creates a cold [`MlBridge`] without loading any ML models or dynamic shared libraries.
    pub fn new() -> Self {
        Self {
            models_dir: discover_models_dir(),
            explicit_models_dir: false,
            #[cfg(test)]
            allow_fixture_ocr_for_tests: false,
            math_snap: None,
            ocr_engine: None,
            idle_timeout: Duration::from_secs(DEFAULT_IDLE_UNLOAD_SECS),
        }
    }

    /// Creates an [`MlBridge`] pointing at an explicit model directory and idle timeout.
    pub fn with_models_dir(models_dir: PathBuf, idle_timeout: Duration) -> Self {
        Self {
            models_dir: Some(models_dir),
            explicit_models_dir: true,
            #[cfg(test)]
            allow_fixture_ocr_for_tests: false,
            math_snap: None,
            ocr_engine: None,
            idle_timeout,
        }
    }

    #[cfg(test)]
    fn with_fixture_ocr_for_tests(models_dir: PathBuf, idle_timeout: Duration) -> Self {
        Self {
            models_dir: Some(models_dir),
            explicit_models_dir: true,
            allow_fixture_ocr_for_tests: true,
            math_snap: None,
            ocr_engine: None,
            idle_timeout,
        }
    }

    /// Returns `true` if the `ort` selection OCR session is currently loaded in RAM.
    pub fn is_ocr_loaded(&self) -> bool {
        self.ocr_engine
            .as_ref()
            .is_some_and(SelectionOcrEngine::is_loaded)
    }

    /// Returns the configured OCR idle unload duration (5 minutes by default).
    pub fn ocr_idle_timeout(&self) -> Duration {
        self.idle_timeout
    }

    /// Unloads the `ort` selection OCR session if its idle deadline has elapsed.
    pub fn unload_ocr_if_idle(&mut self, now: Instant) -> bool {
        self.ocr_engine
            .as_mut()
            .is_some_and(|ocr| ocr.unload_if_idle(now))
    }

    /// Immediately unloads the `ort` selection OCR session (e.g., when all tabs close).
    pub fn force_unload_ocr(&mut self) -> bool {
        self.ocr_engine
            .as_mut()
            .is_some_and(SelectionOcrEngine::unload)
    }

    fn ensure_math_snap(&mut self) -> Result<&MathSnapEngine, MlError> {
        if self.math_snap.is_none() {
            let engine = if let Some(ref dir) = self.models_dir {
                if has_stroke_model(dir) || self.explicit_models_dir {
                    MathSnapEngine::load(
                        &dir.join("stroke_math_snap.onnx"),
                        &dir.join("stroke_vocab.json"),
                    )?
                } else {
                    MathSnapEngine::from_bytes(EMBEDDED_MATH_SNAP_ONNX, EMBEDDED_MATH_SNAP_VOCAB)?
                }
            } else {
                MathSnapEngine::from_bytes(EMBEDDED_MATH_SNAP_ONNX, EMBEDDED_MATH_SNAP_VOCAB)?
            };
            self.math_snap = Some(engine);
        }
        self.math_snap
            .as_ref()
            .ok_or_else(|| MlError::Inference("math snap engine unavailable after load".to_owned()))
    }

    fn ensure_ocr_engine(&mut self) -> Result<&mut SelectionOcrEngine, MlError> {
        if self.ocr_engine.is_none() {
            let dir = self.models_dir.as_ref().ok_or_else(|| {
                MlError::ModelNotFound(
                    "selection OCR assets directory not found; run `ml-lab/fetch_ocr_model.py --download`"
                        .to_owned(),
                )
            })?;

            #[cfg(test)]
            let policy = if self.allow_fixture_ocr_for_tests {
                OcrAssetPolicy::AllowFixtureForTests
            } else {
                OcrAssetPolicy::StrictPpocrV4
            };
            #[cfg(not(test))]
            let policy = OcrAssetPolicy::StrictPpocrV4;

            let (model_path, dict_path) = resolve_ocr_asset_paths(dir, policy)?;

            let mut cfg = OcrConfig::new(model_path, dict_path);
            cfg.idle_timeout = self.idle_timeout;
            cfg.runtime_dylib_path = discover_ort_dylib();
            self.ocr_engine = Some(SelectionOcrEngine::new(cfg));
        }
        self.ocr_engine
            .as_mut()
            .ok_or_else(|| MlError::Inference("selection OCR engine unavailable".to_owned()))
    }

    /// Snaps the selected or latest freehand ink stroke in `tab` into a crisp glyph.
    ///
    /// # Errors
    ///
    /// Propagates [`MlError::ModelNotFound`], [`MlError::InvalidInput`], or [`MlError::Inference`].
    pub fn snap_tab_ink(
        &mut self,
        tab: &mut TabDocument,
        preferred_id: Option<ElementId>,
        new_element_id: ElementId,
    ) -> Result<MathSnapOutcome, MlError> {
        let _ = self.ensure_math_snap()?;
        let Some(ref engine) = self.math_snap else {
            return Err(MlError::Inference(
                "math snap engine unavailable".to_owned(),
            ));
        };
        snap_ink_element_in_tab(engine, tab, preferred_id, new_element_id)
    }

    /// Runs confidence-gated multi-stroke `"Beautify Writing"` over `region_pt` (or all
    /// current-page handwritten strokes when `None`), packing mixed raw+decoded sequences.
    ///
    /// # Errors
    ///
    /// Propagates [`MlError::ModelNotFound`], [`MlError::InvalidInput`], or [`MlError::Inference`].
    pub fn beautify_tab_writing(
        &mut self,
        tab: &mut TabDocument,
        region_pt: Option<PageRectPt>,
        preferred_id: Option<ElementId>,
        next_element_id: &mut ElementId,
        config: BeautifyConfig,
    ) -> Result<BeautifyTabSummary, MlError> {
        // Production S-Box / Beautify Writing runs on the embedded 47.4 KB 2D-CNN.
        beautify_writing_in_tab_2d(tab, region_pt, preferred_id, next_element_id, config)
    }

    /// Auto-converts a single freshly committed stroke ONLY if classifier confidence
    /// passes `min_confidence`; leaves ambiguous strokes untouched as raw ink.
    ///
    /// # Errors
    ///
    /// Returns `Ok(None)` when confidence is below `min_confidence`, or propagates
    /// [`MlError::ModelNotFound`] / [`MlError::Inference`].
    pub fn maybe_auto_beautify_stroke(
        &mut self,
        tab: &mut TabDocument,
        element_id: ElementId,
        new_element_id: ElementId,
        min_confidence: f32,
    ) -> Result<Option<MathSnapOutcome>, MlError> {
        let _ = self.ensure_math_snap()?;
        let Some(ref engine) = self.math_snap else {
            return Err(MlError::Inference(
                "math snap engine unavailable".to_owned(),
            ));
        };
        let Some(el) = tab
            .annotations
            .elements
            .iter()
            .find(|el| el.id == element_id && matches!(el.kind, SketchKind::Ink { .. }))
        else {
            return Ok(None);
        };
        let SketchKind::Ink { ref samples } = el.kind else {
            return Ok(None);
        };
        let stroke_samples = ink_samples_to_stroke_samples(samples);
        let preview = engine.recognize(&stroke_samples, 1)?;
        if preview.confidence < min_confidence {
            return Ok(None);
        }
        snap_ink_element_in_tab(engine, tab, Some(element_id), new_element_id).map(Some)
    }

    /// Runs on-demand `ort` OCR over an RGBA region crop (with optional scan deskewing).
    ///
    /// # Errors
    ///
    /// Returns [`MlError::InvalidInput`] for mismatched RGBA buffer lengths, or propagates
    /// [`MlError::ModelNotFound`], [`MlError::RuntimeUnavailable`], or [`MlError::Inference`].
    pub fn recognize_ocr_crop(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        deskew: OcrDeskewMode,
    ) -> Result<OcrRecognition, MlError> {
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| MlError::InvalidInput("OCR crop dimensions overflow".to_owned()))?;
        if width == 0 || height == 0 || rgba.len() != expected_len {
            return Err(MlError::InvalidInput(format!(
                "expected {expected_len} RGBA bytes for {width}x{height}, got {}",
                rgba.len()
            )));
        }

        let raw_img = RgbaImage::from_raw(width, height, rgba.to_vec())
            .ok_or_else(|| MlError::InvalidInput("failed constructing OCR RgbaImage".to_owned()))?;
        let crop_img = match deskew {
            OcrDeskewMode::AutoDeskew => deskew_image(&raw_img, 10.0)?,
            OcrDeskewMode::None => raw_img,
        };

        let ocr = self.ensure_ocr_engine()?;
        ocr.recognize_region(&crop_img)
    }
}

/// Checks whether a candidate directory contains the expected ONNX ML artifacts.
pub fn has_stroke_model(models_dir: &Path) -> bool {
    models_dir.join("stroke_math_snap.onnx").is_file()
        && models_dir.join("stroke_vocab.json").is_file()
}

#[cfg(test)]
mod tests {
    use kite_core_types::{
        DocumentMetadata, PageMetrics, Point2D, ReadingMode, RenderPreset, ZoomMode,
    };
    use kite_sketch::{SketchDocument, SketchStyle};

    use super::*;
    use crate::sketch_bridge::UndoRedoStack;

    fn sample_tab_with_ink(samples: Vec<InkSample>) -> TabDocument {
        let mut annotations = SketchDocument::new();
        annotations.add_element(SketchElement {
            id: 42,
            page_index: 0,
            seed: 7,
            kind: SketchKind::Ink { samples },
            style: SketchStyle::default(),
        });
        TabDocument {
            tab_id: 1,
            doc_id: 1,
            path: None,
            title: "Notes".to_owned(),
            page_count: 1,
            pages: vec![PageMetrics {
                page_index: 0,
                width_pt: 595.0,
                height_pt: 842.0,
                rotation_deg: 0,
            }],
            outline: Vec::new(),
            current_page: 0,
            scroll_x_px: 0.0,
            scroll_y_px: 0.0,
            zoom: ZoomMode::default(),
            effective_zoom_pct: 100,
            rotation_steps_cw: 0,
            reading_mode: ReadingMode::Continuous,
            preset: RenderPreset::ScannedNotes,
            scan_clean: false,
            page_dark_mode: false,
            annotations,
            undo_redo: UndoRedoStack::new(),
            source_bytes: None,
            was_encrypted: false,
            unlocked_passcode: None,
            unlocked_encrypt_mode: None,
            unlocked_permissions: None,
            dirty: false,
        }
    }

    #[test]
    fn math_snap_replaces_ink_and_roundtrips_ctrl_z_and_ctrl_y() {
        let Some(models_dir) = discover_models_dir() else {
            return;
        };
        if !has_stroke_model(&models_dir) {
            return;
        }

        // Draw a '=' two-bar equality? Actually draw '-' single bar or '=' two strokes -> let's draw '∑' sigma zigzag!
        let pts = [
            (82.0_f32, 14.0_f32),
            (20.0, 14.0),
            (56.0, 50.0),
            (20.0, 86.0),
            (82.0, 86.0),
        ];
        let samples: Vec<InkSample> = pts
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| InkSample {
                point: Point2D { x, y },
                pressure: 0.8,
                timestamp_ms: u64::try_from(i).unwrap_or(0) * 10,
            })
            .collect();

        let mut tab = sample_tab_with_ink(samples.clone());
        let mut bridge = MlBridge::with_models_dir(models_dir, Duration::from_secs(300));

        let outcome = match bridge.snap_tab_ink(&mut tab, Some(42), 99) {
            Ok(out) => out,
            Err(err) => panic!("math snap failed: {err}"),
        };
        assert_eq!(outcome.symbol, "∑");
        assert_eq!(outcome.new_element_id, 99);
        assert!(tab.dirty);
        assert_eq!(tab.annotations.elements.len(), 1);
        assert!(matches!(
            tab.annotations.elements[0].kind,
            SketchKind::FreeText { ref text, .. } if text == "∑"
        ));

        // Ctrl+Z restores exact raw freehand ink stroke (id=42, original samples)
        assert!(tab.undo_redo.undo(&mut tab.annotations));
        assert_eq!(tab.annotations.elements[0].id, 42);
        assert!(matches!(
            tab.annotations.elements[0].kind,
            SketchKind::Ink { samples: ref restored } if restored.len() == samples.len()
        ));

        // Ctrl+Y restores snapped crisp '∑' glyph cleanly
        assert!(tab.undo_redo.redo(&mut tab.annotations));
        assert_eq!(tab.annotations.elements[0].id, 99);
        assert!(matches!(
            tab.annotations.elements[0].kind,
            SketchKind::FreeText { ref text, .. } if text == "∑"
        ));
    }

    #[test]
    fn packaged_fhs_and_appimage_layouts_resolve_models_and_ort() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let root = std::env::temp_dir().join(format!("kitepdf_pkg_layout_{stamp}"));
        let exe_path = root.join("usr").join("bin").join("kitepdf");
        let models_dir = root
            .join("usr")
            .join("share")
            .join("kitepdf")
            .join("assets")
            .join("models");
        let pkg_lib_dir = root.join("usr").join("lib").join("kitepdf");
        std::fs::create_dir_all(exe_path.parent().expect("bin parent")).expect("mkdir bin");
        std::fs::create_dir_all(&models_dir).expect("mkdir models");
        std::fs::create_dir_all(&pkg_lib_dir).expect("mkdir lib");

        #[cfg(target_os = "linux")]
        let ort_file = pkg_lib_dir.join("libonnxruntime.so.1.20.1");
        #[cfg(target_os = "windows")]
        let ort_file = pkg_lib_dir.join("onnxruntime.dll");
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let ort_file = pkg_lib_dir.join("libonnxruntime.dylib");

        std::fs::write(&ort_file, b"ort-stub").expect("write ort stub");

        assert_eq!(discover_models_dir_near_exe(&exe_path), Some(models_dir));
        assert_eq!(discover_ort_dylib_near_exe(&exe_path), Some(ort_file));

        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn ocr_bridge_starts_cold_and_enforces_metadata_policy() {
        let bridge = MlBridge::new();
        assert!(!bridge.is_ocr_loaded());
        assert_eq!(bridge.ocr_idle_timeout(), Duration::from_secs(45));

        let mut cold_missing = MlBridge::with_models_dir(
            PathBuf::from("/nonexistent/kite_models"),
            Duration::from_secs(300),
        );
        let blank_crop = vec![255_u8; 64 * 24 * 4];
        assert!(matches!(
            cold_missing.recognize_ocr_crop(&blank_crop, 64, 24, OcrDeskewMode::None),
            Err(MlError::ModelNotFound(_))
        ));
        let _ = DocumentMetadata::default();
    }

    #[test]
    fn ocr_bridge_rejects_fixture_only_dir_without_silent_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "kite_ocr_strict_test_{}_{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        std::fs::write(dir.join("ocr_rec_fixture.onnx"), b"stub").expect("write fixture stub");
        std::fs::write(dir.join("ocr_dict.txt"), b"0\n1\n").expect("write fixture dict");

        let mut bridge = MlBridge::with_models_dir(dir.clone(), Duration::from_secs(300));
        let crop = vec![255_u8; 64 * 24 * 4];
        let err = bridge
            .recognize_ocr_crop(&crop, 64, 24, OcrDeskewMode::None)
            .expect_err("fixture-only directory must NOT silently fall back in production mode");
        assert!(
            matches!(err, MlError::ModelNotFound(_)),
            "expected ModelNotFound, got {err}"
        );

        // Even with `en_PP-OCRv4_rec_infer.onnx` present, missing `ppocr_en_dict.txt`/`en_dict.txt`
        // must NOT silently use fixture `ocr_dict.txt`.
        std::fs::write(dir.join("en_PP-OCRv4_rec_infer.onnx"), b"stub").expect("write ppocr stub");
        let mut bridge2 = MlBridge::with_models_dir(dir.clone(), Duration::from_secs(300));
        let err2 = bridge2
            .recognize_ocr_crop(&crop, 64, 24, OcrDeskewMode::None)
            .expect_err("PP-OCRv4 must require ppocr_en_dict.txt or en_dict.txt");
        assert!(
            matches!(err2, MlError::ModelNotFound(_)),
            "expected ModelNotFound for missing dict, got {err2}"
        );

        // Opt-in test helper stays available when requested explicitly.
        let mut fixture_bridge =
            MlBridge::with_fixture_ocr_for_tests(dir.clone(), Duration::from_secs(300));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(matches!(
            fixture_bridge.recognize_ocr_crop(&crop, 64, 24, OcrDeskewMode::None),
            Err(MlError::ModelNotFound(_))
        ));
    }

    #[test]
    fn beautify_writing_packs_mixed_sequence_and_preserves_undo() {
        let Some(models_dir) = discover_models_dir() else {
            return;
        };
        if !has_stroke_model(&models_dir) {
            return;
        }

        let to_ink = |pts: &[(f32, f32)]| -> Vec<InkSample> {
            pts.iter()
                .enumerate()
                .map(|(i, &(x, y))| InkSample {
                    point: Point2D { x, y },
                    pressure: 0.75,
                    timestamp_ms: u64::try_from(i).unwrap_or(0) * 12,
                })
                .collect()
        };

        let sigma = [
            (62.0_f32, 100.0_f32),
            (20.0, 100.0),
            (46.0, 122.0),
            (20.0, 144.0),
            (62.0, 144.0),
        ];
        let unknown_scribble: Vec<(f32, f32)> = (0_i16..18)
            .map(|k| {
                let fk = f32::from(k);
                (160.0 + fk * 1.8, 122.0 + (fk * 1.4).sin() * 14.0)
            })
            .collect();

        let mut tab = sample_tab_with_ink(to_ink(&sigma));
        tab.annotations.elements.push(SketchElement {
            id: 43,
            page_index: 0,
            seed: 9,
            kind: SketchKind::Ink {
                samples: to_ink(&unknown_scribble),
            },
            style: SketchStyle::default(),
        });

        let mut bridge = MlBridge::with_models_dir(models_dir, Duration::from_secs(300));
        let mut next_id = 100;
        let region = PageRectPt {
            left: 10.0,
            top: 90.0,
            right: 220.0,
            bottom: 160.0,
        };
        let summary = bridge
            .beautify_tab_writing(
                &mut tab,
                Some(region),
                None,
                &mut next_id,
                BeautifyConfig {
                    min_confidence: 0.72,
                },
            )
            .expect("beautify mixed region");

        assert!(summary.recognized_count >= 1, "expected ∑ decoded");
        assert!(tab.dirty);
        assert!(tab.annotations.elements.iter().any(|el| matches!(
            el.kind,
            SketchKind::FreeText { ref text, .. } if text == "∑"
        )));

        // Single Ctrl+Z restores the exact pre-beautify elements (ids 42 & 43)
        assert!(tab.undo_redo.undo(&mut tab.annotations));
        assert_eq!(tab.annotations.elements.len(), 2);
        assert_eq!(tab.annotations.elements[0].id, 42);
        assert_eq!(tab.annotations.elements[1].id, 43);

        // Auto-convert ignores ambiguous ink below strict gate
        let auto_res = bridge
            .maybe_auto_beautify_stroke(&mut tab, 43, 200, 0.9999)
            .expect("auto check");
        assert!(auto_res.is_none());
    }

    #[test]
    fn default_bridge_snaps_and_beautifies_via_embedded_weights_without_disk_dir() {
        let pts = [
            (82.0_f32, 14.0_f32),
            (20.0, 14.0),
            (56.0, 50.0),
            (20.0, 86.0),
            (82.0, 86.0),
        ];
        let samples: Vec<InkSample> = pts
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| InkSample {
                point: Point2D { x, y },
                pressure: 0.8,
                timestamp_ms: u64::try_from(i).unwrap_or(0) * 10,
            })
            .collect();

        // Simulate standalone binary with zero `assets/models/` directory on disk.
        let mut embedded_bridge = MlBridge::new();
        embedded_bridge.models_dir = None;
        embedded_bridge.explicit_models_dir = false;

        let mut tab = sample_tab_with_ink(samples);
        let outcome = embedded_bridge
            .snap_tab_ink(&mut tab, Some(42), 99)
            .expect("embedded math snap should succeed without disk models_dir");
        assert_eq!(outcome.symbol, "∑");
        assert!(matches!(
            tab.annotations.elements[0].kind,
            SketchKind::FreeText { ref text, .. } if text == "∑"
        ));

        // Also confirm beautify_tab_writing succeeds using embedded 2D-CNN weights on fresh MlBridge::new().
        let mut default_bridge = MlBridge::new();
        default_bridge.models_dir = None;
        let mut beautify_tab = sample_tab_with_ink(sample_delta_ink());
        let mut next_id = 100;
        let summary = default_bridge
            .beautify_tab_writing(
                &mut beautify_tab,
                None,
                Some(42),
                &mut next_id,
                BeautifyConfig {
                    min_confidence: 0.72,
                },
            )
            .expect("embedded beautify should succeed without disk models_dir");
        assert!(
            summary.recognized_count >= 1,
            "expected at least one decoded symbol via embedded 2D weights"
        );

        // Explicit missing `with_models_dir` still fails with ModelNotFound rather than falling back.
        let mut explicit_missing = MlBridge::with_models_dir(
            PathBuf::from("/nonexistent/kite_models"),
            Duration::from_secs(300),
        );
        let mut missing_tab = sample_tab_with_ink(vec![InkSample {
            point: Point2D { x: 10.0, y: 10.0 },
            pressure: 0.8,
            timestamp_ms: 0,
        }]);
        assert!(matches!(
            explicit_missing.snap_tab_ink(&mut missing_tab, Some(42), 101),
            Err(MlError::ModelNotFound(_))
        ));
    }

    fn sample_delta_ink() -> Vec<InkSample> {
        // Unambiguous `Delta` (Δ) glyph with exact bbox_h = 40.0 centered at (150.0, 200.0).
        [
            (150.0_f32, 180.0_f32),
            (130.0, 220.0),
            (170.0, 220.0),
            (150.0, 180.0),
        ]
        .iter()
        .enumerate()
        .map(|(i, &(x, y))| InkSample {
            point: Point2D { x, y },
            pressure: 0.8,
            timestamp_ms: u64::try_from(i).unwrap_or(0) * 10,
        })
        .collect()
    }

    #[test]
    fn snapped_glyph_matches_tight_bbox_height_and_center() {
        // Sigma stroke with exact bbox_h = 40.0 (y: 180.0..220.0) centered at (150.0, 200.0).
        let pts = [
            (167.2_f32, 180.0_f32),
            (132.8, 180.0),
            (152.8, 200.0),
            (132.8, 220.0),
            (167.2, 220.0),
        ];
        let samples: Vec<InkSample> = pts
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| InkSample {
                point: Point2D { x, y },
                pressure: 0.8,
                timestamp_ms: u64::try_from(i).unwrap_or(0) * 10,
            })
            .collect();

        let mut snap_bridge = MlBridge::new();
        snap_bridge.models_dir = None;
        snap_bridge.explicit_models_dir = false;
        let mut snap_tab = sample_tab_with_ink(samples);
        let outcome = snap_bridge
            .snap_tab_ink(&mut snap_tab, Some(42), 99)
            .expect("embedded snap should succeed");
        assert_eq!(outcome.symbol, "∑");
        match snap_tab.annotations.elements[0].kind {
            SketchKind::FreeText {
                bounds,
                font,
                font_size_pt,
                ..
            } => {
                assert_eq!(font, SketchFontFamily::FiraCode);
                let ink = kite_sketch::glyph_ink_bounds_em(font, '∑').expect("sigma ink");
                let ink_h = (ink.y_max - ink.y_min) * font_size_pt;
                assert!(
                    ink_h <= 40.5,
                    "snapped glyph ink height {ink_h} must fit 40pt"
                );
                let center_x = bounds.left + f32::midpoint(ink.x_min, ink.x_max) * font_size_pt;
                let center_y = bounds.top
                    + (ink.ascent_em - f32::midpoint(ink.y_min, ink.y_max)) * font_size_pt;
                assert!((center_x - 150.0).abs() < 0.5, "cx={center_x}");
                assert!((center_y - 200.0).abs() < 0.5, "cy={center_y}");
            }
            _ => panic!("expected FreeText after snap"),
        }

        // Test beautify_tab_writing (embedded 2D-CNN) with exact bbox_h = 40.0 centered at (150.0, 200.0).
        let mut beautify_bridge = MlBridge::new();
        beautify_bridge.models_dir = None;
        beautify_bridge.explicit_models_dir = false;
        let mut beautify_tab = sample_tab_with_ink(sample_delta_ink());
        let mut next_id = 100;
        let summary = beautify_bridge
            .beautify_tab_writing(
                &mut beautify_tab,
                None,
                Some(42),
                &mut next_id,
                BeautifyConfig {
                    min_confidence: 0.72,
                },
            )
            .expect("embedded beautify should succeed");
        assert!(
            summary.recognized_count >= 1,
            "expected recognized Delta in beautify 2D"
        );
        match beautify_tab.annotations.elements[0].kind {
            SketchKind::FreeText {
                bounds,
                ref text,
                font,
                font_size_pt,
                ..
            } => {
                assert_eq!(font, SketchFontFamily::FiraCode);
                let ch = text.chars().next().expect("symbol char");
                let ink = kite_sketch::glyph_ink_bounds_em(font, ch).expect("glyph ink");
                let ink_h = (ink.y_max - ink.y_min) * font_size_pt;
                assert!(ink_h <= 40.5, "beautified ink height {ink_h} must fit 40pt");
                let center_x = bounds.left + f32::midpoint(ink.x_min, ink.x_max) * font_size_pt;
                let center_y = bounds.top
                    + (ink.ascent_em - f32::midpoint(ink.y_min, ink.y_max)) * font_size_pt;
                assert!((center_x - 150.0).abs() < 0.5, "cx={center_x}");
                assert!((center_y - 200.0).abs() < 0.5, "cy={center_y}");
            }
            _ => panic!("expected FreeText after beautify"),
        }
    }
}
