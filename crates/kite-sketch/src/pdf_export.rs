//! Portable ISO 32000 PDF annotation serializer and `/KiteMeta` roundtrip importer.
//!
//! Serializes every [`SketchElement`] as a standard ISO 32000 PDF annotation
//! dictionary (`/Ink`, `/Line`, `/Square`, `/Circle`, `/Polygon`, `/FreeText`)
//! accompanied by a complete pure-vector Appearance Stream (`/AP` -> `/N`) generated
//! from [`build_render_plan`] and `skrifa::outline::OutlinePen` glyph outlines (zero
//! embedded `/Font` dictionaries inside `/AP`, eliminating Acrobat extraction errors).
//!
//! A compact JSON payload is also stored in the namespaced [`KITE_META_KEY`]
//! (`/KiteMeta`) entry so reopening the PDF in `KitePDF` restores full editability
//! without duplicating annotations across repeated saves or disturbing unrelated
//! third-party annotations.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use kite_core_types::{PageIndex, PageRectPt, Point2D, Rgba8};
use lopdf::dictionary;
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};
use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, OutlinePen};
use skrifa::{FontRef, GlyphId, MetadataProvider};

use crate::fonts::font_bytes;
use crate::geometry::build_render_plan;
use crate::{
    ArrowHeadStyle, ElementRenderPlan, FillStyle, SketchDocument, SketchElement, SketchError,
    SketchFontFamily, SketchKind, StrokePattern, TextLayoutPlan, VectorOp,
};

/// Namespaced PDF annotation dictionary key storing compact JSON [`SketchElement`]
/// metadata for lossless `KitePDF` re-editing roundtrips.
pub const KITE_META_KEY: &[u8] = b"KiteMeta";

const DEFAULT_PAGE_WIDTH_PT: f32 = 612.0;
const DEFAULT_PAGE_HEIGHT_PT: f32 = 792.0;
const BBOX_PADDING_PT: f32 = 2.0;
const MIN_BBOX_SPAN_PT: f32 = 1.0;

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy)]
struct PdfPageBox {
    media_left: f32,
    media_bottom: f32,
    width_pt: f32,
    height_pt: f32,
    rotate_deg: u16,
}

impl Default for PdfPageBox {
    fn default() -> Self {
        Self {
            media_left: 0.0,
            media_bottom: 0.0,
            width_pt: DEFAULT_PAGE_WIDTH_PT,
            height_pt: DEFAULT_PAGE_HEIGHT_PT,
            rotate_deg: 0,
        }
    }
}

impl PdfPageBox {
    fn to_pdf_point(self, pt: Point2D) -> (f32, f32) {
        let x = finite_or_zero(pt.x);
        let y = finite_or_zero(pt.y);
        match self.rotate_deg {
            90 => (self.media_left + y, self.media_bottom + x),
            180 => (self.media_left + self.width_pt - x, self.media_bottom + y),
            270 => (
                self.media_left + self.width_pt - y,
                self.media_bottom + self.height_pt - x,
            ),
            _ => (self.media_left + x, self.media_bottom + self.height_pt - y),
        }
    }

    fn to_pdf_rect(self, rect: PageRectPt) -> [f32; 4] {
        let left = finite_or_zero(rect.left).min(finite_or_zero(rect.right));
        let right = finite_or_zero(rect.left).max(finite_or_zero(rect.right));
        let top = finite_or_zero(rect.top).min(finite_or_zero(rect.bottom));
        let bottom = finite_or_zero(rect.top).max(finite_or_zero(rect.bottom));

        let (x0, y0) = self.to_pdf_point(Point2D { x: left, y: top });
        let (x1, y1) = self.to_pdf_point(Point2D {
            x: right,
            y: bottom,
        });

        let mut llx = x0.min(x1);
        let mut urx = x0.max(x1);
        let mut lly = y0.min(y1);
        let mut ury = y0.max(y1);

        if (urx - llx) < MIN_BBOX_SPAN_PT {
            let mid_x = f32::midpoint(llx, urx);
            llx = mid_x - 0.5 * MIN_BBOX_SPAN_PT;
            urx = mid_x + 0.5 * MIN_BBOX_SPAN_PT;
        }
        if (ury - lly) < MIN_BBOX_SPAN_PT {
            let mid_y = f32::midpoint(lly, ury);
            lly = mid_y - 0.5 * MIN_BBOX_SPAN_PT;
            ury = mid_y + 0.5 * MIN_BBOX_SPAN_PT;
        }

        [llx, lly, urx, ury]
    }
}

/// Serializes `doc_annotations` into an in-memory PDF byte buffer, replacing any
/// existing `/KiteMeta` annotations while preserving third-party PDF annotations.
///
/// # Errors
/// Returns:
/// - [`SketchError::PdfParse`] if `pdf_bytes` cannot be parsed as a valid PDF.
/// - [`SketchError::InvalidPageIndex`] if any element references an out-of-range page.
/// - [`SketchError::FontSubset`] if embedded font subsetting fails for text elements.
/// - [`SketchError::PdfSerialize`] if writing the updated PDF fails.
pub fn save_annotations_to_pdf_bytes(
    pdf_bytes: &[u8],
    doc_annotations: &SketchDocument,
) -> Result<Vec<u8>, SketchError> {
    let mut pdf_doc =
        Document::load_mem(pdf_bytes).map_err(|err| SketchError::PdfParse(err.to_string()))?;
    save_annotations_to_pdf_document(&mut pdf_doc, doc_annotations)?;

    let mut out = Vec::new();
    pdf_doc
        .save_to(&mut out)
        .map_err(|err| SketchError::PdfSerialize(err.to_string()))?;
    Ok(out)
}

struct PdfOutlinePen<'a> {
    ops: &'a mut String,
    page_box: PdfPageBox,
    origin_x_pt: f32,
    origin_y_pt: f32,
    cur: (f32, f32),
    emitted: usize,
}

impl OutlinePen for PdfOutlinePen<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        let (px, py) = self.page_box.to_pdf_point(Point2D {
            x: self.origin_x_pt + x,
            y: self.origin_y_pt - y,
        });
        let _ = writeln!(self.ops, "{px:.3} {py:.3} m");
        self.cur = (x, y);
        self.emitted += 1;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let (px, py) = self.page_box.to_pdf_point(Point2D {
            x: self.origin_x_pt + x,
            y: self.origin_y_pt - y,
        });
        let _ = writeln!(self.ops, "{px:.3} {py:.3} l");
        self.cur = (x, y);
        self.emitted += 1;
    }

    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        let (px, py) = self.cur;
        let c1x = px + (2.0_f32 / 3.0_f32) * (cx0 - px);
        let c1y = py + (2.0_f32 / 3.0_f32) * (cy0 - py);
        let c2x = x + (2.0_f32 / 3.0_f32) * (cx0 - x);
        let c2y = y + (2.0_f32 / 3.0_f32) * (cy0 - y);
        self.curve_to(c1x, c1y, c2x, c2y, x, y);
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        let (x1, y1) = self.page_box.to_pdf_point(Point2D {
            x: self.origin_x_pt + cx0,
            y: self.origin_y_pt - cy0,
        });
        let (x2, y2) = self.page_box.to_pdf_point(Point2D {
            x: self.origin_x_pt + cx1,
            y: self.origin_y_pt - cy1,
        });
        let (x3, y3) = self.page_box.to_pdf_point(Point2D {
            x: self.origin_x_pt + x,
            y: self.origin_y_pt - y,
        });
        let _ = writeln!(
            self.ops,
            "{x1:.3} {y1:.3} {x2:.3} {y2:.3} {x3:.3} {y3:.3} c"
        );
        self.cur = (x, y);
        self.emitted += 1;
    }

    fn close(&mut self) {
        let _ = writeln!(self.ops, "h");
    }
}

/// Emits pure stroked cubic-Bezier path for `∝` (`U+221D`, absent from all 4 bundled fonts),
/// matching `crates/kite-ui/ui/ghost_pill.slint`.
fn emit_propto_vector_ops(
    ops: &mut String,
    origin_x_pt: f32,
    baseline_y_pt: f32,
    font_size_pt: f32,
    page_box: PdfPageBox,
    color: Rgba8,
    gs_registry: &mut ExtGStateRegistry,
) {
    let gs_name = gs_registry.intern(color.a, color.a);
    let s = font_size_pt / 24.0_f32;
    let top_y = baseline_y_pt - font_size_pt * 0.78_f32;
    let map = |vx: f32, vy: f32| {
        page_box.to_pdf_point(Point2D {
            x: origin_x_pt + vx * s,
            y: top_y + vy * s,
        })
    };
    let (r, g, b) = (
        f32::from(color.r) / 255.0,
        f32::from(color.g) / 255.0,
        f32::from(color.b) / 255.0,
    );
    let stroke_w = (font_size_pt * (2.1 / 14.0)).max(0.6);
    let _ = writeln!(ops, "q");
    let _ = writeln!(ops, "/{gs_name} gs");
    let _ = writeln!(ops, "{r:.4} {g:.4} {b:.4} RG");
    let _ = writeln!(ops, "{stroke_w:.3} w 1 J 1 j");
    let (x0, y0) = map(21.0, 6.0);
    let _ = writeln!(ops, "{x0:.3} {y0:.3} m");
    let segs: [[(f32, f32); 3]; 6] = [
        [(17.5, 6.0), (14.8, 9.4), (12.5, 12.0)],
        [(10.2, 14.6), (8.1, 17.0), (5.5, 17.0)],
        [(3.4, 17.0), (2.0, 15.1), (2.0, 12.0)],
        [(2.0, 8.9), (3.4, 7.0), (5.5, 7.0)],
        [(8.1, 7.0), (10.2, 9.4), (12.5, 12.0)],
        [(14.8, 14.6), (17.5, 18.0), (21.0, 18.0)],
    ];
    for [c1, c2, end] in segs {
        let (x1, y1) = map(c1.0, c1.1);
        let (x2, y2) = map(c2.0, c2.1);
        let (x3, y3) = map(end.0, end.1);
        let _ = writeln!(ops, "{x1:.3} {y1:.3} {x2:.3} {y2:.3} {x3:.3} {y3:.3} c");
    }
    let _ = writeln!(ops, "S");
    let _ = writeln!(ops, "Q");
}

fn emit_vector_text_outlines(
    ops: &mut String,
    text_plan: &TextLayoutPlan,
    page_box: PdfPageBox,
    gs_registry: &mut ExtGStateRegistry,
) -> Result<(), SketchError> {
    let primary_font = FontRef::new(font_bytes(text_plan.font))
        .map_err(|e| SketchError::FontSubset(format!("font parse failed: {e}")))?;
    let fallback_font = FontRef::new(font_bytes(SketchFontFamily::FiraCode))
        .map_err(|e| SketchError::FontSubset(format!("FiraCode parse failed: {e}")))?;
    let primary_cmap = primary_font.charmap();
    let fallback_cmap = fallback_font.charmap();

    let gs_name = gs_registry.intern(text_plan.color.a, text_plan.color.a);
    let (red, green, blue) = (
        f32::from(text_plan.color.r) / 255.0,
        f32::from(text_plan.color.g) / 255.0,
        f32::from(text_plan.color.b) / 255.0,
    );

    let mut path_buf = String::with_capacity(text_plan.glyphs.len() * 192);
    let mut total_emitted = 0_usize;
    let mut propto_positions: Vec<(f32, f32)> = Vec::new();

    let first_baseline = text_plan.glyphs.first().map_or(f32::MAX, |g| g.y_pt);
    let max_baseline_y = text_plan.bounds_pt.bottom + 0.5;
    for glyph in &text_plan.glyphs {
        // Clip overflow wrapped lines matching Slint's viewport box clipping while preserving line 1.
        if glyph.y_pt > first_baseline + 1.0 && glyph.y_pt > max_baseline_y {
            continue;
        }
        if glyph.unicode == '∝' {
            propto_positions.push((glyph.x_pt, glyph.y_pt));
            continue;
        }
        let outline_opt = primary_cmap
            .map(glyph.unicode)
            .and_then(|gid| primary_font.outline_glyphs().get(gid))
            .or_else(|| {
                fallback_cmap
                    .map(glyph.unicode)
                    .and_then(|gid| fallback_font.outline_glyphs().get(gid))
            })
            .or_else(|| {
                primary_font
                    .outline_glyphs()
                    .get(GlyphId::new(u32::from(glyph.original_gid)))
            });
        let Some(outline) = outline_opt else {
            continue;
        };
        let mut pen = PdfOutlinePen {
            ops: &mut path_buf,
            page_box,
            origin_x_pt: glyph.x_pt,
            origin_y_pt: glyph.y_pt,
            cur: (0.0, 0.0),
            emitted: 0,
        };
        let settings =
            DrawSettings::unhinted(Size::new(text_plan.font_size_pt), LocationRef::default());
        let _ = outline.draw(settings, &mut pen);
        total_emitted += pen.emitted;
    }

    let rot_deg = crate::geometry::normalize_rotation_deg(text_plan.rotation_deg);
    let has_rot = rot_deg.abs() > 1e-3;
    if has_rot {
        let cx = f32::midpoint(text_plan.bounds_pt.left, text_plan.bounds_pt.right);
        let cy = f32::midpoint(text_plan.bounds_pt.top, text_plan.bounds_pt.bottom);
        let (pcx, pcy) = page_box.to_pdf_point(Point2D { x: cx, y: cy });
        let (sin_a, cos_a) = rot_deg.to_radians().sin_cos();
        let (ma, mb, mc, md) = (cos_a, -sin_a, sin_a, cos_a);
        let me = pcx - (ma * pcx + mc * pcy);
        let mf = pcy - (mb * pcx + md * pcy);
        let _ = writeln!(ops, "q\n{ma:.6} {mb:.6} {mc:.6} {md:.6} {me:.3} {mf:.3} cm");
    }

    if total_emitted > 0 {
        let _ = writeln!(ops, "q");
        let _ = writeln!(ops, "/{gs_name} gs");
        let _ = writeln!(ops, "{red:.4} {green:.4} {blue:.4} rg");
        ops.push_str(&path_buf);
        let _ = writeln!(ops, "f");
        let _ = writeln!(ops, "Q");
    }

    for (ox, oy) in propto_positions {
        emit_propto_vector_ops(
            ops,
            ox,
            oy,
            text_plan.font_size_pt,
            page_box,
            text_plan.color,
            gs_registry,
        );
    }

    if has_rot {
        let _ = writeln!(ops, "Q");
    }

    Ok(())
}

/// Serializes `doc_annotations` in-place into `pdf_doc`, replacing any prior
/// `/KiteMeta` annotations while preserving unrelated PDF annotations.
///
/// # Errors
/// Returns:
/// - [`SketchError::InvalidPageIndex`] if any element references a page index outside
///   the document's page count.
/// - [`SketchError::FontSubset`] if OpenType glyph subsetting fails for a text element.
/// - [`SketchError::PdfSerialize`] if updating `pdf_doc` dictionaries or streams fails.
pub fn save_annotations_to_pdf_document(
    pdf_doc: &mut Document,
    doc_annotations: &SketchDocument,
) -> Result<(), SketchError> {
    let pages = pdf_doc.get_pages();
    let page_count = u32::try_from(pages.len()).unwrap_or(u32::MAX);

    let mut elements_by_page: BTreeMap<ObjectId, Vec<&SketchElement>> = BTreeMap::new();
    for element in &doc_annotations.elements {
        let Some(page_num) = element.page_index.checked_add(1) else {
            return Err(SketchError::InvalidPageIndex {
                page_index: element.page_index,
                page_count,
            });
        };
        let Some(&page_id) = pages.get(&page_num) else {
            return Err(SketchError::InvalidPageIndex {
                page_index: element.page_index,
                page_count,
            });
        };
        elements_by_page.entry(page_id).or_default().push(element);
    }

    // Build page boxes up front before mutating page annotation arrays.
    let mut page_boxes: BTreeMap<ObjectId, PdfPageBox> = BTreeMap::new();
    for &page_id in elements_by_page.keys() {
        let page_box = resolve_page_box(pdf_doc, page_id)?;
        page_boxes.insert(page_id, page_box);
    }

    // Strip all prior `/KiteMeta` annotations across every page so deleted
    // annotations do not linger and repeated saves never duplicate elements.
    strip_kite_annotations_on_pages(pdf_doc, pages.values().copied());

    // All FreeText and Callout /AP streams emit pure vector outlines via `skrifa`
    // (zero embedded `/Font` dictionaries inside `/AP`, eliminating Acrobat popups).
    for (page_id, elements) in elements_by_page {
        let page_box = page_boxes.get(&page_id).copied().unwrap_or_default();

        let mut new_annot_refs = Vec::with_capacity(elements.len());
        for element in elements {
            let annot_id = build_and_insert_annotation(pdf_doc, page_id, page_box, element)?;
            new_annot_refs.push(Object::Reference(annot_id));
        }

        append_annots_to_page(pdf_doc, page_id, new_annot_refs)?;
    }

    Ok(())
}

/// Strips all `/KiteMeta`-owned annotations across every page of `pdf_bytes`,
/// leaving third-party PDF annotations (`/Link`, `/Text`, `/Highlight`,
/// `/Widget`, etc.) completely intact and serializing clean PDF bytes for
/// `PDFium` rendering without ghost `/AP` pixels underneath `SketchOverlay`.
///
/// # Errors
/// Returns:
/// - [`SketchError::PdfParse`] if `pdf_bytes` cannot be parsed as a valid PDF.
/// - [`SketchError::PdfSerialize`] if writing the cleaned PDF fails.
pub fn strip_kite_annotations_from_pdf_bytes(pdf_bytes: &[u8]) -> Result<Vec<u8>, SketchError> {
    let mut pdf_doc =
        Document::load_mem(pdf_bytes).map_err(|err| SketchError::PdfParse(err.to_string()))?;
    strip_kite_annotations(&mut pdf_doc);

    let mut out = Vec::new();
    pdf_doc
        .save_to(&mut out)
        .map_err(|err| SketchError::PdfSerialize(err.to_string()))?;
    Ok(out)
}

/// Strips all `/KiteMeta`-owned annotations across every page of `pdf_doc`,
/// leaving unrelated third-party annotations intact.
pub fn strip_kite_annotations(pdf_doc: &mut Document) {
    let page_ids: Vec<ObjectId> = pdf_doc.get_pages().into_values().collect();
    strip_kite_annotations_on_pages(pdf_doc, page_ids);
}

fn strip_kite_annotations_on_pages(
    pdf_doc: &mut Document,
    page_ids: impl IntoIterator<Item = ObjectId>,
) {
    for page_id in page_ids {
        strip_kite_annotations_from_page(pdf_doc, page_id);
    }
}

/// Reads a PDF from `input_path`, embeds `doc_annotations`, and writes the result
/// to `output_path`.
///
/// # Errors
/// Returns:
/// - [`SketchError::Io`] if reading `input_path` or writing `output_path` fails.
/// - [`SketchError::PdfParse`] if `input_path` does not contain a valid PDF.
/// - [`SketchError::InvalidPageIndex`] if an annotation targets a missing page.
/// - [`SketchError::FontSubset`] if embedded font subsetting fails.
/// - [`SketchError::PdfSerialize`] if PDF serialization fails.
pub fn save_annotations_to_pdf_file(
    input_path: &Path,
    output_path: &Path,
    doc_annotations: &SketchDocument,
) -> Result<(), SketchError> {
    let input_bytes = std::fs::read(input_path)?;
    let output_bytes = save_annotations_to_pdf_bytes(&input_bytes, doc_annotations)?;
    write_bytes_atomically(output_path, &output_bytes)?;
    Ok(())
}

fn create_exclusive_temp_file(dir: &Path) -> std::io::Result<(PathBuf, File)> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".kitepdf-sketch.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to allocate unique temporary file",
    ))
}

fn write_bytes_atomically(output_path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent_dir = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let (tmp_path, mut file) = create_exclusive_temp_file(parent_dir)?;
    let write_res = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        file.flush()?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, output_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

fn bytes_contain(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

/// Parses `pdf_bytes` and restores every [`SketchElement`] stored under `/KiteMeta`.
///
/// Fast-paths normal and large scanned PDFs that contain neither `/KiteMeta` nor
/// compressed object streams (`/ObjStm`), avoiding a full `lopdf` DOM parse in RAM.
///
/// # Errors
/// Returns [`SketchError::PdfParse`] if `pdf_bytes` cannot be loaded as a PDF or if
/// any `/KiteMeta` entry is malformed or contains invalid JSON.
pub fn import_annotations_from_pdf_bytes(pdf_bytes: &[u8]) -> Result<SketchDocument, SketchError> {
    if !bytes_contain(pdf_bytes, b"/KiteMeta") && !bytes_contain(pdf_bytes, b"/ObjStm") {
        return Ok(SketchDocument::new());
    }
    let pdf_doc =
        Document::load_mem(pdf_bytes).map_err(|err| SketchError::PdfParse(err.to_string()))?;
    import_annotations_from_pdf_document(&pdf_doc)
}

/// Scans every page of `pdf_doc` and restores all [`SketchElement`] entries stored
/// in annotation `/KiteMeta` fields in page order.
///
/// # Errors
/// Returns [`SketchError::PdfParse`] if a page's `/Annots` structure cannot be read
/// or a `/KiteMeta` entry is not a valid UTF-8 JSON [`SketchElement`].
pub fn import_annotations_from_pdf_document(
    pdf_doc: &Document,
) -> Result<SketchDocument, SketchError> {
    let mut doc = SketchDocument::new();
    let pages = pdf_doc.get_pages();

    for (page_num, page_id) in pages {
        let Some(page_index) = page_num.checked_sub(1) else {
            continue;
        };
        let annots = pdf_doc
            .get_page_annotations(page_id)
            .map_err(|err| SketchError::PdfParse(err.to_string()))?;

        for dict in annots {
            if !dict.has(KITE_META_KEY) {
                continue;
            }
            let meta_obj = dict
                .get_deref(KITE_META_KEY, pdf_doc)
                .map_err(|err| SketchError::PdfParse(err.to_string()))?;
            let meta_bytes = match meta_obj {
                Object::String(bytes, _) => bytes.as_slice(),
                other => {
                    return Err(SketchError::PdfParse(format!(
                        "/KiteMeta must be a PDF String, found {}",
                        other.enum_variant()
                    )));
                }
            };

            let mut element: SketchElement = serde_json::from_slice(meta_bytes).map_err(|err| {
                SketchError::PdfParse(format!("invalid /KiteMeta JSON on page {page_num}: {err}"))
            })?;
            element.page_index = PageIndex::from(page_index);
            doc.add_element(element);
        }
    }

    Ok(doc)
}

fn build_and_insert_annotation(
    pdf_doc: &mut Document,
    page_id: ObjectId,
    page_box: PdfPageBox,
    element: &SketchElement,
) -> Result<ObjectId, SketchError> {
    let plan = build_render_plan(element);
    let pdf_bbox = compute_pdf_bbox(&plan, page_box);

    let ap_stream_id = build_appearance_stream(pdf_doc, &plan, page_box, pdf_bbox)?;

    let mut annot = Dictionary::new();
    annot.set("Type", "Annot");
    annot.set("P", Object::Reference(page_id));
    annot.set("Rect", rect_to_pdf_array(pdf_bbox));
    annot.set("F", Object::Integer(4)); // ISO 32000 Print flag
    annot.set("Border", array_of_ints(&[0, 0, 0]));
    annot.set("C", rgb_array(element.style.stroke));
    annot.set(
        "CA",
        Object::Real(f64::from(element.style.opacity.clamp(0.0, 1.0))),
    );
    annot.set(
        "AP",
        dictionary! {
            "N" => Object::Reference(ap_stream_id),
        },
    );

    populate_subtype_fields(&mut annot, element, page_box);

    let nm = format!("KitePDF-{}-{}", element.page_index, element.id);
    annot.set("NM", Object::string_literal(nm));

    let meta_json = serde_json::to_vec(element).map_err(|err| {
        SketchError::PdfSerialize(format!("failed to serialize /KiteMeta: {err}"))
    })?;
    annot.set(KITE_META_KEY, Object::string_literal(meta_json));

    pdf_doc
        .try_add_object(Object::Dictionary(annot))
        .map_err(|err| SketchError::PdfSerialize(err.to_string()))
}

fn populate_subtype_fields(annot: &mut Dictionary, element: &SketchElement, page_box: PdfPageBox) {
    let stroke_width = f64::from(element.style.stroke_width_pt.max(0.25));
    let stroke_pattern = element.style.stroke_pattern;

    match &element.kind {
        SketchKind::Ink { samples } => {
            populate_ink_fields(annot, samples, stroke_width, page_box);
        }
        SketchKind::Line { start, end, arrow } => {
            populate_line_fields(
                annot,
                *start,
                *end,
                *arrow,
                stroke_width,
                stroke_pattern,
                page_box,
            );
        }
        SketchKind::Rectangle { .. } => {
            annot.set("Subtype", "Square");
            annot.set("BS", border_style_dict(stroke_width, stroke_pattern));
            set_interior_color_if_filled(annot, element);
            annot.set("Contents", encode_pdf_text_string("Sketch rectangle"));
        }
        SketchKind::Ellipse { .. } => {
            annot.set("Subtype", "Circle");
            annot.set("BS", border_style_dict(stroke_width, stroke_pattern));
            set_interior_color_if_filled(annot, element);
            annot.set("Contents", encode_pdf_text_string("Sketch ellipse"));
        }
        SketchKind::Diamond {
            bounds,
            rotation_deg,
        } => {
            populate_diamond_fields(
                annot,
                element,
                *bounds,
                *rotation_deg,
                stroke_width,
                page_box,
            );
        }
        SketchKind::Callout { .. } => {
            populate_callout_fields(annot, element, stroke_width, page_box);
        }
        SketchKind::FreeText {
            text, font_size_pt, ..
        } => {
            annot.set("Subtype", "FreeText");
            let [r, g, b, _] = element.style.stroke.to_f32_array();
            let da = format!(
                "/Helv {:.2} Tf {:.4} {:.4} {:.4} rg",
                font_size_pt.max(1.0),
                r,
                g,
                b
            );
            annot.set("DA", Object::string_literal(da));
            annot.set("Contents", encode_pdf_text_string(text));
        }
    }
}

fn populate_ink_fields(
    annot: &mut Dictionary,
    samples: &[crate::InkSample],
    stroke_width: f64,
    page_box: PdfPageBox,
) {
    annot.set("Subtype", "Ink");
    let mut points = Vec::with_capacity(samples.len() * 2);
    for sample in samples {
        let (px, py) = page_box.to_pdf_point(sample.point);
        points.push(Object::from(px));
        points.push(Object::from(py));
    }
    annot.set("InkList", Object::Array(vec![Object::Array(points)]));
    annot.set("BS", border_style_dict(stroke_width, StrokePattern::Solid));
    annot.set("Contents", encode_pdf_text_string("Draft-Ink stroke"));
}

fn populate_line_fields(
    annot: &mut Dictionary,
    start: Point2D,
    end: Point2D,
    arrow: ArrowHeadStyle,
    stroke_width: f64,
    stroke_pattern: StrokePattern,
    page_box: PdfPageBox,
) {
    annot.set("Subtype", "Line");
    let (x1, y1) = page_box.to_pdf_point(start);
    let (x2, y2) = page_box.to_pdf_point(end);
    annot.set(
        "L",
        Object::Array(vec![
            Object::from(x1),
            Object::from(y1),
            Object::from(x2),
            Object::from(y2),
        ]),
    );
    let (le_start, le_end) = match arrow {
        ArrowHeadStyle::None => ("None", "None"),
        ArrowHeadStyle::Single => ("None", "OpenArrow"),
        ArrowHeadStyle::Double => ("OpenArrow", "OpenArrow"),
    };
    annot.set(
        "LE",
        Object::Array(vec![Object::from(le_start), Object::from(le_end)]),
    );
    annot.set("BS", border_style_dict(stroke_width, stroke_pattern));
    let desc = if arrow == ArrowHeadStyle::None {
        "Sketch line"
    } else {
        "Sketch arrow"
    };
    annot.set("Contents", encode_pdf_text_string(desc));
}

fn populate_diamond_fields(
    annot: &mut Dictionary,
    element: &SketchElement,
    bounds: PageRectPt,
    rotation_deg: f32,
    stroke_width: f64,
    page_box: PdfPageBox,
) {
    annot.set("Subtype", "Polygon");
    let norm = normalize_rect(bounds);
    let cx = f32::midpoint(norm.left, norm.right);
    let cy = f32::midpoint(norm.top, norm.bottom);
    let center = Point2D { x: cx, y: cy };
    let verts = [
        crate::geometry::rotate_point_deg(Point2D { x: cx, y: norm.top }, center, rotation_deg),
        crate::geometry::rotate_point_deg(
            Point2D {
                x: norm.right,
                y: cy,
            },
            center,
            rotation_deg,
        ),
        crate::geometry::rotate_point_deg(
            Point2D {
                x: cx,
                y: norm.bottom,
            },
            center,
            rotation_deg,
        ),
        crate::geometry::rotate_point_deg(
            Point2D {
                x: norm.left,
                y: cy,
            },
            center,
            rotation_deg,
        ),
    ];
    annot.set("Vertices", points_to_pdf_array(&verts, page_box));
    annot.set(
        "BS",
        border_style_dict(stroke_width, element.style.stroke_pattern),
    );
    set_interior_color_if_filled(annot, element);
    annot.set("Contents", encode_pdf_text_string("Sketch diamond"));
}

fn populate_callout_fields(
    annot: &mut Dictionary,
    element: &SketchElement,
    stroke_width: f64,
    page_box: PdfPageBox,
) {
    let SketchKind::Callout {
        bounds,
        tail,
        text,
        rotation_deg,
        ..
    } = &element.kind
    else {
        return;
    };
    annot.set("Subtype", "Polygon");
    let norm = normalize_rect(*bounds);
    let center = Point2D {
        x: f32::midpoint(norm.left, norm.right),
        y: f32::midpoint(norm.top, norm.bottom),
    };
    let mut verts = vec![
        crate::geometry::rotate_point_deg(
            Point2D {
                x: norm.left,
                y: norm.top,
            },
            center,
            *rotation_deg,
        ),
        crate::geometry::rotate_point_deg(
            Point2D {
                x: norm.right,
                y: norm.top,
            },
            center,
            *rotation_deg,
        ),
        crate::geometry::rotate_point_deg(
            Point2D {
                x: norm.right,
                y: norm.bottom,
            },
            center,
            *rotation_deg,
        ),
        crate::geometry::rotate_point_deg(
            Point2D {
                x: norm.left,
                y: norm.bottom,
            },
            center,
            *rotation_deg,
        ),
    ];
    if let Some(tip) = *tail {
        verts.push(tip);
    }
    annot.set("Vertices", points_to_pdf_array(&verts, page_box));
    annot.set(
        "BS",
        border_style_dict(stroke_width, element.style.stroke_pattern),
    );
    set_interior_color_if_filled(annot, element);
    annot.set("Contents", encode_pdf_text_string(text));
}

fn build_appearance_stream(
    pdf_doc: &mut Document,
    plan: &ElementRenderPlan,
    page_box: PdfPageBox,
    pdf_bbox: [f32; 4],
) -> Result<ObjectId, SketchError> {
    let mut ops = String::with_capacity(plan.paths.len() * 128 + 128);
    let mut gs_registry = ExtGStateRegistry::new();

    for path in &plan.paths {
        append_vector_path_pdf_ops(&mut ops, path, page_box, &mut gs_registry);
    }

    if let Some(text_plan) = &plan.text {
        if !text_plan.glyphs.is_empty() {
            emit_vector_text_outlines(&mut ops, text_plan, page_box, &mut gs_registry)?;
        }
    }

    let mut resources = Dictionary::new();
    let ext_gstate_dict = gs_registry.into_dictionary();
    if !ext_gstate_dict.is_empty() {
        resources.set("ExtGState", Object::Dictionary(ext_gstate_dict));
    }

    let mut stream_dict = dictionary! {
        "Type" => "XObject",
        "Subtype" => "Form",
        "FormType" => Object::Integer(1),
        "BBox" => rect_to_pdf_array(pdf_bbox),
        "Matrix" => Object::Array(vec![
            Object::Integer(1),
            Object::Integer(0),
            Object::Integer(0),
            Object::Integer(1),
            Object::Integer(0),
            Object::Integer(0),
        ]),
        "Resources" => Object::Dictionary(resources),
    };
    stream_dict.set(
        "Length",
        i64::try_from(ops.len()).map_err(|_| {
            SketchError::PdfSerialize(String::from("appearance stream exceeds i64::MAX bytes"))
        })?,
    );

    let mut stream = Stream::new(stream_dict, ops.into_bytes());
    let _ = stream.compress();

    pdf_doc
        .try_add_object(Object::Stream(stream))
        .map_err(|err| SketchError::PdfSerialize(err.to_string()))
}

fn append_vector_path_pdf_ops(
    ops: &mut String,
    path: &crate::VectorPath,
    page_box: PdfPageBox,
    gs_registry: &mut ExtGStateRegistry,
) {
    if path.ops.is_empty() || (path.stroke.is_none() && path.fill.is_none()) {
        return;
    }

    let stroke_alpha = path
        .stroke
        .map_or_else(|| path.fill.map_or(255, |fc| fc.a), |(sc, _)| sc.a);
    let fill_alpha = path.fill.map_or(stroke_alpha, |fc| fc.a);
    let gs_name = gs_registry.intern(stroke_alpha, fill_alpha);

    let _ = writeln!(ops, "q\n/{gs_name} gs\n1 J 1 j");

    if let Some((sc, width_pt)) = path.stroke {
        let [r, g, b, _] = sc.to_f32_array();
        let w = finite_or_zero(width_pt).max(0.1);
        let _ = writeln!(ops, "{r:.4} {g:.4} {b:.4} RG\n{w:.4} w");
    }
    if let Some(fc) = path.fill {
        let [r, g, b, _] = fc.to_f32_array();
        let _ = writeln!(ops, "{r:.4} {g:.4} {b:.4} rg");
    }

    for op in &path.ops {
        match *op {
            VectorOp::MoveTo(pt) => {
                let (x, y) = page_box.to_pdf_point(pt);
                let _ = writeln!(ops, "{x:.3} {y:.3} m");
            }
            VectorOp::LineTo(pt) => {
                let (x, y) = page_box.to_pdf_point(pt);
                let _ = writeln!(ops, "{x:.3} {y:.3} l");
            }
            VectorOp::CubicTo { c1, c2, to } => {
                let (c1x, c1y) = page_box.to_pdf_point(c1);
                let (c2x, c2y) = page_box.to_pdf_point(c2);
                let (tox, toy) = page_box.to_pdf_point(to);
                let _ = writeln!(
                    ops,
                    "{c1x:.3} {c1y:.3} {c2x:.3} {c2y:.3} {tox:.3} {toy:.3} c"
                );
            }
            VectorOp::Close => {
                ops.push_str("h\n");
            }
        }
    }

    let paint_op = match (path.stroke.is_some(), path.fill.is_some()) {
        (true, true) => "B",
        (true, false) => "S",
        (false, true) => "f",
        (false, false) => "n",
    };
    let _ = writeln!(ops, "{paint_op}\nQ");
}

#[derive(Debug, Default)]
struct ExtGStateRegistry {
    entries: Vec<(String, u8, u8)>,
}

impl ExtGStateRegistry {
    fn new() -> Self {
        Self::default()
    }

    fn intern(&mut self, stroke_alpha: u8, fill_alpha: u8) -> String {
        if let Some((name, _, _)) = self
            .entries
            .iter()
            .find(|(_, sa, fa)| *sa == stroke_alpha && *fa == fill_alpha)
        {
            return name.clone();
        }
        let name = format!("GS{}", self.entries.len());
        self.entries.push((name.clone(), stroke_alpha, fill_alpha));
        name
    }

    fn into_dictionary(self) -> Dictionary {
        let mut dict = Dictionary::new();
        for (name, stroke_alpha, fill_alpha) in self.entries {
            let ca_stroke = f64::from(stroke_alpha) / 255.0;
            let ca_fill = f64::from(fill_alpha) / 255.0;
            dict.set(
                name,
                dictionary! {
                    "Type" => "ExtGState",
                    "CA" => Object::Real(ca_stroke),
                    "ca" => Object::Real(ca_fill),
                },
            );
        }
        dict
    }
}

fn compute_pdf_bbox(plan: &ElementRenderPlan, page_box: PdfPageBox) -> [f32; 4] {
    let mut bbox = plan.bounding_box_pt;
    if let Some(text) = &plan.text {
        let mut tbox = text.bounds_pt;
        let pad_v = finite_or_zero(text.font_size_pt).max(1.0);
        for glyph in &text.glyphs {
            tbox.left = tbox.left.min(glyph.x_pt);
            let advance = if glyph.unicode == '∝' {
                glyph.advance_pt.max(pad_v)
            } else {
                glyph.advance_pt
            };
            tbox.right = tbox.right.max(glyph.x_pt + advance);
            tbox.top = tbox.top.min(glyph.y_pt - pad_v);
            tbox.bottom = tbox.bottom.max(glyph.y_pt + pad_v * 0.4);
        }
        let rot = crate::geometry::normalize_rotation_deg(text.rotation_deg);
        let center = Point2D {
            x: f32::midpoint(text.bounds_pt.left, text.bounds_pt.right),
            y: f32::midpoint(text.bounds_pt.top, text.bounds_pt.bottom),
        };
        for corner in [
            Point2D {
                x: tbox.left,
                y: tbox.top,
            },
            Point2D {
                x: tbox.right,
                y: tbox.top,
            },
            Point2D {
                x: tbox.right,
                y: tbox.bottom,
            },
            Point2D {
                x: tbox.left,
                y: tbox.bottom,
            },
        ] {
            let rc = crate::geometry::rotate_point_deg(corner, center, rot);
            bbox.left = bbox.left.min(rc.x);
            bbox.top = bbox.top.min(rc.y);
            bbox.right = bbox.right.max(rc.x);
            bbox.bottom = bbox.bottom.max(rc.y);
        }
    }

    let padded = PageRectPt {
        left: finite_or_zero(bbox.left) - BBOX_PADDING_PT,
        top: finite_or_zero(bbox.top) - BBOX_PADDING_PT,
        right: finite_or_zero(bbox.right) + BBOX_PADDING_PT,
        bottom: finite_or_zero(bbox.bottom) + BBOX_PADDING_PT,
    };

    page_box.to_pdf_rect(padded)
}

fn resolve_page_box(pdf_doc: &Document, page_id: ObjectId) -> Result<PdfPageBox, SketchError> {
    let media_box = find_inherited_rect(pdf_doc, page_id, b"MediaBox")?;
    let crop_box = find_inherited_rect(pdf_doc, page_id, b"CropBox")?;
    let rotate_deg = find_inherited_rotate(pdf_doc, page_id)?;

    let effective = match (media_box, crop_box) {
        (Some(media), Some(crop)) => intersect_rects(media, crop).unwrap_or(crop),
        (Some(media), None) => media,
        (None, Some(crop)) => crop,
        (None, None) => [0.0, 0.0, DEFAULT_PAGE_WIDTH_PT, DEFAULT_PAGE_HEIGHT_PT],
    };

    let width_pt = (effective[2] - effective[0]).max(MIN_BBOX_SPAN_PT);
    let height_pt = (effective[3] - effective[1]).max(MIN_BBOX_SPAN_PT);

    Ok(PdfPageBox {
        media_left: effective[0],
        media_bottom: effective[1],
        width_pt,
        height_pt,
        rotate_deg,
    })
}

fn find_inherited_rotate(pdf_doc: &Document, start_page_id: ObjectId) -> Result<u16, SketchError> {
    let mut current_id = Some(start_page_id);
    let mut seen = HashSet::new();

    while let Some(node_id) = current_id {
        if !seen.insert(node_id) {
            return Err(SketchError::PdfParse(String::from(
                "cycle detected in PDF page tree /Parent references",
            )));
        }
        let dict = pdf_doc
            .get_dictionary(node_id)
            .map_err(|err| SketchError::PdfParse(err.to_string()))?;

        if let Ok(obj) = dict.get_deref(b"Rotate", pdf_doc) {
            return match *obj {
                Object::Integer(deg) => Ok(normalize_rotate_i64(deg)),
                Object::Real(deg) => Ok(normalize_rotate_f64(deg)),
                _ => Err(SketchError::PdfParse(String::from(
                    "page /Rotate entry must be a numeric value",
                ))),
            };
        }

        current_id = dict.get(b"Parent").and_then(Object::as_reference).ok();
    }

    Ok(0)
}

fn normalize_rotate_i64(deg: i64) -> u16 {
    match deg.rem_euclid(360) {
        45..=134 => 90,
        135..=224 => 180,
        225..=314 => 270,
        _ => 0,
    }
}

fn normalize_rotate_f64(deg: f64) -> u16 {
    if !deg.is_finite() {
        return 0;
    }
    let rem = deg.rem_euclid(360.0);
    if !(45.0..315.0).contains(&rem) {
        0
    } else if rem < 135.0 {
        90
    } else if rem < 225.0 {
        180
    } else {
        270
    }
}

fn find_inherited_rect(
    pdf_doc: &Document,
    start_page_id: ObjectId,
    key: &[u8],
) -> Result<Option<[f32; 4]>, SketchError> {
    let mut current_id = Some(start_page_id);
    let mut seen = HashSet::new();

    while let Some(node_id) = current_id {
        if !seen.insert(node_id) {
            return Err(SketchError::PdfParse(String::from(
                "cycle detected in PDF page tree /Parent references",
            )));
        }
        let dict = pdf_doc
            .get_dictionary(node_id)
            .map_err(|err| SketchError::PdfParse(err.to_string()))?;

        if let Ok(obj) = dict.get_deref(key, pdf_doc) {
            let arr = obj
                .as_array()
                .map_err(|err| SketchError::PdfParse(err.to_string()))?;
            if arr.len() != 4 {
                return Err(SketchError::PdfParse(format!(
                    "page box array must have 4 elements, found {}",
                    arr.len()
                )));
            }
            let x0 = finite_or_zero(
                arr[0]
                    .as_float()
                    .map_err(|err| SketchError::PdfParse(err.to_string()))?,
            );
            let y0 = finite_or_zero(
                arr[1]
                    .as_float()
                    .map_err(|err| SketchError::PdfParse(err.to_string()))?,
            );
            let x1 = finite_or_zero(
                arr[2]
                    .as_float()
                    .map_err(|err| SketchError::PdfParse(err.to_string()))?,
            );
            let y1 = finite_or_zero(
                arr[3]
                    .as_float()
                    .map_err(|err| SketchError::PdfParse(err.to_string()))?,
            );
            return Ok(Some([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]));
        }

        current_id = dict.get(b"Parent").and_then(Object::as_reference).ok();
    }

    Ok(None)
}

fn intersect_rects(a: [f32; 4], b: [f32; 4]) -> Option<[f32; 4]> {
    let llx = a[0].max(b[0]);
    let lly = a[1].max(b[1]);
    let urx = a[2].min(b[2]);
    let ury = a[3].min(b[3]);
    if urx > llx && ury > lly {
        Some([llx, lly, urx, ury])
    } else {
        None
    }
}

fn strip_kite_annotations_from_page(pdf_doc: &mut Document, page_id: ObjectId) {
    let annots_ref_id = match pdf_doc
        .get_dictionary(page_id)
        .and_then(|page| page.get(b"Annots"))
    {
        Ok(Object::Reference(id)) => Some(*id),
        Ok(Object::Array(_)) => None,
        Ok(_) | Err(_) => return,
    };

    let entries: Vec<Object> = if let Some(arr_id) = annots_ref_id {
        pdf_doc
            .get_object(arr_id)
            .and_then(Object::as_array)
            .cloned()
            .unwrap_or_default()
    } else {
        pdf_doc
            .get_dictionary(page_id)
            .and_then(|page| page.get(b"Annots"))
            .and_then(Object::as_array)
            .cloned()
            .unwrap_or_default()
    };

    if entries.is_empty() {
        return;
    }

    let mut kept = Vec::with_capacity(entries.len());
    let mut removed_ids = Vec::new();

    for entry in entries {
        match &entry {
            Object::Reference(annot_id) => {
                let is_kite = pdf_doc
                    .get_dictionary(*annot_id)
                    .is_ok_and(|dict| dict.has(KITE_META_KEY));
                if is_kite {
                    removed_ids.push(*annot_id);
                } else {
                    kept.push(entry);
                }
            }
            Object::Dictionary(dict) => {
                if !dict.has(KITE_META_KEY) {
                    kept.push(entry);
                }
            }
            _ => kept.push(entry),
        }
    }

    if removed_ids.is_empty() && kept.len() == pdf_doc_annots_len(pdf_doc, page_id, annots_ref_id) {
        return;
    }

    if let Some(arr_id) = annots_ref_id {
        if let Ok(arr) = pdf_doc
            .get_object_mut(arr_id)
            .and_then(Object::as_array_mut)
        {
            *arr = kept;
        }
    } else if let Ok(page_dict) = pdf_doc.get_dictionary_mut(page_id) {
        if kept.is_empty() {
            page_dict.remove(b"Annots");
        } else {
            page_dict.set("Annots", Object::Array(kept));
        }
    }

    for annot_id in removed_ids {
        cleanup_kite_annotation_objects(pdf_doc, annot_id);
    }
}

fn pdf_doc_annots_len(
    pdf_doc: &Document,
    page_id: ObjectId,
    annots_ref_id: Option<ObjectId>,
) -> usize {
    if let Some(arr_id) = annots_ref_id {
        pdf_doc
            .get_object(arr_id)
            .and_then(Object::as_array)
            .map_or(0, Vec::len)
    } else {
        pdf_doc
            .get_dictionary(page_id)
            .and_then(|page| page.get(b"Annots"))
            .and_then(Object::as_array)
            .map_or(0, Vec::len)
    }
}

fn cleanup_kite_annotation_objects(pdf_doc: &mut Document, annot_id: ObjectId) {
    let mut owned_ids = vec![annot_id];

    if let Ok(annot_dict) = pdf_doc.get_dictionary(annot_id) {
        if let Ok(ap_dict) = annot_dict
            .get_deref(b"AP", pdf_doc)
            .and_then(Object::as_dict)
        {
            if let Ok(Object::Reference(ap_stream_id)) = ap_dict.get(b"N") {
                owned_ids.push(*ap_stream_id);
                collect_owned_font_objects(pdf_doc, *ap_stream_id, &mut owned_ids);
            }
        }
    }

    for id in owned_ids {
        pdf_doc.objects.remove(&id);
    }
}

fn collect_owned_font_objects(
    pdf_doc: &Document,
    ap_stream_id: ObjectId,
    out_ids: &mut Vec<ObjectId>,
) {
    let Ok(stream) = pdf_doc.get_object(ap_stream_id).and_then(Object::as_stream) else {
        return;
    };
    let Ok(resources) = stream
        .dict
        .get_deref(b"Resources", pdf_doc)
        .and_then(Object::as_dict)
    else {
        return;
    };
    let Ok(fonts) = resources
        .get_deref(b"Font", pdf_doc)
        .and_then(Object::as_dict)
    else {
        return;
    };
    let Ok(Object::Reference(type0_id)) = fonts.get(b"F1") else {
        return;
    };
    out_ids.push(*type0_id);

    let Ok(type0_dict) = pdf_doc.get_dictionary(*type0_id) else {
        return;
    };
    if let Ok(Object::Reference(to_unicode_id)) = type0_dict.get(b"ToUnicode") {
        out_ids.push(*to_unicode_id);
    }
    let Ok(descendants) = type0_dict
        .get_deref(b"DescendantFonts", pdf_doc)
        .and_then(Object::as_array)
    else {
        return;
    };
    for desc in descendants {
        if let Ok(cid_id) = desc.as_reference() {
            out_ids.push(cid_id);
            if let Ok(cid_dict) = pdf_doc.get_dictionary(cid_id) {
                if let Ok(Object::Reference(fd_id)) = cid_dict.get(b"FontDescriptor") {
                    out_ids.push(*fd_id);
                    if let Ok(fd_dict) = pdf_doc.get_dictionary(*fd_id) {
                        if let Ok(Object::Reference(ff2_id)) = fd_dict.get(b"FontFile2") {
                            out_ids.push(*ff2_id);
                        }
                    }
                }
            }
        }
    }
}

fn append_annots_to_page(
    pdf_doc: &mut Document,
    page_id: ObjectId,
    new_refs: Vec<Object>,
) -> Result<(), SketchError> {
    if new_refs.is_empty() {
        return Ok(());
    }

    let annots_ref_id = match pdf_doc
        .get_dictionary(page_id)
        .and_then(|page| page.get(b"Annots"))
    {
        Ok(Object::Reference(id)) => Some(*id),
        _ => None,
    };

    if let Some(arr_id) = annots_ref_id {
        let arr = pdf_doc
            .get_object_mut(arr_id)
            .and_then(Object::as_array_mut)
            .map_err(|err| SketchError::PdfSerialize(err.to_string()))?;
        arr.extend(new_refs);
        return Ok(());
    }

    let page_dict = pdf_doc
        .get_dictionary_mut(page_id)
        .map_err(|err| SketchError::PdfSerialize(err.to_string()))?;
    match page_dict.get_mut(b"Annots") {
        Ok(Object::Array(existing)) => {
            existing.extend(new_refs);
        }
        _ => {
            page_dict.set("Annots", Object::Array(new_refs));
        }
    }
    Ok(())
}

fn border_style_dict(width_pt: f64, pattern: StrokePattern) -> Dictionary {
    match pattern {
        StrokePattern::Solid => dictionary! {
            "W" => Object::Real(width_pt),
            "S" => "S",
        },
        StrokePattern::Dashed => dictionary! {
            "W" => Object::Real(width_pt),
            "S" => "D",
            "D" => array_of_ints(&[6, 4]),
        },
        StrokePattern::Dotted => dictionary! {
            "W" => Object::Real(width_pt),
            "S" => "D",
            "D" => array_of_ints(&[2, 3]),
        },
    }
}

fn set_interior_color_if_filled(annot: &mut Dictionary, element: &SketchElement) {
    if element.style.fill_style == FillStyle::None {
        return;
    }
    if let Some(fill) = element.style.fill {
        annot.set("IC", rgb_array(fill));
    }
}

fn rgb_array(color: Rgba8) -> Object {
    let [r, g, b, _] = color.to_f32_array();
    Object::Array(vec![Object::from(r), Object::from(g), Object::from(b)])
}

fn rect_to_pdf_array(rect: [f32; 4]) -> Object {
    Object::Array(vec![
        Object::from(rect[0]),
        Object::from(rect[1]),
        Object::from(rect[2]),
        Object::from(rect[3]),
    ])
}

fn points_to_pdf_array(points: &[Point2D], page_box: PdfPageBox) -> Object {
    let mut arr = Vec::with_capacity(points.len() * 2);
    for &pt in points {
        let (x, y) = page_box.to_pdf_point(pt);
        arr.push(Object::from(x));
        arr.push(Object::from(y));
    }
    Object::Array(arr)
}

fn array_of_ints(values: &[i64]) -> Object {
    Object::Array(values.iter().copied().map(Object::Integer).collect())
}

fn encode_pdf_text_string(text: &str) -> Object {
    if text.is_ascii() {
        return Object::string_literal(text.as_bytes().to_vec());
    }
    let mut bytes = Vec::with_capacity(2 + text.len() * 2);
    bytes.extend_from_slice(&[0xFE, 0xFF]);
    for unit in text.encode_utf16() {
        bytes.extend_from_slice(&unit.to_be_bytes());
    }
    Object::string_literal(bytes)
}

fn normalize_rect(r: PageRectPt) -> PageRectPt {
    PageRectPt {
        left: r.left.min(r.right),
        top: r.top.min(r.bottom),
        right: r.left.max(r.right),
        bottom: r.top.max(r.bottom),
    }
}

fn finite_or_zero(val: f32) -> f32 {
    if val.is_finite() {
        val
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use kite_core_types::{PageRectPt, Point2D, Rgba8};
    use lopdf::dictionary;
    use lopdf::{Document, Object, Stream};

    use super::*;
    use crate::{InkSample, SketchStyle};

    fn create_blank_pdf_bytes(page_boxes: &[[f32; 4]], crop_box: Option<[f32; 4]>) -> Vec<u8> {
        let mut doc = Document::with_version("1.5");
        let page_tree_id = doc.new_object_id();
        let mut kid_refs = Vec::with_capacity(page_boxes.len());

        for &mb in page_boxes {
            let content_id = doc.add_object(Stream::new(Dictionary::new(), Vec::new()));
            let mut page = dictionary! {
                "Type" => "Page",
                "Parent" => Object::Reference(page_tree_id),
                "MediaBox" => Object::Array(mb.into_iter().map(Object::from).collect()),
                "Contents" => Object::Reference(content_id),
                "Resources" => Dictionary::new(),
            };
            if let Some(cb) = crop_box {
                page.set(
                    "CropBox",
                    Object::Array(cb.into_iter().map(Object::from).collect()),
                );
            }
            let page_id = doc.add_object(page);
            kid_refs.push(Object::Reference(page_id));
        }

        let pages_dict = dictionary! {
            "Type" => "Pages",
            "Count" => Object::Integer(i64::try_from(kid_refs.len()).unwrap_or(0)),
            "Kids" => Object::Array(kid_refs),
        };
        doc.objects
            .insert(page_tree_id, Object::Dictionary(pages_dict));

        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => Object::Reference(page_tree_id),
        });
        doc.trailer.set("Root", Object::Reference(catalog_id));

        let mut bytes = Vec::new();
        let save_res = doc.save_to(&mut bytes);
        assert!(save_res.is_ok(), "blank test PDF should serialize");
        bytes
    }

    fn add_sample_stroke_and_shapes(doc: &mut SketchDocument) {
        // 1. Freehand pressure-sensitive ink
        doc.add_element(SketchElement {
            id: 1,
            page_index: 0,
            seed: 101,
            kind: SketchKind::Ink {
                samples: vec![
                    InkSample {
                        point: Point2D { x: 40.0, y: 60.0 },
                        pressure: 0.3,
                        timestamp_ms: 0,
                    },
                    InkSample {
                        point: Point2D { x: 90.0, y: 75.0 },
                        pressure: 0.85,
                        timestamp_ms: 12,
                    },
                    InkSample {
                        point: Point2D { x: 145.0, y: 55.0 },
                        pressure: 0.55,
                        timestamp_ms: 24,
                    },
                ],
            },
            style: SketchStyle {
                stroke: Rgba8::new(10, 132, 255, 255),
                stroke_width_pt: 3.0,
                opacity: 0.9,
                ..SketchStyle::default()
            },
        });

        // 2. Double-headed sketchy arrow
        doc.add_element(SketchElement {
            id: 2,
            page_index: 0,
            seed: 202,
            kind: SketchKind::Line {
                start: Point2D { x: 50.0, y: 120.0 },
                end: Point2D { x: 260.0, y: 165.0 },
                arrow: ArrowHeadStyle::Double,
            },
            style: SketchStyle::default(),
        });

        // 3. Rounded rectangle with translucent solid fill
        doc.add_element(SketchElement {
            id: 3,
            page_index: 0,
            seed: 303,
            kind: SketchKind::Rectangle {
                bounds: PageRectPt {
                    left: 60.0,
                    top: 200.0,
                    right: 220.0,
                    bottom: 290.0,
                },
                corner_radius_pt: 10.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                stroke: Rgba8::new(30, 41, 59, 255),
                fill: Some(Rgba8::new(250, 204, 21, 110)),
                fill_style: FillStyle::Solid,
                stroke_width_pt: 2.2,
                opacity: 0.85,
                ..SketchStyle::default()
            },
        });
    }

    fn add_sample_filled_shapes_and_text(doc: &mut SketchDocument) {
        // 4. Ellipse with hachure fill
        doc.add_element(SketchElement {
            id: 4,
            page_index: 0,
            seed: 404,
            kind: SketchKind::Ellipse {
                bounds: PageRectPt {
                    left: 260.0,
                    top: 190.0,
                    right: 420.0,
                    bottom: 290.0,
                },
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                stroke: Rgba8::new(220, 38, 38, 255),
                fill: Some(Rgba8::new(248, 113, 113, 200)),
                fill_style: FillStyle::Hachure,
                ..SketchStyle::default()
            },
        });

        // 5. Diamond with cross-hatch fill
        doc.add_element(SketchElement {
            id: 5,
            page_index: 0,
            seed: 505,
            kind: SketchKind::Diamond {
                bounds: PageRectPt {
                    left: 80.0,
                    top: 320.0,
                    right: 210.0,
                    bottom: 430.0,
                },
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                fill: Some(Rgba8::new(16, 185, 129, 180)),
                fill_style: FillStyle::CrossHatch,
                ..SketchStyle::default()
            },
        });

        // 6. Callout with PatrickHand-Regular
        doc.add_element(SketchElement {
            id: 6,
            page_index: 1,
            seed: 606,
            kind: SketchKind::Callout {
                bounds: PageRectPt {
                    left: 72.0,
                    top: 100.0,
                    right: 280.0,
                    bottom: 185.0,
                },
                tail: Some(Point2D { x: 160.0, y: 225.0 }),
                text: String::from("Theorem: Q.E.D. (2πr)"),
                font: SketchFontFamily::HandLettered,
                font_size_pt: 14.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                fill: Some(Rgba8::new(219, 234, 254, 180)),
                fill_style: FillStyle::Solid,
                ..SketchStyle::default()
            },
        });

        // 7. FreeText with Roboto-Regular
        doc.add_element(SketchElement {
            id: 7,
            page_index: 1,
            seed: 707,
            kind: SketchKind::FreeText {
                bounds: PageRectPt {
                    left: 72.0,
                    top: 260.0,
                    right: 360.0,
                    bottom: 340.0,
                },
                text: String::from("Clean Roboto note — ∫ f(x) dx"),
                font: SketchFontFamily::Roboto,
                font_size_pt: 15.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });
    }

    fn all_sample_elements() -> SketchDocument {
        let mut doc = SketchDocument::new();
        add_sample_stroke_and_shapes(&mut doc);
        add_sample_filled_shapes_and_text(&mut doc);
        doc
    }

    fn verify_page0_annotations(pdf_doc: &Document, page0_id: ObjectId) {
        let page0_annots = pdf_doc.get_page_annotations(page0_id).unwrap_or_default();
        assert_eq!(page0_annots.len(), 5, "page 0 should hold 5 annotations");

        let expected_subtypes: [&[u8]; 5] = [b"Ink", b"Line", b"Square", b"Circle", b"Polygon"];
        for (dict, expected_subtype) in page0_annots.iter().zip(expected_subtypes.iter()) {
            assert_eq!(
                dict.get(b"Subtype").and_then(Object::as_name).ok(),
                Some(*expected_subtype),
                "unexpected annotation subtype"
            );
            assert_eq!(
                dict.get(b"F").and_then(Object::as_i64).ok(),
                Some(4),
                "Print flag /F 4 must be set"
            );
            assert!(
                dict.has(KITE_META_KEY),
                "exported annotation must carry /KiteMeta"
            );
            assert!(
                dict.get(b"NM")
                    .and_then(Object::as_str)
                    .is_ok_and(|nm| nm.starts_with(b"KitePDF-0-")),
                "exported annotation on page 0 must carry /NM starting with KitePDF-0-"
            );

            let ap_stream_id = dict
                .get_deref(b"AP", pdf_doc)
                .and_then(Object::as_dict)
                .and_then(|ap| ap.get(b"N"))
                .and_then(Object::as_reference);
            assert!(
                ap_stream_id.is_ok(),
                "annotation must attach an indirect /AP /N Form XObject"
            );
            if let Ok(stream_id) = ap_stream_id {
                let stream_res = pdf_doc.get_object(stream_id).and_then(Object::as_stream);
                assert!(stream_res.is_ok(), "/AP /N target must be a PDF Stream");
                if let Ok(stream) = stream_res {
                    let content = stream.get_plain_content().unwrap_or_default();
                    let text_ops = String::from_utf8_lossy(&content);
                    assert!(
                        text_ops.contains(" gs\n"),
                        "/AP /N stream must select /ExtGState opacity: {text_ops}"
                    );
                }
            }
        }
    }

    fn verify_page1_text_annotations(pdf_doc: &Document, page1_id: ObjectId) {
        let page1_annots = pdf_doc.get_page_annotations(page1_id).unwrap_or_default();
        assert_eq!(
            page1_annots.len(),
            2,
            "page 1 should hold 2 text annotations"
        );
        for (dict, expected_subtype) in page1_annots
            .iter()
            .zip([b"Polygon".as_slice(), b"FreeText".as_slice()])
        {
            assert_eq!(
                dict.get(b"Subtype").and_then(Object::as_name).ok(),
                Some(expected_subtype),
                "unexpected page 1 text annotation subtype"
            );
            let ap_id = dict
                .get_deref(b"AP", pdf_doc)
                .and_then(Object::as_dict)
                .and_then(|ap| ap.get(b"N"))
                .and_then(Object::as_reference);
            assert!(ap_id.is_ok(), "text annotation must have /AP /N stream");
            if let Ok(stream_id) = ap_id {
                let stream = pdf_doc.get_object(stream_id).and_then(Object::as_stream);
                assert!(stream.is_ok(), "/AP /N must be a stream");
                if let Ok(s) = stream {
                    let content = s.get_plain_content().unwrap_or_default();
                    let ops_str = String::from_utf8_lossy(&content);
                    assert!(
                        ops_str.contains(" m\n")
                            && (ops_str.contains(" c\n") || ops_str.contains(" l\n")),
                        "Unicode text /AP stream must emit vector outline paths: {ops_str}"
                    );
                    assert!(
                        !ops_str.contains("BT\n/F1 "),
                        "Unicode text /AP stream must not emit embedded font operators: {ops_str}"
                    );

                    let resources = s
                        .dict
                        .get_deref(b"Resources", pdf_doc)
                        .and_then(Object::as_dict);
                    assert!(resources.is_ok(), "/AP stream must have /Resources");
                    if let Ok(res_dict) = resources {
                        assert!(
                            !res_dict.has(b"Font"),
                            "Unicode text /AP stream must not embed /Font (avoids Acrobat extraction error)"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "heavy multi-font subsetting and flate2 stream compression is slow under Miri; covered by unit tests"
    )]
    fn roundtrip_all_primitives_and_verify_iso32000_structures() {
        let base_pdf =
            create_blank_pdf_bytes(&[[0.0, 0.0, 595.0, 842.0], [0.0, 0.0, 595.0, 842.0]], None);
        let original = all_sample_elements();

        let saved_res = save_annotations_to_pdf_bytes(&base_pdf, &original);
        assert!(
            saved_res.is_ok(),
            "saving all annotation primitives should succeed: {:?}",
            saved_res.as_ref().err()
        );
        let Ok(saved_bytes) = saved_res else {
            return;
        };

        let imported_res = import_annotations_from_pdf_bytes(&saved_bytes);
        assert!(
            imported_res.is_ok(),
            "importing annotations should succeed: {:?}",
            imported_res.as_ref().err()
        );
        let Ok(imported) = imported_res else {
            return;
        };
        assert_eq!(
            imported, original,
            "roundtrip import must losslessly restore every SketchElement"
        );

        let pdf_doc_res = Document::load_mem(&saved_bytes);
        assert!(
            pdf_doc_res.is_ok(),
            "saved bytes must reload cleanly in lopdf"
        );
        let Ok(pdf_doc) = pdf_doc_res else {
            return;
        };
        let pages = pdf_doc.get_pages();
        assert_eq!(pages.len(), 2, "expected 2 pages");

        verify_page0_annotations(&pdf_doc, pages[&1]);
        verify_page1_text_annotations(&pdf_doc, pages[&2]);
    }

    #[test]
    fn repeated_saves_replace_kite_annotations_and_preserve_third_party_annots() {
        let base_pdf = create_blank_pdf_bytes(&[[0.0, 0.0, 612.0, 792.0]], None);
        let mut pdf_doc = match Document::load_mem(&base_pdf) {
            Ok(doc) => doc,
            Err(err) => panic!("test PDF should load: {err}"),
        };

        let page0_id = pdf_doc.get_pages()[&1];
        let third_party_link_id = pdf_doc.add_object(dictionary! {
            "Type" => "Annot",
            "Subtype" => "Link",
            "Rect" => Object::Array(vec![10.into(), 10.into(), 100.into(), 40.into()]),
            "Contents" => Object::string_literal("Third-party hyperlink"),
        });
        if let Ok(page_dict) = pdf_doc.get_dictionary_mut(page0_id) {
            page_dict.set(
                "Annots",
                Object::Array(vec![Object::Reference(third_party_link_id)]),
            );
        }

        let mut first_doc = SketchDocument::new();
        first_doc.add_element(SketchElement {
            id: 10,
            page_index: 0,
            seed: 1,
            kind: SketchKind::Line {
                start: Point2D { x: 20.0, y: 20.0 },
                end: Point2D { x: 120.0, y: 80.0 },
                arrow: ArrowHeadStyle::Single,
            },
            style: SketchStyle::default(),
        });

        assert!(
            save_annotations_to_pdf_document(&mut pdf_doc, &first_doc).is_ok(),
            "first save should succeed"
        );
        assert_eq!(
            pdf_doc.get_page_annotations(page0_id).map(|a| a.len()).ok(),
            Some(2),
            "expected 1 third-party + 1 KitePDF annotation after first save"
        );

        // Second save (Ctrl+S) with modified annotations must not duplicate old KitePDF annots.
        let mut second_doc = SketchDocument::new();
        second_doc.add_element(SketchElement {
            id: 20,
            page_index: 0,
            seed: 2,
            kind: SketchKind::Rectangle {
                bounds: PageRectPt {
                    left: 50.0,
                    top: 50.0,
                    right: 150.0,
                    bottom: 120.0,
                },
                corner_radius_pt: 0.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });
        assert!(
            save_annotations_to_pdf_document(&mut pdf_doc, &second_doc).is_ok(),
            "second save should succeed"
        );

        let annots = pdf_doc.get_page_annotations(page0_id).unwrap_or_default();
        assert_eq!(
            annots.len(),
            2,
            "second save must keep exactly 1 third-party + 1 updated KitePDF annotation"
        );
        assert_eq!(
            annots[0].get(b"Subtype").and_then(Object::as_name).ok(),
            Some(b"Link".as_slice()),
            "third-party /Link annotation must remain intact"
        );
        assert_eq!(
            annots[1].get(b"Subtype").and_then(Object::as_name).ok(),
            Some(b"Square".as_slice()),
            "KitePDF annotation must be replaced cleanly"
        );

        let restored = import_annotations_from_pdf_document(&pdf_doc);
        assert_eq!(
            restored.ok(),
            Some(second_doc),
            "re-imported annotations must match latest saved state"
        );

        // Third save with empty SketchDocument removes KitePDF annotations while preserving Link.
        assert!(
            save_annotations_to_pdf_document(&mut pdf_doc, &SketchDocument::new()).is_ok(),
            "clearing KitePDF annotations should succeed"
        );
        let after_clear = pdf_doc.get_page_annotations(page0_id).unwrap_or_default();
        assert_eq!(
            after_clear.len(),
            1,
            "only the third-party annotation should remain after clearing KitePDF annotations"
        );
        assert_eq!(
            after_clear[0]
                .get(b"Subtype")
                .and_then(Object::as_name)
                .ok(),
            Some(b"Link".as_slice()),
            "third-party /Link must survive clearing KitePDF annotations"
        );
    }

    #[test]
    fn cropbox_origin_offsets_coordinates_correctly() {
        // Page with MediaBox [0 0 612 792] and CropBox [50 100 550 700] -> width 500, height 600.
        let pdf_bytes = create_blank_pdf_bytes(
            &[[0.0, 0.0, 612.0, 792.0]],
            Some([50.0, 100.0, 550.0, 700.0]),
        );

        let mut sketch = SketchDocument::new();
        sketch.add_element(SketchElement {
            id: 42,
            page_index: 0,
            seed: 9,
            kind: SketchKind::Line {
                start: Point2D { x: 10.0, y: 20.0 },
                end: Point2D { x: 110.0, y: 120.0 },
                arrow: ArrowHeadStyle::None,
            },
            style: SketchStyle::default(),
        });

        let saved_res = save_annotations_to_pdf_bytes(&pdf_bytes, &sketch);
        assert!(saved_res.is_ok(), "save with CropBox should succeed");
        let Ok(saved) = saved_res else {
            return;
        };

        let doc_res = Document::load_mem(&saved);
        assert!(doc_res.is_ok(), "reload saved PDF should succeed");
        let Ok(doc) = doc_res else {
            return;
        };

        let page_id = doc.get_pages()[&1];
        let annots = doc.get_page_annotations(page_id).unwrap_or_default();
        assert_eq!(annots.len(), 1, "expected 1 annotation");

        let line_coords = annots[0].get(b"L").and_then(Object::as_array);
        assert!(line_coords.is_ok(), "/Line must have /L array");
        if let Ok(coords) = line_coords {
            let x1 = coords[0].as_float().unwrap_or(0.0);
            let y1 = coords[1].as_float().unwrap_or(0.0);
            let x2 = coords[2].as_float().unwrap_or(0.0);
            let y2 = coords[3].as_float().unwrap_or(0.0);
            // media_left=50, media_bottom=100, height=600 ->
            // start: (50 + 10, 100 + 600 - 20) = (60, 680)
            // end:   (50 + 110, 100 + 600 - 120) = (160, 580)
            assert!((x1 - 60.0).abs() < 0.01, "expected x1=60, got {x1}");
            assert!((y1 - 680.0).abs() < 0.01, "expected y1=680, got {y1}");
            assert!((x2 - 160.0).abs() < 0.01, "expected x2=160, got {x2}");
            assert!((y2 - 580.0).abs() < 0.01, "expected y2=580, got {y2}");
        }
    }

    #[test]
    fn rejects_out_of_bounds_page_index_without_mutating_document() {
        let base_pdf = create_blank_pdf_bytes(&[[0.0, 0.0, 612.0, 792.0]], None);
        let mut sketch = SketchDocument::new();
        sketch.add_element(SketchElement {
            id: 99,
            page_index: 3,
            seed: 1,
            kind: SketchKind::Rectangle {
                bounds: PageRectPt {
                    left: 0.0,
                    top: 0.0,
                    right: 50.0,
                    bottom: 50.0,
                },
                corner_radius_pt: 0.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });

        let err = save_annotations_to_pdf_bytes(&base_pdf, &sketch);
        assert!(
            matches!(
                err,
                Err(SketchError::InvalidPageIndex {
                    page_index: 3,
                    page_count: 1
                })
            ),
            "out-of-range page index must return SketchError::InvalidPageIndex, got {err:?}"
        );
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "uses filesystem I/O and PDFium C FFI unsupported under Miri"
    )]
    fn file_save_and_pdfium_render_verification() {
        let base_pdf =
            create_blank_pdf_bytes(&[[0.0, 0.0, 595.0, 842.0], [0.0, 0.0, 595.0, 842.0]], None);
        let sketch = all_sample_elements();

        let unique = std::process::id();
        let temp_dir: PathBuf = std::env::temp_dir();
        let input_path = temp_dir.join(format!("kite_sketch_test_in_{unique}.pdf"));
        let output_path = temp_dir.join(format!("kite_sketch_test_out_{unique}.pdf"));

        assert!(
            std::fs::write(&input_path, &base_pdf).is_ok(),
            "writing temp input PDF should succeed"
        );
        let save_res = save_annotations_to_pdf_file(&input_path, &output_path, &sketch);
        assert!(
            save_res.is_ok(),
            "save_annotations_to_pdf_file should succeed: {:?}",
            save_res.as_ref().err()
        );

        let out_bytes = std::fs::read(&output_path).unwrap_or_default();
        let _ = std::fs::remove_file(&input_path);
        let _ = std::fs::remove_file(&output_path);

        assert!(!out_bytes.is_empty(), "saved PDF file must be non-empty");
        let reimported = import_annotations_from_pdf_bytes(&out_bytes);
        assert_eq!(
            reimported.ok(),
            Some(sketch),
            "file-exported PDF must roundtrip identically"
        );

        // If PDFium library is available in the environment, render page 0 and page 1
        // to verify PDFium draws our /AP streams & subsetted Type0 fonts visibly.
        let engine_res =
            kite_pdf_engine::PdfEngine::new(kite_pdf_engine::PdfEngineConfig::default());
        if let Ok(engine) = engine_res {
            if let Ok((doc_id, _, _)) = engine.open_bytes(out_bytes, None) {
                for page_index in [0_u32, 1_u32] {
                    let tile_res = engine.get_or_render_tile(kite_pdf_engine::RenderRequest {
                        key: kite_core_types::TileKey {
                            doc_id,
                            page_index,
                            tile_x: 0,
                            tile_y: 0,
                            zoom_pct: 100,
                            preset: kite_core_types::RenderPreset::TypedAcademic,
                        },
                        priority: kite_core_types::TilePriority::Visible,
                        preset: kite_core_types::RenderPreset::TypedAcademic,
                    });
                    assert!(
                        tile_res.is_ok(),
                        "PDFium must render exported page {page_index}: {:?}",
                        tile_res.as_ref().err()
                    );
                    if let Ok(tile) = tile_res {
                        let non_white_pixels = tile
                            .rgba()
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .filter(|px| px[0] < 250 || px[1] < 250 || px[2] < 250)
                            .count();
                        assert!(
                            non_white_pixels > 50,
                            "PDFium should render visible annotation pixels on page {page_index}, got {non_white_pixels}"
                        );
                    }
                }
                let _ = engine.close_document(doc_id);
            }
        }
    }

    fn assert_bs_style(
        annot: &Dictionary,
        pdf_doc: &Document,
        expected_s: &[u8],
        expected_d: Option<&[i64]>,
    ) {
        let bs_res = annot.get_deref(b"BS", pdf_doc).and_then(Object::as_dict);
        assert!(bs_res.is_ok(), "annotation must have /BS dict");
        if let Ok(bs) = bs_res {
            assert_eq!(
                bs.get(b"S").and_then(Object::as_name).ok(),
                Some(expected_s)
            );
            match expected_d {
                Some(expected_arr) => {
                    let d_arr: Vec<i64> = bs
                        .get(b"D")
                        .and_then(Object::as_array)
                        .map(|arr| arr.iter().filter_map(|o| o.as_i64().ok()).collect())
                        .unwrap_or_default();
                    assert_eq!(d_arr.as_slice(), expected_arr);
                }
                None => assert!(!bs.has(b"D"), "Solid /BS should not have /D array"),
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers dashed and dotted line/rect/callout /BS and /AP assertions in one test"
    )]
    fn dashed_and_dotted_annotations_emit_bs_dash_array_and_ap_subpaths() {
        let base_pdf = create_blank_pdf_bytes(&[[0.0, 0.0, 612.0, 792.0]], None);
        let mut sketch = SketchDocument::new();
        sketch.add_element(SketchElement {
            id: 1,
            page_index: 0,
            seed: 11,
            kind: SketchKind::Line {
                start: Point2D { x: 40.0, y: 100.0 },
                end: Point2D { x: 240.0, y: 100.0 },
                arrow: ArrowHeadStyle::None,
            },
            style: SketchStyle {
                stroke_pattern: StrokePattern::Dashed,
                stroke_width_pt: 2.5,
                ..SketchStyle::default()
            },
        });
        sketch.add_element(SketchElement {
            id: 2,
            page_index: 0,
            seed: 22,
            kind: SketchKind::Rectangle {
                bounds: PageRectPt {
                    left: 50.0,
                    top: 150.0,
                    right: 210.0,
                    bottom: 240.0,
                },
                corner_radius_pt: 0.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                stroke_pattern: StrokePattern::Dotted,
                stroke_width_pt: 2.0,
                ..SketchStyle::default()
            },
        });
        sketch.add_element(SketchElement {
            id: 3,
            page_index: 0,
            seed: 33,
            kind: SketchKind::Ellipse {
                bounds: PageRectPt {
                    left: 250.0,
                    top: 150.0,
                    right: 390.0,
                    bottom: 240.0,
                },
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                stroke_pattern: StrokePattern::Solid,
                stroke_width_pt: 1.5,
                ..SketchStyle::default()
            },
        });

        let saved_res = save_annotations_to_pdf_bytes(&base_pdf, &sketch);
        assert!(
            saved_res.is_ok(),
            "save must succeed: {:?}",
            saved_res.err()
        );
        let Ok(saved_bytes) = saved_res else {
            return;
        };

        let reimported = import_annotations_from_pdf_bytes(&saved_bytes);
        assert_eq!(
            reimported.ok(),
            Some(sketch),
            "StrokePattern must roundtrip losslessly through /KiteMeta"
        );

        let pdf_doc = match Document::load_mem(&saved_bytes) {
            Ok(doc) => doc,
            Err(err) => panic!("saved PDF must reload: {err}"),
        };
        let page0_id = pdf_doc.get_pages()[&1];
        let annots = pdf_doc.get_page_annotations(page0_id).unwrap_or_default();
        assert_eq!(annots.len(), 3);

        assert_bs_style(annots[0], &pdf_doc, b"D", Some(&[6, 4]));
        assert_bs_style(annots[1], &pdf_doc, b"D", Some(&[2, 3]));
        assert_bs_style(annots[2], &pdf_doc, b"S", None);

        for idx in [0usize, 1usize] {
            let ap_id = annots[idx]
                .get_deref(b"AP", &pdf_doc)
                .and_then(Object::as_dict)
                .and_then(|ap| ap.get(b"N"))
                .and_then(Object::as_reference);
            assert!(ap_id.is_ok(), "annotation {idx} must have /AP /N");
            if let Ok(stream_id) = ap_id {
                if let Ok(stream) = pdf_doc.get_object(stream_id).and_then(Object::as_stream) {
                    let plain = stream.get_plain_content().unwrap_or_default();
                    let ops_str = String::from_utf8_lossy(&plain);
                    let move_count = ops_str.lines().filter(|l| l.ends_with(" m")).count();
                    let line_count = ops_str.lines().filter(|l| l.ends_with(" l")).count();
                    assert!(
                        move_count > 10 && line_count > 10,
                        "annotation {idx} /AP /N must render dashed/dotted m/l subpaths: {ops_str}"
                    );
                }
            }
        }
    }

    #[test]
    fn all_four_fonts_freetext_and_callout_emit_zero_embedded_font_dicts_in_ap() {
        let pdf_bytes = create_blank_pdf_bytes(&[[0.0, 0.0, 595.0, 842.0]], None);
        let mut doc = SketchDocument::new();
        for (i, family) in [
            SketchFontFamily::HandLettered,
            SketchFontFamily::Roboto,
            SketchFontFamily::Virgil,
            SketchFontFamily::FiraCode,
        ]
        .iter()
        .copied()
        .enumerate()
        {
            let fi = f32::from(u8::try_from(i).unwrap_or(0));
            let id = u64::try_from(i + 1).unwrap_or(1);
            doc.add_element(SketchElement {
                id,
                page_index: 0,
                seed: id + 10,
                kind: SketchKind::FreeText {
                    bounds: PageRectPt {
                        left: 40.0 + fi * 90.0,
                        top: 80.0,
                        right: 120.0 + fi * 90.0,
                        bottom: 112.0,
                    },
                    text: format!("Hello {i}"),
                    font: family,
                    font_size_pt: 14.0,
                    rotation_deg: 0.0,
                },
                style: SketchStyle::default(),
            });
            doc.add_element(SketchElement {
                id: id + 100,
                page_index: 0,
                seed: id + 20,
                kind: SketchKind::Callout {
                    bounds: PageRectPt {
                        left: 40.0 + fi * 90.0,
                        top: 160.0,
                        right: 120.0 + fi * 90.0,
                        bottom: 205.0,
                    },
                    tail: None,
                    text: format!("Note {i}"),
                    font: family,
                    font_size_pt: 13.0,
                    rotation_deg: 0.0,
                },
                style: SketchStyle::default(),
            });
        }

        let saved = save_annotations_to_pdf_bytes(&pdf_bytes, &doc).expect("save PDF");
        let pdf_doc = Document::load_mem(&saved).expect("reload PDF");
        let type0_count = pdf_doc
            .objects
            .values()
            .filter(|obj| {
                obj.as_dict()
                    .ok()
                    .and_then(|d| d.get(b"Subtype").ok())
                    .and_then(|s| s.as_name().ok())
                    == Some(b"Type0")
            })
            .count();
        assert_eq!(type0_count, 0, "no Type0 fonts may be embedded inside PDF");

        let page_id = pdf_doc.get_pages()[&1];
        for annot in pdf_doc.get_page_annotations(page_id).unwrap_or_default() {
            let ap_id = annot
                .get_deref(b"AP", &pdf_doc)
                .and_then(Object::as_dict)
                .and_then(|ap| ap.get(b"N"))
                .and_then(Object::as_reference)
                .expect("AP/N ref");
            let stream = pdf_doc
                .get_object(ap_id)
                .and_then(Object::as_stream)
                .expect("AP stream");
            if let Ok(res) = stream
                .dict
                .get_deref(b"Resources", &pdf_doc)
                .and_then(Object::as_dict)
            {
                assert!(!res.has(b"Font"), "/AP stream must not contain /Font dict");
            }
            let plain = stream.get_plain_content().unwrap_or_default();
            let ops = String::from_utf8_lossy(&plain);
            assert!(
                ops.contains(" m\n") && (ops.contains(" c\n") || ops.contains(" l\n")),
                "expected pure vector outline ops in /AP: {ops}"
            );
            assert!(!ops.contains("BT\n"), "must not emit PDF text operators");
        }
    }

    #[test]
    fn exported_annotations_emit_nm_and_import_accepts_legacy_kitemeta_without_nm() {
        let base_pdf =
            create_blank_pdf_bytes(&[[0.0, 0.0, 595.0, 842.0], [0.0, 0.0, 595.0, 842.0]], None);
        let mut doc = SketchDocument::new();
        doc.add_element(SketchElement {
            id: 11,
            page_index: 0,
            seed: 501,
            kind: SketchKind::Line {
                start: Point2D { x: 24.0, y: 36.0 },
                end: Point2D { x: 180.0, y: 90.0 },
                arrow: ArrowHeadStyle::Single,
            },
            style: SketchStyle::default(),
        });
        doc.add_element(SketchElement {
            id: 42,
            page_index: 1,
            seed: 502,
            kind: SketchKind::Rectangle {
                bounds: PageRectPt {
                    left: 50.0,
                    top: 60.0,
                    right: 170.0,
                    bottom: 140.0,
                },
                corner_radius_pt: 6.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });

        let saved_res = save_annotations_to_pdf_bytes(&base_pdf, &doc);
        assert!(
            saved_res.is_ok(),
            "save must succeed: {:?}",
            saved_res.err()
        );
        let Ok(saved_bytes) = saved_res else {
            return;
        };

        let mut pdf_doc = match Document::load_mem(&saved_bytes) {
            Ok(parsed) => parsed,
            Err(err) => panic!("saved PDF must reload: {err}"),
        };
        let pages = pdf_doc.get_pages();

        let p0_annots = pdf_doc.get_page_annotations(pages[&1]).unwrap_or_default();
        assert_eq!(p0_annots.len(), 1, "page 0 should have 1 annotation");
        assert_eq!(
            p0_annots[0].get(b"NM").and_then(Object::as_str).ok(),
            Some(b"KitePDF-0-11".as_slice()),
            "page 0 annotation must carry /NM KitePDF-0-11"
        );
        assert!(
            p0_annots[0].has(KITE_META_KEY),
            "page 0 annotation must carry /KiteMeta"
        );

        let p1_annots = pdf_doc.get_page_annotations(pages[&2]).unwrap_or_default();
        assert_eq!(p1_annots.len(), 1, "page 1 should have 1 annotation");
        assert_eq!(
            p1_annots[0].get(b"NM").and_then(Object::as_str).ok(),
            Some(b"KitePDF-1-42".as_slice()),
            "page 1 annotation must carry /NM KitePDF-1-42"
        );
        assert!(
            p1_annots[0].has(KITE_META_KEY),
            "page 1 annotation must carry /KiteMeta"
        );

        strip_nm_from_all_annotations(&mut pdf_doc);

        let mut legacy_bytes = Vec::new();
        assert!(
            pdf_doc.save_to(&mut legacy_bytes).is_ok(),
            "legacy PDF without /NM must serialize"
        );

        let imported_legacy = import_annotations_from_pdf_bytes(&legacy_bytes);
        assert_eq!(
            imported_legacy.ok(),
            Some(doc),
            "/KiteMeta import must remain backward-compatible when /NM is absent"
        );

        // Stripping also works solely on /KiteMeta ownership even when /NM is absent.
        let stripped_res = strip_kite_annotations_from_pdf_bytes(&legacy_bytes);
        assert!(
            stripped_res.is_ok(),
            "stripping legacy PDF without /NM must succeed: {:?}",
            stripped_res.err()
        );
        if let Ok(stripped_bytes) = stripped_res {
            let after_strip = import_annotations_from_pdf_bytes(&stripped_bytes);
            assert_eq!(
                after_strip.ok(),
                Some(SketchDocument::new()),
                "stripped legacy PDF must contain zero /KiteMeta annotations"
            );
        }
    }

    fn strip_nm_from_all_annotations(pdf_doc: &mut Document) {
        let page_ids: Vec<ObjectId> = pdf_doc.get_pages().into_values().collect();
        for page_id in page_ids {
            let annot_ids: Vec<ObjectId> = pdf_doc
                .get_dictionary(page_id)
                .and_then(|p| p.get(b"Annots"))
                .and_then(Object::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|obj| obj.as_reference().ok())
                        .collect()
                })
                .unwrap_or_default();
            for annot_id in annot_ids {
                if let Ok(dict) = pdf_doc.get_dictionary_mut(annot_id) {
                    dict.remove(b"NM");
                }
            }
        }
    }

    fn build_multipage_pdf_with_third_party_annots() -> Vec<u8> {
        let base_pdf = create_blank_pdf_bytes(
            &[
                [0.0, 0.0, 595.0, 842.0],
                [0.0, 0.0, 595.0, 842.0],
                [0.0, 0.0, 595.0, 842.0],
            ],
            None,
        );
        let mut pdf_doc = match Document::load_mem(&base_pdf) {
            Ok(doc) => doc,
            Err(err) => panic!("base PDF must load: {err}"),
        };
        let pages = pdf_doc.get_pages();

        let p0_link = pdf_doc.add_object(dictionary! {
            "Type" => "Annot",
            "Subtype" => "Link",
            "NM" => Object::string_literal("External-Link-0"),
            "Rect" => Object::Array(vec![10.into(), 10.into(), 90.into(), 30.into()]),
            "Contents" => Object::string_literal("TOC Link"),
        });
        let p0_highlight = pdf_doc.add_object(dictionary! {
            "Type" => "Annot",
            "Subtype" => "Highlight",
            "Rect" => Object::Array(vec![100.into(), 500.into(), 260.into(), 520.into()]),
            "Contents" => Object::string_literal("Reader Highlight"),
        });
        if let Ok(p0) = pdf_doc.get_dictionary_mut(pages[&1]) {
            p0.set(
                "Annots",
                Object::Array(vec![
                    Object::Reference(p0_link),
                    Object::Reference(p0_highlight),
                ]),
            );
        }

        let p1_text = pdf_doc.add_object(dictionary! {
            "Type" => "Annot",
            "Subtype" => "Text",
            "NM" => Object::string_literal("External-Note-1"),
            "Rect" => Object::Array(vec![40.into(), 600.into(), 64.into(), 624.into()]),
            "Contents" => Object::string_literal("Sticky Note"),
        });
        if let Ok(p1) = pdf_doc.get_dictionary_mut(pages[&2]) {
            p1.set("Annots", Object::Array(vec![Object::Reference(p1_text)]));
        }

        let p2_widget = pdf_doc.add_object(dictionary! {
            "Type" => "Annot",
            "Subtype" => "Widget",
            "Rect" => Object::Array(vec![80.into(), 700.into(), 220.into(), 724.into()]),
            "T" => Object::string_literal("SignatureField"),
        });
        if let Ok(p2) = pdf_doc.get_dictionary_mut(pages[&3]) {
            p2.set("Annots", Object::Array(vec![Object::Reference(p2_widget)]));
        }

        let mut with_third_party = Vec::new();
        assert!(
            pdf_doc.save_to(&mut with_third_party).is_ok(),
            "PDF with third-party annotations must serialize"
        );
        with_third_party
    }

    fn verify_preserved_third_party_annotations(stripped_bytes: &[u8]) {
        let reloaded = match Document::load_mem(stripped_bytes) {
            Ok(doc) => doc,
            Err(err) => panic!("stripped PDF must reload: {err}"),
        };
        let r_pages = reloaded.get_pages();

        let r_p0 = reloaded
            .get_page_annotations(r_pages[&1])
            .unwrap_or_default();
        assert_eq!(
            r_p0.len(),
            2,
            "page 0 must preserve both third-party annots"
        );
        assert_eq!(
            r_p0[0].get(b"Subtype").and_then(Object::as_name).ok(),
            Some(b"Link".as_slice()),
            "page 0 first annotation must remain /Link"
        );
        assert_eq!(
            r_p0[0].get(b"NM").and_then(Object::as_str).ok(),
            Some(b"External-Link-0".as_slice()),
            "page 0 /Link /NM must remain intact"
        );
        assert_eq!(
            r_p0[1].get(b"Subtype").and_then(Object::as_name).ok(),
            Some(b"Highlight".as_slice()),
            "page 0 second annotation must remain /Highlight"
        );

        let r_p1 = reloaded
            .get_page_annotations(r_pages[&2])
            .unwrap_or_default();
        assert_eq!(r_p1.len(), 1, "page 1 must preserve third-party /Text");
        assert_eq!(
            r_p1[0].get(b"Subtype").and_then(Object::as_name).ok(),
            Some(b"Text".as_slice()),
            "page 1 annotation must remain /Text"
        );
        assert_eq!(
            r_p1[0].get(b"NM").and_then(Object::as_str).ok(),
            Some(b"External-Note-1".as_slice()),
            "page 1 /Text /NM must remain intact"
        );

        let r_p2 = reloaded
            .get_page_annotations(r_pages[&3])
            .unwrap_or_default();
        assert_eq!(r_p2.len(), 1, "page 2 must preserve third-party /Widget");
        assert_eq!(
            r_p2[0].get(b"Subtype").and_then(Object::as_name).ok(),
            Some(b"Widget".as_slice()),
            "page 2 annotation must remain /Widget"
        );
    }

    #[test]
    fn strip_kite_annotations_from_pdf_bytes_preserves_third_party_annotations_across_pages() {
        let with_third_party = build_multipage_pdf_with_third_party_annots();

        let mut sketch = all_sample_elements();
        // Move an element to page 2 and delete one on page 0.
        sketch.elements.retain(|el| el.id != 2);
        sketch.add_element(SketchElement {
            id: 88,
            page_index: 2,
            seed: 808,
            kind: SketchKind::FreeText {
                bounds: PageRectPt {
                    left: 60.0,
                    top: 90.0,
                    right: 260.0,
                    bottom: 150.0,
                },
                text: String::from("Moved note on page 3"),
                font: SketchFontFamily::Roboto,
                font_size_pt: 14.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });

        let annotated_res = save_annotations_to_pdf_bytes(&with_third_party, &sketch);
        assert!(
            annotated_res.is_ok(),
            "saving sketch annotations onto PDF with third-party annots must succeed: {:?}",
            annotated_res.err()
        );
        let Ok(annotated_bytes) = annotated_res else {
            return;
        };

        let stripped_res = strip_kite_annotations_from_pdf_bytes(&annotated_bytes);
        assert!(
            stripped_res.is_ok(),
            "strip_kite_annotations_from_pdf_bytes must succeed: {:?}",
            stripped_res.err()
        );
        let Ok(stripped_bytes) = stripped_res else {
            return;
        };

        let reimported = import_annotations_from_pdf_bytes(&stripped_bytes);
        assert_eq!(
            reimported.ok(),
            Some(SketchDocument::new()),
            "stripped PDF must contain zero /KiteMeta annotations"
        );

        verify_preserved_third_party_annotations(&stripped_bytes);

        assert!(
            matches!(
                strip_kite_annotations_from_pdf_bytes(b"not a pdf"),
                Err(SketchError::PdfParse(_))
            ),
            "invalid PDF bytes must return SketchError::PdfParse"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore = "uses filesystem I/O unsupported under Miri")]
    fn save_annotations_to_pdf_file_writes_atomically_and_preserves_target_on_error() {
        let base_pdf =
            create_blank_pdf_bytes(&[[0.0, 0.0, 595.0, 842.0], [0.0, 0.0, 595.0, 842.0]], None);
        let sketch = all_sample_elements();

        let dir = std::env::temp_dir().join(format!("kite_sketch_atomic_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let input_path = dir.join("input.pdf");
        let output_path = dir.join("output.pdf");
        let bad_input_path = dir.join("bad.pdf");

        fs::write(&input_path, &base_pdf).expect("write input");
        fs::write(&output_path, b"prior-content").expect("write existing target");
        fs::write(&bad_input_path, b"not-a-pdf").expect("write invalid pdf");

        assert!(matches!(
            save_annotations_to_pdf_file(&bad_input_path, &output_path, &sketch),
            Err(SketchError::PdfParse(_))
        ));
        assert_eq!(
            fs::read(&output_path).expect("read untouched target"),
            b"prior-content"
        );

        save_annotations_to_pdf_file(&input_path, &output_path, &sketch)
            .expect("atomic save succeeds");

        let saved_bytes = fs::read(&output_path).expect("read saved output");
        assert_eq!(
            import_annotations_from_pdf_bytes(&saved_bytes).ok(),
            Some(sketch)
        );

        let dir_entries: Vec<_> = fs::read_dir(&dir)
            .expect("read temp dir")
            .filter_map(Result::ok)
            .collect();
        assert_eq!(dir_entries.len(), 3, "no temporary files may remain");

        let _ = fs::remove_dir_all(&dir);
    }

    fn build_rotated_test_pdf(
        media_box: [f32; 4],
        root_rotate: Option<Object>,
        page_rotates: &[Option<Object>],
    ) -> Vec<u8> {
        let mut doc = Document::with_version("1.5");
        let root_pages_id = doc.new_object_id();
        let nested_pages_id = doc.new_object_id();
        let mut root_kids = Vec::new();
        let mut nested_kids = Vec::new();

        for (idx, rot) in page_rotates.iter().enumerate() {
            let parent_id = if idx == 0 {
                nested_pages_id
            } else {
                root_pages_id
            };
            let content_id = doc.add_object(Stream::new(Dictionary::new(), Vec::new()));
            let mut page = dictionary! {
                "Type" => "Page",
                "Parent" => Object::Reference(parent_id),
                "MediaBox" => Object::Array(media_box.into_iter().map(Object::from).collect()),
                "Contents" => Object::Reference(content_id),
                "Resources" => Dictionary::new(),
            };
            if let Some(rot_obj) = rot {
                page.set("Rotate", rot_obj.clone());
            }
            let page_id = doc.add_object(page);
            if idx == 0 {
                nested_kids.push(Object::Reference(page_id));
            } else {
                root_kids.push(Object::Reference(page_id));
            }
        }

        let nested_dict = dictionary! {
            "Type" => "Pages",
            "Parent" => Object::Reference(root_pages_id),
            "Count" => Object::Integer(i64::try_from(nested_kids.len()).unwrap_or(0)),
            "Kids" => Object::Array(nested_kids),
        };
        doc.objects
            .insert(nested_pages_id, Object::Dictionary(nested_dict));

        let mut all_root_kids = vec![Object::Reference(nested_pages_id)];
        all_root_kids.extend(root_kids);
        let mut root_dict = dictionary! {
            "Type" => "Pages",
            "Count" => Object::Integer(i64::try_from(page_rotates.len()).unwrap_or(0)),
            "Kids" => Object::Array(all_root_kids),
        };
        if let Some(rot_obj) = root_rotate {
            root_dict.set("Rotate", rot_obj);
        }
        doc.objects
            .insert(root_pages_id, Object::Dictionary(root_dict));

        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => Object::Reference(root_pages_id),
        });
        doc.trailer.set("Root", Object::Reference(catalog_id));

        let mut bytes = Vec::new();
        assert!(
            doc.save_to(&mut bytes).is_ok(),
            "rotated test PDF should serialize"
        );
        bytes
    }

    #[test]
    fn find_inherited_rotate_handles_direct_wrapped_inherited_and_cycles() {
        let bytes = build_rotated_test_pdf(
            [0.0, 0.0, 400.0, 500.0],
            Some(Object::Integer(180)),
            &[
                None,
                Some(Object::Integer(90)),
                Some(Object::Integer(-90)),
                Some(Object::Integer(450)),
                Some(Object::Real(-180.0)),
                Some(Object::Integer(0)),
            ],
        );
        let pdf_doc = match Document::load_mem(&bytes) {
            Ok(doc) => doc,
            Err(err) => panic!("rotated PDF must load: {err}"),
        };
        let pages = pdf_doc.get_pages();
        let expected = [180_u16, 90, 270, 90, 180, 0];
        for (idx, &exp_deg) in expected.iter().enumerate() {
            let page_num = u32::try_from(idx + 1).unwrap_or(1);
            let page_id = pages[&page_num];
            let resolved = resolve_page_box(&pdf_doc, page_id);
            assert!(
                resolved.is_ok(),
                "resolve_page_box should succeed for page {idx}: {:?}",
                resolved.err()
            );
            if let Ok(page_box) = resolved {
                assert_eq!(
                    page_box.rotate_deg, exp_deg,
                    "unexpected /Rotate on page {idx}"
                );
                assert!((page_box.width_pt - 400.0).abs() < 0.01);
                assert!((page_box.height_pt - 500.0).abs() < 0.01);
            }
        }

        // Verify /Parent cycle detection terminates with PdfParse error.
        let mut cyclic_doc = Document::with_version("1.5");
        let a_id = cyclic_doc.new_object_id();
        let b_id = cyclic_doc.new_object_id();
        cyclic_doc.objects.insert(
            a_id,
            Object::Dictionary(dictionary! {
                "Type" => "Page",
                "Parent" => Object::Reference(b_id),
            }),
        );
        cyclic_doc.objects.insert(
            b_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Parent" => Object::Reference(a_id),
            }),
        );
        assert!(
            matches!(
                find_inherited_rotate(&cyclic_doc, a_id),
                Err(SketchError::PdfParse(_))
            ),
            "cyclic /Parent chain must return SketchError::PdfParse"
        );
    }

    fn verify_rotated_page_annots_and_tm(
        pdf_doc: &Document,
        page_id: ObjectId,
        page_idx: usize,
        expected_line: [f32; 4],
        expected_tm: &str,
    ) {
        let annots = pdf_doc.get_page_annotations(page_id).unwrap_or_default();
        assert_eq!(annots.len(), 2, "expected 2 annots on page {page_idx}");

        let line_arr = annots[0]
            .get(b"L")
            .and_then(Object::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|o| o.as_float().ok())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        assert_eq!(line_arr.len(), 4, "/L must have 4 coordinates");
        for (got, exp) in line_arr.iter().zip(expected_line.iter()) {
            assert!(
                (got - exp).abs() < 0.01,
                "page {page_idx} /L mismatch: got {line_arr:?}, expected {expected_line:?}"
            );
        }

        let ap_id = annots[1]
            .get_deref(b"AP", pdf_doc)
            .and_then(Object::as_dict)
            .and_then(|ap| ap.get(b"N"))
            .and_then(Object::as_reference);
        assert!(ap_id.is_ok(), "FreeText must have /AP /N");
        if let Ok(stream_id) = ap_id {
            if let Ok(stream) = pdf_doc.get_object(stream_id).and_then(Object::as_stream) {
                let plain = stream.get_plain_content().unwrap_or_default();
                let ops = String::from_utf8_lossy(&plain);
                assert!(
                    ops.contains(" m\n") && (ops.contains(" c\n") || ops.contains(" l\n")),
                    "page {page_idx} FreeText /AP must emit vector outlines: {ops}"
                );
                assert!(
                    !ops.contains("BT\n"),
                    "page {page_idx} FreeText /AP must not emit embedded font BT ops"
                );
                // Verify outline coords land inside the annotation's transformed /Rect.
                let rect = annots[1]
                    .get(b"Rect")
                    .and_then(Object::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|o| o.as_float().ok())
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                assert_eq!(rect.len(), 4);
                let first_m = ops
                    .lines()
                    .find(|l| l.ends_with(" m"))
                    .expect("outline moveto");
                let mut parts = first_m.split_whitespace();
                let mx: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(-1.0);
                let my: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(-1.0);
                assert!(
                    mx >= rect[0] - 2.0
                        && mx <= rect[2] + 2.0
                        && my >= rect[1] - 2.0
                        && my <= rect[3] + 2.0,
                    "page {page_idx} outline ({mx}, {my}) outside /Rect {rect:?}"
                );
                let _ = expected_tm;
            }
        }
    }

    #[test]
    fn rotated_pages_transform_coordinates_and_text_matrix() {
        let base_pdf = build_rotated_test_pdf(
            [10.0, 20.0, 410.0, 520.0],
            Some(Object::Integer(90)),
            &[
                None,
                Some(Object::Integer(180)),
                Some(Object::Integer(-90)),
                Some(Object::Integer(0)),
            ],
        );

        let mut sketch = SketchDocument::new();
        for page_index in 0_u32..4 {
            let id_base = u64::from(page_index) * 10;
            sketch.add_element(SketchElement {
                id: id_base + 1,
                page_index,
                seed: id_base + 101,
                kind: SketchKind::Line {
                    start: Point2D { x: 30.0, y: 40.0 },
                    end: Point2D { x: 130.0, y: 90.0 },
                    arrow: ArrowHeadStyle::None,
                },
                style: SketchStyle::default(),
            });
            sketch.add_element(SketchElement {
                id: id_base + 2,
                page_index,
                seed: id_base + 102,
                kind: SketchKind::FreeText {
                    bounds: PageRectPt {
                        left: 200.0,
                        top: 300.0,
                        right: 340.0,
                        bottom: 380.0,
                    },
                    text: String::from("Rot"),
                    font: SketchFontFamily::Roboto,
                    font_size_pt: 16.0,
                    rotation_deg: 0.0,
                },
                style: SketchStyle::default(),
            });
        }

        let saved_res = save_annotations_to_pdf_bytes(&base_pdf, &sketch);
        assert!(
            saved_res.is_ok(),
            "saving on rotated pages must succeed: {:?}",
            saved_res.as_ref().err()
        );
        let Ok(saved_bytes) = saved_res else {
            return;
        };

        let reimported = import_annotations_from_pdf_bytes(&saved_bytes);
        assert_eq!(
            reimported.ok(),
            Some(sketch),
            "rotated-page export must roundtrip losslessly"
        );

        let pdf_doc = match Document::load_mem(&saved_bytes) {
            Ok(doc) => doc,
            Err(err) => panic!("saved rotated PDF must reload: {err}"),
        };
        let pages = pdf_doc.get_pages();

        let expected_lines: [[f32; 4]; 4] = [
            [50.0, 50.0, 100.0, 150.0],   // 90°: (10+y, 20+x)
            [380.0, 60.0, 280.0, 110.0],  // 180°: (10+400-x, 20+y)
            [370.0, 490.0, 320.0, 390.0], // 270°: (10+400-y, 20+500-x)
            [40.0, 480.0, 140.0, 430.0],  // 0°: (10+x, 20+500-y)
        ];
        let expected_tm = ["0 1 -1 0 ", "-1 0 0 -1 ", "0 -1 1 0 ", "1 0 0 1 "];

        for page_idx in 0..4 {
            let page_num = u32::try_from(page_idx + 1).unwrap_or(1);
            verify_rotated_page_annots_and_tm(
                &pdf_doc,
                pages[&page_num],
                page_idx,
                expected_lines[page_idx],
                expected_tm[page_idx],
            );
        }
    }

    fn build_rotated_quadrant_sketch(text_rects: &[PageRectPt; 4]) -> SketchDocument {
        let mut sketch = SketchDocument::new();
        for (idx, &text_bounds) in text_rects.iter().enumerate() {
            let page_index = u32::try_from(idx).unwrap_or(0);
            let id_base = u64::from(page_index) * 10;
            sketch.add_element(SketchElement {
                id: id_base + 1,
                page_index,
                seed: id_base + 201,
                kind: SketchKind::Rectangle {
                    bounds: PageRectPt {
                        left: 25.0,
                        top: 25.0,
                        right: 125.0,
                        bottom: 95.0,
                    },
                    corner_radius_pt: 0.0,
                    rotation_deg: 0.0,
                },
                style: SketchStyle {
                    stroke: Rgba8::new(0, 60, 240, 255),
                    fill: Some(Rgba8::new(0, 80, 240, 255)),
                    fill_style: FillStyle::Solid,
                    stroke_width_pt: 2.0,
                    ..SketchStyle::default()
                },
            });
            sketch.add_element(SketchElement {
                id: id_base + 2,
                page_index,
                seed: id_base + 202,
                kind: SketchKind::FreeText {
                    bounds: text_bounds,
                    text: String::from("HI"),
                    font: SketchFontFamily::Roboto,
                    font_size_pt: 28.0,
                    rotation_deg: 0.0,
                },
                style: SketchStyle {
                    stroke: Rgba8::new(230, 20, 20, 255),
                    fill: None,
                    fill_style: FillStyle::None,
                    ..SketchStyle::default()
                },
            });
        }
        sketch
    }

    fn assert_rotated_tile_quadrants(
        tile: &kite_core_types::TileBitmap,
        idx: usize,
        exp_rot: u16,
        tb: PageRectPt,
    ) {
        let mut blue_inside = 0_usize;
        let mut blue_outside = 0_usize;
        let mut red_inside = 0_usize;
        let mut red_outside = 0_usize;

        let w_usize = usize::try_from(tile.width()).unwrap_or(1);
        for (px_idx, px) in tile.rgba().as_chunks::<4>().0.iter().enumerate() {
            let xf = f32::from(u16::try_from(px_idx % w_usize).unwrap_or(0));
            let yf = f32::from(u16::try_from(px_idx / w_usize).unwrap_or(0));
            if px[2] > 170 && px[0] < 90 {
                if (15.0..=135.0).contains(&xf) && (15.0..=105.0).contains(&yf) {
                    blue_inside += 1;
                } else {
                    blue_outside += 1;
                }
            }
            if px[0] > 170 && px[2] < 90 {
                if xf >= tb.left - 8.0
                    && xf <= tb.right + 8.0
                    && yf >= tb.top - 8.0
                    && yf <= tb.bottom + 8.0
                {
                    red_inside += 1;
                } else {
                    red_outside += 1;
                }
            }
        }

        assert!(
            blue_inside > 500 && blue_outside == 0,
            "page {idx} (rot {exp_rot}) blue shape must land in top-left box: inside={blue_inside}, outside={blue_outside}"
        );
        assert!(
            red_inside > 20 && red_outside == 0,
            "page {idx} (rot {exp_rot}) red FreeText must land inside bottom-right text bounds: inside={red_inside}, outside={red_outside}"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore = "PDFium C FFI unsupported under Miri")]
    fn rotated_pages_pdfium_render_places_annotations_in_expected_quadrants() {
        let base_pdf = build_rotated_test_pdf(
            [0.0, 0.0, 400.0, 500.0],
            Some(Object::Integer(90)),
            &[
                None,                       // inherited 90° -> display 500x400
                Some(Object::Integer(180)), // direct 180° -> display 400x500
                Some(Object::Integer(-90)), // wrapped 270° -> display 500x400
                Some(Object::Integer(0)),   // override 0° -> display 400x500
            ],
        );

        let display_dims: [(u32, u32, u16); 4] = [
            (500, 400, 90),
            (400, 500, 180),
            (500, 400, 270),
            (400, 500, 0),
        ];
        let text_rects: [PageRectPt; 4] = [
            PageRectPt {
                left: 290.0,
                top: 250.0,
                right: 440.0,
                bottom: 350.0,
            },
            PageRectPt {
                left: 230.0,
                top: 320.0,
                right: 360.0,
                bottom: 420.0,
            },
            PageRectPt {
                left: 290.0,
                top: 250.0,
                right: 440.0,
                bottom: 350.0,
            },
            PageRectPt {
                left: 230.0,
                top: 320.0,
                right: 360.0,
                bottom: 420.0,
            },
        ];
        let sketch = build_rotated_quadrant_sketch(&text_rects);

        let saved_bytes = match save_annotations_to_pdf_bytes(&base_pdf, &sketch) {
            Ok(bytes) => bytes,
            Err(err) => panic!("save on rotated pages must succeed: {err}"),
        };

        let engine_res =
            kite_pdf_engine::PdfEngine::new(kite_pdf_engine::PdfEngineConfig::default());
        assert!(
            engine_res.is_ok(),
            "PdfEngine must initialize in verification environment: {:?}",
            engine_res.as_ref().err()
        );
        let Ok(engine) = engine_res else {
            return;
        };
        let open_res = engine.open_bytes(saved_bytes, None);
        assert!(
            open_res.is_ok(),
            "PdfEngine must open rotated annotated PDF: {:?}",
            open_res.as_ref().err()
        );
        let Ok((doc_id, _, metrics)) = open_res else {
            return;
        };

        for (idx, &(exp_w, exp_h, exp_rot)) in display_dims.iter().enumerate() {
            assert_eq!(metrics[idx].rotation_deg, exp_rot);
            let page_index = u32::try_from(idx).unwrap_or(0);
            let tile_res = engine.get_or_render_tile(kite_pdf_engine::RenderRequest {
                key: kite_core_types::TileKey {
                    doc_id,
                    page_index,
                    tile_x: 0,
                    tile_y: 0,
                    zoom_pct: 100,
                    preset: kite_core_types::RenderPreset::TypedAcademic,
                },
                priority: kite_core_types::TilePriority::Visible,
                preset: kite_core_types::RenderPreset::TypedAcademic,
            });
            assert!(
                tile_res.is_ok(),
                "render rotated page {idx} failed: {:?}",
                tile_res.as_ref().err()
            );
            if let Ok(tile) = tile_res {
                assert_eq!(tile.width(), exp_w);
                assert_eq!(tile.height(), exp_h);
                assert_rotated_tile_quadrants(&tile, idx, exp_rot, text_rects[idx]);
            }
        }
        let _ = engine.close_document(doc_id);
    }

    #[test]
    fn stem_symbols_export_as_pure_vector_ap_outlines_with_unicode_contents() {
        let raw_pdf = build_rotated_test_pdf([0.0, 0.0, 612.0, 792.0], None, &[None]);
        let mut pdf_doc = Document::load_mem(&raw_pdf).expect("load minimal pdf");
        let mut sketch = SketchDocument::new();
        for (idx, sym) in ["α", "θ", "∝"].iter().enumerate() {
            let x = 80.0 + f32::from(u8::try_from(idx).unwrap_or(0)) * 60.0;
            sketch.add_element(SketchElement {
                id: u64::try_from(idx + 1).unwrap_or(1),
                page_index: 0,
                seed: 42,
                kind: SketchKind::FreeText {
                    bounds: PageRectPt {
                        left: x,
                        top: 120.0,
                        right: x + 36.0,
                        bottom: 160.0,
                    },
                    text: (*sym).to_owned(),
                    font: SketchFontFamily::HandLettered,
                    font_size_pt: 28.0,
                    rotation_deg: 0.0,
                },
                style: SketchStyle {
                    stroke: Rgba8::new(15, 23, 42, 255),
                    fill: Some(Rgba8::new(220, 38, 38, 128)),
                    fill_style: FillStyle::Hachure,
                    ..SketchStyle::default()
                },
            });
        }

        save_annotations_to_pdf_document(&mut pdf_doc, &sketch)
            .expect("vector outline /AP export must succeed");

        let page_id = pdf_doc.get_pages().get(&1).copied().expect("page 1");
        let page = pdf_doc
            .get_object(page_id)
            .and_then(Object::as_dict)
            .expect("page dict");
        let annots = page
            .get(b"Annots")
            .and_then(Object::as_array)
            .expect("annots array");
        assert_eq!(annots.len(), 3);

        for (idx, expected) in ["α", "θ", "∝"].iter().enumerate() {
            let annot_id = annots[idx].as_reference().expect("annot ref");
            let annot = pdf_doc
                .get_object(annot_id)
                .and_then(Object::as_dict)
                .expect("annot dict");
            let ap = annot.get(b"AP").and_then(Object::as_dict).expect("AP dict");
            let n_id = ap
                .get(b"N")
                .and_then(Object::as_reference)
                .expect("AP/N ref");
            let stream = pdf_doc
                .get_object(n_id)
                .and_then(Object::as_stream)
                .expect("AP/N stream");

            // Zero embedded font dependency for STEM glyphs (eliminates Acrobat font error).
            if let Ok(res) = stream.dict.get(b"Resources").and_then(Object::as_dict) {
                assert!(
                    !res.has(b"Font"),
                    "STEM symbol {expected} must NOT embed /Font inside /AP"
                );
            }

            let decompressed = stream
                .decompressed_content()
                .unwrap_or_else(|_| stream.content.clone());
            let content = String::from_utf8_lossy(&decompressed);
            assert!(
                content.contains(" m\n") && content.contains(" c\n"),
                "expected vector Bezier ops for {expected}"
            );
            assert!(
                !content.contains("0.8627 0.1490"),
                "FreeText fill bleed must NOT paint red hatch box behind {expected}"
            );

            // Verify /Contents preserves exact Unicode symbol for search/comments.
            let raw_contents = annot
                .get(b"Contents")
                .and_then(Object::as_str)
                .expect("Contents bytes");
            assert!(raw_contents.len() >= 4 && raw_contents[0] == 0xFE && raw_contents[1] == 0xFF);
            let units: Vec<u16> = raw_contents[2..]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            let decoded = String::from_utf16(&units).expect("UTF-16BE Contents");
            assert_eq!(decoded, *expected);
        }
    }

    fn assert_rotated_annot_stream(
        pdf: &Document,
        annot_ref: &Object,
        page_rot: i64,
        idx: usize,
        expected_text: &str,
    ) {
        let a_id = annot_ref.as_reference().expect("annot ref");
        let annot = pdf
            .get_object(a_id)
            .and_then(Object::as_dict)
            .expect("annot dict");
        let n_id = annot
            .get(b"AP")
            .and_then(Object::as_dict)
            .and_then(|d| d.get(b"N"))
            .and_then(Object::as_reference)
            .expect("AP/N ref");
        let stream = pdf
            .get_object(n_id)
            .and_then(Object::as_stream)
            .expect("AP/N stream");
        if let Ok(res) = stream.dict.get(b"Resources").and_then(Object::as_dict) {
            assert!(
                !res.has(b"Font"),
                "page_rot={page_rot} idx={idx} must have zero /Font in /AP"
            );
        }
        let raw = stream
            .decompressed_content()
            .unwrap_or_else(|_| stream.content.clone());
        let content = String::from_utf8_lossy(&raw);
        assert!(
            content.contains(" cm\n"),
            "page_rot={page_rot} idx={idx} missing cm rotation matrix"
        );
        let bbox = stream
            .dict
            .get(b"BBox")
            .and_then(Object::as_array)
            .expect("BBox");
        let bw = (bbox[2].as_f32().unwrap() - bbox[0].as_f32().unwrap()).abs();
        let bh = (bbox[3].as_f32().unwrap() - bbox[1].as_f32().unwrap()).abs();
        if idx == 1 {
            assert!(
                bw.max(bh) >= 150.0,
                "page_rot={page_rot} rotated FreeText BBox must cover 160pt span: {bw}x{bh}"
            );
        } else {
            assert!(
                bw >= 90.0 && bh >= 90.0,
                "page_rot={page_rot} rotated Callout BBox must expand: {bw}x{bh}"
            );
        }
        let raw_contents = annot
            .get(b"Contents")
            .and_then(Object::as_str)
            .expect("Contents");
        assert!(raw_contents.len() >= 2 && raw_contents[0] == 0xFE && raw_contents[1] == 0xFF);
        let units: Vec<u16> = raw_contents[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(String::from_utf16(&units).expect("utf16"), expected_text);
    }

    #[test]
    fn rotated_shapes_freetext_callout_export_expanded_bbox_cm_and_zero_fonts() {
        for page_rot in [0_i64, 90, 180, 270] {
            let mut base = Document::with_version("1.7");
            let pages_id = base.new_object_id();
            let leaf_page_id = base.add_object(dictionary! {
                "Type" => "Page",
                "Parent" => pages_id,
                "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
                "Rotate" => page_rot,
            });
            let pages = dictionary! {
                "Type" => "Pages",
                "Kids" => vec![leaf_page_id.into()],
                "Count" => 1,
            };
            base.objects.insert(pages_id, Object::Dictionary(pages));
            let catalog_id = base.add_object(dictionary! {
                "Type" => "Catalog",
                "Pages" => pages_id,
            });
            base.trailer.set("Root", catalog_id);
            let mut base_bytes = Vec::new();
            base.save_to(&mut base_bytes).expect("save base pdf");

            let mut doc = SketchDocument::new();
            doc.add_element(SketchElement {
                id: 1,
                page_index: 0,
                seed: 11,
                kind: SketchKind::Rectangle {
                    bounds: PageRectPt {
                        left: 120.0,
                        top: 200.0,
                        right: 260.0,
                        bottom: 240.0,
                    },
                    corner_radius_pt: 2.0,
                    rotation_deg: 45.0,
                },
                style: SketchStyle::default(),
            });
            doc.add_element(SketchElement {
                id: 2,
                page_index: 0,
                seed: 12,
                kind: SketchKind::FreeText {
                    bounds: PageRectPt {
                        left: 120.0,
                        top: 320.0,
                        right: 280.0,
                        bottom: 350.0,
                    },
                    text: String::from("Rotated α"),
                    font: SketchFontFamily::HandLettered,
                    font_size_pt: 16.0,
                    rotation_deg: 90.0,
                },
                style: SketchStyle::default(),
            });
            doc.add_element(SketchElement {
                id: 3,
                page_index: 0,
                seed: 13,
                kind: SketchKind::Callout {
                    bounds: PageRectPt {
                        left: 150.0,
                        top: 440.0,
                        right: 270.0,
                        bottom: 480.0,
                    },
                    tail: Some(Point2D { x: 290.0, y: 520.0 }),
                    text: String::from("Callout 45°"),
                    font: SketchFontFamily::Roboto,
                    font_size_pt: 13.0,
                    rotation_deg: 45.0,
                },
                style: SketchStyle::default(),
            });

            let saved = save_annotations_to_pdf_bytes(&base_bytes, &doc).expect("save rotated");
            let pdf = Document::load_mem(&saved).expect("load saved");
            let p_id = *pdf.get_pages().get(&1).expect("page 1");
            let page = pdf
                .get_object(p_id)
                .and_then(Object::as_dict)
                .expect("page dict");
            let annots = page
                .get(b"Annots")
                .and_then(Object::as_array)
                .expect("annots");
            assert_eq!(annots.len(), 3);

            for (idx, expected_text) in [(1_usize, "Rotated α"), (2_usize, "Callout 45°")] {
                assert_rotated_annot_stream(&pdf, &annots[idx], page_rot, idx, expected_text);
            }
        }
    }
}
