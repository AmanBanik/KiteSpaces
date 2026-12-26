#![forbid(unsafe_code)]

//! Pure-Rust deterministic Sketch-Vector engine and portable ISO 32000 PDF `/AP`
//! serializer for `KitePDF`.
//!
//! The same seeded cubic Bezier and outline geometry generated in [`geometry`]
//! drives both GPU/SVG interactive preview rendering and hardcoded ISO 32000 PDF
//! annotation appearance streams in [`pdf_export`].

pub mod fonts;
pub mod geometry;
pub mod pdf_export;

use kite_core_types::{PageIndex, PageRectPt, Point2D, Rgba8};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use fonts::{
    fit_stem_glyph_box, font_covers_text, glyph_ink_bounds_em, layout_text,
    select_stem_font_family, subset_font_for_glyphs, GlyphInkBoundsEm, SubsetFontOutput,
};
pub use geometry::{
    build_render_plan, predict_next_ink_sample, render_plan_to_svg_path_data, SvgPathLayer,
};

/// Session-unique identifier for a Sketch-Vector annotation element.
pub type ElementId = u64;

/// Embedded open-source font family available for Sketch-Vector text annotations.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SketchFontFamily {
    /// Hand-lettered `PatrickHand-Regular` sketch typography.
    #[default]
    HandLettered,
    /// Clean geometric sans-serif `Roboto-Regular` typography.
    Roboto,
    /// Sketch-drafting `Virgil-Regular` typography (Ellinor Rapp, SIL OFL 1.1).
    Virgil,
    /// Monospace `FiraCode-Regular` typography (SIL OFL 1.1, ligatures disabled in `/AP`).
    FiraCode,
}

/// Interior fill pattern for closed Sketch-Vector primitives.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum FillStyle {
    /// No interior fill (outline only).
    #[default]
    None,
    /// Solid translucent or opaque polygon fill.
    Solid,
    /// Parallel sketchy hachure scanlines clipped to the shape interior.
    Hachure,
    /// Two perpendicular passes of sketchy hachure scanlines.
    CrossHatch,
}

/// Outline dash/dot pattern for geometric Sketch-Vector strokes.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StrokePattern {
    /// Continuous unbroken outline stroke.
    #[default]
    Solid,
    /// Dashed outline stroke (`6.0 pt` dash, `4.0 pt` gap).
    Dashed,
    /// Dotted outline stroke (`1.2 pt` dot, `3.5 pt` gap).
    Dotted,
}

/// Arrowhead configuration for Sketch-Vector line annotations.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ArrowHeadStyle {
    /// Plain line segment without arrowheads.
    None,
    /// Single arrowhead at the end point.
    #[default]
    Single,
    /// Arrowheads at both start and end points.
    Double,
}

/// Single pointer/stylus sample captured for pressure-sensitive freehand ink.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InkSample {
    /// Sample position in top-down PDF page points.
    #[serde(with = "serde_point2d")]
    pub point: Point2D,
    /// Normalized stylus/pointer pressure in `0.0..=1.0`.
    pub pressure: f32,
    /// Monotonic capture timestamp in milliseconds.
    pub timestamp_ms: u64,
}

/// Geometric variant and payload for a [`SketchElement`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SketchKind {
    /// Freehand pressure-sensitive ink stroke.
    Ink {
        /// Ordered samples along the stroke path.
        samples: Vec<InkSample>,
    },
    /// Straight or arrowed hand-drawn line segment.
    Line {
        /// Starting point in top-down page points.
        #[serde(with = "serde_point2d")]
        start: Point2D,
        /// Ending point in top-down page points.
        #[serde(with = "serde_point2d")]
        end: Point2D,
        /// Arrowhead style applied at the line endpoints.
        arrow: ArrowHeadStyle,
    },
    /// Sketchy rectangle or rounded rectangle.
    Rectangle {
        /// Bounding box in top-down page points.
        #[serde(with = "serde_page_rect_pt")]
        bounds: PageRectPt,
        /// Corner radius in points (`0.0` for sharp corners).
        corner_radius_pt: f32,
        /// Clockwise rotation around bounding-box center in degrees.
        #[serde(default)]
        rotation_deg: f32,
    },
    /// Sketchy ellipse inscribed within `bounds`.
    Ellipse {
        /// Bounding box in top-down page points.
        #[serde(with = "serde_page_rect_pt")]
        bounds: PageRectPt,
        /// Clockwise rotation around bounding-box center in degrees.
        #[serde(default)]
        rotation_deg: f32,
    },
    /// Sketchy four-vertex diamond inscribed within `bounds`.
    Diamond {
        /// Bounding box in top-down page points.
        #[serde(with = "serde_page_rect_pt")]
        bounds: PageRectPt,
        /// Clockwise rotation around bounding-box center in degrees.
        #[serde(default)]
        rotation_deg: f32,
    },
    /// Sketchy callout box with optional pointer tail and embedded text.
    Callout {
        /// Callout box bounding rectangle in top-down page points.
        #[serde(with = "serde_page_rect_pt")]
        bounds: PageRectPt,
        /// Optional pointer tail tip in top-down page points.
        #[serde(with = "serde_opt_point2d")]
        tail: Option<Point2D>,
        /// Callout text content.
        text: String,
        /// Typography family for the callout label.
        font: SketchFontFamily,
        /// Font size in PostScript points.
        font_size_pt: f32,
        /// Clockwise rotation around bounding-box center in degrees.
        #[serde(default)]
        rotation_deg: f32,
    },
    /// Standalone text annotation laid out inside `bounds`.
    FreeText {
        /// Text layout bounding rectangle in top-down page points.
        #[serde(with = "serde_page_rect_pt")]
        bounds: PageRectPt,
        /// Text content.
        text: String,
        /// Typography family for the text annotation.
        font: SketchFontFamily,
        /// Font size in PostScript points.
        font_size_pt: f32,
        /// Clockwise rotation around bounding-box center in degrees.
        #[serde(default)]
        rotation_deg: f32,
    },
}

/// Visual styling parameters shared by every Sketch-Vector element.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchStyle {
    /// Outline / ink / text color.
    #[serde(with = "serde_rgba8")]
    pub stroke: Rgba8,
    /// Optional interior fill color.
    #[serde(with = "serde_opt_rgba8")]
    pub fill: Option<Rgba8>,
    /// Interior fill rendering pattern.
    pub fill_style: FillStyle,
    /// Outline dash/dot pattern for geometric strokes.
    #[serde(default)]
    pub stroke_pattern: StrokePattern,
    /// Base stroke width in PostScript points.
    pub stroke_width_pt: f32,
    /// Deterministic hand-drawn perturbation amplitude (`0.0` = clean, `1.0` = standard sketch).
    pub roughness: f32,
    /// Midpoint curve bowing multiplier (`1.0` = standard).
    pub bowing: f32,
    /// Element-level opacity multiplier in `0.0..=1.0`.
    pub opacity: f32,
}

impl Default for SketchStyle {
    fn default() -> Self {
        Self {
            stroke: Rgba8::new(30, 41, 59, 255),
            fill: None,
            fill_style: FillStyle::None,
            stroke_pattern: StrokePattern::Solid,
            stroke_width_pt: 2.0,
            roughness: 1.0,
            bowing: 1.0,
            opacity: 1.0,
        }
    }
}

/// Complete persisted Sketch-Vector annotation element on a PDF page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchElement {
    /// Unique element identifier within a [`SketchDocument`].
    pub id: ElementId,
    /// Zero-based PDF page index this annotation belongs to.
    pub page_index: PageIndex,
    /// Deterministic PRNG seed ensuring identical strokes across frames and PDF exports.
    pub seed: u64,
    /// Geometric variant and shape payload.
    pub kind: SketchKind,
    /// Visual stroke, fill, and roughness style.
    pub style: SketchStyle,
}

/// Document-wide collection of Sketch-Vector annotations across all pages.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SketchDocument {
    /// Ordered list of annotation elements (back-to-front paint order).
    pub elements: Vec<SketchElement>,
}

impl SketchDocument {
    /// Creates an empty [`SketchDocument`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a [`SketchElement`] in front-most paint order.
    pub fn add_element(&mut self, element: SketchElement) {
        self.elements.push(element);
    }

    /// Removes and returns the element with `id`, if present.
    pub fn remove_element(&mut self, id: ElementId) -> Option<SketchElement> {
        let pos = self.elements.iter().position(|e| e.id == id)?;
        Some(self.elements.remove(pos))
    }

    /// Returns a mutable reference to the element with `id`, if present.
    pub fn element_mut(&mut self, id: ElementId) -> Option<&mut SketchElement> {
        self.elements.iter_mut().find(|e| e.id == id)
    }

    /// Translates the coordinates of element `id` by `(dx_pt, dy_pt)` while keeping
    /// its deterministic `seed` unchanged so strokes never shimmer during drag.
    ///
    /// Returns `false` if `dx_pt` or `dy_pt` is non-finite or if no element has `id`.
    #[expect(
        clippy::similar_names,
        reason = "dx_pt and dy_pt match the public axis delta naming contract"
    )]
    pub fn translate_element(&mut self, id: ElementId, dx_pt: f32, dy_pt: f32) -> bool {
        if !dx_pt.is_finite() || !dy_pt.is_finite() {
            return false;
        }
        let Some(element) = self.element_mut(id) else {
            return false;
        };

        match &mut element.kind {
            SketchKind::Ink { samples } => {
                for sample in samples {
                    sample.point.x += dx_pt;
                    sample.point.y += dy_pt;
                }
            }
            SketchKind::Line { start, end, .. } => {
                start.x += dx_pt;
                start.y += dy_pt;
                end.x += dx_pt;
                end.y += dy_pt;
            }
            SketchKind::Rectangle { bounds, .. }
            | SketchKind::Ellipse { bounds, .. }
            | SketchKind::Diamond { bounds, .. }
            | SketchKind::FreeText { bounds, .. } => {
                translate_rect(bounds, dx_pt, dy_pt);
            }
            SketchKind::Callout { bounds, tail, .. } => {
                translate_rect(bounds, dx_pt, dy_pt);
                if let Some(tip) = tail {
                    tip.x += dx_pt;
                    tip.y += dy_pt;
                }
            }
        }
        true
    }

    /// Iterates over all elements belonging to `page_index` in paint order.
    pub fn elements_on_page(&self, page_index: PageIndex) -> impl Iterator<Item = &SketchElement> {
        self.elements
            .iter()
            .filter(move |element| element.page_index == page_index)
    }

    /// Returns the front-most element on `page_index` within `tolerance_pt` of `pt`.
    pub fn hit_test_page(
        &self,
        page_index: PageIndex,
        pt: Point2D,
        tolerance_pt: f32,
    ) -> Option<ElementId> {
        self.elements
            .iter()
            .rev()
            .find(|element| {
                element.page_index == page_index
                    && geometry::hit_test_element(element, pt, tolerance_pt)
            })
            .map(|element| element.id)
    }

    /// Removes and returns all elements on `page_index` intersecting `(eraser_pt, radius_pt)`.
    pub fn erase_intersecting(
        &mut self,
        page_index: PageIndex,
        eraser_pt: Point2D,
        radius_pt: f32,
    ) -> Vec<SketchElement> {
        let mut erased = Vec::new();
        let mut remaining = Vec::with_capacity(self.elements.len());

        for element in self.elements.drain(..) {
            if element.page_index == page_index
                && geometry::hit_test_element(&element, eraser_pt, radius_pt)
            {
                erased.push(element);
            } else {
                remaining.push(element);
            }
        }

        self.elements = remaining;
        erased
    }
}

/// Low-level vector path primitive produced by the Sketch-Vector geometry engine.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VectorOp {
    /// Starts a new subpath at the given point.
    MoveTo(Point2D),
    /// Appends a straight line segment to the given point.
    LineTo(Point2D),
    /// Appends a cubic Bezier curve segment.
    CubicTo {
        /// First control point.
        c1: Point2D,
        /// Second control point.
        c2: Point2D,
        /// Curve end point.
        to: Point2D,
    },
    /// Closes the current subpath back to its initial `MoveTo` point.
    Close,
}

/// Styled vector path shared by Slint/GPU rendering and PDF `/AP` generation.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorPath {
    /// Ordered path drawing operations in top-down PDF page points.
    pub ops: Vec<VectorOp>,
    /// Optional stroke `(color, width_pt)`.
    pub stroke: Option<(Rgba8, f32)>,
    /// Optional interior fill color.
    pub fill: Option<Rgba8>,
}

/// Single shaped/positioned glyph inside a [`TextLayoutPlan`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositionedGlyph {
    /// Original glyph ID inside the embedded OpenType font.
    pub original_gid: u16,
    /// Unicode scalar value represented by this glyph.
    pub unicode: char,
    /// Baseline origin X coordinate in top-down PDF page points.
    pub x_pt: f32,
    /// Baseline origin Y coordinate in top-down PDF page points.
    pub y_pt: f32,
    /// Horizontal advance width in points.
    pub advance_pt: f32,
}

/// Positioned glyph run for a text or callout Sketch-Vector annotation.
#[derive(Debug, Clone, PartialEq)]
pub struct TextLayoutPlan {
    /// Ordered positioned glyphs in top-down PDF page points.
    pub glyphs: Vec<PositionedGlyph>,
    /// Wrapped text lines matching the exact line breaks used to position [`Self::glyphs`].
    pub wrapped_lines: Vec<String>,
    /// Font family used to lay out the glyphs.
    pub font: SketchFontFamily,
    /// Font size in PostScript points.
    pub font_size_pt: f32,
    /// Effective text color (with element opacity applied).
    pub color: Rgba8,
    /// Text layout bounding rectangle in top-down page points.
    pub bounds_pt: PageRectPt,
    /// Clockwise rotation around [`Self::bounds_pt`] center in degrees.
    pub rotation_deg: f32,
}

/// Complete deterministic render plan for a single [`SketchElement`].
#[derive(Debug, Clone, PartialEq)]
pub struct ElementRenderPlan {
    /// Ordered vector paths (fill paths followed by sketchy outline strokes).
    pub paths: Vec<VectorPath>,
    /// Optional laid-out text run for `Callout` and `FreeText` elements.
    pub text: Option<TextLayoutPlan>,
    /// Tight axis-aligned bounding box in top-down PDF page points.
    pub bounding_box_pt: PageRectPt,
}

/// Typed errors returned by `kite-sketch` font subsetting and PDF serialization.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum SketchError {
    /// Target page index exceeded the PDF document page count.
    #[error("page index {page_index} out of bounds (total pages: {page_count})")]
    InvalidPageIndex {
        /// Requested zero-based page index.
        page_index: PageIndex,
        /// Total number of pages in the PDF document.
        page_count: u32,
    },
    /// Embedded font parsing or OpenType glyph subsetting failed.
    #[error("font subsetting error: {0}")]
    FontSubset(String),
    /// Serializing annotations into a PDF `/AP` stream or `/KiteMeta` dictionary failed.
    #[error("PDF annotation serialization error: {0}")]
    PdfSerialize(String),
    /// Parsing existing annotations or `/KiteMeta` metadata from a PDF failed.
    #[error("PDF annotation parsing error: {0}")]
    PdfParse(String),
    /// Underlying filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

mod serde_point2d {
    use kite_core_types::Point2D;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Point2DProxy {
        x: f32,
        y: f32,
    }

    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde(with) serialize signature requires &T"
    )]
    pub(super) fn serialize<S: Serializer>(
        value: &Point2D,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        Point2DProxy {
            x: value.x,
            y: value.y,
        }
        .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Point2D, D::Error> {
        let proxy = Point2DProxy::deserialize(deserializer)?;
        Ok(Point2D {
            x: proxy.x,
            y: proxy.y,
        })
    }
}

mod serde_opt_point2d {
    use kite_core_types::Point2D;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Point2DProxy {
        x: f32,
        y: f32,
    }

    #[expect(
        clippy::ref_option,
        reason = "serde(with) serialize signature requires &Option<T>"
    )]
    pub(super) fn serialize<S: Serializer>(
        value: &Option<Point2D>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        value
            .map(|p| Point2DProxy { x: p.x, y: p.y })
            .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Point2D>, D::Error> {
        let opt = Option::<Point2DProxy>::deserialize(deserializer)?;
        Ok(opt.map(|p| Point2D { x: p.x, y: p.y }))
    }
}

mod serde_page_rect_pt {
    use kite_core_types::PageRectPt;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct PageRectProxy {
        left: f32,
        top: f32,
        right: f32,
        bottom: f32,
    }

    pub(super) fn serialize<S: Serializer>(
        value: &PageRectPt,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        PageRectProxy {
            left: value.left,
            top: value.top,
            right: value.right,
            bottom: value.bottom,
        }
        .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<PageRectPt, D::Error> {
        let proxy = PageRectProxy::deserialize(deserializer)?;
        Ok(PageRectPt {
            left: proxy.left,
            top: proxy.top,
            right: proxy.right,
            bottom: proxy.bottom,
        })
    }
}

mod serde_rgba8 {
    use kite_core_types::Rgba8;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Rgba8Proxy {
        r: u8,
        g: u8,
        b: u8,
        a: u8,
    }

    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde(with) serialize signature requires &T"
    )]
    pub(super) fn serialize<S: Serializer>(
        value: &Rgba8,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        Rgba8Proxy {
            r: value.r,
            g: value.g,
            b: value.b,
            a: value.a,
        }
        .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Rgba8, D::Error> {
        let proxy = Rgba8Proxy::deserialize(deserializer)?;
        Ok(Rgba8::new(proxy.r, proxy.g, proxy.b, proxy.a))
    }
}

mod serde_opt_rgba8 {
    use kite_core_types::Rgba8;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Rgba8Proxy {
        r: u8,
        g: u8,
        b: u8,
        a: u8,
    }

    #[expect(
        clippy::ref_option,
        clippy::trivially_copy_pass_by_ref,
        reason = "serde(with) serialize signature requires &Option<T>"
    )]
    pub(super) fn serialize<S: Serializer>(
        value: &Option<Rgba8>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        value
            .map(|c| Rgba8Proxy {
                r: c.r,
                g: c.g,
                b: c.b,
                a: c.a,
            })
            .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Rgba8>, D::Error> {
        let opt = Option::<Rgba8Proxy>::deserialize(deserializer)?;
        Ok(opt.map(|c| Rgba8::new(c.r, c.g, c.b, c.a)))
    }
}

fn translate_rect(rect: &mut PageRectPt, delta_x: f32, delta_y: f32) {
    rect.left += delta_x;
    rect.right += delta_x;
    rect.top += delta_y;
    rect.bottom += delta_y;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sketch_style_json_without_stroke_pattern_deserializes_as_solid() {
        let legacy_json = r#"{
            "stroke": { "r": 30, "g": 41, "b": 59, "a": 255 },
            "fill": null,
            "fill_style": "None",
            "stroke_width_pt": 2.0,
            "roughness": 1.0,
            "bowing": 1.0,
            "opacity": 1.0
        }"#;
        let parsed: Result<SketchStyle, _> = serde_json::from_str(legacy_json);
        assert!(
            parsed.is_ok(),
            "legacy SketchStyle JSON without stroke_pattern must deserialize: {:?}",
            parsed.as_ref().err()
        );
        if let Ok(style) = parsed {
            assert_eq!(style.stroke_pattern, StrokePattern::Solid);
        }

        let dashed_style = SketchStyle {
            stroke_pattern: StrokePattern::Dashed,
            ..SketchStyle::default()
        };
        let serialized = serde_json::to_string(&dashed_style);
        assert!(serialized.is_ok(), "SketchStyle must serialize to JSON");
        if let Ok(json) = serialized {
            let roundtrip: Result<SketchStyle, _> = serde_json::from_str(&json);
            assert_eq!(roundtrip.ok(), Some(dashed_style));
        }
    }

    fn sample_all_seven_variants() -> (PageRectPt, SketchDocument) {
        let mut doc = SketchDocument::new();
        let rect = PageRectPt {
            left: 10.0,
            top: 20.0,
            right: 110.0,
            bottom: 80.0,
        };
        doc.add_element(SketchElement {
            id: 1,
            page_index: 0,
            seed: 1001,
            kind: SketchKind::Ink {
                samples: vec![
                    InkSample {
                        point: Point2D { x: 5.0, y: 15.0 },
                        pressure: 0.5,
                        timestamp_ms: 0,
                    },
                    InkSample {
                        point: Point2D { x: 25.0, y: 35.0 },
                        pressure: 0.8,
                        timestamp_ms: 10,
                    },
                ],
            },
            style: SketchStyle::default(),
        });
        doc.add_element(SketchElement {
            id: 2,
            page_index: 0,
            seed: 2002,
            kind: SketchKind::Line {
                start: Point2D { x: 10.0, y: 20.0 },
                end: Point2D { x: 60.0, y: 70.0 },
                arrow: ArrowHeadStyle::Single,
            },
            style: SketchStyle::default(),
        });
        doc.add_element(SketchElement {
            id: 3,
            page_index: 0,
            seed: 3003,
            kind: SketchKind::Rectangle {
                bounds: rect,
                corner_radius_pt: 6.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });
        doc.add_element(SketchElement {
            id: 4,
            page_index: 0,
            seed: 4004,
            kind: SketchKind::Ellipse {
                bounds: rect,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });
        doc.add_element(SketchElement {
            id: 5,
            page_index: 0,
            seed: 5005,
            kind: SketchKind::Diamond {
                bounds: rect,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });
        doc.add_element(SketchElement {
            id: 6,
            page_index: 0,
            seed: 6006,
            kind: SketchKind::Callout {
                bounds: rect,
                tail: Some(Point2D { x: 55.0, y: 120.0 }),
                text: String::from("Callout"),
                font: SketchFontFamily::HandLettered,
                font_size_pt: 12.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });
        doc.add_element(SketchElement {
            id: 7,
            page_index: 0,
            seed: 7007,
            kind: SketchKind::FreeText {
                bounds: rect,
                text: String::from("Note"),
                font: SketchFontFamily::Roboto,
                font_size_pt: 14.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });
        (rect, doc)
    }

    #[test]
    fn translate_element_moves_all_seven_variants_and_preserves_seed() {
        let (rect, mut doc) = sample_all_seven_variants();
        let dx = 12.5_f32;
        let dy = -7.5_f32;
        for id in 1..=7 {
            assert!(
                doc.translate_element(id, dx, dy),
                "translate_element must succeed for id {id}"
            );
        }

        assert!(!doc.translate_element(999, dx, dy), "missing id must fail");
        assert!(
            !doc.translate_element(1, f32::NAN, 1.0),
            "NaN dx must be rejected"
        );
        assert!(
            !doc.translate_element(1, 1.0, f32::INFINITY),
            "infinite dy must be rejected"
        );
        assert!(
            doc.element_mut(999).is_none(),
            "missing element_mut is None"
        );

        let expected_rect = PageRectPt {
            left: rect.left + dx,
            top: rect.top + dy,
            right: rect.right + dx,
            bottom: rect.bottom + dy,
        };

        for elem in &doc.elements {
            match (elem.id, &elem.kind) {
                (1, SketchKind::Ink { samples }) => {
                    assert_eq!(elem.seed, 1001, "seed must stay unchanged");
                    assert_eq!(samples[0].point, Point2D { x: 17.5, y: 7.5 });
                    assert_eq!(samples[1].point, Point2D { x: 37.5, y: 27.5 });
                }
                (2, SketchKind::Line { start, end, .. }) => {
                    assert_eq!(elem.seed, 2002, "seed must stay unchanged");
                    assert_eq!(*start, Point2D { x: 22.5, y: 12.5 });
                    assert_eq!(*end, Point2D { x: 72.5, y: 62.5 });
                }
                (3, SketchKind::Rectangle { bounds, .. }) => {
                    assert_eq!(elem.seed, 3003, "seed must stay unchanged");
                    assert_eq!(*bounds, expected_rect);
                }
                (4, SketchKind::Ellipse { bounds, .. }) => {
                    assert_eq!(elem.seed, 4004, "seed must stay unchanged");
                    assert_eq!(*bounds, expected_rect);
                }
                (5, SketchKind::Diamond { bounds, .. }) => {
                    assert_eq!(elem.seed, 5005, "seed must stay unchanged");
                    assert_eq!(*bounds, expected_rect);
                }
                (6, SketchKind::Callout { bounds, tail, .. }) => {
                    assert_eq!(elem.seed, 6006, "seed must stay unchanged");
                    assert_eq!(*bounds, expected_rect);
                    assert_eq!(*tail, Some(Point2D { x: 67.5, y: 112.5 }));
                }
                (7, SketchKind::FreeText { bounds, .. }) => {
                    assert_eq!(elem.seed, 7007, "seed must stay unchanged");
                    assert_eq!(*bounds, expected_rect);
                }
                other => panic!("unexpected element state: {other:?}"),
            }
        }
    }

    #[test]
    fn serde_defaults_missing_rotation_deg_to_zero() {
        let legacy_rect = r#"{
            "id": 1, "page_index": 0, "seed": 7,
            "kind": { "Rectangle": { "bounds": { "left": 10.0, "top": 20.0, "right": 50.0, "bottom": 60.0 }, "corner_radius_pt": 4.0 } },
            "style": { "stroke": { "r": 17, "g": 24, "b": 39, "a": 255 }, "fill": null, "fill_style": "None", "stroke_pattern": "Solid", "stroke_width_pt": 2.0, "roughness": 1.0, "bowing": 1.0, "opacity": 1.0 }
        }"#;
        let parsed: SketchElement = serde_json::from_str(legacy_rect).expect("legacy rect");
        assert!(matches!(
            parsed.kind,
            SketchKind::Rectangle { rotation_deg, .. } if rotation_deg == 0.0
        ));

        let legacy_ft = r#"{
            "id": 2, "page_index": 0, "seed": 8,
            "kind": { "FreeText": { "bounds": { "left": 10.0, "top": 20.0, "right": 90.0, "bottom": 44.0 }, "text": "Hi", "font": "Roboto", "font_size_pt": 14.0 } },
            "style": { "stroke": { "r": 17, "g": 24, "b": 39, "a": 255 }, "fill": null, "fill_style": "None", "stroke_pattern": "Solid", "stroke_width_pt": 2.0, "roughness": 1.0, "bowing": 1.0, "opacity": 1.0 }
        }"#;
        let parsed_ft: SketchElement = serde_json::from_str(legacy_ft).expect("legacy freetext");
        assert!(matches!(
            parsed_ft.kind,
            SketchKind::FreeText { rotation_deg, .. } if rotation_deg == 0.0
        ));
    }
}
