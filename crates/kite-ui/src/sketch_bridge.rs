//! Bridge between `kite-sketch` deterministic Sketch-Vector geometry, Slint UI
//! vector overlays, per-tab undo/redo history, and ISO 32000 PDF `/AP` saves.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use kite_core_types::{PageIndex, PageRectPt, Point2D, Rgba8, TextCharBox};
use kite_sketch::{
    build_render_plan, geometry::apply_stroke_pattern, pdf_export, ArrowHeadStyle, ElementId,
    FillStyle, InkSample, SketchDocument, SketchElement, SketchFontFamily, SketchKind, SketchStyle,
    StrokePattern, VectorOp,
};

use crate::compositor::{PageLayoutRect, ViewportWindow};
use crate::stylus::SketchTool;
use crate::UiError;

/// Default maximum number of undo/redo snapshots retained per open tab.
const DEFAULT_UNDO_HISTORY_LIMIT: usize = 64;

pub(crate) const SKETCH_STROKE_COLORS: [Rgba8; 6] = [
    Rgba8::new(17, 24, 39, 255),   // 0: #111827 slate
    Rgba8::new(220, 38, 38, 255),  // 1: #dc2626 red
    Rgba8::new(37, 99, 235, 255),  // 2: #2563eb blue
    Rgba8::new(22, 163, 74, 255),  // 3: #16a34a green
    Rgba8::new(217, 119, 6, 255),  // 4: #d97706 amber
    Rgba8::new(147, 51, 234, 255), // 5: #9333ea purple
];

pub(crate) const SKETCH_FILL_COLORS: [Option<Rgba8>; 6] = [
    None,                                 // 0: transparent / auto
    Some(Rgba8::new(254, 240, 138, 255)), // 1: #fef08a yellow
    Some(Rgba8::new(186, 230, 253, 255)), // 2: #bae6fd blue
    Some(Rgba8::new(187, 247, 208, 255)), // 3: #bbf7d0 green
    Some(Rgba8::new(254, 205, 211, 255)), // 4: #fecdd3 rose
    Some(Rgba8::new(233, 213, 255, 255)), // 5: #e9d5ff purple
];

pub(crate) const SKETCH_STROKE_WIDTHS_PT: [f32; 3] = [1.5, 2.5, 4.5];
pub(crate) const SKETCH_OPACITIES: [f32; 2] = [1.0, 0.42];

/// Composes a [`SketchStyle`] from toolbar palette, fill, width, pattern, and opacity indices.
pub fn compose_sketch_style_with_opacity(
    stroke_color_idx: usize,
    fill_color_idx: usize,
    fill_style_idx: usize,
    stroke_width_idx: usize,
    stroke_pattern_idx: usize,
    stroke_opacity_idx: usize,
) -> SketchStyle {
    let mut style = compose_sketch_style(
        stroke_color_idx,
        fill_color_idx,
        fill_style_idx,
        stroke_width_idx,
        stroke_pattern_idx,
    );
    style.opacity = SKETCH_OPACITIES[stroke_opacity_idx % SKETCH_OPACITIES.len()];
    style
}

/// Composes a [`SketchStyle`] from toolbar palette, fill, width, and pattern indices.
pub fn compose_sketch_style(
    stroke_color_idx: usize,
    fill_color_idx: usize,
    fill_style_idx: usize,
    stroke_width_idx: usize,
    stroke_pattern_idx: usize,
) -> SketchStyle {
    let stroke = SKETCH_STROKE_COLORS[stroke_color_idx % SKETCH_STROKE_COLORS.len()];
    let fill_base = SKETCH_FILL_COLORS[fill_color_idx % SKETCH_FILL_COLORS.len()].unwrap_or(stroke);
    let stroke_width_pt = SKETCH_STROKE_WIDTHS_PT[stroke_width_idx % SKETCH_STROKE_WIDTHS_PT.len()];
    let (fill_style, fill) = match fill_style_idx % 4 {
        1 => (
            FillStyle::Solid,
            Some(Rgba8::new(fill_base.r, fill_base.g, fill_base.b, 72)),
        ),
        2 => (
            FillStyle::Hachure,
            Some(Rgba8::new(fill_base.r, fill_base.g, fill_base.b, 185)),
        ),
        3 => (
            FillStyle::CrossHatch,
            Some(Rgba8::new(fill_base.r, fill_base.g, fill_base.b, 185)),
        ),
        _ => (FillStyle::None, None),
    };
    let stroke_pattern = match stroke_pattern_idx % 3 {
        1 => StrokePattern::Dashed,
        2 => StrokePattern::Dotted,
        _ => StrokePattern::Solid,
    };
    SketchStyle {
        stroke,
        fill,
        fill_style,
        stroke_pattern,
        stroke_width_pt,
        roughness: 1.0,
        bowing: 1.0,
        opacity: 1.0,
    }
}

/// Computes accurate multi-line `FreeText`/`Callout` bounds using wrapped line count and
/// font size so committed multi-line text never overflows or clips behind adjacent chrome.
#[must_use]
pub fn compute_wrapped_text_bounds(
    anchor_pt: Point2D,
    text: &str,
    font: SketchFontFamily,
    font_size_pt: f32,
    max_width_pt: f32,
) -> PageRectPt {
    let size = font_size_pt.max(8.0);
    let est_chars = text
        .lines()
        .map(|l| l.chars().count())
        .max()
        .unwrap_or(1)
        .min(200);
    let width = (f32::from(u16::try_from(est_chars).unwrap_or(200)) * size * 0.58)
        .clamp(96.0, max_width_pt.max(120.0));
    let probe_rect = PageRectPt {
        left: anchor_pt.x,
        top: anchor_pt.y,
        right: anchor_pt.x + width,
        bottom: anchor_pt.y + 1000.0,
    };
    let plan = kite_sketch::layout_text(text, font, size, Rgba8::new(0, 0, 0, 255), probe_rect);
    let lines = plan.wrapped_lines.len().max(1);
    let height = (f32::from(u16::try_from(lines.min(200)).unwrap_or(1)) * size * 1.38 + 10.0)
        .max(size * 1.6);
    PageRectPt {
        left: anchor_pt.x,
        top: anchor_pt.y,
        right: anchor_pt.x + width,
        bottom: anchor_pt.y + height,
    }
}

/// Updates an existing `FreeText` or `Callout` element's text and expands wrapped bounds
/// with a single undo snapshot when committed from the inline multi-line composer.
pub(crate) fn apply_inline_text_edit(
    tab: &mut crate::workspace::TabDocument,
    edit_id: ElementId,
    trimmed: &str,
) {
    let pre_doc = tab.annotations.clone();
    let mut updated = false;
    if let Some(el) = tab
        .annotations
        .elements
        .iter_mut()
        .find(|e| e.id == edit_id)
    {
        match &mut el.kind {
            SketchKind::FreeText {
                bounds,
                text,
                font: ef,
                font_size_pt: es,
                ..
            } => {
                let fit = compute_wrapped_text_bounds(
                    Point2D {
                        x: bounds.left,
                        y: bounds.top,
                    },
                    trimmed,
                    *ef,
                    *es,
                    320.0,
                );
                trimmed.clone_into(text);
                bounds.right = bounds.right.max(fit.right);
                bounds.bottom = bounds.bottom.max(fit.bottom);
                updated = true;
            }
            SketchKind::Callout {
                bounds,
                text,
                font: ef,
                font_size_pt: es,
                ..
            } => {
                let fit = compute_wrapped_text_bounds(
                    Point2D {
                        x: bounds.left,
                        y: bounds.top,
                    },
                    trimmed,
                    *ef,
                    *es,
                    260.0,
                );
                trimmed.clone_into(text);
                bounds.right = bounds.right.max(fit.right);
                bounds.bottom = bounds.bottom.max(fit.bottom);
                updated = true;
            }
            _ => {}
        }
    }
    if updated {
        tab.undo_redo.push_snapshot(&pre_doc);
        tab.dirty = true;
    }
}

/// Viewport-positioned vector path ready for Slint `Path` rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct UiSketchPath {
    /// SVG path command string (`M`, `L`, `C`, `Z`) in viewport-local pixel coordinates.
    pub path_data: String,
    /// Stroke color (alpha already modulated by element opacity).
    pub stroke_color: Rgba8,
    /// Stroke width in logical viewport pixels (`0.0` when fill-only).
    pub stroke_width_px: f32,
    /// Optional interior fill color (alpha already modulated by element opacity).
    pub fill_color: Option<Rgba8>,
    /// Original element opacity multiplier in `0.0..=1.0`.
    pub opacity: f32,
}

/// Viewport-positioned text annotation label ready for Slint `Text` rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct UiSketchText {
    /// Annotation text string.
    pub text: String,
    /// Left edge in viewport-local pixels.
    pub x_px: f32,
    /// Top edge in viewport-local pixels.
    pub y_px: f32,
    /// Layout box width in viewport-local pixels.
    pub width_px: f32,
    /// Layout box height in viewport-local pixels.
    pub height_px: f32,
    /// Font size in viewport-local pixels.
    pub font_size_px: f32,
    /// Embedded typography family (`HandLettered` or `Roboto`).
    pub font_family: SketchFontFamily,
    /// Text color (alpha already modulated by element opacity).
    pub color: Rgba8,
    /// Original element opacity multiplier in `0.0..=1.0`.
    pub opacity: f32,
    /// Clockwise rotation angle in degrees around the box center.
    pub rotation_deg: f32,
}

/// Complete vector and text overlay payload for one reading pane.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PaneSketchOverlay {
    /// Committed annotation vector paths visible in the pane.
    pub paths: Vec<UiSketchPath>,
    /// Committed annotation text labels visible in the pane.
    pub texts: Vec<UiSketchText>,
}

/// Optional active drawing preview rendered on top of committed annotations.
#[derive(Debug, Clone, Copy)]
pub struct LiveSketchPreview<'a> {
    /// Active freehand ink stroke `(page_index, samples, predicted_tip_pt, style)`.
    pub live_ink: Option<(PageIndex, &'a [InkSample], Option<Point2D>, &'a SketchStyle)>,
    /// Active shape drag preview `(tool, page_index, start_pt, current_pt, style, seed)`.
    pub live_shape: Option<(
        SketchTool,
        PageIndex,
        Point2D,
        Point2D,
        &'a SketchStyle,
        u64,
    )>,
    /// Currently selected annotation element ID highlighted with a dashed cobalt frame.
    pub selected_element_id: Option<ElementId>,
}

/// Converts a top-down PDF page coordinate (`pt`) on `layout` into viewport-local pixels.
pub fn page_pt_to_viewport_px(
    layout: &PageLayoutRect,
    scroll_y_px: f32,
    rotation_steps_cw: u8,
    pt: Point2D,
) -> Point2D {
    page_pt_to_viewport_px_2d(layout, 0.0, scroll_y_px, rotation_steps_cw, pt)
}

/// Converts a top-down PDF page coordinate (`pt`) on `layout` into 2D-scrolled viewport-local pixels.
#[expect(
    clippy::similar_names,
    reason = "explicit horizontal and vertical scroll offsets"
)]
pub fn page_pt_to_viewport_px_2d(
    layout: &PageLayoutRect,
    scroll_x_px: f32,
    scroll_y_px: f32,
    rotation_steps_cw: u8,
    pt: Point2D,
) -> Point2D {
    let safe_scroll_x = if scroll_x_px.is_finite() {
        scroll_x_px.max(0.0)
    } else {
        0.0
    };
    let safe_scroll_y = if scroll_y_px.is_finite() {
        scroll_y_px.max(0.0)
    } else {
        0.0
    };
    let scale = layout.scale_px_per_pt.max(0.01);
    let sx = pt.x * scale;
    let sy = pt.y * scale;
    let (dx, dy) = match rotation_steps_cw % 4 {
        1 => (layout.width_px - sy, sx),
        2 => (layout.width_px - sx, layout.height_px - sy),
        3 => (sy, layout.height_px - sx),
        _ => (sx, sy),
    };
    Point2D {
        x: layout.x_px - safe_scroll_x + dx,
        y: layout.y_px - safe_scroll_y + dy,
    }
}

/// Maps a viewport-local pixel coordinate `(horiz_px, vert_px)` to `(page_index, page_pt)`.
///
/// Returns `None` if the point lies outside every laid-out page card.
pub fn viewport_px_to_page_pt(
    layouts: &[PageLayoutRect],
    scroll_y_px: f32,
    rotation_steps_cw: u8,
    horiz_px: f32,
    vert_px: f32,
) -> Option<(PageIndex, Point2D)> {
    viewport_px_to_page_pt_2d(
        layouts,
        0.0,
        scroll_y_px,
        rotation_steps_cw,
        horiz_px,
        vert_px,
    )
}

/// Maps a 2D-scrolled viewport-local pixel coordinate `(horiz_px, vert_px)` to `(page_index, page_pt)`.
///
/// Returns `None` if the point lies outside every laid-out page card.
#[expect(
    clippy::similar_names,
    reason = "explicit horizontal and vertical scroll offsets"
)]
pub fn viewport_px_to_page_pt_2d(
    layouts: &[PageLayoutRect],
    scroll_x_px: f32,
    scroll_y_px: f32,
    rotation_steps_cw: u8,
    horiz_px: f32,
    vert_px: f32,
) -> Option<(PageIndex, Point2D)> {
    if !horiz_px.is_finite() || !vert_px.is_finite() {
        return None;
    }
    let safe_scroll_x = if scroll_x_px.is_finite() {
        scroll_x_px.max(0.0)
    } else {
        0.0
    };
    let safe_scroll_y = if scroll_y_px.is_finite() {
        scroll_y_px.max(0.0)
    } else {
        0.0
    };
    let canvas_x = horiz_px + safe_scroll_x;
    let canvas_y = vert_px + safe_scroll_y;

    let layout = layouts.iter().find(|r| {
        canvas_x >= r.x_px
            && canvas_x <= r.x_px + r.width_px
            && canvas_y >= r.y_px
            && canvas_y <= r.y_px + r.height_px
    })?;

    let dx = (canvas_x - layout.x_px).clamp(0.0, layout.width_px);
    let dy = (canvas_y - layout.y_px).clamp(0.0, layout.height_px);
    let scale = layout.scale_px_per_pt.max(0.01);

    let (raw_px_x, raw_px_y) = match rotation_steps_cw % 4 {
        1 => (dy, layout.width_px - dx),
        2 => (layout.width_px - dx, layout.height_px - dy),
        3 => (layout.height_px - dy, dx),
        _ => (dx, dy),
    };

    Some((
        layout.page_index,
        Point2D {
            x: raw_px_x / scale,
            y: raw_px_y / scale,
        },
    ))
}

/// Builds viewport-positioned [`UiSketchPath`] and [`UiSketchText`] overlays for all
/// visible pages in `layouts`, optionally appending a live ink/shape preview + 1-frame
/// predicted tip segment.
pub fn build_pane_sketch_overlays(
    doc: &SketchDocument,
    layouts: &[PageLayoutRect],
    scroll_y_px: f32,
    viewport_h_px: f32,
    rotation_steps_cw: u8,
    live_preview: Option<LiveSketchPreview<'_>>,
) -> (PaneSketchOverlay, Vec<UiSketchPath>) {
    build_pane_sketch_overlays_2d(
        doc,
        layouts,
        ViewportWindow {
            scroll_x_px: 0.0,
            scroll_y_px,
            width_px: f32::MAX,
            height_px: viewport_h_px,
        },
        rotation_steps_cw,
        live_preview,
    )
}

/// Builds 2D-scrolled viewport-positioned [`UiSketchPath`] and [`UiSketchText`] overlays,
/// culling pages outside `viewport` horizontally and vertically.
pub fn build_pane_sketch_overlays_2d(
    doc: &SketchDocument,
    layouts: &[PageLayoutRect],
    viewport: ViewportWindow,
    rotation_steps_cw: u8,
    live_preview: Option<LiveSketchPreview<'_>>,
) -> (PaneSketchOverlay, Vec<UiSketchPath>) {
    if layouts.is_empty()
        || !viewport.width_px.is_finite()
        || viewport.width_px <= 0.0
        || !viewport.height_px.is_finite()
        || viewport.height_px <= 0.0
    {
        return (PaneSketchOverlay::default(), Vec::new());
    }

    let safe_scroll_x = if viewport.scroll_x_px.is_finite() {
        viewport.scroll_x_px.max(0.0)
    } else {
        0.0
    };
    let safe_scroll_y = if viewport.scroll_y_px.is_finite() {
        viewport.scroll_y_px.max(0.0)
    } else {
        0.0
    };
    let vis_left = (safe_scroll_x - 200.0).max(0.0);
    let vis_right = if viewport.width_px >= f32::MAX - safe_scroll_x - 200.0 {
        f32::MAX
    } else {
        safe_scroll_x + viewport.width_px + 200.0
    };
    let vis_top = (safe_scroll_y - 200.0).max(0.0);
    let vis_bottom = if viewport.height_px >= f32::MAX - safe_scroll_y - 200.0 {
        f32::MAX
    } else {
        safe_scroll_y + viewport.height_px + 200.0
    };

    let mut overlay = PaneSketchOverlay::default();
    let mut live_paths = Vec::new();

    for layout in layouts {
        if layout.y_px + layout.height_px <= vis_top
            || layout.y_px >= vis_bottom
            || layout.x_px + layout.width_px <= vis_left
            || layout.x_px >= vis_right
        {
            continue;
        }

        for element in doc.elements_on_page(layout.page_index) {
            append_element_to_overlay(
                element,
                layout,
                safe_scroll_x,
                safe_scroll_y,
                rotation_steps_cw,
                &mut overlay,
            );
        }

        if let Some(preview) = live_preview {
            append_live_preview_for_page(
                doc,
                preview,
                layout,
                safe_scroll_x,
                safe_scroll_y,
                rotation_steps_cw,
                &mut live_paths,
            );
        }
    }

    (overlay, live_paths)
}

/// Builds a dashed cobalt (`#0a84ff`, alpha `220`) selection rectangle overlay path
/// around `element`'s rendered bounding box (padded by `4.0 pt` on all sides).
pub fn build_selection_box_overlay(
    element: &SketchElement,
    layout: &PageLayoutRect,
    scroll_y_px: f32,
    rotation_steps_cw: u8,
) -> Option<UiSketchPath> {
    build_selection_box_overlay_2d(element, layout, 0.0, scroll_y_px, rotation_steps_cw)
}

/// Builds a dashed cobalt (`#0a84ff`, alpha `220`) selection rectangle overlay path
/// around `element`'s rendered bounding box in 2D-scrolled viewport coordinates.
#[expect(
    clippy::similar_names,
    reason = "explicit horizontal and vertical scroll offsets"
)]
pub fn build_selection_box_overlay_2d(
    element: &SketchElement,
    layout: &PageLayoutRect,
    scroll_x_px: f32,
    scroll_y_px: f32,
    rotation_steps_cw: u8,
) -> Option<UiSketchPath> {
    if element.page_index != layout.page_index {
        return None;
    }
    let plan = build_render_plan(element);
    let bb = plan.bounding_box_pt;
    let pad = 4.0_f32;
    let left = bb.left - pad;
    let top = bb.top - pad;
    let right = bb.right + pad;
    let bottom = bb.bottom + pad;
    if !left.is_finite() || !top.is_finite() || !right.is_finite() || !bottom.is_finite() {
        return None;
    }

    let tl = Point2D { x: left, y: top };
    let tr = Point2D { x: right, y: top };
    let br = Point2D {
        x: right,
        y: bottom,
    };
    let bl = Point2D { x: left, y: bottom };
    let rect_ops = [
        VectorOp::MoveTo(tl),
        VectorOp::LineTo(tr),
        VectorOp::LineTo(br),
        VectorOp::LineTo(bl),
        VectorOp::LineTo(tl),
    ];
    let dashed_ops = apply_stroke_pattern(&rect_ops, StrokePattern::Dashed);
    if dashed_ops.is_empty() {
        return None;
    }
    let path_data = vector_ops_to_svg_path(
        &dashed_ops,
        layout,
        scroll_x_px,
        scroll_y_px,
        rotation_steps_cw,
    );
    if path_data.is_empty() {
        return None;
    }
    let scale = layout.scale_px_per_pt.max(0.01);
    Some(UiSketchPath {
        path_data,
        stroke_color: Rgba8::new(10, 132, 255, 220),
        stroke_width_px: (1.5 * scale).clamp(1.25, 2.5),
        fill_color: None,
        opacity: 1.0,
    })
}

fn append_live_preview_for_page(
    doc: &SketchDocument,
    preview: LiveSketchPreview<'_>,
    layout: &PageLayoutRect,
    scroll_x: f32,
    scroll_y: f32,
    rotation_steps_cw: u8,
    out_paths: &mut Vec<UiSketchPath>,
) {
    if let Some(selected_id) = preview.selected_element_id {
        if let Some(elem) = doc
            .elements_on_page(layout.page_index)
            .find(|e| e.id == selected_id)
        {
            if let Some(selection_path) =
                build_selection_box_overlay_2d(elem, layout, scroll_x, scroll_y, rotation_steps_cw)
            {
                out_paths.push(selection_path);
            }
        }
    }
    if let Some((page_index, samples, predicted_tip, style)) = preview.live_ink {
        if page_index == layout.page_index && !samples.is_empty() {
            let temp_element = SketchElement {
                id: 0,
                page_index,
                seed: 1,
                kind: SketchKind::Ink {
                    samples: samples.to_vec(),
                },
                style: style.clone(),
            };
            let mut temp_overlay = PaneSketchOverlay::default();
            append_element_to_overlay(
                &temp_element,
                layout,
                scroll_x,
                scroll_y,
                rotation_steps_cw,
                &mut temp_overlay,
            );
            out_paths.extend(temp_overlay.paths);

            // Append 1-frame predicted nib lead segment so ink stays glued to the stylus tip.
            if let (Some(last), Some(tip)) = (samples.last(), predicted_tip) {
                let dx = tip.x - last.point.x;
                let dy = tip.y - last.point.y;
                if (dx * dx + dy * dy) > 0.01 {
                    let p0 = page_pt_to_viewport_px_2d(
                        layout,
                        scroll_x,
                        scroll_y,
                        rotation_steps_cw,
                        last.point,
                    );
                    let p1 = page_pt_to_viewport_px_2d(
                        layout,
                        scroll_x,
                        scroll_y,
                        rotation_steps_cw,
                        tip,
                    );
                    let opacity = style.opacity.clamp(0.0, 1.0);
                    let mut path_data = String::with_capacity(40);
                    let _ = write!(
                        path_data,
                        "M {:.2} {:.2} L {:.2} {:.2}",
                        p0.x, p0.y, p1.x, p1.y
                    );
                    out_paths.push(UiSketchPath {
                        path_data,
                        stroke_color: modulate_alpha(style.stroke, opacity),
                        stroke_width_px: (style.stroke_width_pt * layout.scale_px_per_pt).max(0.75),
                        fill_color: None,
                        opacity,
                    });
                }
            }
        }
    }

    if let Some((tool, page_index, start_pt, current_pt, style, seed)) = preview.live_shape {
        if page_index == layout.page_index {
            if let Some(temp_element) =
                build_shape_element(0, page_index, seed, tool, start_pt, current_pt, style)
            {
                let mut temp_overlay = PaneSketchOverlay::default();
                append_element_to_overlay(
                    &temp_element,
                    layout,
                    scroll_x,
                    scroll_y,
                    rotation_steps_cw,
                    &mut temp_overlay,
                );
                out_paths.extend(temp_overlay.paths);
            }
        }
    }
}

/// Returns the topmost editable text annotation (`FreeText` or `Callout`) on `page_index`
/// whose bounds intersect `pt` within `tolerance_pt`, for double-click inline editing.
#[must_use]
pub fn hit_test_editable_text(
    doc: &SketchDocument,
    page_index: PageIndex,
    pt: Point2D,
    tolerance_pt: f32,
) -> Option<(ElementId, PageRectPt, String)> {
    if !pt.x.is_finite() || !pt.y.is_finite() {
        return None;
    }
    let tol = if tolerance_pt.is_finite() {
        tolerance_pt.max(0.0)
    } else {
        0.0
    };
    for element in doc.elements.iter().rev() {
        if element.page_index != page_index {
            continue;
        }
        let (bounds, text, rotation_deg) = match &element.kind {
            SketchKind::FreeText {
                bounds,
                text,
                rotation_deg,
                ..
            }
            | SketchKind::Callout {
                bounds,
                text,
                rotation_deg,
                ..
            } => (*bounds, text, *rotation_deg),
            _ => continue,
        };
        if !bounds.left.is_finite()
            || !bounds.top.is_finite()
            || !bounds.right.is_finite()
            || !bounds.bottom.is_finite()
        {
            continue;
        }
        let norm = normalize_page_rect(bounds);
        let center = Point2D {
            x: f32::midpoint(norm.left, norm.right),
            y: f32::midpoint(norm.top, norm.bottom),
        };
        let local_pt = kite_sketch::geometry::rotate_point_deg(pt, center, -rotation_deg);
        if local_pt.x >= norm.left - tol
            && local_pt.x <= norm.right + tol
            && local_pt.y >= norm.top - tol
            && local_pt.y <= norm.bottom + tol
        {
            return Some((element.id, norm, text.clone()));
        }
    }
    None
}

#[derive(Debug, Clone)]
struct DragTextLineBand {
    top: f32,
    bottom: f32,
    chars: Vec<TextCharBox>,
}

fn normalize_page_rect(rect: PageRectPt) -> PageRectPt {
    PageRectPt {
        left: rect.left.min(rect.right),
        top: rect.top.min(rect.bottom),
        right: rect.left.max(rect.right),
        bottom: rect.top.max(rect.bottom),
    }
}

fn group_chars_into_line_bands(chars: &[TextCharBox]) -> Vec<DragTextLineBand> {
    let mut valid: Vec<TextCharBox> = chars
        .iter()
        .copied()
        .filter(|c| {
            c.ch != '\0'
                && (!c.ch.is_control() || c.ch == ' ' || c.ch == '\t')
                && c.bounds_pt.left.is_finite()
                && c.bounds_pt.top.is_finite()
                && c.bounds_pt.right.is_finite()
                && c.bounds_pt.bottom.is_finite()
        })
        .map(|c| TextCharBox {
            ch: c.ch,
            bounds_pt: normalize_page_rect(c.bounds_pt),
        })
        .collect();

    if valid.is_empty() {
        return Vec::new();
    }

    valid.sort_by(|a, b| {
        let cy_a = f32::midpoint(a.bounds_pt.top, a.bounds_pt.bottom);
        let cy_b = f32::midpoint(b.bounds_pt.top, b.bounds_pt.bottom);
        cy_a.total_cmp(&cy_b)
            .then_with(|| a.bounds_pt.left.total_cmp(&b.bounds_pt.left))
    });

    let mut raw_bands: Vec<Vec<TextCharBox>> = Vec::new();
    for ch in valid {
        let ch_cy = f32::midpoint(ch.bounds_pt.top, ch.bounds_pt.bottom);
        let ch_h = (ch.bounds_pt.bottom - ch.bounds_pt.top).abs().max(4.0);
        let placed = if let Some(last_band) = raw_bands.last_mut() {
            let count =
                f32::from(u16::try_from(last_band.len().min(usize::from(u16::MAX))).unwrap_or(1));
            let band_cy = last_band
                .iter()
                .map(|c| f32::midpoint(c.bounds_pt.top, c.bounds_pt.bottom))
                .sum::<f32>()
                / count;
            let band_h = last_band
                .iter()
                .map(|c| (c.bounds_pt.bottom - c.bounds_pt.top).abs().max(4.0))
                .sum::<f32>()
                / count;
            if (ch_cy - band_cy).abs() <= 0.55 * ch_h.min(band_h) {
                last_band.push(ch);
                true
            } else {
                false
            }
        } else {
            false
        };
        if !placed {
            raw_bands.push(vec![ch]);
        }
    }

    raw_bands
        .into_iter()
        .map(|mut band| {
            band.sort_by(|a, b| a.bounds_pt.left.total_cmp(&b.bounds_pt.left));
            let mut top = f32::INFINITY;
            let mut bottom = f32::NEG_INFINITY;
            for c in &band {
                top = top.min(c.bounds_pt.top);
                bottom = bottom.max(c.bounds_pt.bottom);
            }
            DragTextLineBand {
                top,
                bottom,
                chars: band,
            }
        })
        .collect()
}

/// Selects extracted PDF characters between `start_pt` and `end_pt` in reading order across
/// line bands, joining multi-line runs with `'\n'` and merging each line's selected character
/// boxes into a single highlight rectangle.
#[must_use]
pub fn collect_text_selection_in_drag(
    chars: &[TextCharBox],
    start_pt: Point2D,
    end_pt: Point2D,
) -> (String, Vec<PageRectPt>) {
    if chars.is_empty()
        || !start_pt.x.is_finite()
        || !start_pt.y.is_finite()
        || !end_pt.x.is_finite()
        || !end_pt.y.is_finite()
    {
        return (String::new(), Vec::new());
    }

    let bands = group_chars_into_line_bands(chars);
    if bands.is_empty() {
        return (String::new(), Vec::new());
    }

    let min_y = start_pt.y.min(end_pt.y);
    let max_y = start_pt.y.max(end_pt.y);
    let matching_indices: Vec<usize> = bands
        .iter()
        .enumerate()
        .filter_map(|(idx, band)| (band.bottom >= min_y && band.top <= max_y).then_some(idx))
        .collect();

    let Some(&first_idx) = matching_indices.first() else {
        return (String::new(), Vec::new());
    };
    let last_idx = matching_indices[matching_indices.len() - 1];

    let (top_x, bottom_x) = if start_pt.y <= end_pt.y {
        (start_pt.x, end_pt.x)
    } else {
        (end_pt.x, start_pt.x)
    };
    let single_x_min = start_pt.x.min(end_pt.x);
    let single_x_max = start_pt.x.max(end_pt.x);

    let mut selected_text = String::new();
    let mut highlight_rects = Vec::new();

    for (idx, band) in bands.iter().enumerate().take(last_idx + 1).skip(first_idx) {
        let mut line_text = String::new();
        let mut line_rect: Option<PageRectPt> = None;

        for ch_box in &band.chars {
            let cx = f32::midpoint(ch_box.bounds_pt.left, ch_box.bounds_pt.right);
            let in_range = if first_idx == last_idx {
                cx >= single_x_min && cx <= single_x_max
            } else if idx == first_idx {
                cx >= top_x
            } else if idx == last_idx {
                cx <= bottom_x
            } else {
                true
            };
            if !in_range {
                continue;
            }
            line_text.push(ch_box.ch);
            line_rect = Some(match line_rect {
                None => ch_box.bounds_pt,
                Some(acc) => PageRectPt {
                    left: acc.left.min(ch_box.bounds_pt.left),
                    top: acc.top.min(ch_box.bounds_pt.top),
                    right: acc.right.max(ch_box.bounds_pt.right),
                    bottom: acc.bottom.max(ch_box.bounds_pt.bottom),
                },
            });
        }

        if let Some(rect) = line_rect {
            if !selected_text.is_empty() {
                selected_text.push('\n');
            }
            selected_text.push_str(&line_text);
            highlight_rects.push(rect);
        }
    }

    (selected_text, highlight_rects)
}

/// Constructs a [`SketchElement`] from a shape drag `(start_pt, end_pt)` and [`SketchTool`].
pub fn build_shape_element(
    id: ElementId,
    page_index: PageIndex,
    seed: u64,
    tool: SketchTool,
    start_pt: Point2D,
    end_pt: Point2D,
    style: &SketchStyle,
) -> Option<SketchElement> {
    let bounds = PageRectPt {
        left: start_pt.x.min(end_pt.x),
        top: start_pt.y.min(end_pt.y),
        right: start_pt.x.max(end_pt.x).max(start_pt.x.min(end_pt.x) + 1.0),
        bottom: start_pt.y.max(end_pt.y).max(start_pt.y.min(end_pt.y) + 1.0),
    };
    let kind = match tool {
        SketchTool::Arrow => SketchKind::Line {
            start: start_pt,
            end: end_pt,
            arrow: ArrowHeadStyle::Single,
        },
        SketchTool::Box => SketchKind::Rectangle {
            bounds,
            corner_radius_pt: 4.0,
            rotation_deg: 0.0,
        },
        SketchTool::Diamond => SketchKind::Diamond {
            bounds,
            rotation_deg: 0.0,
        },
        SketchTool::Ellipse => SketchKind::Ellipse {
            bounds,
            rotation_deg: 0.0,
        },
        SketchTool::Callout => SketchKind::Callout {
            bounds,
            tail: Some(Point2D {
                x: (bounds.left - 18.0).max(4.0),
                y: bounds.bottom + 14.0,
            }),
            text: String::from("Callout"),
            font: SketchFontFamily::HandLettered,
            font_size_pt: 14.0,
            rotation_deg: 0.0,
        },
        _ => return None,
    };

    Some(SketchElement {
        id,
        page_index,
        seed,
        kind,
        style: style.clone(),
    })
}

fn vector_ops_to_svg_path(
    ops: &[VectorOp],
    layout: &PageLayoutRect,
    scroll_x: f32,
    scroll_y: f32,
    rotation_steps_cw: u8,
) -> String {
    let mut svg = String::with_capacity(ops.len() * 24);
    for (idx, op) in ops.iter().enumerate() {
        if idx > 0 {
            svg.push(' ');
        }
        match *op {
            VectorOp::MoveTo(pt) => {
                let p =
                    page_pt_to_viewport_px_2d(layout, scroll_x, scroll_y, rotation_steps_cw, pt);
                let _ = write!(svg, "M {:.2} {:.2}", p.x, p.y);
            }
            VectorOp::LineTo(pt) => {
                let p =
                    page_pt_to_viewport_px_2d(layout, scroll_x, scroll_y, rotation_steps_cw, pt);
                let _ = write!(svg, "L {:.2} {:.2}", p.x, p.y);
            }
            VectorOp::CubicTo { c1, c2, to } => {
                let p1 =
                    page_pt_to_viewport_px_2d(layout, scroll_x, scroll_y, rotation_steps_cw, c1);
                let p2 =
                    page_pt_to_viewport_px_2d(layout, scroll_x, scroll_y, rotation_steps_cw, c2);
                let p3 =
                    page_pt_to_viewport_px_2d(layout, scroll_x, scroll_y, rotation_steps_cw, to);
                let _ = write!(
                    svg,
                    "C {:.2} {:.2} {:.2} {:.2} {:.2} {:.2}",
                    p1.x, p1.y, p2.x, p2.y, p3.x, p3.y
                );
            }
            VectorOp::Close => {
                svg.push('Z');
            }
            _ => {}
        }
    }
    svg
}

fn append_element_to_overlay(
    element: &SketchElement,
    layout: &PageLayoutRect,
    scroll_x: f32,
    scroll_y: f32,
    rotation_steps_cw: u8,
    overlay: &mut PaneSketchOverlay,
) {
    let plan = build_render_plan(element);
    let opacity = element.style.opacity.clamp(0.0, 1.0);
    let scale = layout.scale_px_per_pt.max(0.01);

    for vpath in &plan.paths {
        if vpath.ops.is_empty() {
            continue;
        }
        let svg = vector_ops_to_svg_path(&vpath.ops, layout, scroll_x, scroll_y, rotation_steps_cw);

        let (stroke_color, stroke_width_px) = match vpath.stroke {
            Some((c, w_pt)) => (c, (w_pt * scale).max(0.5)),
            None => (Rgba8::new(0, 0, 0, 0), 0.0),
        };

        overlay.paths.push(UiSketchPath {
            path_data: svg,
            stroke_color,
            stroke_width_px,
            fill_color: vpath.fill,
            opacity,
        });
    }

    if let Some(text_plan) = &plan.text {
        let mid_pt = Point2D {
            x: f32::midpoint(text_plan.bounds_pt.left, text_plan.bounds_pt.right),
            y: f32::midpoint(text_plan.bounds_pt.top, text_plan.bounds_pt.bottom),
        };
        let center_px =
            page_pt_to_viewport_px_2d(layout, scroll_x, scroll_y, rotation_steps_cw, mid_pt);
        let raw_w = (text_plan.bounds_pt.right - text_plan.bounds_pt.left).abs() * scale;
        let raw_h = (text_plan.bounds_pt.bottom - text_plan.bounds_pt.top).abs() * scale;
        let width_px = raw_w.max(24.0);
        let height_px = raw_h.max(16.0);
        let x_px = center_px.x - width_px * 0.5;
        let y_px = center_px.y - height_px * 0.5;
        let rotation_deg = kite_sketch::geometry::normalize_rotation_deg(
            text_plan.rotation_deg + f32::from(rotation_steps_cw % 4) * 90.0,
        );

        let fallback_text = match &element.kind {
            SketchKind::FreeText { text, .. } | SketchKind::Callout { text, .. } => text.as_str(),
            _ => "",
        };
        let display_text = if text_plan.wrapped_lines.is_empty() {
            fallback_text.to_owned()
        } else {
            text_plan.wrapped_lines.join("\n")
        };
        if !display_text.is_empty() {
            overlay.texts.push(UiSketchText {
                text: display_text,
                x_px,
                y_px,
                width_px,
                height_px,
                font_size_px: (text_plan.font_size_pt * scale).max(6.0),
                font_family: text_plan.font,
                color: text_plan.color,
                opacity,
                rotation_deg,
            });
        }
    }
}

fn modulate_alpha(color: Rgba8, opacity: f32) -> Rgba8 {
    let scaled = (f32::from(color.a) * opacity.clamp(0.0, 1.0))
        .round()
        .clamp(0.0, 255.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "scaled is finite and clamped to 0.0..=255.0"
    )]
    let a = scaled as u8;
    Rgba8::new(color.r, color.g, color.b, a)
}

/// Compact element-level diff capturing only added, removed, or modified elements.
#[derive(Debug, Clone, PartialEq)]
struct SketchDelta {
    /// Element IDs removed when rolling back to the prior state.
    remove_ids: Vec<ElementId>,
    /// `(index, element)` pairs restored or inserted when applying the inverse delta.
    restore_elements: Vec<(usize, SketchElement)>,
}

#[derive(Debug, Clone, PartialEq)]
enum HistoryEntry {
    PendingFull(SketchDocument),
    Delta(SketchDelta),
}

fn compute_reverse_delta(before: &SketchDocument, after: &SketchDocument) -> SketchDelta {
    let mut after_map: HashMap<ElementId, &SketchElement> =
        HashMap::with_capacity(after.elements.len());
    for el in &after.elements {
        after_map.insert(el.id, el);
    }
    let mut before_ids = std::collections::HashSet::with_capacity(before.elements.len());
    let mut restore_elements = Vec::new();
    for (idx, el) in before.elements.iter().enumerate() {
        before_ids.insert(el.id);
        match after_map.get(&el.id) {
            Some(&after_el) if *after_el == *el => {}
            _ => restore_elements.push((idx, el.clone())),
        }
    }
    let mut remove_ids = Vec::new();
    for el in &after.elements {
        if !before_ids.contains(&el.id) {
            remove_ids.push(el.id);
        }
    }
    SketchDelta {
        remove_ids,
        restore_elements,
    }
}

fn apply_delta_transition(
    current: &SketchDocument,
    delta: &SketchDelta,
) -> (SketchDocument, SketchDelta) {
    let mut prev = current.clone();
    if !delta.remove_ids.is_empty() {
        let remove_set: std::collections::HashSet<ElementId> =
            delta.remove_ids.iter().copied().collect();
        prev.elements.retain(|el| !remove_set.contains(&el.id));
    }
    let mut restore_map: HashMap<ElementId, usize> =
        HashMap::with_capacity(delta.restore_elements.len());
    for &(orig_idx, ref el) in &delta.restore_elements {
        restore_map.insert(el.id, orig_idx);
    }
    for el in &mut prev.elements {
        if let Some(&idx_hint) = restore_map.get(&el.id) {
            if let Some((_, replacement)) = delta
                .restore_elements
                .iter()
                .find(|(idx, rel)| *idx == idx_hint && rel.id == el.id)
            {
                *el = replacement.clone();
                restore_map.remove(&el.id);
            }
        }
    }
    for &(orig_idx, ref el) in &delta.restore_elements {
        if restore_map.contains_key(&el.id) {
            let insert_at = orig_idx.min(prev.elements.len());
            prev.elements.insert(insert_at, el.clone());
        }
    }
    let inverse = compute_reverse_delta(current, &prev);
    (prev, inverse)
}

/// Bounded per-tab delta-compressed undo/redo stack for [`SketchDocument`] edits.
#[derive(Debug, Clone, PartialEq)]
pub struct UndoRedoStack {
    undo_stack: Vec<HistoryEntry>,
    redo_stack: Vec<SketchDelta>,
    max_depth: usize,
}

impl Default for UndoRedoStack {
    fn default() -> Self {
        Self::new()
    }
}

impl UndoRedoStack {
    /// Creates an empty [`UndoRedoStack`] with a bounded 64-step history.
    pub fn new() -> Self {
        Self::with_max_depth(DEFAULT_UNDO_HISTORY_LIMIT)
    }

    /// Creates an empty [`UndoRedoStack`] retaining up to `max_depth` steps.
    pub fn with_max_depth(max_depth: usize) -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            max_depth: max_depth.max(1),
        }
    }

    /// Records `snapshot` prior to mutating the active [`SketchDocument`] and clears redo history.
    ///
    /// Automatically compresses any preceding full snapshot into a lightweight element delta
    /// so long annotation sessions do not hold `max_depth` full document clones in RAM.
    pub fn push_snapshot(&mut self, snapshot: &SketchDocument) {
        if let Some(last) = self.undo_stack.last_mut() {
            if let HistoryEntry::PendingFull(older) = last {
                let delta = compute_reverse_delta(older, snapshot);
                *last = HistoryEntry::Delta(delta);
            }
        }
        if self.undo_stack.len() >= self.max_depth {
            let overflow = self.undo_stack.len() + 1 - self.max_depth;
            self.undo_stack.drain(0..overflow);
        }
        self.undo_stack
            .push(HistoryEntry::PendingFull(snapshot.clone()));
        self.redo_stack.clear();
    }

    /// Reverts `current` to the previous state, pushing the forward delta onto the redo stack.
    ///
    /// Returns `true` if an undo step was applied.
    pub fn undo(&mut self, current: &mut SketchDocument) -> bool {
        let Some(entry) = self.undo_stack.pop() else {
            return false;
        };
        let prev = match entry {
            HistoryEntry::PendingFull(prev_doc) => {
                let forward_delta = compute_reverse_delta(current, &prev_doc);
                self.redo_stack.push(forward_delta);
                prev_doc
            }
            HistoryEntry::Delta(rev_delta) => {
                let (prev_doc, forward_delta) = apply_delta_transition(current, &rev_delta);
                self.redo_stack.push(forward_delta);
                prev_doc
            }
        };
        *current = prev;
        true
    }

    /// Re-applies the next step from the redo stack, pushing its reverse delta onto the undo stack.
    ///
    /// Returns `true` if a redo step was applied.
    pub fn redo(&mut self, current: &mut SketchDocument) -> bool {
        let Some(forward_delta) = self.redo_stack.pop() else {
            return false;
        };
        let (next_doc, rev_delta) = apply_delta_transition(current, &forward_delta);
        if self.undo_stack.len() >= self.max_depth {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(HistoryEntry::Delta(rev_delta));
        *current = next_doc;
        true
    }

    /// Returns `true` when at least one undo step is available.
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Returns `true` when at least one redo step is available.
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Clears all stored undo and redo history.
    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }
}

/// Saves `annotations` embedded as portable ISO 32000 `/AP` streams + `/KiteMeta`
/// into `output_path` from either `source_bytes` or `source_pdf_path`.
///
/// # Errors
/// Returns [`UiError::NoSourcePdf`] if neither `source_bytes` nor `source_pdf_path` is provided,
/// [`UiError::Sketch`] if PDF annotation serialization fails, or [`UiError::Io`] on write failure.
pub fn save_tab_annotations_to_path(
    source_pdf_path: Option<&Path>,
    source_bytes: Option<&[u8]>,
    output_path: &Path,
    annotations: &SketchDocument,
) -> Result<(), UiError> {
    let base_bytes = crate::toolkit_bridge::resolve_pdf_bytes(source_pdf_path, source_bytes)?;
    let saved_bytes = pdf_export::save_annotations_to_pdf_bytes(&base_bytes, annotations)?;
    crate::toolkit_bridge::atomic_write_bytes(output_path, &saved_bytes)?;
    Ok(())
}

/// Live style mutation dispatched from `Style ▾` or `Text ▾` onto the selected annotation.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StylePatch {
    /// Update stroke color to `SKETCH_STROKE_COLORS[idx]`.
    StrokeColor(usize),
    /// Update fill color to `SKETCH_FILL_COLORS[idx]` (uses current/default fill style).
    FillColor {
        /// Index into `SKETCH_FILL_COLORS`.
        color_idx: usize,
        /// Current toolbar fill style index (used if switching from `None`).
        fill_style_idx: usize,
    },
    /// Update fill style (`0=None, 1=Solid, 2=Hachure, 3=CrossHatch`).
    FillStyle {
        /// Index into fill styles.
        fill_style_idx: usize,
        /// Current toolbar fill color index.
        fill_color_idx: usize,
    },
    /// Update stroke pattern (`0=Solid, 1=Dashed, 2=Dotted`).
    StrokePattern(usize),
    /// Update stroke width from `SKETCH_STROKE_WIDTHS_PT`.
    StrokeWidth(usize),
    /// Update opacity from `SKETCH_OPACITIES`.
    StrokeOpacity(usize),
    /// Set deterministic roughness seed.
    Seed(u64),
    /// Update annotation font family on `FreeText` / `Callout` elements.
    FontFamily(SketchFontFamily),
    /// Update annotation font size (clamped) on `FreeText` / `Callout` elements.
    FontSize(f32),
}

/// Result of attempting to apply a [`StylePatch`] to the currently selected annotation.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StyleApplyOutcome {
    /// No annotation is selected; tool default updated only.
    NoSelection,
    /// Selected ID no longer exists in the active tab (caller should clear selection).
    StaleSelection,
    /// Element matched but the requested property was unchanged or inapplicable.
    Unchanged,
    /// Element mutated, undo snapshot recorded, and tab marked dirty.
    Updated,
}

fn fill_rgba_for_style(base: Rgba8, fill_style_idx: usize) -> (FillStyle, Option<Rgba8>) {
    match fill_style_idx % 4 {
        1 => (
            FillStyle::Solid,
            Some(Rgba8::new(base.r, base.g, base.b, 72)),
        ),
        2 => (
            FillStyle::Hachure,
            Some(Rgba8::new(base.r, base.g, base.b, 185)),
        ),
        3 => (
            FillStyle::CrossHatch,
            Some(Rgba8::new(base.r, base.g, base.b, 185)),
        ),
        _ => (FillStyle::None, None),
    }
}

/// Applies `patch` in place to `elem`, returning `true` iff any field changed.
pub(crate) fn apply_style_patch_to_element(elem: &mut SketchElement, patch: StylePatch) -> bool {
    let before = elem.clone();
    match patch {
        StylePatch::StrokeColor(idx) => {
            elem.style.stroke = SKETCH_STROKE_COLORS[idx % SKETCH_STROKE_COLORS.len()];
        }
        StylePatch::FillColor {
            color_idx,
            fill_style_idx,
        } => {
            if !matches!(
                elem.kind,
                SketchKind::Rectangle { .. }
                    | SketchKind::Ellipse { .. }
                    | SketchKind::Diamond { .. }
                    | SketchKind::Callout { .. }
            ) {
                return false;
            }
            let effective_style =
                if fill_style_idx % 4 == 0 && color_idx % SKETCH_FILL_COLORS.len() != 0 {
                    1
                } else {
                    fill_style_idx % 4
                };
            let base = SKETCH_FILL_COLORS[color_idx % SKETCH_FILL_COLORS.len()]
                .unwrap_or(elem.style.stroke);
            let (fs, fill) = fill_rgba_for_style(base, effective_style);
            elem.style.fill_style = fs;
            elem.style.fill = fill;
        }
        StylePatch::FillStyle {
            fill_style_idx,
            fill_color_idx,
        } => {
            if !matches!(
                elem.kind,
                SketchKind::Rectangle { .. }
                    | SketchKind::Ellipse { .. }
                    | SketchKind::Diamond { .. }
                    | SketchKind::Callout { .. }
            ) {
                return false;
            }
            let base = SKETCH_FILL_COLORS[fill_color_idx % SKETCH_FILL_COLORS.len()]
                .unwrap_or(elem.style.stroke);
            let (fs, fill) = fill_rgba_for_style(base, fill_style_idx);
            elem.style.fill_style = fs;
            elem.style.fill = fill;
        }
        StylePatch::StrokePattern(idx) => {
            elem.style.stroke_pattern = match idx % 3 {
                1 => StrokePattern::Dashed,
                2 => StrokePattern::Dotted,
                _ => StrokePattern::Solid,
            };
        }
        StylePatch::StrokeWidth(idx) => {
            elem.style.stroke_width_pt =
                SKETCH_STROKE_WIDTHS_PT[idx % SKETCH_STROKE_WIDTHS_PT.len()];
        }
        StylePatch::StrokeOpacity(idx) => {
            elem.style.opacity = SKETCH_OPACITIES[idx % SKETCH_OPACITIES.len()];
        }
        StylePatch::Seed(seed) => {
            elem.seed = seed.max(1);
        }
        StylePatch::FontFamily(font) => match &mut elem.kind {
            SketchKind::FreeText { font: f, .. } | SketchKind::Callout { font: f, .. } => {
                *f = font;
            }
            _ => return false,
        },
        StylePatch::FontSize(size_pt) => {
            let clamped = crate::appearance::clamp_annotation_font_size(size_pt);
            match &mut elem.kind {
                SketchKind::FreeText { font_size_pt, .. }
                | SketchKind::Callout { font_size_pt, .. } => {
                    *font_size_pt = clamped;
                }
                _ => return false,
            }
        }
    }
    *elem != before
}

/// Applies `patch` live to `selected_id` in `tab`, pushing a delta-compressed undo snapshot
/// and marking `tab.dirty = true` only when the element actually changes.
pub fn apply_style_patch_to_selected(
    tab: &mut crate::workspace::TabDocument,
    selected_id: Option<ElementId>,
    patch: StylePatch,
) -> StyleApplyOutcome {
    let Some(id) = selected_id else {
        return StyleApplyOutcome::NoSelection;
    };
    let Some(pos) = tab.annotations.elements.iter().position(|e| e.id == id) else {
        return StyleApplyOutcome::StaleSelection;
    };
    let mut after = tab.annotations.elements[pos].clone();
    if !apply_style_patch_to_element(&mut after, patch) {
        return StyleApplyOutcome::Unchanged;
    }
    tab.undo_redo.push_snapshot(&tab.annotations);
    tab.annotations.elements[pos] = after;
    tab.dirty = true;
    StyleApplyOutcome::Updated
}

/// Applies `patch` to the active pane's selected annotation, clearing stale selections.
pub fn apply_style_to_active_workspace(
    ws: &mut crate::workspace::WorkspaceState,
    stylus: &mut crate::stylus::StylusRouter,
    patch: StylePatch,
) {
    let pane = ws.split.active_pane;
    let Some(tab) = ws.tab_for_pane_mut(pane) else {
        return;
    };
    if apply_style_patch_to_selected(tab, stylus.selected_element_id, patch)
        == StyleApplyOutcome::StaleSelection
    {
        stylus.clear_selection();
    }
}

/// Maps an existing [`SketchElement`]'s style back onto toolbar indices for live UI readouts.
pub fn style_indices_from_element(
    elem: &SketchElement,
) -> (usize, usize, usize, usize, usize, usize, u64) {
    let stroke_idx = SKETCH_STROKE_COLORS
        .iter()
        .position(|c| *c == elem.style.stroke)
        .unwrap_or(0);
    let fill_idx = elem.style.fill.map_or(0, |f| {
        SKETCH_FILL_COLORS
            .iter()
            .position(|opt| opt.is_some_and(|c| c.r == f.r && c.g == f.g && c.b == f.b))
            .unwrap_or(0)
    });
    let fill_style_idx = match elem.style.fill_style {
        FillStyle::Solid => 1,
        FillStyle::Hachure => 2,
        FillStyle::CrossHatch => 3,
        _ => 0,
    };
    let pattern_idx = match elem.style.stroke_pattern {
        StrokePattern::Dashed => 1,
        StrokePattern::Dotted => 2,
        _ => 0,
    };
    let width_idx = SKETCH_STROKE_WIDTHS_PT
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (*a - elem.style.stroke_width_pt)
                .abs()
                .total_cmp(&(*b - elem.style.stroke_width_pt).abs())
        })
        .map_or(1, |(i, _)| i);
    let opacity_idx = usize::from(elem.style.opacity < 0.75);
    (
        stroke_idx,
        fill_idx,
        fill_style_idx,
        pattern_idx,
        width_idx,
        opacity_idx,
        elem.seed.max(1),
    )
}

#[cfg(test)]
mod tests {
    use kite_core_types::ReadingMode;
    use kite_sketch::FillStyle;

    use super::*;

    fn test_layout() -> PageLayoutRect {
        PageLayoutRect {
            page_index: 0,
            x_px: 100.0,
            y_px: 20.0,
            width_px: 595.0,
            height_px: 842.0,
            scale_px_per_pt: 1.0,
        }
    }

    #[test]
    fn builds_viewport_sketch_overlays_and_predicted_ink_tip() {
        let mut doc = SketchDocument::new();
        doc.add_element(SketchElement {
            id: 1,
            page_index: 0,
            seed: 9,
            kind: SketchKind::Rectangle {
                bounds: PageRectPt {
                    left: 10.0,
                    top: 15.0,
                    right: 110.0,
                    bottom: 65.0,
                },
                corner_radius_pt: 0.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                stroke: Rgba8::new(10, 132, 255, 255),
                fill: Some(Rgba8::new(10, 132, 255, 40)),
                fill_style: FillStyle::Solid,
                stroke_width_pt: 2.0,
                ..SketchStyle::default()
            },
        });
        doc.add_element(SketchElement {
            id: 2,
            page_index: 0,
            seed: 10,
            kind: SketchKind::FreeText {
                bounds: PageRectPt {
                    left: 30.0,
                    top: 100.0,
                    right: 200.0,
                    bottom: 140.0,
                },
                text: String::from("Theorem 2"),
                font: SketchFontFamily::HandLettered,
                font_size_pt: 14.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });

        let layout = test_layout();
        let samples = [
            InkSample {
                point: Point2D { x: 20.0, y: 20.0 },
                pressure: 0.6,
                timestamp_ms: 0,
            },
            InkSample {
                point: Point2D { x: 40.0, y: 30.0 },
                pressure: 0.8,
                timestamp_ms: 10,
            },
        ];
        let live_style = SketchStyle::default();
        let preview = LiveSketchPreview {
            live_ink: Some((0, &samples, Some(Point2D { x: 52.0, y: 36.0 }), &live_style)),
            live_shape: None,
            selected_element_id: Some(1),
        };

        let (overlay, live_paths) =
            build_pane_sketch_overlays(&doc, &[layout], 5.0, 600.0, 0, Some(preview));

        assert!(!overlay.paths.is_empty(), "rect paths emitted");
        assert_eq!(overlay.texts.len(), 1, "free text emitted");
        assert_eq!(overlay.texts[0].text, "Theorem 2");
        assert!(
            (overlay.texts[0].x_px - 130.0).abs() < 0.1,
            "page x offset applied"
        );
        assert!(
            (overlay.texts[0].y_px - 115.0).abs() < 0.1,
            "page y minus scroll applied"
        );
        assert!(
            live_paths.len() >= 3,
            "selection box, live ink stroke, and 1-frame predicted tip segment emitted"
        );
        assert!(
            live_paths
                .iter()
                .any(|p| p.stroke_color == Rgba8::new(10, 132, 255, 220)),
            "dashed cobalt selection box emitted in live_paths"
        );
    }

    #[test]
    fn selection_box_overlay_pads_bounds_and_uses_dashed_cobalt() {
        let elem = SketchElement {
            id: 7,
            page_index: 0,
            seed: 12,
            kind: SketchKind::Rectangle {
                bounds: PageRectPt {
                    left: 40.0,
                    top: 50.0,
                    right: 120.0,
                    bottom: 90.0,
                },
                corner_radius_pt: 0.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        };
        let layout = test_layout();
        let path = build_selection_box_overlay(&elem, &layout, 0.0, 0);
        assert!(path.is_some(), "selection box built for matching page");
        if let Some(sel) = path {
            assert_eq!(sel.stroke_color, Rgba8::new(10, 132, 255, 220));
            assert!(sel.fill_color.is_none());
            // Multiple 'M' subpaths confirm dashed segments were emitted
            assert!(sel.path_data.matches("M ").count() > 1);
        }
    }

    #[test]
    fn ui_sketch_text_uses_exact_wrapped_lines_from_layout_plan() {
        let mut doc = SketchDocument::new();
        let element = SketchElement {
            id: 11,
            page_index: 0,
            seed: 5,
            kind: SketchKind::FreeText {
                bounds: PageRectPt {
                    left: 20.0,
                    top: 30.0,
                    right: 110.0,
                    bottom: 120.0,
                },
                text: String::from("Distributed Systems Lecture Notes Wrap Parity Check"),
                font: SketchFontFamily::HandLettered,
                font_size_pt: 14.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        };
        let expected_plan = build_render_plan(&element);
        let expected_wrapped = expected_plan
            .text
            .as_ref()
            .map(|t| t.wrapped_lines.join("\n"))
            .unwrap_or_default();
        assert!(
            expected_wrapped.contains('\n'),
            "narrow box should wrap into multiple lines"
        );
        doc.add_element(element);

        let (overlay, _) = build_pane_sketch_overlays(&doc, &[test_layout()], 0.0, 800.0, 0, None);
        assert_eq!(overlay.texts.len(), 1);
        assert_eq!(overlay.texts[0].text, expected_wrapped);
    }

    #[test]
    fn coordinate_roundtrip_handles_rotation_and_scroll() {
        let layouts = vec![PageLayoutRect {
            page_index: 0,
            x_px: 50.0,
            y_px: 100.0,
            width_px: 842.0,
            height_px: 595.0,
            scale_px_per_pt: 1.0,
        }];
        let orig = Point2D { x: 120.0, y: 80.0 };
        let vp = page_pt_to_viewport_px(&layouts[0], 40.0, 1, orig);
        let mapped = viewport_px_to_page_pt(&layouts, 40.0, 1, vp.x, vp.y);
        assert!(mapped.is_some(), "point inside rotated page maps back");
        let (pg, pt) = mapped.unwrap_or((99, Point2D { x: 0.0, y: 0.0 }));
        assert_eq!(pg, 0);
        assert!((pt.x - orig.x).abs() < 0.1, "x roundtrips under 90deg");
        assert!((pt.y - orig.y).abs() < 0.1, "y roundtrips under 90deg");
        let _ = ReadingMode::Continuous;
    }

    #[test]
    fn undo_redo_stack_restores_and_clears_redo_on_new_edit() {
        let mut stack = UndoRedoStack::with_max_depth(3);
        let mut doc = SketchDocument::new();

        stack.push_snapshot(&doc);
        doc.add_element(SketchElement {
            id: 1,
            page_index: 0,
            seed: 1,
            kind: SketchKind::Line {
                start: Point2D { x: 0.0, y: 0.0 },
                end: Point2D { x: 10.0, y: 10.0 },
                arrow: ArrowHeadStyle::Single,
            },
            style: SketchStyle::default(),
        });
        assert_eq!(doc.elements.len(), 1);
        assert!(stack.can_undo());
        assert!(!stack.can_redo());

        assert!(stack.undo(&mut doc), "undo restores empty doc");
        assert_eq!(doc.elements.len(), 0, "document is empty after undo");
        assert!(stack.can_redo());

        assert!(stack.redo(&mut doc), "redo restores line");
        assert_eq!(doc.elements.len(), 1);

        // New edit clears redo stack after an undo
        assert!(stack.undo(&mut doc));
        stack.push_snapshot(&doc);
        assert!(!stack.can_redo(), "new snapshot clears redo history");
    }

    #[test]
    fn delta_undo_redo_compresses_history_across_many_edits() {
        let mut stack = UndoRedoStack::new();
        let mut doc = SketchDocument::new();
        for i in 1_u64..=20 {
            stack.push_snapshot(&doc);
            doc.add_element(SketchElement {
                id: i,
                page_index: 0,
                seed: i,
                kind: SketchKind::Line {
                    start: Point2D { x: 0.0, y: 0.0 },
                    end: Point2D { x: 10.0, y: 10.0 },
                    arrow: ArrowHeadStyle::None,
                },
                style: SketchStyle::default(),
            });
        }
        assert_eq!(doc.elements.len(), 20);
        let full_count = stack
            .undo_stack
            .iter()
            .filter(|e| matches!(e, HistoryEntry::PendingFull(_)))
            .count();
        assert_eq!(full_count, 1, "at most one PendingFull tip retained");

        for expected in (0_usize..20).rev() {
            assert!(stack.undo(&mut doc));
            assert_eq!(doc.elements.len(), expected);
        }
        for expected in 1_usize..=20 {
            assert!(stack.redo(&mut doc));
            assert_eq!(doc.elements.len(), expected);
        }
    }

    #[test]
    fn coordinate_roundtrip_and_overlays_handle_2d_horizontal_scroll() {
        let layouts = vec![PageLayoutRect {
            page_index: 0,
            x_px: 16.0,
            y_px: 16.0,
            width_px: 1190.0,
            height_px: 1684.0,
            scale_px_per_pt: 2.0,
        }];
        let orig = Point2D { x: 240.0, y: 150.0 };
        let scroll_x = 320.0;
        let scroll_y = 140.0;
        let vp = page_pt_to_viewport_px_2d(&layouts[0], scroll_x, scroll_y, 0, orig);
        assert!(
            (vp.x - (16.0 - scroll_x + 480.0)).abs() < 0.01,
            "horizontal scroll subtracted from viewport x"
        );
        assert!(
            (vp.y - (16.0 - scroll_y + 300.0)).abs() < 0.01,
            "vertical scroll subtracted from viewport y"
        );

        let mapped = viewport_px_to_page_pt_2d(&layouts, scroll_x, scroll_y, 0, vp.x, vp.y);
        assert!(mapped.is_some(), "2D scrolled point maps back to page");
        let (pg, pt) = mapped.unwrap_or((99, Point2D { x: 0.0, y: 0.0 }));
        assert_eq!(pg, 0);
        assert!((pt.x - orig.x).abs() < 0.05, "x roundtrips with scroll_x");
        assert!((pt.y - orig.y).abs() < 0.05, "y roundtrips with scroll_y");

        let mut doc = SketchDocument::new();
        doc.add_element(SketchElement {
            id: 5,
            page_index: 0,
            seed: 3,
            kind: SketchKind::FreeText {
                bounds: PageRectPt {
                    left: 200.0,
                    top: 100.0,
                    right: 350.0,
                    bottom: 140.0,
                },
                text: String::from("2D Pan"),
                font: SketchFontFamily::Roboto,
                font_size_pt: 12.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });

        let (visible_overlay, _) = build_pane_sketch_overlays_2d(
            &doc,
            &layouts,
            ViewportWindow {
                scroll_x_px: scroll_x,
                scroll_y_px: scroll_y,
                width_px: 600.0,
                height_px: 500.0,
            },
            0,
            None,
        );
        assert_eq!(visible_overlay.texts.len(), 1, "visible 2D page emits text");
        assert!(
            (visible_overlay.texts[0].x_px - (16.0 - scroll_x + 400.0)).abs() < 0.1,
            "text x offset reflects scroll_x"
        );

        let (culled_overlay, _) = build_pane_sketch_overlays_2d(
            &doc,
            &layouts,
            ViewportWindow {
                scroll_x_px: 2000.0,
                scroll_y_px: scroll_y,
                width_px: 600.0,
                height_px: 500.0,
            },
            0,
            None,
        );
        assert!(
            culled_overlay.texts.is_empty(),
            "horizontally off-screen page is culled from overlay"
        );
    }

    #[test]
    fn callout_shape_element_and_editable_text_hit_test() {
        let style = SketchStyle::default();
        let callout = build_shape_element(
            21,
            0,
            13,
            SketchTool::Callout,
            Point2D { x: 100.0, y: 120.0 },
            Point2D { x: 240.0, y: 180.0 },
            &style,
        )
        .expect("callout builds");
        match &callout.kind {
            SketchKind::Callout {
                bounds,
                tail,
                text,
                font,
                font_size_pt,
                ..
            } => {
                assert!((bounds.left - 100.0).abs() < 0.01);
                assert!((bounds.bottom - 180.0).abs() < 0.01);
                let tail_pt = tail.expect("callout tail present");
                assert!((tail_pt.x - 82.0).abs() < 0.01);
                assert!((tail_pt.y - 194.0).abs() < 0.01);
                assert_eq!(text, "Callout");
                assert_eq!(*font, SketchFontFamily::HandLettered);
                assert!((*font_size_pt - 14.0).abs() < 0.01);
            }
            other => panic!("expected callout, got {other:?}"),
        }

        let mut doc = SketchDocument::new();
        doc.add_element(SketchElement {
            id: 1,
            page_index: 0,
            seed: 1,
            kind: SketchKind::FreeText {
                bounds: PageRectPt {
                    left: 90.0,
                    top: 110.0,
                    right: 220.0,
                    bottom: 160.0,
                },
                text: String::from("Lower Note"),
                font: SketchFontFamily::Roboto,
                font_size_pt: 12.0,
                rotation_deg: 0.0,
            },
            style,
        });
        doc.add_element(callout);

        // Overlapping area returns topmost element (callout id=21)
        let hit_top = hit_test_editable_text(&doc, 0, Point2D { x: 150.0, y: 140.0 }, 2.0)
            .expect("hits topmost editable text");
        assert_eq!(hit_top.0, 21);
        assert_eq!(hit_top.2, "Callout");

        // Non-overlapping area of FreeText returns id=1
        let hit_lower = hit_test_editable_text(&doc, 0, Point2D { x: 95.0, y: 115.0 }, 0.0)
            .expect("hits lower FreeText");
        assert_eq!(hit_lower.0, 1);
        assert_eq!(hit_lower.2, "Lower Note");

        // Wrong page or miss returns None
        assert!(hit_test_editable_text(&doc, 1, Point2D { x: 150.0, y: 140.0 }, 4.0).is_none());
        assert!(hit_test_editable_text(&doc, 0, Point2D { x: 400.0, y: 400.0 }, 4.0).is_none());
    }

    #[test]
    fn collect_text_selection_handles_single_and_multiline_with_merged_rects() {
        let mut chars = Vec::new();
        for (idx, ch) in "Hello world".chars().enumerate() {
            let x = 50.0 + f32::from(u16::try_from(idx).unwrap_or(0)) * 10.0;
            chars.push(TextCharBox {
                ch,
                bounds_pt: PageRectPt {
                    left: x,
                    top: 100.0,
                    right: x + 9.0,
                    bottom: 114.0,
                },
            });
        }
        for (idx, ch) in "Second line".chars().enumerate() {
            let x = 50.0 + f32::from(u16::try_from(idx).unwrap_or(0)) * 10.0;
            chars.push(TextCharBox {
                ch,
                bounds_pt: PageRectPt {
                    left: x,
                    top: 124.0,
                    right: x + 9.0,
                    bottom: 138.0,
                },
            });
        }

        // Single-line partial drag ("llo w")
        let (single_txt, single_rects) = collect_text_selection_in_drag(
            &chars,
            Point2D { x: 72.0, y: 107.0 },
            Point2D { x: 118.0, y: 107.0 },
        );
        assert_eq!(single_txt, "llo w");
        assert_eq!(single_rects.len(), 1);
        assert!((single_rects[0].left - 70.0).abs() < 0.01);
        assert!((single_rects[0].right - 119.0).abs() < 0.01);

        // Multi-line forward drag ("world\nSecond")
        let (multi_txt, multi_rects) = collect_text_selection_in_drag(
            &chars,
            Point2D { x: 112.0, y: 106.0 },
            Point2D { x: 108.0, y: 130.0 },
        );
        assert_eq!(multi_txt, "world\nSecond");
        assert_eq!(multi_rects.len(), 2);
        assert!((multi_rects[0].left - 110.0).abs() < 0.01);
        assert!((multi_rects[0].right - 159.0).abs() < 0.01);
        assert!((multi_rects[1].left - 50.0).abs() < 0.01);
        assert!((multi_rects[1].right - 109.0).abs() < 0.01);

        // Reverse drag yields identical reading-order selection
        let (rev_txt, rev_rects) = collect_text_selection_in_drag(
            &chars,
            Point2D { x: 108.0, y: 130.0 },
            Point2D { x: 112.0, y: 106.0 },
        );
        assert_eq!(rev_txt, multi_txt);
        assert_eq!(rev_rects, multi_rects);
    }

    #[test]
    fn compose_sketch_style_combines_charcoal_stroke_pastel_fill_and_dashed_pattern() {
        let style = compose_sketch_style(0, 2, 2, 1, 1);
        assert_eq!(style.stroke, Rgba8::new(17, 24, 39, 255));
        assert_eq!(style.fill, Some(Rgba8::new(186, 230, 253, 185)));
        assert_eq!(style.fill_style, FillStyle::Hachure);
        assert_eq!(style.stroke_pattern, StrokePattern::Dashed);
        assert!((style.stroke_width_pt - 2.5).abs() < f32::EPSILON);

        let solid_sage = compose_sketch_style(0, 3, 1, 0, 2);
        assert_eq!(solid_sage.fill, Some(Rgba8::new(187, 247, 208, 72)));
        assert_eq!(solid_sage.fill_style, FillStyle::Solid);
        assert_eq!(solid_sage.stroke_pattern, StrokePattern::Dotted);
    }

    #[test]
    fn compose_sketch_style_auto_fill_matches_stroke_rgb() {
        let style = compose_sketch_style(1, 0, 3, 2, 0);
        assert_eq!(style.stroke, Rgba8::new(220, 38, 38, 255));
        assert_eq!(style.fill, Some(Rgba8::new(220, 38, 38, 185)));
        assert_eq!(style.fill_style, FillStyle::CrossHatch);
        assert_eq!(style.stroke_pattern, StrokePattern::Solid);
    }

    #[test]
    fn style_patch_mutates_selected_element_with_undo_and_handles_edge_cases() {
        let mut ws = crate::workspace::WorkspaceState::new();
        let tab_id = ws.open_tab(
            1,
            None,
            &kite_core_types::DocumentMetadata {
                title: Some(String::from("test.pdf")),
                author: None,
                subject: None,
                creator: None,
                producer: None,
                page_count: 1,
            },
            vec![kite_core_types::PageMetrics {
                page_index: 0,
                width_pt: 612.0,
                height_pt: 792.0,
                rotation_deg: 0,
            }],
            Vec::new(),
        );
        let tab = ws
            .tab_for_pane_mut(ws.split.active_pane)
            .expect("tab exists");
        let _ = tab_id;
        let rect_id = 42_u64;
        tab.annotations.add_element(SketchElement {
            id: rect_id,
            page_index: 0,
            kind: SketchKind::Rectangle {
                bounds: PageRectPt {
                    left: 40.0,
                    top: 40.0,
                    right: 140.0,
                    bottom: 100.0,
                },
                corner_radius_pt: 0.0,
                rotation_deg: 0.0,
            },
            style: compose_sketch_style(0, 0, 0, 1, 0),
            seed: 1,
        });
        assert_eq!(
            apply_style_patch_to_selected(tab, None, StylePatch::StrokeColor(1)),
            StyleApplyOutcome::NoSelection
        );
        assert_eq!(
            apply_style_patch_to_selected(tab, Some(999_999), StylePatch::StrokeColor(1)),
            StyleApplyOutcome::StaleSelection
        );
        assert_eq!(
            apply_style_patch_to_selected(
                tab,
                Some(rect_id),
                StylePatch::FontFamily(SketchFontFamily::FiraCode)
            ),
            StyleApplyOutcome::Unchanged
        );
        assert_eq!(
            apply_style_patch_to_selected(tab, Some(rect_id), StylePatch::StrokeColor(5)),
            StyleApplyOutcome::Updated
        );
        assert!(tab.dirty);
        assert_eq!(
            tab.annotations.elements[0].style.stroke,
            SKETCH_STROKE_COLORS[5]
        );
        assert_eq!(
            apply_style_patch_to_selected(
                tab,
                Some(rect_id),
                StylePatch::FillColor {
                    color_idx: 2,
                    fill_style_idx: 0
                }
            ),
            StyleApplyOutcome::Updated
        );
        assert_eq!(
            tab.annotations.elements[0].style.fill_style,
            FillStyle::Solid
        );
        let idx = style_indices_from_element(&tab.annotations.elements[0]);
        assert_eq!(idx.0, 5);
        assert_eq!(idx.1, 2);
        assert_eq!(idx.2, 1);
        assert!(tab.undo_redo.undo(&mut tab.annotations));
        assert_eq!(
            tab.annotations.elements[0].style.fill_style,
            FillStyle::None
        );
        assert!(tab.undo_redo.redo(&mut tab.annotations));
        assert_eq!(
            tab.annotations.elements[0].style.fill_style,
            FillStyle::Solid
        );
    }

    #[test]
    fn callout_click_preview_never_panics() {
        let style = compose_sketch_style(0, 1, 0, 0, 1);
        let doc = SketchDocument::new();
        let layouts = [PageLayoutRect {
            page_index: 0,
            x_px: 0.0,
            y_px: 0.0,
            width_px: 612.0,
            height_px: 792.0,
            scale_px_per_pt: 1.0,
        }];
        let viewport = ViewportWindow {
            scroll_x_px: 0.0,
            scroll_y_px: 0.0,
            width_px: 800.0,
            height_px: 600.0,
        };
        let click_pt = Point2D { x: 180.0, y: 220.0 };
        let preview = LiveSketchPreview {
            live_ink: None,
            live_shape: Some((SketchTool::Callout, 0, click_pt, click_pt, &style, 1)),
            selected_element_id: None,
        };
        let (_overlay, live_paths) =
            build_pane_sketch_overlays_2d(&doc, &layouts, viewport, 0, Some(preview));
        assert!(
            !live_paths.is_empty(),
            "zero-size Callout click preview must render paths without panicking"
        );
    }

    #[test]
    fn freetext_ignores_fill_style_and_fill_color_patches() {
        let mut elem = SketchElement {
            id: 7,
            page_index: 0,
            seed: 1,
            kind: SketchKind::FreeText {
                bounds: PageRectPt {
                    left: 40.0,
                    top: 40.0,
                    right: 120.0,
                    bottom: 70.0,
                },
                text: "α".to_owned(),
                font: SketchFontFamily::FiraCode,
                font_size_pt: 16.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        };
        assert!(!apply_style_patch_to_element(
            &mut elem,
            StylePatch::FillStyle {
                fill_style_idx: 2,
                fill_color_idx: 1,
            }
        ));
        assert!(!apply_style_patch_to_element(
            &mut elem,
            StylePatch::FillColor {
                color_idx: 1,
                fill_style_idx: 1,
            }
        ));
        assert_eq!(elem.style.fill_style, FillStyle::None);
        assert_eq!(elem.style.fill, None);
    }
}
