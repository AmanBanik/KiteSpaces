//! `Snappy` (`Beautify Writing`) controller: 2D-scrolled & rotated `S-Box` viewport-to-page
//! lasso resolution, active-tab / lasso-region beautification entry points, and pen-up auto-snappy.

use kite_core_types::{PageIndex, PageRectPt};
use kite_ml::{BeautifyConfig, MlError};
use kite_sketch::ElementId;

use crate::compositor::PageLayoutRect;
use crate::ml_bridge::{BeautifyTabSummary, MathSnapOutcome, MlBridge};
use crate::sketch_bridge::viewport_px_to_page_pt_2d;
use crate::workspace::TabDocument;

/// Minimum softmax confidence required for automatic pen-up `Snappy` conversion.
pub const AUTO_SNAPPY_MIN_CONFIDENCE: f32 = 0.78;

/// Controls whether newly committed freehand ink strokes trigger automatic pen-up `Snappy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum AutoSnappyMode {
    /// Leave newly committed strokes untouched as raw freehand ink.
    #[default]
    Disabled,
    /// Automatically convert high-confidence strokes immediately on pen-up.
    Enabled,
}

/// Viewport-local rectangular lasso selection in logical pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportLassoRect {
    /// Left edge of the lasso box in viewport-local pixels.
    pub x_px: f32,
    /// Top edge of the lasso box in viewport-local pixels.
    pub y_px: f32,
    /// Width of the lasso box in logical pixels.
    pub width_px: f32,
    /// Height of the lasso box in logical pixels.
    pub height_px: f32,
}

fn sanitize_scroll(scroll_px: f32) -> f32 {
    if scroll_px.is_finite() {
        scroll_px.max(0.0)
    } else {
        0.0
    }
}

fn canvas_coord_to_viewport_px(
    canvas_coord: f32,
    scroll_px: f32,
    page_min_px: f32,
    page_max_px: f32,
) -> f32 {
    let mut vp_coord = canvas_coord - scroll_px;
    if vp_coord + scroll_px < page_min_px {
        vp_coord = vp_coord.next_up();
    }
    if vp_coord + scroll_px > page_max_px {
        vp_coord = vp_coord.next_down();
    }
    vp_coord
}

/// Resolves a viewport-local lasso box `rect_px` into `(page_index, page_rect_pt)` across
/// arbitrary zoom levels, horizontal/vertical scroll offsets, and clockwise page rotations.
///
/// Transforms all four clamped corners via [`viewport_px_to_page_pt_2d`] and returns their
/// axis-aligned PDF-point bounding box so lasso hits match stored ink strokes 1:1.
/// Returns `None` if `rect_px` has non-finite values or misses every laid-out page.
#[expect(
    clippy::similar_names,
    reason = "explicit horizontal and vertical scroll offsets"
)]
pub fn resolve_lasso_page_rect(
    layouts: &[PageLayoutRect],
    scroll_x_px: f32,
    scroll_y_px: f32,
    rotation_steps_cw: u8,
    rect_px: ViewportLassoRect,
) -> Option<(PageIndex, PageRectPt)> {
    if !rect_px.x_px.is_finite()
        || !rect_px.y_px.is_finite()
        || !rect_px.width_px.is_finite()
        || !rect_px.height_px.is_finite()
    {
        return None;
    }

    let safe_scroll_x = sanitize_scroll(scroll_x_px);
    let safe_scroll_y = sanitize_scroll(scroll_y_px);

    let sel_left = rect_px.x_px + safe_scroll_x;
    let sel_top = rect_px.y_px + safe_scroll_y;
    let sel_right = sel_left + rect_px.width_px.max(1.0);
    let sel_bottom = sel_top + rect_px.height_px.max(1.0);

    let hit_page = *layouts.iter().find(|r| {
        sel_right > r.x_px
            && sel_left < r.x_px + r.width_px
            && sel_bottom > r.y_px
            && sel_top < r.y_px + r.height_px
    })?;

    if !hit_page.x_px.is_finite()
        || !hit_page.y_px.is_finite()
        || hit_page.width_px <= 0.0
        || hit_page.height_px <= 0.0
    {
        return None;
    }

    let page_right = hit_page.x_px + hit_page.width_px;
    let page_bottom = hit_page.y_px + hit_page.height_px;
    let clamp_max_x = (page_right - 0.01).max(hit_page.x_px);
    let clamp_max_y = (page_bottom - 0.01).max(hit_page.y_px);

    let clamped_left = sel_left.clamp(hit_page.x_px, clamp_max_x);
    let clamped_right = sel_right.clamp(hit_page.x_px, clamp_max_x);
    let clamped_top = sel_top.clamp(hit_page.y_px, clamp_max_y);
    let clamped_bottom = sel_bottom.clamp(hit_page.y_px, clamp_max_y);

    let vp_left =
        canvas_coord_to_viewport_px(clamped_left, safe_scroll_x, hit_page.x_px, page_right);
    let vp_right =
        canvas_coord_to_viewport_px(clamped_right, safe_scroll_x, hit_page.x_px, page_right);
    let vp_top =
        canvas_coord_to_viewport_px(clamped_top, safe_scroll_y, hit_page.y_px, page_bottom);
    let vp_bottom =
        canvas_coord_to_viewport_px(clamped_bottom, safe_scroll_y, hit_page.y_px, page_bottom);

    let page_slice = std::slice::from_ref(&hit_page);
    let corners = [
        (vp_left, vp_top),
        (vp_right, vp_top),
        (vp_left, vp_bottom),
        (vp_right, vp_bottom),
    ];

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for (vx, vy) in corners {
        let (_, pt) = viewport_px_to_page_pt_2d(
            page_slice,
            safe_scroll_x,
            safe_scroll_y,
            rotation_steps_cw,
            vx,
            vy,
        )?;
        min_x = min_x.min(pt.x);
        min_y = min_y.min(pt.y);
        max_x = max_x.max(pt.x);
        max_y = max_y.max(pt.y);
    }

    Some((
        hit_page.page_index,
        PageRectPt {
            left: min_x,
            top: min_y,
            right: max_x,
            bottom: max_y,
        },
    ))
}

/// Formats the user-facing status banner after a `"Snappy"` beautification pass.
pub fn format_beautify_banner(summary: &BeautifyTabSummary) -> String {
    format!(
        "Snappy converted {} glyph(s), kept {} raw ink ({:.1} ms) — Ctrl+Z undo / Ctrl+Y redo",
        summary.recognized_count, summary.preserved_count, summary.total_latency_ms
    )
}

/// Runs `"Snappy"` (`Beautify Writing`) over the active tab's current-page ink strokes
/// (or `preferred_id`), allocating replacement IDs starting at `next_element_id`.
///
/// # Errors
///
/// Propagates [`MlError`] if recognition fails or no convertible ink strokes are present.
pub fn run_snappy_active_tab(
    ml: &mut MlBridge,
    tab: &mut TabDocument,
    preferred_id: Option<ElementId>,
    next_element_id: &mut ElementId,
) -> Result<BeautifyTabSummary, MlError> {
    ml.beautify_tab_writing(
        tab,
        None,
        preferred_id,
        next_element_id,
        BeautifyConfig::default(),
    )
}

/// Runs `"Snappy"` (`Beautify Writing`) over ink strokes intersecting `region_pt` on `tab`'s
/// active page, allocating replacement IDs starting at `next_element_id`.
///
/// # Errors
///
/// Propagates [`MlError`] if recognition fails or no matching ink strokes exist in `region_pt`.
pub fn run_snappy_in_region(
    ml: &mut MlBridge,
    tab: &mut TabDocument,
    region_pt: PageRectPt,
    next_element_id: &mut ElementId,
) -> Result<BeautifyTabSummary, MlError> {
    ml.beautify_tab_writing(
        tab,
        Some(region_pt),
        None,
        next_element_id,
        BeautifyConfig::default(),
    )
}

/// Executes automatic pen-up `Snappy` conversion on `element_id` when `mode` is
/// [`AutoSnappyMode::Enabled`], returning `Some(outcome)` if confidence meets the gate.
pub fn auto_snappy_if_enabled(
    mode: AutoSnappyMode,
    ml: &mut MlBridge,
    tab: &mut TabDocument,
    element_id: ElementId,
    converted_id: ElementId,
) -> Option<MathSnapOutcome> {
    if mode != AutoSnappyMode::Enabled {
        return None;
    }
    ml.maybe_auto_beautify_stroke(tab, element_id, converted_id, AUTO_SNAPPY_MIN_CONFIDENCE)
        .ok()
        .flatten()
}

#[cfg(test)]
mod tests {
    use kite_core_types::{PageMetrics, Point2D, ReadingMode, RenderPreset, ZoomMode};
    use kite_sketch::SketchDocument;

    use crate::compositor::compute_page_layouts;
    use crate::sketch_bridge::{page_pt_to_viewport_px_2d, UndoRedoStack};

    use super::*;

    fn rects_intersect(a: PageRectPt, b: PageRectPt) -> bool {
        a.left <= b.right && a.right >= b.left && a.top <= b.bottom && a.bottom >= b.top
    }

    fn single_page_layouts(zoom_pct: u16, rotation_steps_cw: u8) -> Vec<PageLayoutRect> {
        let pages = [PageMetrics {
            page_index: 0,
            width_pt: 595.0,
            height_pt: 842.0,
            rotation_deg: 0,
        }];
        let (layouts, _) = compute_page_layouts(
            &pages,
            ReadingMode::Continuous,
            zoom_pct,
            rotation_steps_cw,
            800.0,
        );
        layouts
    }

    #[test]
    fn resolve_lasso_page_rect_155_pct_scrolled_roundtrips_strokes() {
        let layouts = single_page_layouts(155, 0);
        let scroll_x = 185.0_f32;
        let scroll_y = 310.0_f32;

        // Simulate drawing a stroke at viewport coordinates while scrolled horizontally + vertically.
        let vp_stroke = [(140.0_f32, 160.0_f32), (195.0, 185.0), (220.0, 215.0)];
        let mut ink_min_x = f32::INFINITY;
        let mut ink_min_y = f32::INFINITY;
        let mut ink_max_x = f32::NEG_INFINITY;
        let mut ink_max_y = f32::NEG_INFINITY;

        for (vx, vy) in vp_stroke {
            let (page_idx, pt) = viewport_px_to_page_pt_2d(&layouts, scroll_x, scroll_y, 0, vx, vy)
                .expect("stroke sample inside page");
            assert_eq!(page_idx, 0);
            ink_min_x = ink_min_x.min(pt.x);
            ink_min_y = ink_min_y.min(pt.y);
            ink_max_x = ink_max_x.max(pt.x);
            ink_max_y = ink_max_y.max(pt.y);
        }
        let ink_bbox = PageRectPt {
            left: ink_min_x,
            top: ink_min_y,
            right: ink_max_x,
            bottom: ink_max_y,
        };

        let lasso = ViewportLassoRect {
            x_px: 135.0,
            y_px: 155.0,
            width_px: 90.0,
            height_px: 65.0,
        };
        let (hit_page, region_pt) = resolve_lasso_page_rect(&layouts, scroll_x, scroll_y, 0, lasso)
            .expect("lasso at 155% scroll should resolve");
        assert_eq!(hit_page, 0);
        assert!(
            rects_intersect(ink_bbox, region_pt),
            "155% lasso region {region_pt:?} must intersect ink bbox {ink_bbox:?}"
        );
        assert!(
            region_pt.left <= ink_bbox.left + 0.01
                && region_pt.right >= ink_bbox.right - 0.01
                && region_pt.top <= ink_bbox.top + 0.01
                && region_pt.bottom >= ink_bbox.bottom - 0.01,
            "resolved lasso {region_pt:?} should enclose ink bbox {ink_bbox:?}"
        );
    }

    #[test]
    fn resolve_lasso_page_rect_271_pct_scrolled_and_rotated_intersects_ink_bbox() {
        let scroll_x = 340.0_f32;
        let scroll_y = 620.0_f32;
        let ink_bbox = PageRectPt {
            left: 240.0,
            top: 310.0,
            right: 292.0,
            bottom: 358.0,
        };

        for rotation_steps_cw in [1_u8, 2, 3] {
            let layouts = single_page_layouts(271, rotation_steps_cw);
            let layout = &layouts[0];

            // Project stored PDF ink corners into scrolled viewport space.
            let corners_pt = [
                Point2D {
                    x: ink_bbox.left,
                    y: ink_bbox.top,
                },
                Point2D {
                    x: ink_bbox.right,
                    y: ink_bbox.top,
                },
                Point2D {
                    x: ink_bbox.left,
                    y: ink_bbox.bottom,
                },
                Point2D {
                    x: ink_bbox.right,
                    y: ink_bbox.bottom,
                },
            ];
            let mut vp_min_x = f32::INFINITY;
            let mut vp_min_y = f32::INFINITY;
            let mut vp_max_x = f32::NEG_INFINITY;
            let mut vp_max_y = f32::NEG_INFINITY;
            for pt in corners_pt {
                let vp =
                    page_pt_to_viewport_px_2d(layout, scroll_x, scroll_y, rotation_steps_cw, pt);
                vp_min_x = vp_min_x.min(vp.x);
                vp_min_y = vp_min_y.min(vp.y);
                vp_max_x = vp_max_x.max(vp.x);
                vp_max_y = vp_max_y.max(vp.y);
            }

            let lasso = ViewportLassoRect {
                x_px: vp_min_x - 4.0,
                y_px: vp_min_y - 4.0,
                width_px: (vp_max_x - vp_min_x) + 8.0,
                height_px: (vp_max_y - vp_min_y) + 8.0,
            };
            let (page_idx, resolved) =
                resolve_lasso_page_rect(&layouts, scroll_x, scroll_y, rotation_steps_cw, lasso)
                    .expect("271% scrolled rotated lasso should resolve");
            assert_eq!(page_idx, 0);
            assert!(
                rects_intersect(ink_bbox, resolved),
                "rotation {rotation_steps_cw}: resolved {resolved:?} missed ink {ink_bbox:?}"
            );
            assert!(
                resolved.left <= ink_bbox.left + 0.05
                    && resolved.right >= ink_bbox.right - 0.05
                    && resolved.top <= ink_bbox.top + 0.05
                    && resolved.bottom >= ink_bbox.bottom - 0.05,
                "rotation {rotation_steps_cw}: resolved {resolved:?} did not enclose {ink_bbox:?}"
            );
        }

        // Lasso outside page bounds or with NaN returns None cleanly.
        let layouts = single_page_layouts(271, 1);
        let missed = ViewportLassoRect {
            x_px: -500.0,
            y_px: -500.0,
            width_px: 20.0,
            height_px: 20.0,
        };
        assert!(
            resolve_lasso_page_rect(&layouts, 0.0, 0.0, 1, missed).is_none(),
            "off-page lasso must return None"
        );
        let non_finite = ViewportLassoRect {
            x_px: f32::NAN,
            y_px: 10.0,
            width_px: 20.0,
            height_px: 20.0,
        };
        assert!(
            resolve_lasso_page_rect(&layouts, 0.0, 0.0, 1, non_finite).is_none(),
            "non-finite lasso must return None"
        );
    }

    #[test]
    fn format_beautify_banner_and_auto_snappy_disabled_behave_cleanly() {
        let summary = BeautifyTabSummary {
            recognized_count: 3,
            preserved_count: 1,
            total_latency_ms: 4.25,
            combined_latex: String::from("a + b ?"),
        };
        let banner = format_beautify_banner(&summary);
        assert!(
            banner.contains("3 glyph(s), kept 1 raw ink (4.2 ms)")
                || banner.contains("3 glyph(s), kept 1 raw ink (4.3 ms)"),
            "unexpected banner formatting: {banner}"
        );

        let mut tab = TabDocument {
            tab_id: 1,
            doc_id: 1,
            path: None,
            title: "Test".to_owned(),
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
            annotations: SketchDocument::new(),
            undo_redo: UndoRedoStack::new(),
            source_bytes: None,
            was_encrypted: false,
            unlocked_passcode: None,
            unlocked_encrypt_mode: None,
            unlocked_permissions: None,
            dirty: false,
        };
        let mut ml = MlBridge::new();
        assert!(
            auto_snappy_if_enabled(AutoSnappyMode::Disabled, &mut ml, &mut tab, 1, 2).is_none(),
            "disabled AutoSnappyMode must not mutate or run inference"
        );
    }
}
