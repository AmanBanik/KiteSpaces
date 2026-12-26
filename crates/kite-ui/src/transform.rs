//! Interactive corner resize / transform handles for single-selected annotations and
//! `MultiSelect` lasso groups (`Track B` Feature #7).
//!
//! Operates in PDF page coordinates so hit-testing and scaling remain 1:1 across zoom
//! levels, page rotations, and Split View `P2`, with single-step `Ctrl+Z` undo.

use kite_core_types::{PageIndex, PageRectPt, Point2D, Rgba8};
use kite_sketch::{ElementId, SketchDocument, SketchElement, SketchFontFamily, SketchKind};
use slint::{Color, SharedString};

use crate::compositor::{PageLayoutRect, ViewportWindow};
use crate::multi_select::{element_bbox, union_selection_bounds};
use crate::sketch_bridge::{page_pt_to_viewport_px_2d, viewport_px_to_page_pt_2d};
use crate::slint_generated::{UiHighlightRect, UiSketchPath, UiSketchText};
use crate::stylus::{PointerKind, PointerPhase, SketchTool};
use crate::workspace::{PaneId, TabId};
use crate::{pane_to_index, AppController};
use slint::language::{PointerEvent, PointerEventButton};

/// Converts [`Rgba8`] to a Slint [`Color`].
#[must_use]
pub(crate) fn rgba8_to_slint_color(c: Rgba8) -> Color {
    Color::from_argb_u8(c.a, c.r, c.g, c.b)
}

/// Converts a bridge vector path to the Slint overlay struct.
#[must_use]
pub(crate) fn bridge_path_to_ui(p: &crate::sketch_bridge::UiSketchPath) -> UiSketchPath {
    UiSketchPath {
        commands: SharedString::from(p.path_data.as_str()),
        stroke_color: rgba8_to_slint_color(p.stroke_color),
        stroke_width: p.stroke_width_px,
        has_stroke: p.stroke_width_px > 0.0 && p.stroke_color.a > 0,
        fill_color: p
            .fill_color
            .map_or_else(|| Color::from_argb_u8(0, 0, 0, 0), rgba8_to_slint_color),
        has_fill: p.fill_color.is_some_and(|c| c.a > 0),
    }
}

/// Returns the exact bundled Slint `font-family` string for a [`SketchFontFamily`].
#[must_use]
pub(crate) const fn font_family_slint_name(font: SketchFontFamily) -> &'static str {
    match font {
        SketchFontFamily::Virgil => "Virgil",
        SketchFontFamily::FiraCode => "Fira Code",
        SketchFontFamily::Roboto => "Roboto",
        _ => "Patrick Hand",
    }
}

/// Converts a bridge text annotation to the Slint overlay struct preserving per-element font.
#[must_use]
pub(crate) fn bridge_text_to_ui(t: &crate::sketch_bridge::UiSketchText) -> UiSketchText {
    UiSketchText {
        text: SharedString::from(t.text.as_str()),
        x: t.x_px,
        y: t.y_px,
        width: t.width_px,
        height: t.height_px,
        font_size: t.font_size_px,
        font_family: SharedString::from(font_family_slint_name(t.font_family)),
        color: rgba8_to_slint_color(t.color),
    }
}

/// Converts a PDF-point highlight rect into a viewport-pixel [`UiHighlightRect`].
#[must_use]
pub(crate) fn convert_page_rect_to_highlight(
    layout: &PageLayoutRect,
    rotation_steps_cw: u8,
    rect: PageRectPt,
    kind: i32,
) -> UiHighlightRect {
    let p0 = page_pt_to_viewport_px_2d(
        layout,
        0.0,
        0.0,
        rotation_steps_cw,
        Point2D {
            x: rect.left,
            y: rect.top,
        },
    );
    let p1 = page_pt_to_viewport_px_2d(
        layout,
        0.0,
        0.0,
        rotation_steps_cw,
        Point2D {
            x: rect.right,
            y: rect.bottom,
        },
    );
    UiHighlightRect {
        x: p0.x.min(p1.x),
        y: p0.y.min(p1.y),
        width: (p0.x - p1.x).abs().max(2.0),
        height: (p0.y - p1.y).abs().max(2.0),
        kind,
    }
}

/// Hardware stylus nib active state for Slint pointer disambiguation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum HardwareNibState {
    Inactive,
    Active,
}

/// Classifies a Slint pointer event into mouse, touch, pen nib, barrel, or eraser.
#[must_use]
pub(crate) fn classify_slint_pointer_kind(
    event: &PointerEvent,
    nib: HardwareNibState,
) -> PointerKind {
    if nib == HardwareNibState::Active && event.touch_finger_id == 0 {
        return match event.button {
            PointerEventButton::Right | PointerEventButton::Other => PointerKind::PenBarrel,
            PointerEventButton::Back => PointerKind::PenEraser,
            _ => PointerKind::PenNib,
        };
    }
    if event.touch_finger_id > 0 {
        return PointerKind::Touch;
    }
    match event.button {
        PointerEventButton::Right | PointerEventButton::Other => PointerKind::PenBarrel,
        PointerEventButton::Back => PointerKind::PenEraser,
        _ => PointerKind::Mouse,
    }
}

/// Padding matching the selection bounding-box outline in PDF points.
pub const HANDLE_PAD_PT: f32 = 4.0;

/// Minimum allowed width/height during resize (prevents inversion/collapse).
pub const MIN_RESIZE_DIM_PT: f32 = 6.0;

/// Identifies one of the four corner resize handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CornerHandle {
    /// North-West (top-left) corner.
    Nw,
    /// North-East (top-right) corner.
    Ne,
    /// South-West (bottom-left) corner.
    Sw,
    /// South-East (bottom-right) corner.
    Se,
}

/// Active interactive corner resize drag session.
#[derive(Debug, Clone)]
pub struct ActiveResize {
    /// Pane owning the resized selection.
    pub pane: PaneId,
    /// Tab ID owning the resized selection.
    pub tab_id: TabId,
    /// Page index of the resized elements.
    pub page_index: PageIndex,
    /// Dragged corner handle.
    pub handle: CornerHandle,
    /// Target element IDs (1 for single selection, `>= 1` for lasso group).
    pub ids: Vec<ElementId>,
    /// Original unpadded PDF-point union bounding box at pointer-down.
    pub initial_bbox: PageRectPt,
    /// Full pre-drag document snapshot (zero cumulative drift + single-step undo).
    pub snapshot: SketchDocument,
    /// Whether the drag moved any handle enough to modify the document.
    pub moved: bool,
}

/// State stored on `AppController` for corner resize handles.
#[derive(Debug, Clone, Default)]
pub struct TransformState {
    /// Active drag session, if currently resizing.
    pub active: Option<ActiveResize>,
}

/// Whether corner resize preserves the original aspect ratio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AspectLock {
    /// Free X/Y scaling.
    Free,
    /// Proportional aspect-ratio scaling.
    Locked,
}

/// Computes `(page_index, ids, union_bbox)` for the active group or single selection on `pane`.
#[must_use]
pub(crate) fn selection_bbox_and_ids(
    ctrl: &AppController,
    pane: PaneId,
    doc: &SketchDocument,
) -> Option<(PageIndex, Vec<ElementId>, PageRectPt)> {
    if ctrl.multi_select.has_selection() && ctrl.multi_select.pane == pane {
        let pg_idx = ctrl.multi_select.page_index?;
        let bbox = union_selection_bounds(doc, pg_idx, &ctrl.multi_select.ids)?;
        return Some((pg_idx, ctrl.multi_select.ids.clone(), bbox));
    }
    if ctrl.workspace.split.active_pane == pane {
        if let Some(id) = ctrl.stylus.selected_element_id {
            let elem = doc.elements.iter().find(|e| e.id == id)?;
            let bbox = element_bbox_with_tail(elem)?;
            return Some((elem.page_index, vec![id], bbox));
        }
    }
    None
}

fn element_bbox_with_tail(elem: &SketchElement) -> Option<PageRectPt> {
    let mut b = element_bbox(elem)?;
    if let SketchKind::Callout {
        tail: Some(tail), ..
    } = elem.kind
    {
        b.left = b.left.min(tail.x);
        b.top = b.top.min(tail.y);
        b.right = b.right.max(tail.x);
        b.bottom = b.bottom.max(tail.y);
    }
    Some(b)
}

fn handle_points(bbox: PageRectPt, pad_pt: f32) -> [(CornerHandle, Point2D); 4] {
    let l = bbox.left - pad_pt;
    let r = bbox.right + pad_pt;
    let t = bbox.top - pad_pt;
    let b = bbox.bottom + pad_pt;
    [
        (CornerHandle::Nw, Point2D { x: l, y: t }),
        (CornerHandle::Ne, Point2D { x: r, y: t }),
        (CornerHandle::Sw, Point2D { x: l, y: b }),
        (CornerHandle::Se, Point2D { x: r, y: b }),
    ]
}

/// Returns the corner handle hit by `pt` within `tol_pt`, if any.
#[must_use]
pub fn hit_test_corner_handle(
    bbox: PageRectPt,
    pad_pt: f32,
    pt: Point2D,
    tol_pt: f32,
) -> Option<CornerHandle> {
    handle_points(bbox, pad_pt)
        .into_iter()
        .find(|(_, hp)| (pt.x - hp.x).abs() <= tol_pt && (pt.y - hp.y).abs() <= tol_pt)
        .map(|(h, _)| h)
}

/// Computes the updated unpadded bounding box after dragging `handle` to `cursor`.
#[must_use]
pub fn resize_bbox_for_drag(
    initial: PageRectPt,
    handle: CornerHandle,
    cursor: Point2D,
    aspect: AspectLock,
) -> PageRectPt {
    let (anchor_x, anchor_y, sign_x, sign_y) = match handle {
        CornerHandle::Nw => (initial.right, initial.bottom, -1.0_f32, -1.0_f32),
        CornerHandle::Ne => (initial.left, initial.bottom, 1.0_f32, -1.0_f32),
        CornerHandle::Sw => (initial.right, initial.top, -1.0_f32, 1.0_f32),
        CornerHandle::Se => (initial.left, initial.top, 1.0_f32, 1.0_f32),
    };
    let mut w = ((cursor.x - anchor_x) * sign_x).max(MIN_RESIZE_DIM_PT);
    let mut h = ((cursor.y - anchor_y) * sign_y).max(MIN_RESIZE_DIM_PT);

    if aspect == AspectLock::Locked {
        let init_w = (initial.right - initial.left).max(MIN_RESIZE_DIM_PT);
        let init_h = (initial.bottom - initial.top).max(MIN_RESIZE_DIM_PT);
        let scale = (w / init_w).max(h / init_h);
        w = (init_w * scale).max(MIN_RESIZE_DIM_PT);
        h = (init_h * scale).max(MIN_RESIZE_DIM_PT);
    }

    let (left, right) = if sign_x > 0.0 {
        (anchor_x, anchor_x + w)
    } else {
        (anchor_x - w, anchor_x)
    };
    let (top, bottom) = if sign_y > 0.0 {
        (anchor_y, anchor_y + h)
    } else {
        (anchor_y - h, anchor_y)
    };
    PageRectPt {
        left,
        top,
        right,
        bottom,
    }
}

/// Scales `elem` affinely from `old_bbox` into `new_bbox` (preserving ink pressure & timestamps).
pub fn scale_element_in_bbox(elem: &mut SketchElement, old_bbox: PageRectPt, new_bbox: PageRectPt) {
    let old_w = (old_bbox.right - old_bbox.left).max(1.0);
    let old_h = (old_bbox.bottom - old_bbox.top).max(1.0);
    let new_w = (new_bbox.right - new_bbox.left).max(MIN_RESIZE_DIM_PT);
    let new_h = (new_bbox.bottom - new_bbox.top).max(MIN_RESIZE_DIM_PT);
    let sx = new_w / old_w;
    let sy = new_h / old_h;
    let map_pt = |p: Point2D| Point2D {
        x: new_bbox.left + (p.x - old_bbox.left) * sx,
        y: new_bbox.top + (p.y - old_bbox.top) * sy,
    };
    let map_rect = |r: PageRectPt| PageRectPt {
        left: new_bbox.left + (r.left - old_bbox.left) * sx,
        top: new_bbox.top + (r.top - old_bbox.top) * sy,
        right: new_bbox.left + (r.right - old_bbox.left) * sx,
        bottom: new_bbox.top + (r.bottom - old_bbox.top) * sy,
    };

    match &mut elem.kind {
        SketchKind::Ink { samples } => {
            for s in samples {
                s.point = map_pt(s.point);
            }
        }
        SketchKind::Line { start, end, .. } => {
            *start = map_pt(*start);
            *end = map_pt(*end);
        }
        SketchKind::Rectangle {
            bounds,
            corner_radius_pt,
        } => {
            *bounds = map_rect(*bounds);
            *corner_radius_pt = (*corner_radius_pt * sx.min(sy)).clamp(0.0, 48.0);
        }
        SketchKind::Ellipse { bounds } | SketchKind::Diamond { bounds } => {
            *bounds = map_rect(*bounds);
        }
        SketchKind::Callout {
            bounds,
            tail,
            font_size_pt,
            ..
        } => {
            *bounds = map_rect(*bounds);
            if let Some(t) = tail {
                *t = map_pt(*t);
            }
            *font_size_pt = (*font_size_pt * f32::midpoint(sx, sy)).clamp(8.0, 96.0);
        }
        SketchKind::FreeText {
            bounds,
            font_size_pt,
            ..
        } => {
            *bounds = map_rect(*bounds);
            *font_size_pt = (*font_size_pt * sy).clamp(8.0, 96.0);
        }
        _ => {}
    }
}

/// Handles pointer `Down` / `Up` / `Cancel` for corner resize handles.
/// Returns `true` when the event was consumed by an active or newly started resize drag.
pub(crate) fn handle_pointer_event(
    ctrl: &mut AppController,
    pane: PaneId,
    phase: PointerPhase,
    x_px: f32,
    y_px: f32,
) -> bool {
    match phase {
        PointerPhase::Down => {
            if !matches!(
                ctrl.stylus.active_tool,
                SketchTool::Select | SketchTool::MultiSelect
            ) {
                return false;
            }
            let pane_idx = pane_to_index(pane);
            let Some((tab_id, scroll_x, scroll_y, rot, bbox_info, scale)) =
                ctrl.workspace.tab_for_pane(pane).and_then(|t| {
                    let info = selection_bbox_and_ids(ctrl, pane, &t.annotations)?;
                    let scale = ctrl.pane_layouts[pane_idx]
                        .iter()
                        .find(|l| l.page_index == info.0)
                        .map_or(1.0, |l| l.scale_px_per_pt.max(0.01));
                    Some((
                        t.tab_id,
                        t.scroll_x_px,
                        t.scroll_y_px,
                        t.rotation_steps_cw,
                        info,
                        scale,
                    ))
                })
            else {
                return false;
            };
            let (page_index, ids, bbox) = bbox_info;
            let Some((hit_page, pt)) = viewport_px_to_page_pt_2d(
                &ctrl.pane_layouts[pane_idx],
                scroll_x,
                scroll_y,
                rot,
                x_px,
                y_px,
            ) else {
                return false;
            };
            if hit_page != page_index {
                return false;
            }
            let tol_pt = 9.0 / scale;
            let Some(handle) = hit_test_corner_handle(bbox, HANDLE_PAD_PT, pt, tol_pt) else {
                return false;
            };
            let Some(snapshot) = ctrl
                .workspace
                .tab_for_pane(pane)
                .map(|t| t.annotations.clone())
            else {
                return false;
            };
            ctrl.transform.active = Some(ActiveResize {
                pane,
                tab_id,
                page_index,
                handle,
                ids,
                initial_bbox: bbox,
                snapshot,
                moved: false,
            });
            true
        }
        PointerPhase::Up => {
            let Some(session) = ctrl.transform.active.take() else {
                return false;
            };
            if session.moved {
                if let Some(tab) = ctrl.workspace.tab_for_pane_mut(session.pane) {
                    if tab.tab_id == session.tab_id {
                        tab.undo_redo.push_snapshot(&session.snapshot);
                        tab.dirty = true;
                    }
                }
            }
            true
        }
        PointerPhase::Cancel => {
            let Some(session) = ctrl.transform.active.take() else {
                return false;
            };
            if let Some(tab) = ctrl.workspace.tab_for_pane_mut(session.pane) {
                if tab.tab_id == session.tab_id {
                    tab.annotations = session.snapshot;
                }
            }
            true
        }
        PointerPhase::Move | PointerPhase::Hover => false,
    }
}

/// Forwards a pressed pointer-move event into an active resize drag, if any.
pub(crate) fn handle_move_if_active(
    ctrl: &mut AppController,
    pane: PaneId,
    x_px: f32,
    y_px: f32,
) -> bool {
    let Some(session) = ctrl.transform.active.as_ref() else {
        return false;
    };
    if session.pane != pane {
        return false;
    }
    let pane_idx = pane_to_index(pane);
    let Some((scroll_x, scroll_y, rot)) = ctrl
        .workspace
        .tab_for_pane(pane)
        .map(|t| (t.scroll_x_px, t.scroll_y_px, t.rotation_steps_cw))
    else {
        return false;
    };
    let Some((_, cursor_pt)) = viewport_px_to_page_pt_2d(
        &ctrl.pane_layouts[pane_idx],
        scroll_x,
        scroll_y,
        rot,
        x_px,
        y_px,
    ) else {
        return true;
    };

    let (handle, init_bbox, ids, snapshot, tab_id) = (
        session.handle,
        session.initial_bbox,
        session.ids.clone(),
        session.snapshot.clone(),
        session.tab_id,
    );
    let aspect = if ids.len() == 1
        && snapshot
            .elements
            .iter()
            .any(|e| e.id == ids[0] && matches!(e.kind, SketchKind::FreeText { .. }))
    {
        AspectLock::Locked
    } else {
        AspectLock::Free
    };
    let new_bbox = resize_bbox_for_drag(init_bbox, handle, cursor_pt, aspect);

    if let Some(tab) = ctrl.workspace.tab_for_pane_mut(pane) {
        if tab.tab_id == tab_id {
            for id in &ids {
                if let (Some(orig), Some(dst)) = (
                    snapshot.elements.iter().find(|e| e.id == *id),
                    tab.annotations.elements.iter_mut().find(|e| e.id == *id),
                ) {
                    *dst = orig.clone();
                    scale_element_in_bbox(dst, init_bbox, new_bbox);
                }
            }
        }
    }
    if let Some(active) = ctrl.transform.active.as_mut() {
        active.moved |= new_bbox != init_bbox;
    }
    true
}

/// Draws four crisp white-filled, cobalt-stroked corner resize handles around the active
/// single selection or `MultiSelect` lasso group on `pane`.
pub(crate) fn append_handles_for_pane(
    ctrl: &AppController,
    pane: PaneId,
    doc: &SketchDocument,
    layouts: &[PageLayoutRect],
    viewport: ViewportWindow,
    rot: u8,
    out: &mut Vec<UiSketchPath>,
) {
    if !matches!(
        ctrl.stylus.active_tool,
        SketchTool::Select | SketchTool::MultiSelect
    ) {
        return;
    }
    let Some((page_index, _, bbox)) = selection_bbox_and_ids(ctrl, pane, doc) else {
        return;
    };
    let Some(layout) = layouts.iter().find(|l| l.page_index == page_index) else {
        return;
    };
    let half = 4.5_f32;
    let fill = slint::Color::from_argb_u8(255, 255, 255, 255);
    let stroke = slint::Color::from_argb_u8(255, 10, 132, 255);
    for (_, pt) in handle_points(bbox, HANDLE_PAD_PT) {
        let p =
            page_pt_to_viewport_px_2d(layout, viewport.scroll_x_px, viewport.scroll_y_px, rot, pt);
        let cmd = format!(
            "M {:.1} {:.1} L {:.1} {:.1} L {:.1} {:.1} L {:.1} {:.1} Z",
            p.x - half,
            p.y - half,
            p.x + half,
            p.y - half,
            p.x + half,
            p.y + half,
            p.x - half,
            p.y + half
        );
        out.push(UiSketchPath {
            commands: cmd.into(),
            stroke_color: stroke,
            stroke_width: 1.5,
            fill_color: fill,
            has_fill: true,
            has_stroke: true,
        });
    }
}

#[cfg(test)]
mod tests {
    use kite_sketch::{InkSample, SketchFontFamily, SketchStyle};

    use super::*;

    #[test]
    fn corner_handle_hit_test_and_se_resize_scale_ink_preserving_anchor() {
        let bbox = PageRectPt {
            left: 100.0,
            top: 100.0,
            right: 150.0,
            bottom: 140.0,
        };
        assert_eq!(
            hit_test_corner_handle(bbox, HANDLE_PAD_PT, Point2D { x: 154.0, y: 144.0 }, 8.0),
            Some(CornerHandle::Se)
        );
        assert_eq!(
            hit_test_corner_handle(bbox, HANDLE_PAD_PT, Point2D { x: 96.0, y: 96.0 }, 8.0),
            Some(CornerHandle::Nw)
        );
        assert_eq!(
            hit_test_corner_handle(bbox, HANDLE_PAD_PT, Point2D { x: 125.0, y: 120.0 }, 8.0),
            None
        );

        let new_bbox = resize_bbox_for_drag(
            bbox,
            CornerHandle::Se,
            Point2D { x: 200.0, y: 180.0 },
            AspectLock::Free,
        );
        assert!((new_bbox.left - 100.0).abs() < 1e-4);
        assert!((new_bbox.top - 100.0).abs() < 1e-4);
        assert!((new_bbox.right - 200.0).abs() < 1e-4);
        assert!((new_bbox.bottom - 180.0).abs() < 1e-4);

        let mut ink = SketchElement {
            id: 1,
            page_index: 0,
            seed: 1,
            kind: SketchKind::Ink {
                samples: vec![
                    InkSample {
                        point: Point2D { x: 100.0, y: 100.0 },
                        pressure: 0.7,
                        timestamp_ms: 0,
                    },
                    InkSample {
                        point: Point2D { x: 150.0, y: 140.0 },
                        pressure: 0.9,
                        timestamp_ms: 20,
                    },
                ],
            },
            style: SketchStyle::default(),
        };
        scale_element_in_bbox(&mut ink, bbox, new_bbox);
        if let SketchKind::Ink { samples } = ink.kind {
            assert!((samples[0].point.x - 100.0).abs() < 1e-3);
            assert!((samples[1].point.x - 200.0).abs() < 1e-3);
            assert!((samples[1].point.y - 180.0).abs() < 1e-3);
            assert!((samples[1].pressure - 0.9).abs() < 1e-5);
        } else {
            panic!("expected ink element");
        }

        // FreeText font size scales proportionally with height.
        let mut txt = SketchElement {
            id: 2,
            page_index: 0,
            seed: 2,
            kind: SketchKind::FreeText {
                bounds: bbox,
                text: "α".to_owned(),
                font: SketchFontFamily::Roboto,
                font_size_pt: 20.0,
            },
            style: SketchStyle::default(),
        };
        scale_element_in_bbox(&mut txt, bbox, new_bbox);
        if let SketchKind::FreeText { font_size_pt, .. } = txt.kind {
            assert!((font_size_pt - 40.0).abs() < 1e-3);
        } else {
            panic!("expected freetext element");
        }
    }

    #[test]
    fn bridge_text_to_ui_maps_all_four_font_families() {
        for (font, expected) in [
            (SketchFontFamily::HandLettered, "Patrick Hand"),
            (SketchFontFamily::Virgil, "Virgil"),
            (SketchFontFamily::FiraCode, "Fira Code"),
            (SketchFontFamily::Roboto, "Roboto"),
        ] {
            let src = crate::sketch_bridge::UiSketchText {
                text: "α".to_owned(),
                x_px: 10.0,
                y_px: 20.0,
                width_px: 30.0,
                height_px: 24.0,
                font_size_px: 14.0,
                opacity: 1.0,
                font_family: font,
                color: Rgba8::new(17, 24, 39, 255),
            };
            let ui = bridge_text_to_ui(&src);
            assert_eq!(ui.font_family.as_str(), expected);
        }
    }

    #[test]
    fn resize_bbox_clamps_minimum_dimension_without_inverting() {
        let bbox = PageRectPt {
            left: 100.0,
            top: 100.0,
            right: 150.0,
            bottom: 140.0,
        };
        let collapsed = resize_bbox_for_drag(
            bbox,
            CornerHandle::Se,
            Point2D { x: 20.0, y: 30.0 },
            AspectLock::Free,
        );
        assert!(collapsed.right - collapsed.left >= MIN_RESIZE_DIM_PT);
        assert!(collapsed.bottom - collapsed.top >= MIN_RESIZE_DIM_PT);
    }
}
