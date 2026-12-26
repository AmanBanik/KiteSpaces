//! Interactive corner resize / transform handles for single-selected annotations and
//! `MultiSelect` lasso groups (`Track B` Feature #7).
//!
//! Operates in PDF page coordinates so hit-testing and scaling remain 1:1 across zoom
//! levels, page rotations, and Split View `P2`, with single-step `Ctrl+Z` undo.

use kite_core_types::{OutlineNode, PageIndex, PageRectPt, Point2D, Rgba8, ZoomMode};
use kite_sketch::{ElementId, SketchDocument, SketchElement, SketchFontFamily, SketchKind};
use slint::{Color, SharedString};

use crate::compositor::{PageLayoutRect, ViewportWindow};
use crate::multi_select::{element_bbox, union_selection_bounds};
use crate::sketch_bridge::{page_pt_to_viewport_px_2d, viewport_px_to_page_pt_2d};
use crate::slint_generated::{UiHighlightRect, UiOutlineItem, UiSketchPath, UiSketchText};
use crate::stylus::{PointerKind, PointerPhase, SketchTool};
use crate::workspace::{PaneId, TabDocument, TabId};
use crate::AppController;
use slint::language::{PointerEvent, PointerEventButton};

/// Flattens a PDF outline tree into Slint sidebar rows.
pub(crate) fn flatten_outline(nodes: &[OutlineNode], depth: i32, out: &mut Vec<UiOutlineItem>) {
    for node in nodes {
        out.push(UiOutlineItem {
            title: SharedString::from(node.title.as_str()),
            page_index: node.page_index.map_or(-1, u32_to_i32_saturating),
            depth,
        });
        flatten_outline(&node.children, depth.saturating_add(1), out);
    }
}

/// Returns the page index visible near the upper third of the viewport scroll offset.
#[must_use]
pub(crate) fn page_at_scroll(
    layouts: &[PageLayoutRect],
    scroll_y_px: f32,
    viewport_h_px: f32,
) -> Option<PageIndex> {
    let mid_y = scroll_y_px + viewport_h_px * 0.35;
    layouts
        .iter()
        .find(|r| r.y_px + r.height_px >= mid_y)
        .or_else(|| layouts.last())
        .map(|r| r.page_index)
}

/// Formats the zoom pill label for a tab.
#[must_use]
pub(crate) fn format_zoom_label(tab: &TabDocument) -> String {
    match tab.zoom {
        ZoomMode::FitWidth => format!("Fit W ({}%)", tab.effective_zoom_pct),
        ZoomMode::FitPage => format!("Fit P ({}%)", tab.effective_zoom_pct),
        ZoomMode::CustomPct(_) | _ => format!("{}%", tab.effective_zoom_pct),
    }
}

/// Converts a [`PaneId`] to its array slot index (`0` or `1`).
#[must_use]
pub(crate) const fn pane_to_index(pane: PaneId) -> usize {
    match pane {
        PaneId::Primary => 0,
        PaneId::Secondary => 1,
    }
}

/// Converts a Slint pane ID (`0` or `1`) back to a [`PaneId`].
#[must_use]
pub(crate) const fn index_to_pane(id: i32) -> PaneId {
    if id == 1 {
        PaneId::Secondary
    } else {
        PaneId::Primary
    }
}

/// Saturating conversion from `u32` to `i32`.
#[must_use]
pub(crate) fn u32_to_i32_saturating(val: u32) -> i32 {
    i32::try_from(val).unwrap_or(i32::MAX)
}

/// Saturating conversion from `u64` to `i32`.
#[must_use]
pub(crate) fn u64_to_i32_saturating(val: u64) -> i32 {
    i32::try_from(val).unwrap_or(i32::MAX)
}

/// Saturating conversion from `usize` to `i32`.
#[must_use]
pub(crate) fn usize_to_i32_saturating(val: usize) -> i32 {
    i32::try_from(val).unwrap_or(i32::MAX)
}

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
        rotation_deg: t.rotation_deg,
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

/// Vertical stem height (in screen pixels) above the top edge for the rotation handle.
pub const ROTATE_HANDLE_OFFSET_PX: f32 = 22.0;

/// Radius of the circular top-center rotation handle in screen pixels.
pub const ROTATE_HANDLE_RADIUS_PX: f32 = 6.0;

/// Dynamic OS cursor shape synced to Slint only on state transitions (zero idle redraws).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
#[non_exhaustive]
pub enum SelectionCursorMode {
    /// Default tool cursor.
    #[default]
    Default = 0,
    /// Selection interior move cursor.
    Move = 1,
    /// NW / SE diagonal resize cursor.
    NwSeResize = 2,
    /// NE / SW diagonal resize cursor.
    NeSwResize = 3,
    /// Hovering over the top-center rotation handle.
    Grab = 4,
    /// Actively rotating with the rotation handle.
    Grabbing = 5,
    /// Horizontal (left / right) edge resize cursor.
    EwResize = 6,
    /// Vertical (top / bottom) edge resize cursor.
    NsResize = 7,
}

/// Identifies one of the four bounding-box edges for single-axis resize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EdgeHandle {
    /// Top edge.
    North,
    /// Bottom edge.
    South,
    /// Right edge.
    East,
    /// Left edge.
    West,
}

/// Active interactive transform gesture (corner/edge resize OR top-center rotation).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum TransformMode {
    /// Dragging a corner resize handle.
    Resize(CornerHandle),
    /// Dragging an edge resize handle.
    ResizeEdge(EdgeHandle),
    /// Dragging the top-center rotation handle around `center`.
    Rotate {
        /// Bounding-box center pivot in PDF page points.
        center: Point2D,
        /// Initial pointer angle from `center` in radians.
        start_angle_rad: f32,
    },
}

/// Active interactive transform drag session.
#[derive(Debug, Clone)]
pub struct ActiveResize {
    /// Pane owning the transformed selection.
    pub pane: PaneId,
    /// Tab ID owning the transformed selection.
    pub tab_id: TabId,
    /// Page index of the transformed elements.
    pub page_index: PageIndex,
    /// Active resize or rotate mode.
    pub mode: TransformMode,
    /// Target element IDs (1 for single selection, `>= 1` for lasso group).
    pub ids: Vec<ElementId>,
    /// Original unpadded PDF-point union bounding box at pointer-down.
    pub initial_bbox: PageRectPt,
    /// Full pre-drag document snapshot (zero cumulative drift + single-step undo).
    pub snapshot: SketchDocument,
    /// Whether the drag moved enough to modify the document.
    pub moved: bool,
}

/// State stored on `AppController` for corner resize & top-center rotation handles.
#[derive(Debug, Clone, Default)]
pub struct TransformState {
    /// Active drag session, if currently resizing or rotating.
    pub active: Option<ActiveResize>,
    /// Whether `Shift` is held (snaps rotation to `15°` increments).
    pub shift_held: bool,
    /// Last synced OS cursor mode to avoid redundant Slint updates.
    pub last_cursor_mode: SelectionCursorMode,
}

/// Returns `true` if `doc` contains at least one selectable rotatable element among `ids`.
/// All 7 `SketchKind` variants now support lossless native rotation (`rotation_deg` / vertices).
#[must_use]
pub fn has_rotatable_element(doc: &SketchDocument, ids: &[ElementId]) -> bool {
    doc.elements.iter().any(|e| ids.contains(&e.id))
}

/// Computes the top-center rotation handle position in PDF points.
#[must_use]
pub fn rotation_handle_point(bbox: PageRectPt, pad_pt: f32, scale_px_per_pt: f32) -> Point2D {
    let offset_pt = ROTATE_HANDLE_OFFSET_PX / scale_px_per_pt.max(0.25);
    Point2D {
        x: f32::midpoint(bbox.left, bbox.right),
        y: (bbox.top - pad_pt) - offset_pt,
    }
}

/// Whether rotation snaps to `15°` increments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AngleSnap {
    /// Free continuous rotation.
    Free,
    /// Snap to `15°` (`π/12`) steps (`Shift` held).
    Step15Deg,
}

/// Snaps `delta_rad` to `15°` (`π/12`) increments when `snap == AngleSnap::Step15Deg`.
#[must_use]
pub fn snap_angle_rad(delta_rad: f32, snap: AngleSnap) -> f32 {
    if snap == AngleSnap::Free {
        return delta_rad;
    }
    let step = std::f32::consts::PI / 12.0;
    (delta_rad / step).round() * step
}

fn rotate_pt(pt: Point2D, center: Point2D, cos_a: f32, sin_a: f32) -> Point2D {
    let dx = pt.x - center.x;
    let dy = pt.y - center.y;
    Point2D {
        x: center.x + dx * cos_a - dy * sin_a,
        y: center.y + dx * sin_a + dy * cos_a,
    }
}

/// Rotates `elem` around `center` by `angle_rad`. Point-based `Ink` and `Line` rotate
/// vertices directly; all 5 boxed variants orbit their center AND accumulate `rotation_deg`
/// (with `Callout.tail` rotating in world space).
pub fn rotate_element_around(elem: &mut SketchElement, center: Point2D, angle_rad: f32) {
    let (sin_a, cos_a) = angle_rad.sin_cos();
    let delta_deg = angle_rad.to_degrees();
    let orbit_rect = |r: &mut PageRectPt| {
        let rc = Point2D {
            x: f32::midpoint(r.left, r.right),
            y: f32::midpoint(r.top, r.bottom),
        };
        let nr = rotate_pt(rc, center, cos_a, sin_a);
        let dx = nr.x - rc.x;
        let dy = nr.y - rc.y;
        r.left += dx;
        r.right += dx;
        r.top += dy;
        r.bottom += dy;
    };
    match &mut elem.kind {
        SketchKind::Ink { samples } => {
            for s in samples {
                s.point = rotate_pt(s.point, center, cos_a, sin_a);
            }
        }
        SketchKind::Line { start, end, .. } => {
            *start = rotate_pt(*start, center, cos_a, sin_a);
            *end = rotate_pt(*end, center, cos_a, sin_a);
        }
        SketchKind::Rectangle {
            bounds,
            rotation_deg,
            ..
        }
        | SketchKind::Ellipse {
            bounds,
            rotation_deg,
            ..
        }
        | SketchKind::Diamond {
            bounds,
            rotation_deg,
            ..
        }
        | SketchKind::FreeText {
            bounds,
            rotation_deg,
            ..
        } => {
            orbit_rect(bounds);
            *rotation_deg =
                kite_sketch::geometry::normalize_rotation_deg(*rotation_deg + delta_deg);
        }
        SketchKind::Callout {
            bounds,
            tail,
            rotation_deg,
            ..
        } => {
            orbit_rect(bounds);
            *rotation_deg =
                kite_sketch::geometry::normalize_rotation_deg(*rotation_deg + delta_deg);
            if let Some(t) = tail {
                *t = rotate_pt(*t, center, cos_a, sin_a);
            }
        }
        _ => {}
    }
}

/// Cancels any active resize/rotation drag cleanly and restores the pre-drag snapshot
/// (prevents invisible transforms if user presses Spacebar or switches tools mid-drag).
pub(crate) fn cancel_active(ctrl: &mut AppController) {
    if let Some(session) = ctrl.transform.active.take() {
        if let Some(tab) = ctrl.workspace.tab_for_pane_mut(session.pane) {
            if tab.tab_id == session.tab_id {
                tab.annotations = session.snapshot;
            }
        }
    }
    ctrl.transform.last_cursor_mode = SelectionCursorMode::Default;
}

fn active_drag_cursor_mode(ctrl: &AppController, active: &ActiveResize) -> SelectionCursorMode {
    let rot_odd = ctrl
        .workspace
        .tab_for_pane(active.pane)
        .is_some_and(|t| t.rotation_steps_cw % 2 == 1);
    match active.mode {
        TransformMode::Resize(CornerHandle::Nw | CornerHandle::Se) => {
            if rot_odd {
                SelectionCursorMode::NeSwResize
            } else {
                SelectionCursorMode::NwSeResize
            }
        }
        TransformMode::Resize(CornerHandle::Ne | CornerHandle::Sw) => {
            if rot_odd {
                SelectionCursorMode::NwSeResize
            } else {
                SelectionCursorMode::NeSwResize
            }
        }
        TransformMode::ResizeEdge(EdgeHandle::East | EdgeHandle::West) => {
            if rot_odd {
                SelectionCursorMode::NsResize
            } else {
                SelectionCursorMode::EwResize
            }
        }
        TransformMode::ResizeEdge(EdgeHandle::North | EdgeHandle::South) => {
            if rot_odd {
                SelectionCursorMode::EwResize
            } else {
                SelectionCursorMode::NsResize
            }
        }
        TransformMode::Rotate { .. } => SelectionCursorMode::Grabbing,
    }
}

/// Resolves the dynamic OS cursor mode for a hovering pointer on `pane`.
#[must_use]
pub(crate) fn resolve_hover_cursor_mode(
    ctrl: &AppController,
    pane: PaneId,
    x_px: f32,
    y_px: f32,
) -> SelectionCursorMode {
    if let Some(active) = &ctrl.transform.active {
        return active_drag_cursor_mode(ctrl, active);
    }
    if !matches!(
        ctrl.stylus.active_tool,
        SketchTool::Select | SketchTool::MultiSelect
    ) {
        return SelectionCursorMode::Default;
    }
    let pane_idx = pane_to_index(pane);
    let Some((scroll_x, scroll_y, rot, info, scale, rotatable)) =
        ctrl.workspace.tab_for_pane(pane).and_then(|t| {
            let info = selection_bbox_and_ids(ctrl, pane, &t.annotations)?;
            let scale = ctrl.pane_layouts[pane_idx]
                .iter()
                .find(|l| l.page_index == info.0)
                .map_or(1.0, |l| l.scale_px_per_pt.max(0.25));
            let rotatable = has_rotatable_element(&t.annotations, &info.1);
            Some((
                t.scroll_x_px,
                t.scroll_y_px,
                t.rotation_steps_cw,
                info,
                scale,
                rotatable,
            ))
        })
    else {
        return SelectionCursorMode::Default;
    };
    let (page_index, _ids, bbox) = info;
    let Some((hit_page, pt)) = viewport_px_to_page_pt_2d(
        &ctrl.pane_layouts[pane_idx],
        scroll_x,
        scroll_y,
        rot,
        x_px,
        y_px,
    ) else {
        return SelectionCursorMode::Default;
    };
    if hit_page != page_index {
        return SelectionCursorMode::Default;
    }
    let tol_pt = 9.0 / scale;
    if rotatable {
        let rh = rotation_handle_point(bbox, HANDLE_PAD_PT, scale);
        if (pt.x - rh.x).hypot(pt.y - rh.y) <= (ROTATE_HANDLE_RADIUS_PX + 5.0) / scale {
            return SelectionCursorMode::Grab;
        }
    }
    if let Some(corner) = hit_test_corner_handle(bbox, HANDLE_PAD_PT, pt, tol_pt) {
        let diag_swapped = rot % 2 == 1;
        return match (corner, diag_swapped) {
            (CornerHandle::Nw | CornerHandle::Se, false)
            | (CornerHandle::Ne | CornerHandle::Sw, true) => SelectionCursorMode::NwSeResize,
            (CornerHandle::Ne | CornerHandle::Sw, false)
            | (CornerHandle::Nw | CornerHandle::Se, true) => SelectionCursorMode::NeSwResize,
        };
    }
    let pad = HANDLE_PAD_PT;
    if let Some(edge) = hit_test_edge_handle(bbox, pad, pt, 5.0 / scale) {
        let axis_swapped = rot % 2 == 1;
        return match (edge, axis_swapped) {
            (EdgeHandle::East | EdgeHandle::West, false)
            | (EdgeHandle::North | EdgeHandle::South, true) => SelectionCursorMode::EwResize,
            (EdgeHandle::North | EdgeHandle::South, false)
            | (EdgeHandle::East | EdgeHandle::West, true) => SelectionCursorMode::NsResize,
        };
    }
    if pt.x >= bbox.left - pad
        && pt.x <= bbox.right + pad
        && pt.y >= bbox.top - pad
        && pt.y <= bbox.bottom + pad
    {
        return SelectionCursorMode::Move;
    }
    SelectionCursorMode::Default
}

/// Syncs `ctrl.transform.last_cursor_mode` to Slint when `sync_ui` runs so cancellations
/// (`Spacebar`, `Esc`, `Up`) never leave a stale OS cursor behind.
pub(crate) fn sync_cursor_mode(ctrl: &AppController, window: &crate::MainWindow) {
    let want = ctrl.transform.last_cursor_mode as i32;
    if window.get_selection_cursor_mode() != want {
        window.set_selection_cursor_mode(want);
    }
}

/// Syncs `selection-cursor-mode` to Slint ONLY when it changes (zero idle redraw loops).
pub(crate) fn update_hover_cursor(
    ctrl: &mut AppController,
    window: Option<&crate::MainWindow>,
    pane: PaneId,
    x_px: f32,
    y_px: f32,
) {
    let next = resolve_hover_cursor_mode(ctrl, pane, x_px, y_px);
    if next != ctrl.transform.last_cursor_mode {
        ctrl.transform.last_cursor_mode = next;
        if let Some(win) = window {
            win.set_selection_cursor_mode(next as i32);
        }
    }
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
    if ctrl.workspace.split.active_pane == pane
        && ctrl.multi_select.has_selection()
        && ctrl.multi_select.pane == pane
    {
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
            ..
        } => {
            *bounds = map_rect(*bounds);
            *corner_radius_pt = (*corner_radius_pt * sx.min(sy)).clamp(0.0, 48.0);
        }
        SketchKind::Ellipse { bounds, .. }
        | SketchKind::Diamond { bounds, .. }
        | SketchKind::FreeText { bounds, .. } => {
            *bounds = map_rect(*bounds);
        }
        SketchKind::Callout { bounds, tail, .. } => {
            *bounds = map_rect(*bounds);
            if let Some(t) = tail {
                *t = map_pt(*t);
            }
        }
        _ => {}
    }
}

/// Returns the edge handle hit by `pt` within `tol_pt`, if any.
#[must_use]
pub fn hit_test_edge_handle(
    bbox: PageRectPt,
    pad_pt: f32,
    pt: Point2D,
    tol_pt: f32,
) -> Option<EdgeHandle> {
    let in_x = pt.x >= bbox.left - pad_pt - tol_pt && pt.x <= bbox.right + pad_pt + tol_pt;
    let in_y = pt.y >= bbox.top - pad_pt - tol_pt && pt.y <= bbox.bottom + pad_pt + tol_pt;
    if (pt.x - (bbox.left - pad_pt)).abs() <= tol_pt && in_y {
        return Some(EdgeHandle::West);
    }
    if (pt.x - (bbox.right + pad_pt)).abs() <= tol_pt && in_y {
        return Some(EdgeHandle::East);
    }
    if (pt.y - (bbox.top - pad_pt)).abs() <= tol_pt && in_x {
        return Some(EdgeHandle::North);
    }
    if (pt.y - (bbox.bottom + pad_pt)).abs() <= tol_pt && in_x {
        return Some(EdgeHandle::South);
    }
    None
}

/// Computes the updated unpadded bounding box after dragging an edge handle to `cursor`.
#[must_use]
pub fn resize_bbox_for_edge(
    initial: PageRectPt,
    edge: EdgeHandle,
    cursor: Point2D,
    aspect: AspectLock,
) -> PageRectPt {
    let mut next = initial;
    match edge {
        EdgeHandle::West => next.left = cursor.x.min(initial.right - MIN_RESIZE_DIM_PT),
        EdgeHandle::East => next.right = cursor.x.max(initial.left + MIN_RESIZE_DIM_PT),
        EdgeHandle::North => next.top = cursor.y.min(initial.bottom - MIN_RESIZE_DIM_PT),
        EdgeHandle::South => next.bottom = cursor.y.max(initial.top + MIN_RESIZE_DIM_PT),
    }
    if aspect == AspectLock::Locked {
        let init_w = (initial.right - initial.left).max(MIN_RESIZE_DIM_PT);
        let init_h = (initial.bottom - initial.top).max(MIN_RESIZE_DIM_PT);
        let cx = f32::midpoint(initial.left, initial.right);
        let cy = f32::midpoint(initial.top, initial.bottom);
        let scale = match edge {
            EdgeHandle::West | EdgeHandle::East => ((next.right - next.left) / init_w).max(0.05),
            EdgeHandle::North | EdgeHandle::South => ((next.bottom - next.top) / init_h).max(0.05),
        };
        let nw = (init_w * scale).max(MIN_RESIZE_DIM_PT);
        let nh = (init_h * scale).max(MIN_RESIZE_DIM_PT);
        match edge {
            EdgeHandle::West => {
                next.left = next.right - nw;
                next.top = cy - nh * 0.5;
                next.bottom = cy + nh * 0.5;
            }
            EdgeHandle::East => {
                next.right = next.left + nw;
                next.top = cy - nh * 0.5;
                next.bottom = cy + nh * 0.5;
            }
            EdgeHandle::North => {
                next.top = next.bottom - nh;
                next.left = cx - nw * 0.5;
                next.right = cx + nw * 0.5;
            }
            EdgeHandle::South => {
                next.bottom = next.top + nh;
                next.left = cx - nw * 0.5;
                next.right = cx + nw * 0.5;
            }
        }
    }
    next
}

fn has_rotated_boxed_element(doc: &SketchDocument, ids: &[ElementId]) -> bool {
    doc.elements.iter().any(|e| {
        if !ids.contains(&e.id) {
            return false;
        }
        match e.kind {
            SketchKind::Rectangle { rotation_deg, .. }
            | SketchKind::Ellipse { rotation_deg, .. }
            | SketchKind::Diamond { rotation_deg, .. }
            | SketchKind::Callout { rotation_deg, .. }
            | SketchKind::FreeText { rotation_deg, .. } => {
                kite_sketch::geometry::normalize_rotation_deg(rotation_deg).abs() > 1e-3
            }
            _ => false,
        }
    })
}

fn resolve_handle_mode(
    ctrl: &AppController,
    pane: PaneId,
    ids: &[ElementId],
    bbox: PageRectPt,
    pt: Point2D,
    scale: f32,
) -> Option<TransformMode> {
    let rotatable = ctrl
        .workspace
        .tab_for_pane(pane)
        .is_some_and(|t| has_rotatable_element(&t.annotations, ids));
    let rh = rotation_handle_point(bbox, HANDLE_PAD_PT, scale);
    if rotatable && (pt.x - rh.x).hypot(pt.y - rh.y) <= (ROTATE_HANDLE_RADIUS_PX + 5.0) / scale {
        let center = Point2D {
            x: f32::midpoint(bbox.left, bbox.right),
            y: f32::midpoint(bbox.top, bbox.bottom),
        };
        return Some(TransformMode::Rotate {
            center,
            start_angle_rad: (pt.y - center.y).atan2(pt.x - center.x),
        });
    }
    if let Some(corner) = hit_test_corner_handle(bbox, HANDLE_PAD_PT, pt, 9.0 / scale) {
        return Some(TransformMode::Resize(corner));
    }
    hit_test_edge_handle(bbox, HANDLE_PAD_PT, pt, 5.0 / scale).map(TransformMode::ResizeEdge)
}

/// Handles pointer `Down` / `Up` / `Cancel` for corner resize & top-center rotation handles.
/// Returns `true` when the event was consumed by an active or newly started transform drag.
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
            let Some(mode) = resolve_handle_mode(ctrl, pane, &ids, bbox, pt, scale) else {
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
                mode,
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
            ctrl.transform.last_cursor_mode = SelectionCursorMode::Default;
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
            ctrl.transform.last_cursor_mode = SelectionCursorMode::Default;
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

fn apply_resize_to_tab(
    ctrl: &mut AppController,
    pane: PaneId,
    tab_id: TabId,
    ids: &[ElementId],
    snapshot: &SketchDocument,
    init_bbox: PageRectPt,
    new_bbox: PageRectPt,
) {
    if let Some(tab) = ctrl.workspace.tab_for_pane_mut(pane) {
        if tab.tab_id == tab_id {
            for id in ids {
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

    let (mode, init_bbox, ids, snapshot, tab_id) = (
        session.mode,
        session.initial_bbox,
        session.ids.clone(),
        session.snapshot.clone(),
        session.tab_id,
    );
    let snap_15 = if ctrl.transform.shift_held {
        AngleSnap::Step15Deg
    } else {
        AngleSnap::Free
    };
    let aspect = if has_rotated_boxed_element(&snapshot, &ids) {
        // Uniform scaling commutes with rotation so rotated boxed elements never skew or flip.
        AspectLock::Locked
    } else {
        AspectLock::Free
    };
    let moved_now = match mode {
        TransformMode::Resize(handle) => {
            let new_bbox = resize_bbox_for_drag(init_bbox, handle, cursor_pt, aspect);
            apply_resize_to_tab(ctrl, pane, tab_id, &ids, &snapshot, init_bbox, new_bbox);
            new_bbox != init_bbox
        }
        TransformMode::ResizeEdge(edge) => {
            let new_bbox = resize_bbox_for_edge(init_bbox, edge, cursor_pt, aspect);
            apply_resize_to_tab(ctrl, pane, tab_id, &ids, &snapshot, init_bbox, new_bbox);
            new_bbox != init_bbox
        }
        TransformMode::Rotate {
            center,
            start_angle_rad,
        } => {
            let curr_angle = (cursor_pt.y - center.y).atan2(cursor_pt.x - center.x);
            let delta = snap_angle_rad(curr_angle - start_angle_rad, snap_15);
            if let Some(tab) = ctrl.workspace.tab_for_pane_mut(pane) {
                if tab.tab_id == tab_id {
                    for id in &ids {
                        if let (Some(orig), Some(dst)) = (
                            snapshot.elements.iter().find(|e| e.id == *id),
                            tab.annotations.elements.iter_mut().find(|e| e.id == *id),
                        ) {
                            *dst = orig.clone();
                            rotate_element_around(dst, center, delta);
                        }
                    }
                }
            }
            delta.abs() > 1e-4
        }
    };
    if let Some(active) = ctrl.transform.active.as_mut() {
        active.moved |= moved_now;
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
    let Some((page_index, ids, bbox)) = selection_bbox_and_ids(ctrl, pane, doc) else {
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
    // OneNote-style top-center circular rotation handle (only when selection contains rotatable ink/line).
    if has_rotatable_element(doc, &ids) {
        let top_mid = Point2D {
            x: f32::midpoint(bbox.left, bbox.right),
            y: bbox.top - HANDLE_PAD_PT,
        };
        let rot_pt = rotation_handle_point(bbox, HANDLE_PAD_PT, layout.scale_px_per_pt);
        let p_top = page_pt_to_viewport_px_2d(
            layout,
            viewport.scroll_x_px,
            viewport.scroll_y_px,
            rot,
            top_mid,
        );
        let p_rot = page_pt_to_viewport_px_2d(
            layout,
            viewport.scroll_x_px,
            viewport.scroll_y_px,
            rot,
            rot_pt,
        );
        let stem = format!(
            "M {:.1} {:.1} L {:.1} {:.1}",
            p_top.x, p_top.y, p_rot.x, p_rot.y
        );
        out.push(UiSketchPath {
            commands: stem.into(),
            stroke_color: stroke,
            stroke_width: 1.3,
            fill_color: fill,
            has_fill: false,
            has_stroke: true,
        });
        let r = ROTATE_HANDLE_RADIUS_PX;
        let k = r * 0.5523;
        let circle = format!(
            "M {:.1} {:.1} C {:.1} {:.1} {:.1} {:.1} {:.1} {:.1} C {:.1} {:.1} {:.1} {:.1} {:.1} {:.1} C {:.1} {:.1} {:.1} {:.1} {:.1} {:.1} C {:.1} {:.1} {:.1} {:.1} {:.1} {:.1} Z",
            p_rot.x, p_rot.y - r,
            p_rot.x + k, p_rot.y - r, p_rot.x + r, p_rot.y - k, p_rot.x + r, p_rot.y,
            p_rot.x + r, p_rot.y + k, p_rot.x + k, p_rot.y + r, p_rot.x, p_rot.y + r,
            p_rot.x - k, p_rot.y + r, p_rot.x - r, p_rot.y + k, p_rot.x - r, p_rot.y,
            p_rot.x - r, p_rot.y - k, p_rot.x - k, p_rot.y - r, p_rot.x, p_rot.y - r,
        );
        out.push(UiSketchPath {
            commands: circle.into(),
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

        // FreeText resizing reflows bounds cleanly without erratic font-size jumps.
        let mut txt = SketchElement {
            id: 2,
            page_index: 0,
            seed: 2,
            kind: SketchKind::FreeText {
                bounds: bbox,
                text: "α".to_owned(),
                font: SketchFontFamily::Roboto,
                font_size_pt: 20.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        };
        scale_element_in_bbox(&mut txt, bbox, new_bbox);
        if let SketchKind::FreeText {
            bounds,
            font_size_pt,
            ..
        } = txt.kind
        {
            assert!((font_size_pt - 20.0).abs() < 1e-3);
            assert!((bounds.right - 200.0).abs() < 1e-3);
            assert!((bounds.bottom - 180.0).abs() < 1e-3);
        } else {
            panic!("expected freetext element");
        }
    }

    #[test]
    fn rotate_line_90deg_and_shift_15deg_snap_work_accurately() {
        let center = Point2D { x: 100.0, y: 100.0 };
        let mut line = SketchElement {
            id: 5,
            page_index: 0,
            seed: 1,
            kind: SketchKind::Line {
                start: Point2D { x: 50.0, y: 100.0 },
                end: Point2D { x: 150.0, y: 100.0 },
                arrow: kite_sketch::ArrowHeadStyle::None,
            },
            style: SketchStyle::default(),
        };
        let snapped = snap_angle_rad(17.0_f32.to_radians(), AngleSnap::Step15Deg);
        assert!((snapped.to_degrees() - 15.0).abs() < 1e-3);
        rotate_element_around(&mut line, center, std::f32::consts::FRAC_PI_2);
        if let SketchKind::Line { start, end, .. } = line.kind {
            assert!((start.x - 100.0).abs() < 1e-3 && (start.y - 50.0).abs() < 1e-3);
            assert!((end.x - 100.0).abs() < 1e-3 && (end.y - 150.0).abs() < 1e-3);
        } else {
            panic!("expected line");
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
                rotation_deg: 0.0,
                font_family: font,
                color: Rgba8::new(17, 24, 39, 255),
            };
            let ui = bridge_text_to_ui(&src);
            assert_eq!(ui.font_family.as_str(), expected);
        }
    }

    #[test]
    fn rotate_boxed_variants_and_mixed_group_update_rotation_deg_and_undo() {
        let mut doc = SketchDocument::new();
        let rect_bounds = PageRectPt {
            left: 100.0,
            top: 100.0,
            right: 200.0,
            bottom: 140.0,
        };
        let ft_bounds = PageRectPt {
            left: 100.0,
            top: 160.0,
            right: 220.0,
            bottom: 190.0,
        };
        let callout_bounds = PageRectPt {
            left: 100.0,
            top: 210.0,
            right: 200.0,
            bottom: 250.0,
        };
        doc.add_element(SketchElement {
            id: 1,
            page_index: 0,
            seed: 1,
            kind: SketchKind::Rectangle {
                bounds: rect_bounds,
                corner_radius_pt: 2.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });
        doc.add_element(SketchElement {
            id: 2,
            page_index: 0,
            seed: 2,
            kind: SketchKind::FreeText {
                bounds: ft_bounds,
                text: "Note".to_owned(),
                font: SketchFontFamily::Roboto,
                font_size_pt: 14.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });
        doc.add_element(SketchElement {
            id: 3,
            page_index: 0,
            seed: 3,
            kind: SketchKind::Callout {
                bounds: callout_bounds,
                tail: Some(Point2D { x: 240.0, y: 270.0 }),
                text: "Tip".to_owned(),
                font: SketchFontFamily::HandLettered,
                font_size_pt: 12.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });
        assert!(has_rotatable_element(&doc, &[1]));
        assert!(has_rotatable_element(&doc, &[2]));
        assert!(has_rotatable_element(&doc, &[3]));

        let snapshot = doc.clone();
        let mut undo = crate::sketch_bridge::UndoRedoStack::new();
        let group_center = Point2D { x: 160.0, y: 175.0 };
        for elem in &mut doc.elements {
            rotate_element_around(elem, group_center, 30.0_f32.to_radians());
        }
        undo.push_snapshot(&snapshot);

        assert!(matches!(
            doc.elements[0].kind,
            SketchKind::Rectangle { rotation_deg, .. } if (rotation_deg - 30.0).abs() < 1e-2
        ));
        assert!(matches!(
            doc.elements[1].kind,
            SketchKind::FreeText { rotation_deg, .. } if (rotation_deg - 30.0).abs() < 1e-2
        ));
        assert!(matches!(
            doc.elements[2].kind,
            SketchKind::Callout { rotation_deg, .. } if (rotation_deg - 30.0).abs() < 1e-2
        ));
        assert!(undo.undo(&mut doc));
        assert_eq!(doc, snapshot);
    }

    #[test]
    fn edge_resize_and_uniform_rotated_rect_resize_stay_exact() {
        let bbox = PageRectPt {
            left: 100.0,
            top: 100.0,
            right: 200.0,
            bottom: 140.0,
        };
        let east = resize_bbox_for_edge(
            bbox,
            EdgeHandle::East,
            Point2D { x: 250.0, y: 120.0 },
            AspectLock::Free,
        );
        assert!((east.right - 250.0).abs() < 1e-3 && (east.bottom - 140.0).abs() < 1e-3);

        // Rotated 90° rect (local 100x50 -> world AABB 50x100) scaled uniformly stays aligned!
        let mut rect = SketchElement {
            id: 9,
            page_index: 0,
            seed: 1,
            kind: SketchKind::Rectangle {
                bounds: PageRectPt {
                    left: 0.0,
                    top: 0.0,
                    right: 100.0,
                    bottom: 50.0,
                },
                corner_radius_pt: 2.0,
                rotation_deg: 90.0,
            },
            style: SketchStyle::default(),
        };
        let old_aabb = element_bbox(&rect).expect("old aabb");
        let new_aabb = resize_bbox_for_drag(
            old_aabb,
            CornerHandle::Se,
            Point2D {
                x: old_aabb.left + 100.0,
                y: old_aabb.top + 100.0,
            },
            AspectLock::Locked,
        );
        scale_element_in_bbox(&mut rect, old_aabb, new_aabb);
        let scaled_aabb = element_bbox(&rect).expect("scaled aabb");
        assert!((scaled_aabb.left - new_aabb.left).abs() < 1e-2);
        assert!((scaled_aabb.right - new_aabb.right).abs() < 1e-2);
        assert!((scaled_aabb.top - new_aabb.top).abs() < 1e-2);
        assert!((scaled_aabb.bottom - new_aabb.bottom).abs() < 1e-2);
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
