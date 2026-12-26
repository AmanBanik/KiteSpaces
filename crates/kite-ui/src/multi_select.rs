//! Independent multi-stroke group selection tool (`M6.5-D` P1 #5).
//!
//! Separate from `Pin Snippet` and `S-Box Beautify`, supporting:
//! - **Rectangular Marquee** (`SelectShapeMode::RectMarquee`)
//! - **Freeform Lasso** (`SelectShapeMode::FreeformLasso`)
//! - **`Shift+Click`** add/remove toggle
//! - Unified group **move**, **delete**, **live `Style ▾` restyle**, and **`Convert Selected`**
//!   with single-step `Ctrl+Z` undo.

use std::cell::RefCell;
use std::rc::Rc;

use crate::compositor::PageLayoutRect;
use crate::ml_bridge::{apply_beautified_tokens_pub, BeautifyTabSummary};
use crate::sketch_bridge::{
    apply_style_patch_to_element, page_pt_to_viewport_px_2d, viewport_px_to_page_pt_2d, StylePatch,
};
use crate::slint_generated::UiSketchPath;
use crate::snappy_ghost::with_snappy_2d_blocking;
use crate::stylus::{PointerPhase, SketchTool};
use crate::workspace::{PaneId, TabDocument, TabId};
use crate::{pane_to_index, AppController, MainWindow};
use kite_core_types::{PageIndex, PageRectPt, Point2D, Rgba8};
use kite_ml::{beautify_ink_sequence_2d, BeautifyConfig, MlError, RawInkItem};
use kite_sketch::{ElementId, SketchDocument, SketchElement, SketchKind};

/// Geometric capture shape for the independent multi-select tool (`SketchTool::MultiSelect`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum SelectShapeMode {
    /// Axis-aligned rectangular marquee drag.
    #[default]
    RectMarquee,
    /// Arbitrary closed freeform lasso polygon drag.
    FreeformLasso,
}

/// Active multi-selection state owned by `AppController`.
#[derive(Debug, Clone)]
pub struct MultiSelectState {
    /// Current selection shape mode (`RectMarquee` or `FreeformLasso`).
    pub mode: SelectShapeMode,
    /// Split pane owning the current selection.
    pub pane: PaneId,
    /// Page index owning the selected elements.
    pub page_index: Option<PageIndex>,
    /// Ordered unique element IDs in the active group selection.
    pub ids: Vec<ElementId>,
    /// Active marquee drag start point in PDF page coordinates.
    pub marquee_start_pt: Option<Point2D>,
    /// Active marquee drag current point in PDF page coordinates.
    pub marquee_curr_pt: Option<Point2D>,
    /// Active freeform lasso vertices in PDF page coordinates.
    pub freeform_pts: Vec<Point2D>,
    /// Previous drag cursor position when moving a selected group.
    pub drag_last_pt: Option<Point2D>,
    /// Pre-drag document snapshot pushed once when a group move finishes (`Ctrl+Z`).
    pub pre_drag_snapshot: Option<(TabId, SketchDocument)>,
    /// Whether the current drag has actually translated any element.
    pub drag_moved: bool,
}

impl Default for MultiSelectState {
    fn default() -> Self {
        Self {
            mode: SelectShapeMode::RectMarquee,
            pane: PaneId::Primary,
            page_index: None,
            ids: Vec::new(),
            marquee_start_pt: None,
            marquee_curr_pt: None,
            freeform_pts: Vec::new(),
            drag_last_pt: None,
            pre_drag_snapshot: None,
            drag_moved: false,
        }
    }
}

impl MultiSelectState {
    /// Clears all selected elements and cancels any in-progress marquee/freeform/move drag.
    pub fn clear(&mut self) {
        self.page_index = None;
        self.ids.clear();
        self.marquee_start_pt = None;
        self.marquee_curr_pt = None;
        self.freeform_pts.clear();
        self.drag_last_pt = None;
        self.pre_drag_snapshot = None;
        self.drag_moved = false;
    }

    /// Returns `true` when at least one element is currently selected.
    #[must_use]
    pub fn has_selection(&self) -> bool {
        !self.ids.is_empty()
    }

    /// Returns `true` when an in-progress marquee/lasso drag preview should be rendered.
    #[must_use]
    pub fn has_live_overlay(&self) -> bool {
        !self.ids.is_empty()
            || (self.marquee_start_pt.is_some() && self.marquee_curr_pt.is_some())
            || self.freeform_pts.len() >= 2
    }

    /// Sets selection mode (`0` = Rect Marquee, `1` = Freeform Lasso).
    pub fn set_mode_from_index(&mut self, idx: i32) {
        self.mode = if idx == 1 {
            SelectShapeMode::FreeformLasso
        } else {
            SelectShapeMode::RectMarquee
        };
    }

    /// Toggles `id` in the group (`Shift+Click` add/remove).
    pub fn toggle_id(&mut self, pane: PaneId, page_index: PageIndex, id: ElementId) {
        if self.pane != pane || self.page_index != Some(page_index) {
            self.ids.clear();
            self.pane = pane;
            self.page_index = Some(page_index);
        }
        if let Some(pos) = self.ids.iter().position(|&x| x == id) {
            self.ids.remove(pos);
            if self.ids.is_empty() {
                self.page_index = None;
            }
        } else {
            self.ids.push(id);
        }
    }
}

/// Computes an element's tight PDF-point axis-aligned bounding box.
#[must_use]
pub fn element_bbox(elem: &SketchElement) -> Option<PageRectPt> {
    match elem.kind {
        SketchKind::Ink { ref samples } => {
            let first = samples.first()?;
            let mut left = first.point.x;
            let mut right = first.point.x;
            let mut top = first.point.y;
            let mut bottom = first.point.y;
            for s in samples.iter().skip(1) {
                left = left.min(s.point.x);
                right = right.max(s.point.x);
                top = top.min(s.point.y);
                bottom = bottom.max(s.point.y);
            }
            Some(PageRectPt {
                left,
                top,
                right,
                bottom,
            })
        }
        SketchKind::Line { start, end, .. } => Some(PageRectPt {
            left: start.x.min(end.x),
            top: start.y.min(end.y),
            right: start.x.max(end.x),
            bottom: start.y.max(end.y),
        }),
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
        | SketchKind::Callout {
            bounds,
            rotation_deg,
            ..
        }
        | SketchKind::FreeText {
            bounds,
            rotation_deg,
            ..
        } => Some(kite_sketch::geometry::rotate_rect_aabb(
            bounds,
            rotation_deg,
        )),
        _ => None,
    }
}

fn rects_intersect(a: PageRectPt, b: PageRectPt) -> bool {
    a.right >= b.left && a.left <= b.right && a.bottom >= b.top && a.top <= b.bottom
}

/// Normalizes two drag corners into an ordered [`PageRectPt`].
#[must_use]
pub fn norm_rect(a: Point2D, b: Point2D) -> PageRectPt {
    PageRectPt {
        left: a.x.min(b.x),
        top: a.y.min(b.y),
        right: a.x.max(b.x),
        bottom: a.y.max(b.y),
    }
}

/// Standard even-odd ray-casting point-in-polygon test.
#[must_use]
pub fn point_in_polygon(pt: Point2D, poly: &[Point2D]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let pi = poly[i];
        let pj = poly[j];
        let crosses_y = (pi.y > pt.y) != (pj.y > pt.y);
        if crosses_y {
            let dy = pj.y - pi.y;
            if dy.abs() > 1e-6 {
                let x_hit = (pj.x - pi.x) * (pt.y - pi.y) / dy + pi.x;
                if pt.x < x_hit {
                    inside = !inside;
                }
            }
        }
        j = i;
    }
    inside
}

/// Returns all element IDs on `page_index` intersecting `rect`.
#[must_use]
pub fn elements_in_rect(
    doc: &SketchDocument,
    page_index: PageIndex,
    rect: PageRectPt,
) -> Vec<ElementId> {
    doc.elements_on_page(page_index)
        .filter(|e| element_bbox(e).is_some_and(|b| rects_intersect(b, rect)))
        .map(|e| e.id)
        .collect()
}

/// Returns all element IDs on `page_index` enclosed by the freeform polygon `poly`.
#[must_use]
pub fn elements_in_polygon(
    doc: &SketchDocument,
    page_index: PageIndex,
    poly: &[Point2D],
) -> Vec<ElementId> {
    if poly.len() < 3 {
        return Vec::new();
    }
    doc.elements_on_page(page_index)
        .filter(|e| {
            let center_hit = element_bbox(e).is_some_and(|b| {
                let center = Point2D {
                    x: f32::midpoint(b.left, b.right),
                    y: f32::midpoint(b.top, b.bottom),
                };
                point_in_polygon(center, poly)
            });
            if center_hit {
                return true;
            }
            if let SketchKind::Ink { ref samples } = e.kind {
                samples.iter().any(|s| point_in_polygon(s.point, poly))
            } else {
                false
            }
        })
        .map(|e| e.id)
        .collect()
}

/// Computes the union PDF-point bounding box of the selected elements on `page_index`.
#[must_use]
pub fn union_selection_bounds(
    doc: &SketchDocument,
    page_index: PageIndex,
    ids: &[ElementId],
) -> Option<PageRectPt> {
    let mut out: Option<PageRectPt> = None;
    for elem in doc.elements_on_page(page_index) {
        if !ids.contains(&elem.id) {
            continue;
        }
        let Some(b) = element_bbox(elem) else {
            continue;
        };
        out = Some(match out {
            None => b,
            Some(prev) => PageRectPt {
                left: prev.left.min(b.left),
                top: prev.top.min(b.top),
                right: prev.right.max(b.right),
                bottom: prev.bottom.max(b.bottom),
            },
        });
    }
    out
}

/// Deletes all selected group elements as a single undoable step.
pub fn delete_group(tab: &mut TabDocument, ids: &[ElementId]) -> bool {
    if ids.is_empty() {
        return false;
    }
    let any_exists = tab.annotations.elements.iter().any(|e| ids.contains(&e.id));
    if !any_exists {
        return false;
    }
    tab.undo_redo.push_snapshot(&tab.annotations);
    tab.annotations.elements.retain(|e| !ids.contains(&e.id));
    tab.dirty = true;
    true
}

/// Applies `patch` live to every selected element in `ids` with a single undo snapshot.
pub fn apply_style_patch_group(
    tab: &mut TabDocument,
    ids: &[ElementId],
    patch: StylePatch,
) -> bool {
    if ids.is_empty() {
        return false;
    }
    let any_exists = tab.annotations.elements.iter().any(|e| ids.contains(&e.id));
    if !any_exists {
        return false;
    }
    let snapshot = tab.annotations.clone();
    let mut changed = false;
    for elem in &mut tab.annotations.elements {
        if ids.contains(&elem.id) && apply_style_patch_to_element(elem, patch) {
            changed = true;
        }
    }
    if changed {
        tab.undo_redo.push_snapshot(&snapshot);
        tab.dirty = true;
    }
    changed
}

/// Converts selected ink elements as a single unit through the embedded `47.4 KB` 2D-CNN
/// with one `Ctrl+Z` undo snapshot.
///
/// # Errors
/// Returns [`MlError`] if no ink strokes are selected or inference fails.
pub fn convert_selected_group(
    tab: &mut TabDocument,
    ids: &[ElementId],
    next_element_id: &mut ElementId,
) -> Result<BeautifyTabSummary, MlError> {
    let mut raw_items = Vec::new();
    let mut by_id = std::collections::HashMap::new();
    let mut target_page = tab.current_page;

    for el in &tab.annotations.elements {
        if !ids.contains(&el.id) {
            continue;
        }
        if let SketchKind::Ink { ref samples } = el.kind {
            target_page = el.page_index;
            raw_items.push(RawInkItem {
                id: el.id,
                points: samples.iter().map(|s| s.point).collect(),
            });
            by_id.insert(el.id, el.clone());
        }
    }
    if raw_items.is_empty() {
        return Err(MlError::InvalidInput(
            "no freehand ink strokes in selected group".to_owned(),
        ));
    }

    let outcome = with_snappy_2d_blocking(|engine| {
        beautify_ink_sequence_2d(engine, &raw_items, BeautifyConfig::default())
    })
    .map_err(MlError::Inference)??;

    if outcome.recognized_count == 0 && outcome.preserved_count == 0 {
        return Err(MlError::InvalidInput(
            "selected strokes contained no convertible clusters".to_owned(),
        ));
    }

    let summary = BeautifyTabSummary {
        recognized_count: outcome.recognized_count,
        preserved_count: outcome.preserved_count,
        total_latency_ms: outcome.total_latency_ms,
        combined_latex: outcome.combined_latex.clone(),
    };

    tab.undo_redo.push_snapshot(&tab.annotations);
    apply_beautified_tokens_pub(tab, outcome, &by_id, target_page, next_element_id);
    Ok(summary)
}

/// Shift modifier state for multi-select `Shift+Click` add/remove toggling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShiftModifier {
    /// Shift key not held (replace selection).
    Up,
    /// Shift key held (toggle hit element in group).
    Held,
}

/// Appends dashed group selection bounds and active marquee/freeform trail into `out_paths`.
pub fn append_multi_select_overlay(
    state: &MultiSelectState,
    doc: &SketchDocument,
    pane: PaneId,
    layout: &PageLayoutRect,
    viewport: crate::compositor::ViewportWindow,
    rotation_steps_cw: u8,
    out_paths: &mut Vec<UiSketchPath>,
) {
    let (scroll_x, scroll_y) = (viewport.scroll_x_px, viewport.scroll_y_px);
    if state.pane != pane || state.page_index != Some(layout.page_index) {
        return;
    }

    if let Some(bounds) = union_selection_bounds(doc, layout.page_index, &state.ids) {
        let pad = 4.0_f32;
        let corners = [
            Point2D {
                x: bounds.left - pad,
                y: bounds.top - pad,
            },
            Point2D {
                x: bounds.right + pad,
                y: bounds.top - pad,
            },
            Point2D {
                x: bounds.right + pad,
                y: bounds.bottom + pad,
            },
            Point2D {
                x: bounds.left - pad,
                y: bounds.bottom + pad,
            },
        ];
        if let Some(svg) = build_closed_svg(&corners, layout, scroll_x, scroll_y, rotation_steps_cw)
        {
            out_paths.push(UiSketchPath {
                commands: svg.into(),
                stroke_color: slint_color(Rgba8::new(10, 132, 255, 230)),
                stroke_width: 1.75,
                fill_color: slint_color(Rgba8::new(10, 132, 255, 20)),
                has_fill: true,
                has_stroke: true,
            });
        }
    }

    if let (Some(a), Some(b)) = (state.marquee_start_pt, state.marquee_curr_pt) {
        let r = norm_rect(a, b);
        let corners = [
            Point2D {
                x: r.left,
                y: r.top,
            },
            Point2D {
                x: r.right,
                y: r.top,
            },
            Point2D {
                x: r.right,
                y: r.bottom,
            },
            Point2D {
                x: r.left,
                y: r.bottom,
            },
        ];
        if let Some(svg) = build_closed_svg(&corners, layout, scroll_x, scroll_y, rotation_steps_cw)
        {
            out_paths.push(UiSketchPath {
                commands: svg.into(),
                stroke_color: slint_color(Rgba8::new(10, 132, 255, 220)),
                stroke_width: 1.5,
                fill_color: slint_color(Rgba8::new(10, 132, 255, 32)),
                has_fill: true,
                has_stroke: true,
            });
        }
    } else if state.freeform_pts.len() >= 2 {
        if let Some(svg) = build_open_svg(
            &state.freeform_pts,
            layout,
            scroll_x,
            scroll_y,
            rotation_steps_cw,
        ) {
            out_paths.push(UiSketchPath {
                commands: svg.into(),
                stroke_color: slint_color(Rgba8::new(10, 132, 255, 220)),
                stroke_width: 1.5,
                fill_color: slint_color(Rgba8::new(10, 132, 255, 28)),
                has_fill: state.freeform_pts.len() >= 3,
                has_stroke: true,
            });
        }
    }
}

fn slint_color(c: Rgba8) -> slint::Color {
    slint::Color::from_argb_u8(c.a, c.r, c.g, c.b)
}

/// Syncs multi-select mode & group availability flags to Slint.
pub(crate) fn sync_ui_props(ctrl: &AppController, window: &MainWindow) {
    let mode_idx = i32::from(ctrl.multi_select.mode == SelectShapeMode::FreeformLasso);
    window.set_multi_select_mode(mode_idx);
    window.set_multi_select_has_group(ctrl.multi_select.has_selection());
}

/// Wires `Select ▾` dropdown callbacks for Rect Marquee, Freeform Lasso, Convert, and Delete.
pub(crate) fn wire_callbacks(
    window: &MainWindow,
    controller: &Rc<RefCell<AppController>>,
    weak_win: &slint::Weak<MainWindow>,
) {
    {
        let (ctrl_rc, weak) = (Rc::clone(controller), weak_win.clone());
        window.on_set_multi_select_mode(move |idx| {
            {
                let mut ctrl = ctrl_rc.borrow_mut();
                crate::point_eraser::clear_session_and_cursor(&mut ctrl);
                ctrl.multi_select.set_mode_from_index(idx);
                ctrl.lasso_mode = crate::LassoMode::None;
                ctrl.stylus.set_active_tool(SketchTool::MultiSelect);
            }
            crate::sync_weak_ui(&ctrl_rc, &weak);
        });
    }
    {
        let (ctrl_rc, weak) = (Rc::clone(controller), weak_win.clone());
        window.on_convert_selected_group(move || {
            let banner = {
                let mut ctrl = ctrl_rc.borrow_mut();
                let ids = ctrl.multi_select.ids.clone();
                if ids.is_empty() {
                    None
                } else {
                    let pane = ctrl.multi_select.pane;
                    let mut next_id = ctrl.next_element_id;
                    let res = ctrl
                        .workspace
                        .tab_for_pane_mut(pane)
                        .map(|tab| convert_selected_group(tab, &ids, &mut next_id));
                    ctrl.next_element_id = next_id;
                    match res {
                        Some(Ok(summary)) => {
                            ctrl.multi_select.clear();
                            Some(crate::snappy_controller::format_beautify_banner(&summary))
                        }
                        Some(Err(err)) => Some(format!("Convert Selected: {err}")),
                        None => None,
                    }
                }
            };
            if let Some(msg) = banner {
                ctrl_rc.borrow_mut().status_banner = msg;
            }
            crate::sync_weak_ui(&ctrl_rc, &weak);
        });
    }
    {
        let (ctrl_rc, weak) = (Rc::clone(controller), weak_win.clone());
        window.on_delete_selected_group(move || {
            {
                let mut ctrl = ctrl_rc.borrow_mut();
                let ids = ctrl.multi_select.ids.clone();
                let pane = ctrl.multi_select.pane;
                if ctrl
                    .workspace
                    .tab_for_pane_mut(pane)
                    .is_some_and(|tab| delete_group(tab, &ids))
                {
                    ctrl.multi_select.clear();
                }
            }
            crate::sync_weak_ui(&ctrl_rc, &weak);
        });
    }
}

/// Forwards a pressed pointer-move event when `SketchTool::MultiSelect` is active.
pub(crate) fn handle_move_if_active(
    ctrl: &mut AppController,
    pane: PaneId,
    x_px: f32,
    y_px: f32,
) -> bool {
    if ctrl.stylus.active_tool == SketchTool::MultiSelect
        && ctrl.last_down_pointer_kind != crate::stylus::PointerKind::PenBarrel
    {
        handle_pointer_event(
            ctrl,
            pane,
            PointerPhase::Move,
            ShiftModifier::Up,
            x_px,
            y_px,
        );
        true
    } else {
        false
    }
}

/// Handles pointer down/move/up for [`SketchTool::MultiSelect`].
#[expect(
    clippy::too_many_lines,
    reason = "single cohesive state machine for RectMarquee, FreeformLasso, Shift+Click, and group drag"
)]
pub(crate) fn handle_pointer_event(
    ctrl: &mut AppController,
    pane: PaneId,
    phase: PointerPhase,
    shift: ShiftModifier,
    x_px: f32,
    y_px: f32,
) -> bool {
    let pane_idx = pane_to_index(pane);
    let Some(tab_meta) = ctrl
        .workspace
        .tab_for_pane(pane)
        .map(|t| (t.tab_id, t.scroll_x_px, t.scroll_y_px, t.rotation_steps_cw))
    else {
        return false;
    };
    let (tab_id, scroll_x, scroll_y, rot) = tab_meta;
    let mapped = viewport_px_to_page_pt_2d(
        &ctrl.pane_layouts[pane_idx],
        scroll_x,
        scroll_y,
        rot,
        x_px,
        y_px,
    );

    match phase {
        PointerPhase::Down => {
            let Some((page_index, pt)) = mapped else {
                ctrl.multi_select.clear();
                return true;
            };
            if shift == ShiftModifier::Held {
                if let Some(hit_id) = ctrl
                    .workspace
                    .tab_for_pane(pane)
                    .and_then(|t| t.annotations.hit_test_page(page_index, pt, 8.0))
                {
                    ctrl.multi_select.toggle_id(pane, page_index, hit_id);
                    return true;
                }
            }
            // Start dragging the existing group if clicking inside its union bounds.
            if ctrl.multi_select.pane == pane
                && ctrl.multi_select.page_index == Some(page_index)
                && ctrl.multi_select.has_selection()
            {
                let in_group = ctrl
                    .workspace
                    .tab_for_pane(pane)
                    .and_then(|t| {
                        union_selection_bounds(&t.annotations, page_index, &ctrl.multi_select.ids)
                    })
                    .is_some_and(|b| {
                        pt.x >= b.left - 6.0
                            && pt.x <= b.right + 6.0
                            && pt.y >= b.top - 6.0
                            && pt.y <= b.bottom + 6.0
                    });
                if in_group {
                    let snapshot = ctrl
                        .workspace
                        .tab_for_pane(pane)
                        .map(|t| (tab_id, t.annotations.clone()));
                    ctrl.multi_select.drag_last_pt = Some(pt);
                    ctrl.multi_select.pre_drag_snapshot = snapshot;
                    ctrl.multi_select.drag_moved = false;
                    return true;
                }
            }
            ctrl.multi_select.clear();
            ctrl.multi_select.pane = pane;
            ctrl.multi_select.page_index = Some(page_index);
            match ctrl.multi_select.mode {
                SelectShapeMode::RectMarquee => {
                    ctrl.multi_select.marquee_start_pt = Some(pt);
                    ctrl.multi_select.marquee_curr_pt = Some(pt);
                }
                SelectShapeMode::FreeformLasso => {
                    ctrl.multi_select.freeform_pts.push(pt);
                }
            }
            true
        }
        PointerPhase::Move => {
            let Some((_, pt)) = mapped else {
                return false;
            };
            if let Some(prev) = ctrl.multi_select.drag_last_pt {
                let dx = pt.x - prev.x;
                let dy = pt.y - prev.y;
                if dx.abs() > 0.01 || dy.abs() > 0.01 {
                    let ids = ctrl.multi_select.ids.clone();
                    if let Some(tab) = ctrl.workspace.tab_for_pane_mut(pane) {
                        for id in ids {
                            let _ = tab.annotations.translate_element(id, dx, dy);
                        }
                        ctrl.multi_select.drag_moved = true;
                    }
                    ctrl.multi_select.drag_last_pt = Some(pt);
                }
                return true;
            }
            if ctrl.multi_select.marquee_start_pt.is_some() {
                ctrl.multi_select.marquee_curr_pt = Some(pt);
                return true;
            }
            if !ctrl.multi_select.freeform_pts.is_empty() {
                let should_push = ctrl
                    .multi_select
                    .freeform_pts
                    .last()
                    .is_some_and(|l| (pt.x - l.x).hypot(pt.y - l.y) >= 3.0);
                if should_push && ctrl.multi_select.freeform_pts.len() < 512 {
                    ctrl.multi_select.freeform_pts.push(pt);
                }
                return true;
            }
            false
        }
        PointerPhase::Up | PointerPhase::Cancel => {
            if ctrl.multi_select.drag_last_pt.take().is_some() {
                let moved = ctrl.multi_select.drag_moved;
                ctrl.multi_select.drag_moved = false;
                if let Some((snap_tab_id, snapshot)) = ctrl.multi_select.pre_drag_snapshot.take() {
                    if moved {
                        if let Some(tab) = ctrl.workspace.tab_for_pane_mut(pane) {
                            if tab.tab_id == snap_tab_id {
                                tab.undo_redo.push_snapshot(&snapshot);
                                tab.dirty = true;
                            }
                        }
                    }
                }
                return true;
            }
            if let (Some(a), Some(b)) = (
                ctrl.multi_select.marquee_start_pt.take(),
                ctrl.multi_select.marquee_curr_pt.take(),
            ) {
                if let Some(page) = ctrl.multi_select.page_index {
                    let rect = norm_rect(a, b);
                    let ids = ctrl
                        .workspace
                        .tab_for_pane(pane)
                        .map(|t| elements_in_rect(&t.annotations, page, rect))
                        .unwrap_or_default();
                    if ids.is_empty() {
                        ctrl.multi_select.page_index = None;
                    }
                    ctrl.multi_select.ids = ids;
                }
                return true;
            }
            if !ctrl.multi_select.freeform_pts.is_empty() {
                let poly = std::mem::take(&mut ctrl.multi_select.freeform_pts);
                if let Some(page) = ctrl.multi_select.page_index {
                    let ids = ctrl
                        .workspace
                        .tab_for_pane(pane)
                        .map(|t| elements_in_polygon(&t.annotations, page, &poly))
                        .unwrap_or_default();
                    if ids.is_empty() {
                        ctrl.multi_select.page_index = None;
                    }
                    ctrl.multi_select.ids = ids;
                }
                return true;
            }
            false
        }
        PointerPhase::Hover => false,
    }
}

/// Applies a `StylePatch` to the active multi-select group if present, else to the single selection.
pub(crate) fn apply_style_or_single(ctrl: &mut AppController, patch: StylePatch) {
    if ctrl.multi_select.has_selection() {
        let ids = ctrl.multi_select.ids.clone();
        let pane = ctrl.multi_select.pane;
        if let Some(tab) = ctrl.workspace.tab_for_pane_mut(pane) {
            apply_style_patch_group(tab, &ids, patch);
        }
    } else {
        crate::sketch_bridge::apply_style_to_active_workspace(
            &mut ctrl.workspace,
            &mut ctrl.stylus,
            patch,
        );
    }
}

/// Filters `layouts` down to visible page card descriptors for Slint rendering.
#[must_use]
pub(crate) fn visible_page_cards(
    layouts: &[PageLayoutRect],
    viewport: crate::compositor::ViewportWindow,
) -> Vec<crate::slint_generated::UiPageCard> {
    let vis_top = (viewport.scroll_y_px - 200.0).max(0.0);
    let vis_bottom = viewport.scroll_y_px + viewport.height_px + 200.0;
    let vis_left = (viewport.scroll_x_px - 200.0).max(0.0);
    let vis_right = viewport.scroll_x_px + viewport.width_px + 200.0;
    layouts
        .iter()
        .filter(|r| {
            r.y_px + r.height_px > vis_top
                && r.y_px < vis_bottom
                && r.x_px + r.width_px > vis_left
                && r.x_px < vis_right
        })
        .map(|r| crate::slint_generated::UiPageCard {
            page_index: crate::u32_to_i32_saturating(r.page_index),
            x: r.x_px,
            y: r.y_px,
            width: r.width_px,
            height: r.height_px,
        })
        .collect()
}

/// Deletes the active single selection (when no multi-select group is active) with one undo step.
pub(crate) fn delete_single_from_tab(
    tab: &mut TabDocument,
    stylus: &mut crate::stylus::StylusRouter,
) -> bool {
    let Some(selected_id) = stylus.selected_element_id else {
        return false;
    };
    if !tab.annotations.elements.iter().any(|e| e.id == selected_id) {
        stylus.clear_selection();
        return false;
    }
    tab.undo_redo.push_snapshot(&tab.annotations);
    if stylus.delete_selected(&mut tab.annotations).is_some() {
        tab.dirty = true;
        true
    } else {
        false
    }
}

/// Deletes the active multi-select group if present; returns `true` if handled.
pub(crate) fn delete_if_group_selected(ctrl: &mut AppController) -> bool {
    if !ctrl.multi_select.has_selection() {
        return false;
    }
    let ids = ctrl.multi_select.ids.clone();
    let pane = ctrl.multi_select.pane;
    if ctrl
        .workspace
        .tab_for_pane_mut(pane)
        .is_some_and(|tab| delete_group(tab, &ids))
    {
        ctrl.multi_select.clear();
        ctrl.status_banner.clear();
        true
    } else {
        false
    }
}

/// Appends multi-select overlays for all visible layouts in `pane`.
pub(crate) fn append_overlay_for_pane(
    ctrl: &AppController,
    pane: PaneId,
    doc: &SketchDocument,
    layouts: &[PageLayoutRect],
    viewport: crate::compositor::ViewportWindow,
    rot: u8,
    out: &mut Vec<UiSketchPath>,
) {
    if !ctrl.multi_select.has_live_overlay() || ctrl.multi_select.pane != pane {
        return;
    }
    if let Some(page_index) = ctrl.multi_select.page_index {
        if let Some(layout) = layouts.iter().find(|l| l.page_index == page_index) {
            append_multi_select_overlay(&ctrl.multi_select, doc, pane, layout, viewport, rot, out);
        }
    }
}

fn build_closed_svg(
    pts: &[Point2D],
    layout: &PageLayoutRect,
    scroll_x: f32,
    scroll_y: f32,
    rotation_steps_cw: u8,
) -> Option<String> {
    let mut s = build_open_svg(pts, layout, scroll_x, scroll_y, rotation_steps_cw)?;
    s.push_str(" Z");
    Some(s)
}

fn build_open_svg(
    pts: &[Point2D],
    layout: &PageLayoutRect,
    scroll_x: f32,
    scroll_y: f32,
    rotation_steps_cw: u8,
) -> Option<String> {
    use std::fmt::Write;
    let first = *pts.first()?;
    let fp = page_pt_to_viewport_px_2d(layout, scroll_x, scroll_y, rotation_steps_cw, first);
    let mut out = String::with_capacity(pts.len() * 18);
    let _ = write!(out, "M {:.1} {:.1}", fp.x, fp.y);
    for &p in pts.iter().skip(1) {
        let vp = page_pt_to_viewport_px_2d(layout, scroll_x, scroll_y, rotation_steps_cw, p);
        let _ = write!(out, " L {:.1} {:.1}", vp.x, vp.y);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use kite_core_types::{PageMetrics, ReadingMode, RenderPreset, ZoomMode};
    use kite_sketch::{InkSample, SketchStyle};

    use super::*;
    use crate::sketch_bridge::UndoRedoStack;

    fn make_ink(id: u64, x0: f32, y0: f32, x1: f32, y1: f32) -> SketchElement {
        SketchElement {
            id,
            page_index: 0,
            seed: id,
            kind: SketchKind::Ink {
                samples: vec![
                    InkSample {
                        point: Point2D { x: x0, y: y0 },
                        pressure: 0.8,
                        timestamp_ms: 0,
                    },
                    InkSample {
                        point: Point2D { x: x1, y: y1 },
                        pressure: 0.8,
                        timestamp_ms: 10,
                    },
                ],
            },
            style: SketchStyle::default(),
        }
    }

    fn make_tab(elements: Vec<SketchElement>) -> TabDocument {
        let mut annotations = SketchDocument::new();
        for e in elements {
            annotations.add_element(e);
        }
        TabDocument {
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
    fn rect_marquee_and_freeform_lasso_select_three_stroke_pi_group() {
        let tab = make_tab(vec![
            make_ink(1, 20.0, 20.0, 60.0, 20.0), // pi top bar
            make_ink(2, 30.0, 20.0, 30.0, 60.0), // pi left leg
            make_ink(3, 50.0, 20.0, 50.0, 60.0), // pi right leg
            make_ink(9, 200.0, 200.0, 220.0, 220.0),
        ]);

        let rect = PageRectPt {
            left: 10.0,
            top: 10.0,
            right: 70.0,
            bottom: 70.0,
        };
        assert_eq!(elements_in_rect(&tab.annotations, 0, rect), vec![1, 2, 3]);

        let poly = [
            Point2D { x: 10.0, y: 10.0 },
            Point2D { x: 80.0, y: 10.0 },
            Point2D { x: 80.0, y: 80.0 },
            Point2D { x: 10.0, y: 80.0 },
        ];
        assert_eq!(
            elements_in_polygon(&tab.annotations, 0, &poly),
            vec![1, 2, 3]
        );
    }

    #[test]
    fn shift_toggle_delete_and_restyle_group_undo_in_single_step() {
        let mut tab = make_tab(vec![
            make_ink(1, 20.0, 20.0, 60.0, 20.0),
            make_ink(2, 30.0, 20.0, 30.0, 60.0),
            make_ink(3, 200.0, 200.0, 220.0, 220.0),
        ]);
        let mut state = MultiSelectState::default();
        state.toggle_id(PaneId::Primary, 0, 1);
        state.toggle_id(PaneId::Primary, 0, 2);
        state.toggle_id(PaneId::Primary, 0, 3);
        state.toggle_id(PaneId::Primary, 0, 3); // Shift+Click remove
        assert_eq!(state.ids, vec![1, 2]);

        // Live restyle group with single undo step (`1` = #dc2626 red)
        assert!(apply_style_patch_group(
            &mut tab,
            &state.ids,
            StylePatch::StrokeColor(1)
        ));
        assert_eq!(
            tab.annotations.elements[0].style.stroke,
            Rgba8::new(220, 38, 38, 255)
        );
        assert_eq!(
            tab.annotations.elements[1].style.stroke,
            Rgba8::new(220, 38, 38, 255)
        );
        assert!(tab.undo_redo.undo(&mut tab.annotations));
        assert_ne!(
            tab.annotations.elements[0].style.stroke,
            Rgba8::new(220, 38, 38, 255)
        );

        // Delete group with single undo step
        assert!(delete_group(&mut tab, &state.ids));
        assert_eq!(tab.annotations.elements.len(), 1);
        assert!(tab.undo_redo.undo(&mut tab.annotations));
        assert_eq!(tab.annotations.elements.len(), 3);
    }
}
