//! OneNote-style Point / Partial Eraser (`Track B` Feature #9).
//!
//! Splits and trims [`SketchKind::Ink`] polylines cleanly at the erased segment instead
//! of deleting the entire stroke, preserving pressure/timestamps/style, dropping tiny
//! dust leftovers (`< 1.0 pt`), falling back to whole-element deletion for non-ink shapes,
//! and pushing **one** `Ctrl+Z` undo snapshot per eraser drag.

use std::cell::RefCell;
use std::rc::Rc;

use kite_core_types::{PageIndex, Point2D};
use kite_sketch::{ElementId, InkSample, SketchDocument, SketchElement, SketchKind};

use crate::sketch_bridge::viewport_px_to_page_pt_2d;
use crate::snappy_ghost::{pane_local_to_canvas_offset, SplitLayoutMode};
use crate::stylus::{PointerPhase, SketchTool};
use crate::workspace::{PaneId, TabId};
use crate::{pane_to_index, AppController, MainWindow};

/// Default eraser block radius in PDF points.
pub const DEFAULT_POINT_ERASER_RADIUS_PT: f32 = 8.0;

/// Minimum surviving arc length (PDF points) for a single-segment sub-stroke.
const MIN_LEFTOVER_LEN_PT: f32 = 1.0;

/// Eraser interaction mode selectable under `Eraser ▾`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum EraserMode {
    /// Existing mode: removes the entire touched element.
    #[default]
    WholeStroke,
    /// OneNote-style mode: splits/trims ink strokes at the erased region.
    Point,
}

/// Runtime state for the Point / Partial Eraser tool stored on `AppController`.
#[derive(Debug, Clone)]
pub struct PointEraserState {
    /// Active eraser mode (`WholeStroke` or `Point`).
    pub mode: EraserMode,
    /// Block eraser half-size / radius in PDF points.
    pub radius_pt: f32,
    /// Whether an eraser drag is currently active.
    pub erasing: bool,
    /// Pane currently displaying the block cursor overlay.
    pub cursor_pane: PaneId,
    /// Hover/drag cursor position in pane-local pixels (`None` when outside canvas).
    pub cursor_px: Option<Point2D>,
    /// Previous drag point in PDF page space for swept anti-tunneling erasure.
    pub last_pt: Option<Point2D>,
    /// Active page index of the active drag.
    pub active_page: Option<PageIndex>,
    /// Pane owning the active drag session so `Up` / `Cancel` always finalize cleanly.
    pub session_pane: Option<PaneId>,
    /// Pre-drag document snapshot pushed once on the first mutation in the drag.
    pub pre_drag_snapshot: Option<(TabId, SketchDocument)>,
    /// Whether any element was modified during the current drag.
    pub mutated: bool,
}

impl Default for PointEraserState {
    fn default() -> Self {
        Self {
            mode: EraserMode::WholeStroke,
            radius_pt: DEFAULT_POINT_ERASER_RADIUS_PT,
            erasing: false,
            cursor_pane: PaneId::Primary,
            cursor_px: None,
            last_pt: None,
            active_page: None,
            session_pane: None,
            pre_drag_snapshot: None,
            mutated: false,
        }
    }
}

impl PointEraserState {
    /// Switches mode from UI index (`0` = Whole-Stroke, `1` = Point).
    pub fn set_mode_from_index(&mut self, idx: i32) {
        self.mode = if idx == 1 {
            EraserMode::Point
        } else {
            EraserMode::WholeStroke
        };
        if self.mode != EraserMode::Point {
            self.cursor_px = None;
        }
    }
}

fn lerp_sample(a: &InkSample, b: &InkSample, t: f32) -> InkSample {
    let clamped = t.clamp(0.0, 1.0);
    let ts_a = f64::from(u32::try_from(a.timestamp_ms).unwrap_or(u32::MAX));
    let ts_b = f64::from(u32::try_from(b.timestamp_ms).unwrap_or(u32::MAX));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "interpolated millisecond timestamp bounded between non-negative u32 values"
    )]
    let timestamp_ms = (ts_a + (ts_b - ts_a) * f64::from(clamped)).round().max(0.0) as u64;
    InkSample {
        point: Point2D {
            x: a.point.x + (b.point.x - a.point.x) * clamped,
            y: a.point.y + (b.point.y - a.point.y) * clamped,
        },
        pressure: a.pressure + (b.pressure - a.pressure) * clamped,
        timestamp_ms,
    }
}

/// Maximum segment length (PDF points) before pre-subdividing for exact edge splitting.
const MAX_SPLIT_SEG_LEN_PT: f32 = 2.0;

/// Absolute endpoint tolerance in PDF points so long segments never lose slivers.
const SPLIT_EPS_PT: f32 = 0.05;

/// Solves parameter interval `[t0, t1] ⊆ [0, 1]` where segment `a -> b` lies inside circle `(c, r)`
/// using `f64` math to eliminate cancellation on long straight segments.
fn segment_circle_inside_interval(
    a: Point2D,
    b: Point2D,
    c: Point2D,
    r: f32,
) -> Option<(f32, f32)> {
    let dx = f64::from(b.x) - f64::from(a.x);
    let dy = f64::from(b.y) - f64::from(a.y);
    let fx = f64::from(a.x) - f64::from(c.x);
    let fy = f64::from(a.y) - f64::from(c.y);
    let aa = dx * dx + dy * dy;
    let r_sq = f64::from(r) * f64::from(r);
    if aa <= 1.0e-12 {
        return if fx * fx + fy * fy <= r_sq {
            Some((0.0, 1.0))
        } else {
            None
        };
    }
    let bb = 2.0 * (fx * dx + fy * dy);
    let cc = fx * fx + fy * fy - r_sq;
    let disc = bb * bb - 4.0 * aa * cc;
    if disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let raw_t0 = (-bb - sqrt_d) / (2.0 * aa);
    let raw_t1 = (-bb + sqrt_d) / (2.0 * aa);
    if raw_t1 < 0.0 || raw_t0 > 1.0 {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "t0/t1 are explicitly clamped to [0.0, 1.0] before casting to f32"
    )]
    let t0 = raw_t0.clamp(0.0, 1.0) as f32;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "t0/t1 are explicitly clamped to [0.0, 1.0] before casting to f32"
    )]
    let t1 = raw_t1.clamp(0.0, 1.0) as f32;
    if t0 <= t1 {
        Some((t0, t1))
    } else {
        None
    }
}

/// Pre-subdivides long straight ink segments so Catmull-Rom smoothing stays tight right
/// up to the erased circle edge instead of distorting/deleting oversized chunks.
fn subdivide_long_segments(samples: &[InkSample]) -> Vec<InkSample> {
    let mut out = Vec::with_capacity(samples.len());
    let Some(first) = samples.first() else {
        return out;
    };
    out.push(*first);
    for pair in samples.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        let len = (b.point.x - a.point.x).hypot(b.point.y - a.point.y);
        if len > MAX_SPLIT_SEG_LEN_PT {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "steps is explicitly clamped to 2.0..=256.0"
            )]
            let steps = (len / MAX_SPLIT_SEG_LEN_PT).ceil().clamp(2.0, 256.0) as u32;
            for i in 1..steps {
                let t = f32::from(u16::try_from(i).unwrap_or(1))
                    / f32::from(u16::try_from(steps).unwrap_or(1));
                out.push(lerp_sample(a, b, t));
            }
        }
        out.push(*b);
    }
    out
}

fn polyline_arc_len(samples: &[InkSample]) -> f32 {
    samples
        .windows(2)
        .map(|w| (w[1].point.x - w[0].point.x).hypot(w[1].point.y - w[0].point.y))
        .sum()
}

/// Splits an ink polyline against eraser circle `(center, radius_pt)`, returning surviving
/// sub-strokes (`None` if untouched so caller avoids allocations/churn).
#[must_use]
pub fn split_ink_by_circle(
    samples: &[InkSample],
    center: Point2D,
    radius_pt: f32,
) -> Option<Vec<Vec<InkSample>>> {
    if samples.is_empty() {
        return Some(Vec::new());
    }
    if samples.len() == 1 {
        let p = samples[0].point;
        let dist_sq = (p.x - center.x).powi(2) + (p.y - center.y).powi(2);
        return if dist_sq <= radius_pt * radius_pt {
            Some(Vec::new())
        } else {
            None
        };
    }

    // Fast-path: check raw segments first so untouched strokes incur zero allocations.
    let any_hit = samples.windows(2).any(|p| {
        segment_circle_inside_interval(p[0].point, p[1].point, center, radius_pt).is_some()
    });
    if !any_hit {
        return None;
    }

    let dense = subdivide_long_segments(samples);
    let mut pieces: Vec<Vec<InkSample>> = Vec::new();
    let mut current: Vec<InkSample> = Vec::new();

    for pair in dense.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        let Some((t0, t1)) = segment_circle_inside_interval(a.point, b.point, center, radius_pt)
        else {
            if current.is_empty() {
                current.push(*a);
            }
            current.push(*b);
            continue;
        };

        let seg_len = (b.point.x - a.point.x)
            .hypot(b.point.y - a.point.y)
            .max(1.0e-3);
        let eps = (SPLIT_EPS_PT / seg_len).min(0.25);

        if t0 > eps {
            if current.is_empty() {
                current.push(*a);
            }
            current.push(lerp_sample(a, b, t0));
        }
        if !current.is_empty() {
            pieces.push(std::mem::take(&mut current));
        }
        if t1 < 1.0 - eps {
            current.push(lerp_sample(a, b, t1));
            current.push(*b);
        }
    }
    if !current.is_empty() {
        pieces.push(current);
    }

    let cleaned: Vec<Vec<InkSample>> = pieces
        .into_iter()
        .filter(|p| p.len() >= 2 && polyline_arc_len(p) >= MIN_LEFTOVER_LEN_PT)
        .collect();
    Some(cleaned)
}

/// Applies one circular erase stamp at `center` on `page_index`, splitting ink strokes in
/// place (preserving z-order) and deleting non-ink shapes that intersect `center`.
pub fn apply_point_erase_stamp(
    doc: &mut SketchDocument,
    page_index: PageIndex,
    center: Point2D,
    radius_pt: f32,
    next_element_id: &mut ElementId,
) -> bool {
    let mut any_changed = false;
    let mut out: Vec<SketchElement> = Vec::with_capacity(doc.elements.len());

    for elem in doc.elements.drain(..) {
        if elem.page_index != page_index {
            out.push(elem);
            continue;
        }
        match elem.kind {
            SketchKind::Ink { ref samples } => {
                if let Some(pieces) = split_ink_by_circle(samples, center, radius_pt) {
                    any_changed = true;
                    for (k, piece) in pieces.into_iter().enumerate() {
                        let (id, seed) = if k == 0 {
                            (elem.id, elem.seed)
                        } else {
                            let new_id = *next_element_id;
                            *next_element_id = next_element_id.saturating_add(1);
                            (
                                new_id,
                                elem.seed.wrapping_add(u64::try_from(k).unwrap_or(1)),
                            )
                        };
                        out.push(SketchElement {
                            id,
                            page_index: elem.page_index,
                            seed,
                            kind: SketchKind::Ink { samples: piece },
                            style: elem.style.clone(),
                        });
                    }
                } else {
                    out.push(elem);
                }
            }
            _ => {
                if kite_sketch::geometry::hit_test_element(&elem, center, radius_pt) {
                    any_changed = true;
                } else {
                    out.push(elem);
                }
            }
        }
    }

    doc.elements = out;
    any_changed
}

/// Sweeps erasure from `a` to `b` in small sub-steps so fast drags never tunnel through ink.
pub fn apply_point_erase_sweep(
    doc: &mut SketchDocument,
    page_index: PageIndex,
    a: Point2D,
    b: Point2D,
    radius_pt: f32,
    next_element_id: &mut ElementId,
) -> bool {
    let dist = (b.x - a.x).hypot(b.y - a.y);
    let step = (radius_pt * 0.5).max(2.0);
    let steps = (dist / step).ceil().clamp(1.0, 256.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "steps is clamped to 1.0..=256.0 before rounding to u32"
    )]
    let steps_u32 = (steps.round() as u32).max(1);
    let mut changed = false;
    for i in 1..=steps_u32 {
        let t = f32::from(u16::try_from(i).unwrap_or(1))
            / f32::from(u16::try_from(steps_u32).unwrap_or(1));
        let pt = Point2D {
            x: a.x + (b.x - a.x) * t,
            y: a.y + (b.y - a.y) * t,
        };
        if apply_point_erase_stamp(doc, page_index, pt, radius_pt, next_element_id) {
            changed = true;
        }
    }
    changed
}

/// Syncs `Eraser ▾` mode and the floating rectangular block cursor overlay to Slint.
pub(crate) fn sync_ui_props(ctrl: &AppController, window: &MainWindow) {
    let mode_idx = i32::from(ctrl.point_eraser.mode == EraserMode::Point);
    if window.get_eraser_mode() != mode_idx {
        window.set_eraser_mode(mode_idx);
    }

    let show_cursor = ctrl.stylus.active_tool == SketchTool::Eraser
        && ctrl.point_eraser.mode == EraserMode::Point
        && ctrl.point_eraser.cursor_px.is_some();
    if !show_cursor {
        if window.get_eraser_cursor_visible() {
            window.set_eraser_cursor_visible(false);
        }
        return;
    }

    let Some(cpx) = ctrl.point_eraser.cursor_px else {
        return;
    };
    let pane = ctrl.point_eraser.cursor_pane;
    let pane_idx = pane_to_index(pane);
    let scale = ctrl
        .workspace
        .tab_for_pane(pane)
        .and_then(|t| {
            viewport_px_to_page_pt_2d(
                &ctrl.pane_layouts[pane_idx],
                t.scroll_x_px,
                t.scroll_y_px,
                t.rotation_steps_cw,
                cpx.x,
                cpx.y,
            )
        })
        .map(|(pg, _)| pg)
        .or(ctrl.point_eraser.active_page)
        .and_then(|pg| {
            ctrl.pane_layouts[pane_idx]
                .iter()
                .find(|l| l.page_index == pg)
        })
        .or_else(|| ctrl.pane_layouts[pane_idx].first())
        .map_or(1.0, |l| l.scale_px_per_pt.max(0.25));
    let size_px = (ctrl.point_eraser.radius_pt * 2.0 * scale).clamp(8.0, 96.0);
    let split_mode = if ctrl.workspace.split.enabled {
        SplitLayoutMode::Split
    } else {
        SplitLayoutMode::Single
    };
    let (ox, oy) = pane_local_to_canvas_offset(
        split_mode,
        ctrl.workspace.split.orientation,
        pane,
        ctrl.pane_viewports[0],
    );
    window.set_eraser_cursor_x(cpx.x + ox - size_px * 0.5);
    window.set_eraser_cursor_y(cpx.y + oy - size_px * 0.5);
    window.set_eraser_cursor_size(size_px);
    window.set_eraser_cursor_visible(true);
}

/// Wires `Eraser ▾` mode selection callback.
pub(crate) fn wire_callbacks(
    window: &MainWindow,
    controller: &Rc<RefCell<AppController>>,
    weak_win: &slint::Weak<MainWindow>,
) {
    let (ctrl_rc, weak) = (Rc::clone(controller), weak_win.clone());
    window.on_set_eraser_mode(move |idx| {
        {
            let mut ctrl = ctrl_rc.borrow_mut();
            crate::transform::cancel_active(&mut ctrl);
            finalize_active_session(&mut ctrl);
            ctrl.point_eraser.set_mode_from_index(idx);
            ctrl.lasso_mode = crate::LassoMode::None;
            ctrl.stylus.set_active_tool(SketchTool::Eraser);
        }
        crate::sync_weak_ui(&ctrl_rc, &weak);
    });
}

fn finalize_active_session(ctrl: &mut AppController) {
    if !ctrl.point_eraser.erasing {
        return;
    }
    ctrl.point_eraser.erasing = false;
    ctrl.point_eraser.last_pt = None;
    ctrl.point_eraser.active_page = None;
    let session_pane = ctrl.point_eraser.session_pane.take();
    let mutated = ctrl.point_eraser.mutated;
    ctrl.point_eraser.mutated = false;
    if let (Some(pane), Some((snap_tab_id, snapshot))) =
        (session_pane, ctrl.point_eraser.pre_drag_snapshot.take())
    {
        if mutated {
            if let Some(tab) = ctrl.workspace.tab_for_pane_mut(pane) {
                if tab.tab_id == snap_tab_id {
                    tab.undo_redo.push_snapshot(&snapshot);
                    tab.dirty = true;
                }
            }
        }
    } else {
        ctrl.point_eraser.pre_drag_snapshot = None;
    }
}

/// Clears any active point-eraser drag (finalizing undo if mutated) and hides the cursor overlay.
pub(crate) fn clear_session_and_cursor(ctrl: &mut AppController) {
    finalize_active_session(ctrl);
    ctrl.point_eraser.cursor_px = None;
}

/// Hides the floating cursor when the pointer leaves the canvas (unless actively dragging).
pub(crate) fn clear_cursor_on_exit(ctrl: &mut AppController) {
    if !ctrl.point_eraser.erasing {
        ctrl.point_eraser.cursor_px = None;
    }
}

/// Computes the exact effective erase radius in PDF points matching the rendered cursor diameter.
#[must_use]
pub fn effective_radius_pt_for_scale(base_radius_pt: f32, scale_px_per_pt: f32) -> f32 {
    let scale = scale_px_per_pt.max(0.25);
    let diameter_px = (base_radius_pt * 2.0 * scale).clamp(8.0, 96.0);
    diameter_px / (2.0 * scale)
}

/// Updates the hovering rectangular block cursor inside `handle_slint_pointer_move`.
pub(crate) fn update_hover_cursor(
    ctrl: &mut AppController,
    pane: PaneId,
    x_px: f32,
    y_px: f32,
) -> bool {
    if ctrl.stylus.active_tool == SketchTool::Eraser && ctrl.point_eraser.mode == EraserMode::Point
    {
        ctrl.point_eraser.cursor_pane = pane;
        ctrl.point_eraser.cursor_px = Some(Point2D { x: x_px, y: y_px });
        true
    } else {
        false
    }
}

/// Handles pointer `Down` / `Up` / `Cancel` when Point Eraser mode is active.
pub(crate) fn handle_pointer_event(
    ctrl: &mut AppController,
    pane: PaneId,
    phase: PointerPhase,
    x_px: f32,
    y_px: f32,
) -> bool {
    match phase {
        PointerPhase::Down => {
            if ctrl.stylus.active_tool != SketchTool::Eraser
                || ctrl.point_eraser.mode != EraserMode::Point
            {
                return false;
            }
            let pane_idx = pane_to_index(pane);
            let Some((tab_id, scroll_x, scroll_y, rot)) = ctrl
                .workspace
                .tab_for_pane(pane)
                .map(|t| (t.tab_id, t.scroll_x_px, t.scroll_y_px, t.rotation_steps_cw))
            else {
                return false;
            };
            ctrl.point_eraser.cursor_pane = pane;
            ctrl.point_eraser.cursor_px = Some(Point2D { x: x_px, y: y_px });
            let Some((pg_idx, pt)) = viewport_px_to_page_pt_2d(
                &ctrl.pane_layouts[pane_idx],
                scroll_x,
                scroll_y,
                rot,
                x_px,
                y_px,
            ) else {
                return true;
            };
            let scale = ctrl.pane_layouts[pane_idx]
                .iter()
                .find(|l| l.page_index == pg_idx)
                .map_or(1.0, |l| l.scale_px_per_pt.max(0.25));
            let radius = effective_radius_pt_for_scale(ctrl.point_eraser.radius_pt, scale);
            let snapshot = ctrl
                .workspace
                .tab_for_pane(pane)
                .map(|t| (tab_id, t.annotations.clone()));
            ctrl.point_eraser.erasing = true;
            ctrl.point_eraser.active_page = Some(pg_idx);
            ctrl.point_eraser.session_pane = Some(pane);
            ctrl.point_eraser.last_pt = Some(pt);
            ctrl.point_eraser.pre_drag_snapshot = snapshot;
            ctrl.point_eraser.mutated = false;

            let mut next_id = ctrl.next_element_id;
            let changed = ctrl.workspace.tab_for_pane_mut(pane).is_some_and(|tab| {
                apply_point_erase_stamp(&mut tab.annotations, pg_idx, pt, radius, &mut next_id)
            });
            ctrl.next_element_id = next_id;
            if changed {
                ctrl.point_eraser.mutated = true;
            }
            true
        }
        PointerPhase::Up => {
            if !ctrl.point_eraser.erasing {
                return false;
            }
            finalize_active_session(ctrl);
            if matches!(
                ctrl.last_pointer_kind,
                crate::stylus::PointerKind::Touch | crate::stylus::PointerKind::PenEraser
            ) {
                ctrl.point_eraser.cursor_px = None;
            }
            true
        }
        PointerPhase::Cancel => {
            if !ctrl.point_eraser.erasing {
                ctrl.point_eraser.cursor_px = None;
                return false;
            }
            ctrl.point_eraser.erasing = false;
            ctrl.point_eraser.last_pt = None;
            ctrl.point_eraser.active_page = None;
            ctrl.point_eraser.cursor_px = None;
            let session_pane = ctrl.point_eraser.session_pane.take();
            ctrl.point_eraser.mutated = false;
            if let (Some(target_pane), Some((snap_tab_id, snapshot))) =
                (session_pane, ctrl.point_eraser.pre_drag_snapshot.take())
            {
                if let Some(tab) = ctrl.workspace.tab_for_pane_mut(target_pane) {
                    if tab.tab_id == snap_tab_id {
                        tab.annotations = snapshot;
                    }
                }
            } else {
                ctrl.point_eraser.pre_drag_snapshot = None;
            }
            true
        }
        PointerPhase::Move | PointerPhase::Hover => false,
    }
}

/// Forwards a pressed pointer-move drag when Point Eraser mode is actively erasing.
pub(crate) fn handle_move_if_active(
    ctrl: &mut AppController,
    pane: PaneId,
    x_px: f32,
    y_px: f32,
) -> bool {
    if !ctrl.point_eraser.erasing
        || ctrl.stylus.active_tool != SketchTool::Eraser
        || ctrl.point_eraser.mode != EraserMode::Point
    {
        return false;
    }
    ctrl.point_eraser.cursor_pane = pane;
    ctrl.point_eraser.cursor_px = Some(Point2D { x: x_px, y: y_px });
    let pane_idx = pane_to_index(pane);
    let Some(pg_idx) = ctrl.point_eraser.active_page else {
        return true;
    };
    let Some(prev_pt) = ctrl.point_eraser.last_pt else {
        return true;
    };
    let Some((scroll_x, scroll_y, rot)) = ctrl
        .workspace
        .tab_for_pane(pane)
        .map(|t| (t.scroll_x_px, t.scroll_y_px, t.rotation_steps_cw))
    else {
        return true;
    };
    let Some((_, pt)) = viewport_px_to_page_pt_2d(
        &ctrl.pane_layouts[pane_idx],
        scroll_x,
        scroll_y,
        rot,
        x_px,
        y_px,
    ) else {
        return true;
    };
    let scale = ctrl.pane_layouts[pane_idx]
        .iter()
        .find(|l| l.page_index == pg_idx)
        .map_or(1.0, |l| l.scale_px_per_pt.max(0.25));
    let radius = effective_radius_pt_for_scale(ctrl.point_eraser.radius_pt, scale);
    let mut next_id = ctrl.next_element_id;
    let changed = ctrl.workspace.tab_for_pane_mut(pane).is_some_and(|tab| {
        apply_point_erase_sweep(
            &mut tab.annotations,
            pg_idx,
            prev_pt,
            pt,
            radius,
            &mut next_id,
        )
    });
    ctrl.next_element_id = next_id;
    if changed {
        ctrl.point_eraser.mutated = true;
    }
    ctrl.point_eraser.last_pt = Some(pt);
    true
}

#[cfg(test)]
mod tests {
    use kite_sketch::SketchStyle;

    use super::*;

    fn line_ink(id: u64, x0: f32, y: f32, x1: f32) -> SketchElement {
        SketchElement {
            id,
            page_index: 0,
            seed: 42,
            kind: SketchKind::Ink {
                samples: vec![
                    InkSample {
                        point: Point2D { x: x0, y },
                        pressure: 0.4,
                        timestamp_ms: 0,
                    },
                    InkSample {
                        point: Point2D { x: x1, y },
                        pressure: 0.8,
                        timestamp_ms: 100,
                    },
                ],
            },
            style: SketchStyle::default(),
        }
    }

    #[test]
    fn center_cut_splits_stroke_into_two_preserving_pressure_and_timestamps() {
        let mut doc = SketchDocument::new();
        doc.add_element(line_ink(10, 0.0, 50.0, 100.0));
        let mut next_id = 200;

        assert!(apply_point_erase_stamp(
            &mut doc,
            0,
            Point2D { x: 50.0, y: 50.0 },
            10.0,
            &mut next_id
        ));
        assert_eq!(doc.elements.len(), 2);
        assert_eq!(doc.elements[0].id, 10);
        assert_eq!(doc.elements[1].id, 200);

        if let SketchKind::Ink { ref samples } = doc.elements[0].kind {
            assert!((samples.last().unwrap().point.x - 40.0).abs() < 0.05);
            assert!(samples.last().unwrap().timestamp_ms > 0);
        } else {
            panic!("expected ink piece 0");
        }
        if let SketchKind::Ink { ref samples } = doc.elements[1].kind {
            assert!((samples[0].point.x - 60.0).abs() < 0.05);
            assert!(samples[0].pressure > 0.5);
        } else {
            panic!("expected ink piece 1");
        }
    }

    #[test]
    fn end_trim_keeps_single_id_and_full_cover_deletes_stroke() {
        let mut doc = SketchDocument::new();
        doc.add_element(line_ink(1, 0.0, 50.0, 40.0));
        let mut next_id = 50;
        assert!(apply_point_erase_stamp(
            &mut doc,
            0,
            Point2D { x: 38.0, y: 50.0 },
            10.0,
            &mut next_id
        ));
        assert_eq!(doc.elements.len(), 1);
        assert_eq!(doc.elements[0].id, 1);

        // Full cover removes the remaining piece cleanly.
        assert!(apply_point_erase_stamp(
            &mut doc,
            0,
            Point2D { x: 14.0, y: 50.0 },
            30.0,
            &mut next_id
        ));
        assert_eq!(doc.elements.len(), 0);
    }

    #[test]
    fn fast_sweep_splits_vertical_stroke_without_tunneling() {
        let mut doc = SketchDocument::new();
        doc.add_element(SketchElement {
            id: 7,
            page_index: 0,
            seed: 7,
            kind: SketchKind::Ink {
                samples: vec![
                    InkSample {
                        point: Point2D { x: 50.0, y: 0.0 },
                        pressure: 0.8,
                        timestamp_ms: 0,
                    },
                    InkSample {
                        point: Point2D { x: 50.0, y: 100.0 },
                        pressure: 0.8,
                        timestamp_ms: 50,
                    },
                ],
            },
            style: SketchStyle::default(),
        });
        let mut next_id = 99;
        assert!(apply_point_erase_sweep(
            &mut doc,
            0,
            Point2D { x: 0.0, y: 50.0 },
            Point2D { x: 100.0, y: 50.0 },
            8.0,
            &mut next_id
        ));
        assert_eq!(doc.elements.len(), 2);
    }

    #[test]
    fn long_straight_segment_bites_exact_circle_edge_and_matches_zoom_radius() {
        let mut doc = SketchDocument::new();
        doc.add_element(line_ink(20, 0.0, 50.0, 400.0));
        let mut next_id = 100;
        assert!(apply_point_erase_stamp(
            &mut doc,
            0,
            Point2D { x: 200.0, y: 50.0 },
            8.0,
            &mut next_id
        ));
        assert_eq!(doc.elements.len(), 2);
        if let SketchKind::Ink { samples } = &doc.elements[0].kind {
            let max_x = samples.iter().map(|s| s.point.x).fold(f32::MIN, f32::max);
            assert!(
                (max_x - 192.0).abs() < 0.25,
                "left edge must stop cleanly at 192.0, got {max_x}"
            );
            assert!(
                samples.len() > 4,
                "long straight segment must be subdivided for crisp Catmull-Rom cut"
            );
        } else {
            panic!("expected ink left piece");
        }
        if let SketchKind::Ink { samples } = &doc.elements[1].kind {
            let min_x = samples.iter().map(|s| s.point.x).fold(f32::MAX, f32::min);
            assert!(
                (min_x - 208.0).abs() < 0.25,
                "right edge must start cleanly at 208.0, got {min_x}"
            );
        } else {
            panic!("expected ink right piece");
        }
        // High-zoom parity: at scale 3.5, 16pt diameter = 56px <= 96px cap -> exact 8.0pt radius.
        assert!((effective_radius_pt_for_scale(8.0, 3.5) - 8.0).abs() < 1e-3);
        // Very high zoom clamped to 96px keeps effective radius == 96 / (2 * scale).
        assert!((effective_radius_pt_for_scale(8.0, 10.0) - 4.8).abs() < 1e-3);
    }

    #[test]
    fn grazing_long_segment_keeps_surviving_endpoint_sliver() {
        let mut doc = SketchDocument::new();
        doc.add_element(line_ink(21, 0.0, 50.0, 500.0));
        let mut next_id = 120;
        assert!(apply_point_erase_stamp(
            &mut doc,
            0,
            Point2D { x: 0.0, y: 50.0 },
            8.0,
            &mut next_id
        ));
        assert_eq!(doc.elements.len(), 1);
        if let SketchKind::Ink { samples } = &doc.elements[0].kind {
            let min_x = samples.iter().map(|s| s.point.x).fold(f32::MAX, f32::min);
            let max_x = samples.iter().map(|s| s.point.x).fold(f32::MIN, f32::max);
            assert!((min_x - 8.0).abs() < 0.25);
            assert!((max_x - 500.0).abs() < 0.25);
        } else {
            panic!("expected surviving ink");
        }
    }
}
