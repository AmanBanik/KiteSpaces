//! `M6.5-D` Snappy v2 (`32x32` INT8 2D-CNN) background engine loader, `800 ms`
//! hand-resting dwell clusterer, non-blocking inline ghost suggestion state, and
//! undo-safe candidate acceptance.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use kite_core_types::{PageIndex, PageRectPt};
use kite_ml::{
    should_suppress_live_cluster, Snappy2dCalibration, Snappy2dCandidate, Snappy2dEngine,
};
use kite_sketch::{ElementId, SketchElement, SketchFontFamily, SketchKind, SketchStyle};
use serde::Deserialize;
use slint::{SharedString, Timer, TimerMode};

use crate::compositor::PageLayoutRect;
use crate::stylus::PointerKind;
use crate::workspace::{PaneId, TabDocument, TabId};
use crate::{pane_to_index, AppController, MainWindow};

/// Calm desktop mouse/trackpad hand-resting dwell delay before evaluating a stroke cluster.
pub const SNAPPY_DWELL_MOUSE_MS: u64 = 1_250;

/// Faster stylus/touch hand-resting dwell delay for pen/tablet writing.
pub const SNAPPY_DWELL_PEN_MS: u64 = 750;

/// Default fallback dwell delay (non-touch mouse/trackpad profile).
pub const SNAPPY_DWELL_MS: u64 = SNAPPY_DWELL_MOUSE_MS;

/// Set asynchronously post-bootstrap via Windows `GetSystemMetrics(SM_DIGITIZER)`.
static HAS_HARDWARE_DIGITIZER: AtomicBool = AtomicBool::new(false);
static DIGITIZER_PROBED: OnceLock<()> = OnceLock::new();

/// Hardware pen digitizer detection state reported asynchronously post-bootstrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DigitizerPresence {
    /// No integrated or external pen digitizer reported.
    Absent,
    /// Pen digitizer reported ready by the OS.
    Present,
}

/// Split-view layout mode used for pane-to-canvas coordinate translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SplitLayoutMode {
    /// Single full-canvas pane (no `SplitPaneHeader`).
    Single,
    /// Dual-pane Split View (`28px` header + `5px` divider).
    Split,
}

/// Computes the per-stroke dwell timeout strictly from input modality.
#[must_use]
pub const fn dwell_ms_for_pointer(kind: PointerKind, _digitizer: DigitizerPresence) -> u64 {
    match kind {
        PointerKind::PenNib | PointerKind::Touch => SNAPPY_DWELL_PEN_MS,
        PointerKind::Mouse | PointerKind::PenBarrel | PointerKind::PenEraser => {
            SNAPPY_DWELL_MOUSE_MS
        }
    }
}

/// Returns whether a hardware pen digitizer was detected asynchronously post-bootstrap.
#[must_use]
pub fn has_hardware_digitizer() -> DigitizerPresence {
    if HAS_HARDWARE_DIGITIZER.load(Ordering::Relaxed) {
        DigitizerPresence::Present
    } else {
        DigitizerPresence::Absent
    }
}

/// Runs a zero-startup-impact post-bootstrap async check for pen digitizer hardware.
pub fn probe_digitizer_async() {
    if DIGITIZER_PROBED.get().is_some() {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("digitizer-probe".to_owned())
        .spawn(|| {
            let () = DIGITIZER_PROBED.get_or_init(|| {
                let detected = probe_digitizer_os();
                HAS_HARDWARE_DIGITIZER.store(detected, Ordering::Relaxed);
            });
        });
}

#[cfg(target_os = "windows")]
fn probe_digitizer_os() -> bool {
    const SM_DIGITIZER: i32 = 94;
    const NID_INTEGRATED_PEN: i32 = 0x04;
    const NID_EXTERNAL_PEN: i32 = 0x08;
    const NID_READY: i32 = 0x80;
    // SAFETY: GetSystemMetrics(SM_DIGITIZER) is a thread-safe Win32 query taking a plain i32.
    unsafe extern "system" {
        fn GetSystemMetrics(n_index: i32) -> i32;
    }
    // SAFETY: Passing constant SM_DIGITIZER index to standard user32 GetSystemMetrics.
    let flags = unsafe { GetSystemMetrics(SM_DIGITIZER) };
    (flags & NID_READY) != 0 && (flags & (NID_INTEGRATED_PEN | NID_EXTERNAL_PEN)) != 0
}

#[cfg(not(target_os = "windows"))]
fn probe_digitizer_os() -> bool {
    false
}

/// Minimum probability required before displaying a secondary alternative candidate slot.
pub const ALT_CANDIDATE_MIN_PROB: f32 = 0.08;

/// Embedded `47.4 KB` INT8 `32x32` DS-CNN model (zero external path fragility in production).
const EMBEDDED_SNAPPY_2D_ONNX: &[u8] = include_bytes!("../../../assets/models/snappy_2d_int8.onnx");
const EMBEDDED_SNAPPY_2D_CLASSES: &str =
    include_str!("../../../assets/models/snappy_2d_classes.json");
const EMBEDDED_SNAPPY_2D_META: &str = include_str!("../../../assets/models/snappy_2d_meta.json");

#[derive(Deserialize)]
struct EmbeddedMeta {
    temperature: f32,
    reject_index: usize,
    min_prob: f32,
    min_margin: f32,
}

static SNAPPY_2D_SLOT: OnceLock<Result<Mutex<Snappy2dEngine>, String>> = OnceLock::new();

fn build_embedded_engine() -> Result<Mutex<Snappy2dEngine>, String> {
    let meta: EmbeddedMeta =
        serde_json::from_str(EMBEDDED_SNAPPY_2D_META).map_err(|e| format!("meta json: {e}"))?;
    let cal = Snappy2dCalibration {
        temperature: meta.temperature,
        reject_index: meta.reject_index,
        min_prob: meta.min_prob,
        min_margin: meta.min_margin,
    };
    let engine =
        Snappy2dEngine::from_bytes(EMBEDDED_SNAPPY_2D_ONNX, EMBEDDED_SNAPPY_2D_CLASSES, cal)
            .map_err(|e| format!("snappy 2d init: {e}"))?;
    Ok(Mutex::new(engine))
}

/// Spawns lazy background initialization of the `tract-onnx` `Snappy2dEngine` so the
/// Slint UI thread never stalls on first Snappy use or startup.
pub fn warm_snappy_2d_async() {
    if SNAPPY_2D_SLOT.get().is_some() {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("snappy-2d-init".to_owned())
        .spawn(|| {
            let _ = SNAPPY_2D_SLOT.get_or_init(build_embedded_engine);
        });
}

/// Executes `f` against the lazily initialized `Snappy2dEngine` (returns `None` while
/// still warming up on a background thread so UI input never blocks).
pub fn try_with_snappy_2d<R>(f: impl FnOnce(&mut Snappy2dEngine) -> R) -> Option<R> {
    let slot = SNAPPY_2D_SLOT.get()?;
    let mutex = slot.as_ref().ok()?;
    let mut guard = mutex.try_lock().ok()?;
    Some(f(&mut guard))
}

/// Synchronously runs `f` against the embedded `Snappy2dEngine` (used by explicit
/// `S-Box` / Beautify clicks and unit tests where waiting ~12 ms is acceptable).
///
/// # Errors
/// Returns an error string if embedded model initialization fails or the engine mutex is poisoned.
pub fn with_snappy_2d_blocking<R>(f: impl FnOnce(&mut Snappy2dEngine) -> R) -> Result<R, String> {
    let slot = SNAPPY_2D_SLOT.get_or_init(build_embedded_engine);
    let mutex = slot.as_ref().map_err(Clone::clone)?;
    let mut guard = mutex
        .lock()
        .map_err(|_| "snappy 2d engine lock poisoned".to_owned())?;
    Ok(f(&mut guard))
}

/// Single stroke entry tracked inside [`GhostDwellTracker`].
#[derive(Debug, Clone)]
pub struct PendingDwellStroke {
    /// Element ID in `tab.annotations`.
    pub element_id: ElementId,
    /// Polyline points in PDF page points.
    pub points: Vec<(f32, f32)>,
    /// Tight PDF-point bounding box.
    pub bounds: PageRectPt,
    /// Monotonic commit time for temporal separation between symbols (`α` vs `m`).
    pub committed_at: Instant,
}

/// Accumulates consecutive pen-up strokes within `1.5x` median stroke height during
/// the `800 ms` hand-resting dwell window.
#[derive(Debug, Clone)]
pub struct GhostDwellTracker {
    /// Target split pane.
    pub pane: PaneId,
    /// Target tab ID.
    pub tab_id: TabId,
    /// Target page index.
    pub page_index: PageIndex,
    /// Pending strokes belonging to the active cluster.
    pub strokes: Vec<PendingDwellStroke>,
}

impl Default for GhostDwellTracker {
    fn default() -> Self {
        Self {
            pane: PaneId::Primary,
            tab_id: 0,
            page_index: 0,
            strokes: Vec::new(),
        }
    }
}

impl GhostDwellTracker {
    /// Clears all buffered dwell strokes.
    pub fn clear(&mut self) {
        self.strokes.clear();
    }

    /// Appends a committed ink stroke; resets the cluster if it belongs to a different
    /// pane/tab/page or sits farther than the active dwell/spatial clustering window.
    pub fn push_stroke(
        &mut self,
        pane: PaneId,
        tab_id: TabId,
        page_index: PageIndex,
        element_id: ElementId,
        points: Vec<(f32, f32)>,
        bounds: PageRectPt,
    ) {
        self.push_stroke_at(
            pane,
            tab_id,
            page_index,
            element_id,
            points,
            bounds,
            SNAPPY_DWELL_MOUSE_MS,
            Instant::now(),
        );
    }

    /// Deterministic clock/dwell variant of [`Self::push_stroke`] used by both live
    /// adaptive dwell (`SNAPPY_DWELL_MOUSE_MS` / `SNAPPY_DWELL_PEN_MS`) and unit tests.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors stroke payload plus explicit dwell_ms and monotonic clock"
    )]
    pub fn push_stroke_at(
        &mut self,
        pane: PaneId,
        tab_id: TabId,
        page_index: PageIndex,
        element_id: ElementId,
        points: Vec<(f32, f32)>,
        bounds: PageRectPt,
        dwell_ms: u64,
        now: Instant,
    ) {
        let same_target = !self.strokes.is_empty()
            && self.pane == pane
            && self.tab_id == tab_id
            && self.page_index == page_index;
        let cand_w = (bounds.right - bounds.left).max(1.0);
        let cand_h = (bounds.bottom - bounds.top).max(1.0);
        let stacked_flat = same_target
            && cand_h <= 0.45 * cand_w
            && self.strokes.iter().all(|s| {
                let sw = (s.bounds.right - s.bounds.left).max(1.0);
                let sh = (s.bounds.bottom - s.bounds.top).max(1.0);
                sh <= 0.45 * sw
            });
        let overlaps = same_target && self.overlaps_any_stroke(bounds);
        let max_gap_ms = if stacked_flat || overlaps {
            dwell_ms.saturating_add(400)
        } else {
            900
        };
        let temporal_ok = self.strokes.last().is_some_and(|prev| {
            now.saturating_duration_since(prev.committed_at) <= Duration::from_millis(max_gap_ms)
        });

        if !same_target
            || (!temporal_ok && !self.overlaps_any_stroke(bounds))
            || !self.is_within_cluster(bounds)
        {
            self.strokes.clear();
            self.pane = pane;
            self.tab_id = tab_id;
            self.page_index = page_index;
        }
        self.strokes.push(PendingDwellStroke {
            element_id,
            points,
            bounds,
            committed_at: now,
        });
    }

    fn overlaps_any_stroke(&self, candidate: PageRectPt) -> bool {
        self.strokes.iter().any(|s| {
            let ox =
                (candidate.right.min(s.bounds.right) - candidate.left.max(s.bounds.left)).max(0.0);
            let oy =
                (candidate.bottom.min(s.bounds.bottom) - candidate.top.max(s.bounds.top)).max(0.0);
            ox > 0.0 && oy > 0.0
        })
    }

    fn is_within_cluster(&self, candidate: PageRectPt) -> bool {
        let mut spans: Vec<f32> = self
            .strokes
            .iter()
            .map(|s| {
                (s.bounds.bottom - s.bounds.top)
                    .max(s.bounds.right - s.bounds.left)
                    .max(1.0)
            })
            .collect();
        spans.push(
            (candidate.bottom - candidate.top)
                .max(candidate.right - candidate.left)
                .max(1.0),
        );
        spans.sort_by(f32::total_cmp);
        let ref_span = spans[spans.len() / 2].clamp(18.0, 96.0);

        let mut cluster = self.strokes[0].bounds;
        for s in self.strokes.iter().skip(1) {
            cluster = union_rect(cluster, s.bounds);
        }
        let overlap_x =
            (candidate.right.min(cluster.right) - candidate.left.max(cluster.left)).max(0.0);
        let overlap_y =
            (candidate.bottom.min(cluster.bottom) - candidate.top.max(cluster.top)).max(0.0);
        let cw = (candidate.right - candidate.left).max(1.0);
        let ch = (candidate.bottom - candidate.top).max(1.0);
        let clw = (cluster.right - cluster.left).max(1.0);
        let clh = (cluster.bottom - cluster.top).max(1.0);
        let min_w = cw.min(clw);
        let gap_x =
            (candidate.left.max(cluster.left) - candidate.right.min(cluster.right)).max(0.0);
        let gap_y =
            (candidate.top.max(cluster.top) - candidate.bottom.min(cluster.bottom)).max(0.0);

        // 1. Touching / intersecting strokes (`π`, `τ`, `≠`, `+`, `×`, `θ`, `φ`)
        //    Ignore narrow side-by-side grazing so tightly written `α` + `m` never chain.
        let both_tall = ch > cw * 0.7 && clh > clw * 0.7;
        let min_h = ch.min(clh);
        let corner_graze = both_tall
            && (overlap_x <= 0.10 * min_w
                || (overlap_x <= 0.20 * min_w && overlap_y <= 0.25 * min_h));
        if overlap_x > 0.0 && overlap_y > 0.0 && !corner_graze {
            return true;
        }
        if gap_x <= 0.03 * ref_span && gap_y <= 0.08 * ref_span && !both_tall {
            return true;
        }
        // 2. Vertically stacked with shared horizontal footprint (`=`, `≡`, `≤`, `≥`, `≈`, `÷`, gapped `π`/`τ`).
        //    Check individual stroke flatness (not union height!) so the 3rd bar of `≡`
        //    still merges cleanly onto an existing 2-bar `=` cluster.
        let all_existing_flat = self.strokes.iter().all(|s| {
            let sw = (s.bounds.right - s.bounds.left).max(1.0);
            let sh = (s.bounds.bottom - s.bounds.top).max(1.0);
            sh <= 0.45 * sw
        });
        let both_flat = ch <= 0.45 * cw && all_existing_flat;
        let stacked_limit = if both_flat { 0.60 } else { 0.35 } * ref_span;
        if overlap_x / min_w >= 0.35 && gap_y <= stacked_limit {
            return true;
        }
        // Non-overlapping horizontal neighbors (`α` followed by `m`/`a`/`n`) stay isolated!
        false
    }

    /// Evaluates the buffered cluster once the `800 ms` dwell timer expires.
    /// Returns `Some(GhostSuggestion)` only when the word/underline guard passes AND
    /// the calibrated `Snappy2dEngine` accepts the cluster.
    pub fn evaluate_if_ready(&mut self) -> Option<GhostSuggestion> {
        if self.strokes.is_empty() {
            return None;
        }
        let polylines: Vec<Vec<(f32, f32)>> =
            self.strokes.iter().map(|s| s.points.clone()).collect();
        if should_suppress_live_cluster(&polylines) {
            self.strokes.clear();
            return None;
        }

        let mut bounds = self.strokes[0].bounds;
        let mut source_ids = Vec::with_capacity(self.strokes.len());
        for s in &self.strokes {
            bounds = union_rect(bounds, s.bounds);
            source_ids.push(s.element_id);
        }
        let pane = self.pane;
        let tab_id = self.tab_id;
        let page_index = self.page_index;
        let style_ref_id = source_ids[0];
        self.strokes.clear();

        let (result, reject_index) = try_with_snappy_2d(|engine| {
            (
                engine.predict(&polylines).ok(),
                engine.calibration().reject_index,
            )
        })?;
        let result = result?;
        if !result.accepted {
            return None;
        }
        let top1 = result.top_k.first()?.clone();
        if top1.symbol.is_empty() {
            return None;
        }
        let alt = result
            .top_k
            .get(1)
            .filter(|c| is_valid_alt_candidate(&top1, c, reject_index))
            .cloned();

        Some(GhostSuggestion {
            pane,
            tab_id,
            page_index,
            source_ids,
            style_ref_id,
            bounds,
            primary: top1,
            alt,
        })
    }
}

/// Returns `true` iff `alt` should be displayed in the optional second pill slot.
///
/// Hides `alt` when it is `__reject__`, identical in symbol/ID to `primary`, empty, or
/// below [`ALT_CANDIDATE_MIN_PROB`].
#[must_use]
pub fn is_valid_alt_candidate(
    primary: &Snappy2dCandidate,
    alt: &Snappy2dCandidate,
    reject_index: usize,
) -> bool {
    alt.index != reject_index
        && !alt.symbol.is_empty()
        && alt.symbol != primary.symbol
        && alt.id != primary.id
        && alt.probability >= ALT_CANDIDATE_MIN_PROB
}

/// Active non-blocking inline ghost suggestion pill state.
#[derive(Debug, Clone, PartialEq)]
pub struct GhostSuggestion {
    /// Split pane owning the candidate ink strokes.
    pub pane: PaneId,
    /// Tab ID owning the candidate ink strokes.
    pub tab_id: TabId,
    /// Page index owning the candidate ink strokes.
    pub page_index: PageIndex,
    /// Raw ink element IDs replaced if accepted (restored cleanly by `Ctrl+Z`).
    pub source_ids: Vec<ElementId>,
    /// First source stroke ID used to inherit stroke color/opacity.
    pub style_ref_id: ElementId,
    /// Tight PDF-point bounding box of the source cluster.
    pub bounds: PageRectPt,
    /// Primary top-1 candidate (`Tab` or click `[ α ✓ ]`).
    pub primary: Snappy2dCandidate,
    /// Optional secondary candidate (hidden when invalid/redundant/negligible).
    pub alt: Option<Snappy2dCandidate>,
}

/// Computes `(x_px, y_px)` inside the canvas viewport for the floating ghost pill.
#[must_use]
#[expect(
    clippy::similar_names,
    reason = "explicit horizontal and vertical scroll offsets"
)]
pub fn project_ghost_pill_pos(
    suggestion: &GhostSuggestion,
    layouts: &[PageLayoutRect],
    scroll_x_px: f32,
    scroll_y_px: f32,
    viewport_w: f32,
    viewport_h: f32,
) -> Option<(f32, f32)> {
    let layout = layouts
        .iter()
        .find(|l| l.page_index == suggestion.page_index)?;
    let scale = layout.scale_px_per_pt.max(0.01);
    let sx = layout.x_px + suggestion.bounds.left * scale - scroll_x_px;
    let sy = layout.y_px + suggestion.bounds.top * scale - scroll_y_px;
    let pill_w = if suggestion.alt.is_some() {
        118.0_f32
    } else {
        84.0_f32
    };
    let pill_h = 30.0_f32;
    let x = sx.clamp(12.0, (viewport_w - pill_w - 12.0).max(12.0));
    let y = (sy - pill_h - 8.0).clamp(12.0, (viewport_h - pill_h - 68.0).max(12.0));
    Some((x, y))
}

/// Accepts candidate slot `0` (primary) or `1` (alt), pushing an undo snapshot so
/// `Ctrl+Z` cleanly restores the exact original raw ink strokes.
pub fn accept_ghost_suggestion(
    suggestion: &GhostSuggestion,
    slot_index: usize,
    tab: &mut TabDocument,
    new_element_id: ElementId,
    font_family: SketchFontFamily,
) -> bool {
    let chosen = match slot_index {
        0 => &suggestion.primary,
        1 => match suggestion.alt.as_ref() {
            Some(c) => c,
            None => return false,
        },
        _ => return false,
    };
    if tab.tab_id != suggestion.tab_id {
        return false;
    }

    let mut style = tab
        .annotations
        .elements
        .iter()
        .find(|e| e.id == suggestion.style_ref_id)
        .map_or_else(SketchStyle::default, |e| e.style.clone());
    // Converted STEM symbols must never inherit closed-shape fill or hatch patterns.
    style.fill = None;
    style.fill_style = kite_sketch::FillStyle::None;

    let before_count = tab.annotations.elements.len();
    let snapshot = tab.annotations.clone();
    tab.annotations
        .elements
        .retain(|e| !suggestion.source_ids.contains(&e.id));
    if tab.annotations.elements.len() == before_count {
        return false;
    }

    let (resolved_font, font_size_pt, bounds) =
        kite_sketch::fit_stem_glyph_box(font_family, &chosen.symbol, suggestion.bounds, 10.0, 96.0);

    tab.annotations.add_element(SketchElement {
        id: new_element_id,
        page_index: suggestion.page_index,
        seed: new_element_id,
        kind: SketchKind::FreeText {
            bounds,
            text: chosen.symbol.clone(),
            font: resolved_font,
            font_size_pt,
            rotation_deg: 0.0,
        },
        style,
    });

    tab.undo_redo.push_snapshot(&snapshot);
    tab.dirty = true;
    true
}

/// Computes the tight PDF-point bounding box of a raw `(x, y)` stroke polyline.
#[must_use]
pub fn stroke_bounds(points: &[(f32, f32)]) -> Option<PageRectPt> {
    let &(fx, fy) = points.first()?;
    if !fx.is_finite() || !fy.is_finite() {
        return None;
    }
    let mut left = fx;
    let mut right = fx;
    let mut top = fy;
    let mut bottom = fy;
    for &(x, y) in points.iter().skip(1) {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        left = left.min(x);
        right = right.max(x);
        top = top.min(y);
        bottom = bottom.max(y);
    }
    Some(PageRectPt {
        left,
        top,
        right: right.max(left + 1.0),
        bottom: bottom.max(top + 1.0),
    })
}

/// Bundles all runtime UI state for the non-blocking Snappy v2 ghost suggestion pill.
#[derive(Default)]
pub struct GhostUiState {
    /// Active dwell-window stroke accumulator (`800 ms` hand-resting delay).
    pub dwell: GhostDwellTracker,
    /// Currently visible ghost suggestion pill, if any.
    pub active: Option<GhostSuggestion>,
    /// Resettable single-shot adaptive Slint timer driving live evaluation.
    pub dwell_timer: Option<Timer>,
    /// Freshly committed ink stroke waiting to arm/reset the dwell timer once `ctrl` borrow drops.
    pub pending_commit: Option<(PaneId, SketchElement, u64)>,
    /// Saved dwell timeout when a mid-stroke `PointerPhase::Down` paused an active countdown.
    pub paused_dwell_ms: Option<u64>,
    /// True while a drawing pointer is held down between `Down` and `Up`/`Cancel`.
    pub stroke_in_flight: bool,
}

impl std::fmt::Debug for GhostUiState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GhostUiState")
            .field("buffered_strokes", &self.dwell.strokes.len())
            .field("active_visible", &self.active.is_some())
            .field("timer_armed", &self.dwell_timer.is_some())
            .field("pending_commit", &self.pending_commit.is_some())
            .field("paused_dwell_ms", &self.paused_dwell_ms)
            .field("stroke_in_flight", &self.stroke_in_flight)
            .finish()
    }
}

impl GhostUiState {
    /// Dismisses any visible pill silently and cancels pending dwell timer/strokes.
    pub fn clear(&mut self) {
        self.active = None;
        self.dwell.clear();
        self.dwell_timer = None;
        self.pending_commit = None;
        self.paused_dwell_ms = None;
        self.stroke_in_flight = false;
    }

    /// Fades any visible pill silently when the user resumes drawing without discarding
    /// strokes currently being buffered within the active dwell cluster.
    pub fn dismiss_active_on_draw(&mut self) {
        self.active = None;
    }

    /// Cancels an active countdown timer while the user is mid-stroke so multi-stroke
    /// symbols (`≡`, `π`, `Σ`) never fire early as `=` before the final bar is lifted.
    /// Records `dwell_ms` so cancelled or non-committing clicks re-arm instead of stranding strokes.
    pub fn pause_dwell_on_draw(&mut self, dwell_ms: u64) {
        self.active = None;
        self.stroke_in_flight = true;
        if self.dwell_timer.take().is_some() && !self.dwell.strokes.is_empty() {
            self.paused_dwell_ms = Some(dwell_ms);
        }
    }

    /// Marks the active pointer stroke finished so `flush_pending_dwell` re-arms any paused countdown.
    pub fn end_draw_stroke(&mut self) {
        self.stroke_in_flight = false;
    }

    /// Queues a committed ink stroke if live Snappy is enabled; returns immediately
    /// (zero cloning, zero allocation, zero timer) when disabled.
    pub fn queue_committed_ink(
        &mut self,
        mode: crate::snappy_controller::AutoSnappyMode,
        pane: PaneId,
        pointer_kind: PointerKind,
        element: &SketchElement,
    ) {
        if mode != crate::snappy_controller::AutoSnappyMode::Enabled {
            self.clear();
            return;
        }
        if matches!(element.kind, SketchKind::Ink { .. }) {
            let dwell_ms = dwell_ms_for_pointer(pointer_kind, has_hardware_digitizer());
            self.active = None;
            self.pending_commit = Some((pane, element.clone(), dwell_ms));
        }
    }
}

/// Flushes any queued committed ink stroke into [`GhostDwellTracker`] and arms/resets
/// the single-shot adaptive dwell timer (safe to call outside any `RefCell` borrow).
/// If a prior `PointerPhase::Down` paused a countdown without committing a new stroke
/// (e.g., palm-rejection cancel or tap outside page bounds), re-arms cleanly instead of stranding.
pub(crate) fn flush_pending_dwell(
    ctrl_rc: &Rc<RefCell<AppController>>,
    weak: &slint::Weak<MainWindow>,
) {
    let (pending, paused) = {
        let mut ctrl = ctrl_rc.borrow_mut();
        let pending = ctrl.ghost.pending_commit.take();
        let paused = if pending.is_some() {
            ctrl.ghost.paused_dwell_ms = None;
            ctrl.ghost.stroke_in_flight = false;
            None
        } else if !ctrl.ghost.stroke_in_flight {
            ctrl.ghost.paused_dwell_ms.take()
        } else {
            None
        };
        (pending, paused)
    };
    if let Some((pane, element, dwell_ms)) = pending {
        handle_committed_ink_dwell(ctrl_rc, weak, pane, &element, dwell_ms);
    } else if let Some(dwell_ms) = paused {
        let has_strokes = {
            let ctrl = ctrl_rc.borrow();
            ctrl.workspace.auto_beautify_writing && !ctrl.ghost.dwell.strokes.is_empty()
        };
        if has_strokes {
            arm_dwell_timer(ctrl_rc, weak, dwell_ms);
        }
    }
}

fn arm_dwell_timer(
    ctrl_rc: &Rc<RefCell<AppController>>,
    weak: &slint::Weak<MainWindow>,
    dwell_ms: u64,
) {
    let timer = Timer::default();
    let ctrl_cb = Rc::clone(ctrl_rc);
    let weak_cb = weak.clone();
    timer.start(
        TimerMode::SingleShot,
        Duration::from_millis(dwell_ms),
        move || {
            let suggestion = {
                let mut ctrl = ctrl_cb.borrow_mut();
                ctrl.ghost.dwell_timer = None;
                if ctrl.workspace.auto_beautify_writing {
                    ctrl.ghost.dwell.evaluate_if_ready()
                } else {
                    ctrl.ghost.clear();
                    None
                }
            };
            if let Some(s) = suggestion {
                ctrl_cb.borrow_mut().ghost.active = Some(s);
            }
            if let Some(win) = weak_cb.upgrade() {
                sync_ghost_to_window(&ctrl_cb.borrow(), &win);
            }
        },
    );
    ctrl_rc.borrow_mut().ghost.dwell_timer = Some(timer);
}

/// Handles a newly committed ink stroke on pen-up.
///
/// Early-returns immediately (zero `TabDocument` clone, zero ML warm-up, zero timer)
/// when `auto_beautify_writing` is disabled.
pub(crate) fn handle_committed_ink_dwell(
    ctrl_rc: &Rc<RefCell<AppController>>,
    weak: &slint::Weak<MainWindow>,
    pane: PaneId,
    element: &SketchElement,
    dwell_ms: u64,
) {
    let should_arm = {
        let mut ctrl = ctrl_rc.borrow_mut();
        if !ctrl.workspace.auto_beautify_writing {
            ctrl.ghost.clear();
            return;
        }
        let SketchKind::Ink { ref samples } = element.kind else {
            return;
        };
        let Some(tab) = ctrl.workspace.tab_for_pane(pane) else {
            return;
        };
        let tab_id = tab.tab_id;
        let pts: Vec<(f32, f32)> = samples.iter().map(|s| (s.point.x, s.point.y)).collect();
        let Some(bounds) = stroke_bounds(&pts) else {
            return;
        };
        warm_snappy_2d_async();
        ctrl.ghost.active = None;
        ctrl.ghost.dwell.push_stroke_at(
            pane,
            tab_id,
            element.page_index,
            element.id,
            pts,
            bounds,
            dwell_ms,
            Instant::now(),
        );
        true
    };
    if !should_arm {
        return;
    }

    arm_dwell_timer(ctrl_rc, weak, dwell_ms);
}

/// Translates pane-local `(x_px, y_px)` into `canvas-area` coordinates accounting for
/// `SplitPaneHeader` (`28px`) and secondary pane offset in both Horizontal & Vertical Split View.
#[must_use]
pub fn pane_local_to_canvas_offset(
    split_mode: SplitLayoutMode,
    orientation: kite_core_types::SplitOrientation,
    pane: PaneId,
    primary_vp_wh: (f32, f32),
) -> (f32, f32) {
    if split_mode == SplitLayoutMode::Single {
        return (0.0, 0.0);
    }
    let mut ox = 0.0_f32;
    let mut oy = 28.0_f32; // SplitPaneHeader height for P1 and P2
    if pane == PaneId::Secondary {
        let (pw, ph) = primary_vp_wh;
        match orientation {
            kite_core_types::SplitOrientation::Horizontal => ox += pw + 5.0,
            kite_core_types::SplitOrientation::Vertical | _ => oy += ph + 5.0 + 28.0,
        }
    }
    (ox, oy)
}

/// Pushes current ghost pill geometry/labels to Slint (zero redraw when hidden).
pub(crate) fn sync_ghost_to_window(ctrl: &AppController, window: &MainWindow) {
    let Some(ref suggestion) = ctrl.ghost.active else {
        if window.get_ghost_visible() {
            window.set_ghost_visible(false);
        }
        return;
    };
    if !ctrl.workspace.auto_beautify_writing {
        if window.get_ghost_visible() {
            window.set_ghost_visible(false);
        }
        return;
    }
    let Some(tab) = ctrl
        .workspace
        .tab_for_pane(suggestion.pane)
        .filter(|t| t.tab_id == suggestion.tab_id)
    else {
        window.set_ghost_visible(false);
        return;
    };
    let pane_idx = pane_to_index(suggestion.pane);
    let (vw, vh) = ctrl.pane_viewports[pane_idx];
    let layouts = &ctrl.pane_layouts[pane_idx];
    // Verify the suggestion's page actually overlaps the visible viewport (avoids hiding
    // on continuous-scroll pages above/below the 35% `current_page` anchor line).
    let page_visible = layouts.iter().any(|l| {
        l.page_index == suggestion.page_index
            && l.x_px + l.width_px > tab.scroll_x_px
            && l.x_px < tab.scroll_x_px + vw
            && l.y_px + l.height_px > tab.scroll_y_px
            && l.y_px < tab.scroll_y_px + vh
    });
    if !page_visible {
        window.set_ghost_visible(false);
        return;
    }
    let Some((local_x, local_y)) = project_ghost_pill_pos(
        suggestion,
        layouts,
        tab.scroll_x_px,
        tab.scroll_y_px,
        vw,
        vh,
    ) else {
        window.set_ghost_visible(false);
        return;
    };
    let split_mode = if ctrl.workspace.split.enabled {
        SplitLayoutMode::Split
    } else {
        SplitLayoutMode::Single
    };
    let (ox, oy) = pane_local_to_canvas_offset(
        split_mode,
        ctrl.workspace.split.orientation,
        suggestion.pane,
        ctrl.pane_viewports[0],
    );
    window.set_ghost_x(local_x + ox);
    window.set_ghost_y(local_y + oy);
    window.set_ghost_primary(SharedString::from(suggestion.primary.symbol.as_str()));
    if let Some(ref alt) = suggestion.alt {
        window.set_ghost_alt(SharedString::from(alt.symbol.as_str()));
        window.set_ghost_has_alt(true);
    } else {
        window.set_ghost_alt(SharedString::default());
        window.set_ghost_has_alt(false);
    }
    window.set_ghost_visible(true);
}

/// Wires accept (`Tab`/click) and dismiss (`×`) callbacks for [`GhostPill`].
pub(crate) fn wire_ghost_callbacks(
    window: &MainWindow,
    controller: &Rc<RefCell<AppController>>,
    weak_win: &slint::Weak<MainWindow>,
) {
    {
        let ctrl_rc = Rc::clone(controller);
        let weak = weak_win.clone();
        window.on_accept_ghost_suggestion(move |slot| {
            let slot_idx = usize::try_from(slot).unwrap_or(usize::MAX);
            let accepted = {
                let mut ctrl = ctrl_rc.borrow_mut();
                let Some(suggestion) = ctrl.ghost.active.take() else {
                    return;
                };
                let new_id = ctrl.next_element_id;
                let (font_family, _) =
                    crate::appearance::read_window_annotation_font(weak.upgrade().as_ref());
                let ok = ctrl
                    .workspace
                    .tab_for_pane_mut(suggestion.pane)
                    .is_some_and(|tab| {
                        accept_ghost_suggestion(&suggestion, slot_idx, tab, new_id, font_family)
                    });
                if ok {
                    ctrl.next_element_id = ctrl.next_element_id.saturating_add(1);
                }
                ok
            };
            if accepted {
                crate::sync_weak_ui(&ctrl_rc, &weak);
            } else if let Some(win) = weak.upgrade() {
                sync_ghost_to_window(&ctrl_rc.borrow(), &win);
            }
        });
    }
    {
        let ctrl_rc = Rc::clone(controller);
        let weak = weak_win.clone();
        window.on_dismiss_ghost_suggestion(move || {
            ctrl_rc.borrow_mut().ghost.clear();
            if let Some(win) = weak.upgrade() {
                sync_ghost_to_window(&ctrl_rc.borrow(), &win);
            }
        });
    }
}

fn union_rect(a: PageRectPt, b: PageRectPt) -> PageRectPt {
    PageRectPt {
        left: a.left.min(b.left),
        top: a.top.min(b.top),
        right: a.right.max(b.right),
        bottom: a.bottom.max(b.bottom),
    }
}

#[cfg(test)]
mod tests {
    use kite_core_types::{PageMetrics, Point2D, ReadingMode, RenderPreset, ZoomMode};
    use kite_sketch::{InkSample, SketchDocument};

    use super::*;
    use crate::sketch_bridge::UndoRedoStack;

    fn cand(index: usize, id: &str, symbol: &str, prob: f32) -> Snappy2dCandidate {
        Snappy2dCandidate {
            index,
            id: id.to_owned(),
            symbol: symbol.to_owned(),
            latex: symbol.to_owned(),
            probability: prob,
        }
    }

    #[test]
    fn dwell_cluster_merges_flat_top_pi_and_isolates_alpha_from_man() {
        let mut tracker = GhostDwellTracker::default();
        // Flat top bar of `π` (tiny height h=2, wide w=36) followed by two vertical legs.
        tracker.push_stroke(
            PaneId::Primary,
            1,
            0,
            1,
            vec![(10.0, 10.0), (46.0, 10.0)],
            PageRectPt {
                left: 10.0,
                top: 9.0,
                right: 46.0,
                bottom: 11.0,
            },
        );
        tracker.push_stroke(
            PaneId::Primary,
            1,
            0,
            2,
            vec![(18.0, 11.0), (18.0, 42.0)],
            PageRectPt {
                left: 17.0,
                top: 11.0,
                right: 19.0,
                bottom: 42.0,
            },
        );
        tracker.push_stroke(
            PaneId::Primary,
            1,
            0,
            3,
            vec![(38.0, 12.0), (38.0, 42.0)],
            PageRectPt {
                left: 37.0,
                top: 12.0,
                right: 39.0,
                bottom: 42.0,
            },
        );
        assert_eq!(tracker.strokes.len(), 3, "3-stroke π must stay merged");

        // Neighboring horizontal word letter `m` separated by 12pt starts a fresh cluster.
        tracker.push_stroke(
            PaneId::Primary,
            1,
            0,
            4,
            vec![(58.0, 20.0), (88.0, 42.0)],
            PageRectPt {
                left: 58.0,
                top: 20.0,
                right: 88.0,
                bottom: 42.0,
            },
        );
        assert_eq!(
            tracker.strokes.len(),
            1,
            "horizontally separated neighbor letter must NOT merge into preceding symbol"
        );
    }

    #[test]
    fn adaptive_dwell_uses_750ms_pen_touch_and_1250ms_mouse() {
        assert_eq!(
            dwell_ms_for_pointer(PointerKind::PenNib, DigitizerPresence::Present),
            750
        );
        assert_eq!(
            dwell_ms_for_pointer(PointerKind::Touch, DigitizerPresence::Absent),
            750
        );
        assert_eq!(
            dwell_ms_for_pointer(PointerKind::Mouse, DigitizerPresence::Present),
            1_250
        );
        assert_eq!(
            dwell_ms_for_pointer(PointerKind::Mouse, DigitizerPresence::Absent),
            1_250
        );
    }

    #[test]
    fn split_view_p2_offsets_match_horizontal_and_vertical_layout() {
        use kite_core_types::SplitOrientation;
        assert_eq!(
            pane_local_to_canvas_offset(
                SplitLayoutMode::Single,
                SplitOrientation::Horizontal,
                PaneId::Secondary,
                (500.0, 600.0)
            ),
            (0.0, 0.0)
        );
        assert_eq!(
            pane_local_to_canvas_offset(
                SplitLayoutMode::Split,
                SplitOrientation::Horizontal,
                PaneId::Primary,
                (500.0, 600.0)
            ),
            (0.0, 28.0)
        );
        assert_eq!(
            pane_local_to_canvas_offset(
                SplitLayoutMode::Split,
                SplitOrientation::Horizontal,
                PaneId::Secondary,
                (500.0, 600.0)
            ),
            (505.0, 28.0)
        );
        assert_eq!(
            pane_local_to_canvas_offset(
                SplitLayoutMode::Split,
                SplitOrientation::Vertical,
                PaneId::Secondary,
                (500.0, 600.0)
            ),
            (0.0, 661.0)
        );
    }

    #[test]
    fn alt_candidate_hides_reject_duplicate_and_negligible() {
        let primary = cand(0, "alpha", "α", 0.80);
        assert!(!is_valid_alt_candidate(
            &primary,
            &cand(44, "__reject__", "", 0.15),
            44
        ));
        assert!(!is_valid_alt_candidate(
            &primary,
            &cand(0, "alpha", "α", 0.12),
            44
        ));
        assert!(!is_valid_alt_candidate(
            &primary,
            &cand(29, "propto", "∝", 0.03),
            44
        ));
        assert!(is_valid_alt_candidate(
            &primary,
            &cand(29, "propto", "∝", 0.14),
            44
        ));
    }

    #[test]
    fn accept_ghost_replaces_only_cluster_and_ctrl_z_restores_raw_ink() {
        let mut annotations = SketchDocument::new();
        for id in [1_u64, 2, 99] {
            annotations.add_element(SketchElement {
                id,
                page_index: 0,
                seed: id,
                kind: SketchKind::Ink {
                    samples: vec![
                        InkSample {
                            point: Point2D { x: 10.0, y: 10.0 },
                            pressure: 0.8,
                            timestamp_ms: 0,
                        },
                        InkSample {
                            point: Point2D { x: 30.0, y: 30.0 },
                            pressure: 0.8,
                            timestamp_ms: 10,
                        },
                    ],
                },
                style: SketchStyle::default(),
            });
        }
        let mut tab = TabDocument {
            tab_id: 7,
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
        };
        let suggestion = GhostSuggestion {
            pane: PaneId::Primary,
            tab_id: 7,
            page_index: 0,
            source_ids: vec![1, 2],
            style_ref_id: 1,
            bounds: PageRectPt {
                left: 10.0,
                top: 10.0,
                right: 30.0,
                bottom: 30.0,
            },
            primary: cand(0, "alpha", "α", 0.82),
            alt: None,
        };
        assert!(accept_ghost_suggestion(
            &suggestion,
            0,
            &mut tab,
            100,
            SketchFontFamily::HandLettered
        ));
        assert_eq!(tab.annotations.elements.len(), 2); // id 99 kept + new text 100
        assert!(tab.annotations.elements.iter().any(|e| e.id == 99));
        assert!(tab.annotations.elements.iter().any(|e| e.id == 100));

        // Undo restores exact original raw ink strokes 1, 2, 99.
        assert!(tab.undo_redo.undo(&mut tab.annotations));
        assert_eq!(tab.annotations.elements.len(), 3);
        assert!(tab.annotations.elements.iter().any(|e| e.id == 1));
        assert!(tab.annotations.elements.iter().any(|e| e.id == 2));
        assert!(tab.annotations.elements.iter().any(|e| e.id == 99));
    }

    #[test]
    fn tight_alpha_and_m_stay_isolated_while_equiv_three_bars_cluster_and_use_firacode() {
        let mut tracker = GhostDwellTracker::default();
        // Tall α stroke followed immediately by tightly adjacent tall m stroke (1pt grazing).
        tracker.push_stroke(
            PaneId::Primary,
            1,
            0,
            1,
            vec![(100.0, 100.0), (124.0, 132.0)],
            PageRectPt {
                left: 100.0,
                top: 100.0,
                right: 124.0,
                bottom: 132.0,
            },
        );
        tracker.push_stroke(
            PaneId::Primary,
            1,
            0,
            2,
            vec![(123.0, 102.0), (155.0, 132.0)],
            PageRectPt {
                left: 123.0,
                top: 102.0,
                right: 155.0,
                bottom: 132.0,
            },
        );
        assert_eq!(
            tracker.strokes.len(),
            1,
            "tightly written α + m must reset cluster instead of pulling m into α"
        );
        assert_eq!(tracker.strokes[0].element_id, 2);

        // Three stacked horizontal bars forming ≡ with 18pt vertical gap.
        let mut eq_tracker = GhostDwellTracker::default();
        for (i, y) in [(10_u64, 100.0_f32), (11, 118.0), (12, 136.0)] {
            eq_tracker.push_stroke(
                PaneId::Primary,
                1,
                0,
                i,
                vec![(50.0, y), (90.0, y)],
                PageRectPt {
                    left: 50.0,
                    top: y,
                    right: 90.0,
                    bottom: y + 1.0,
                },
            );
        }
        assert_eq!(
            eq_tracker.strokes.len(),
            3,
            "all 3 bars of ≡ must remain clustered together"
        );
        // Accepting ≡ with HandLettered default must auto-select FiraCode so live overlay never shows tofu.
        assert_eq!(
            kite_sketch::select_stem_font_family(SketchFontFamily::HandLettered, "≡"),
            SketchFontFamily::FiraCode
        );
    }

    #[test]
    fn equiv_three_bars_with_1050ms_mouse_pause_stay_clustered_and_predict_equiv() {
        let mut tracker = GhostDwellTracker::default();
        let t0 = Instant::now();
        // Realistic mouse-drawn 3-bar ≡ with 1050 ms pause between bars (> 900 ms legacy cutoff, < 1250 ms mouse dwell).
        for (i, (y, dt_ms)) in [
            (100.0_f32, 0_u64),
            (116.0_f32, 1_050_u64),
            (132.0_f32, 2_100_u64),
        ]
        .into_iter()
        .enumerate()
        {
            let pts: Vec<(f32, f32)> = (0_u16..=10)
                .map(|k| (50.0 + f32::from(k) * 5.0, y + f32::from(k % 2) * 0.6))
                .collect();
            let bounds = stroke_bounds(&pts).expect("bar bounds");
            tracker.push_stroke_at(
                PaneId::Primary,
                1,
                0,
                i as u64 + 1,
                pts,
                bounds,
                SNAPPY_DWELL_MOUSE_MS,
                t0 + Duration::from_millis(dt_ms),
            );
        }
        assert_eq!(
            tracker.strokes.len(),
            3,
            "3-bar ≡ with 1050 ms mouse pauses must stay clustered together"
        );
        let polylines: Vec<Vec<(f32, f32)>> =
            tracker.strokes.iter().map(|s| s.points.clone()).collect();
        assert!(!should_suppress_live_cluster(&polylines));
        let pred = with_snappy_2d_blocking(|engine| engine.predict(&polylines))
            .expect("embedded snappy init")
            .expect("predict ok");
        assert!(pred.accepted, "expected ≡ accepted, got {pred:?}");
        assert_eq!(pred.top_k[0].symbol, "≡", "got {:?}", pred.top_k);
        assert_eq!(
            kite_sketch::select_stem_font_family(SketchFontFamily::HandLettered, "≡"),
            SketchFontFamily::FiraCode
        );
    }

    #[test]
    fn pause_dwell_on_draw_cancels_timer_without_dropping_buffered_strokes() {
        let mut ui = GhostUiState::default();
        ui.dwell.push_stroke_at(
            PaneId::Primary,
            1,
            0,
            1,
            vec![(10.0, 10.0), (50.0, 10.0)],
            PageRectPt {
                left: 10.0,
                top: 10.0,
                right: 50.0,
                bottom: 12.0,
            },
            SNAPPY_DWELL_MOUSE_MS,
            Instant::now(),
        );
        ui.pause_dwell_on_draw(SNAPPY_DWELL_MOUSE_MS);
        assert!(ui.active.is_none());
        assert!(ui.dwell_timer.is_none());
        assert_eq!(ui.dwell.strokes.len(), 1);
    }
}
