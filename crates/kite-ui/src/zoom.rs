//! Instant cursor-anchored GPU zoom math and `~100 ms` re-raster debounce state.
//!
//! Keeps `Ctrl+Scroll` and trackpad pinch gestures locked to the pointer at `120 FPS`
//! by adjusting scroll offsets analytically (`scroll' = (scroll + cursor) * (zoom' / zoom) - cursor`)
//! and deferring crisp `512x512` `PDFium` re-rasterization until the gesture settles.

use std::time::{Duration, Instant};

use kite_core_types::{PageIndex, ReadingMode, ZoomMode, MAX_ZOOM_PCT, MIN_ZOOM_PCT};

use crate::compositor::PrefetchMode;
use crate::workspace::{compute_cursor_zoom_scroll, PaneId, WorkspaceState};

/// Crisp `512x512` re-raster debounce interval (`100 ms`, within the `90–110 ms` target window).
pub const ZOOM_DEBOUNCE_DELAY_MS: u64 = 100;

/// Wheel notch multiplicative zoom step (`~12%` per discrete notch).
pub const WHEEL_ZOOM_STEP_FACTOR: f32 = 1.12;

/// Computes the next clamped zoom percentage for a wheel or pinch tick.
pub fn compute_wheel_zoom_pct(old_pct: u16, delta_y: f32) -> u16 {
    if !delta_y.is_finite() || delta_y == 0.0 {
        return old_pct.clamp(MIN_ZOOM_PCT, MAX_ZOOM_PCT);
    }
    let factor = if delta_y > 0.0 {
        WHEEL_ZOOM_STEP_FACTOR
    } else {
        1.0 / WHEEL_ZOOM_STEP_FACTOR
    };
    let raw_pct = (f32::from(old_pct.max(1)) * factor).round();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped strictly to MIN_ZOOM_PCT..=MAX_ZOOM_PCT"
    )]
    let next = raw_pct.clamp(f32::from(MIN_ZOOM_PCT), f32::from(MAX_ZOOM_PCT)) as u16;
    next
}

/// Computes exact cursor-anchored scroll offsets for a zoom transition:
/// `scroll' = (scroll + cursor) * (zoom' / zoom) - cursor`.
pub fn cursor_anchored_scroll(
    old_scroll_x: f32,
    old_scroll_y: f32,
    old_zoom_pct: u16,
    new_zoom_pct: u16,
    cursor_x: f32,
    cursor_y: f32,
) -> (f32, f32) {
    compute_cursor_zoom_scroll(
        old_scroll_x,
        old_scroll_y,
        old_zoom_pct,
        new_zoom_pct,
        cursor_x,
        cursor_y,
    )
}

/// Converts a logical pixel coordinate into physical device pixels while preserving
/// exact `125%` / `150%` DPI display scaling (`OBS-124`).
pub fn logical_to_physical_px(logical_px: f32, scale_factor: f32) -> f32 {
    if !logical_px.is_finite() || !scale_factor.is_finite() || scale_factor <= 0.0 {
        return 0.0;
    }
    logical_px * scale_factor
}

/// Tracks active zoom gestures so intermediate frames render instant GPU-scaled textures
/// and crisp `512x512` re-rasterization fires once after `delay` (`100 ms` default).
#[derive(Debug, Clone)]
pub struct ZoomDebounceState {
    delay: Duration,
    last_tick_at: Option<Instant>,
    pending_reraster: bool,
}

impl Default for ZoomDebounceState {
    fn default() -> Self {
        Self::new(Duration::from_millis(ZOOM_DEBOUNCE_DELAY_MS))
    }
}

impl ZoomDebounceState {
    /// Creates a new debounce tracker with the given settle delay.
    pub fn new(delay: Duration) -> Self {
        Self {
            delay,
            last_tick_at: None,
            pending_reraster: false,
        }
    }

    /// Returns the configured settle delay.
    pub fn delay(&self) -> Duration {
        self.delay
    }

    /// Records a zoom gesture tick at `now`, deferring crisp tile re-rasterization.
    pub fn record_zoom_tick(&mut self, now: Instant) {
        self.last_tick_at = Some(now);
        self.pending_reraster = true;
    }

    /// Returns `true` while a zoom gesture is still inside its GPU-scaled settle window.
    pub fn is_debouncing(&self, now: Instant) -> bool {
        let Some(last) = self.last_tick_at else {
            return false;
        };
        self.pending_reraster && now.saturating_duration_since(last) < self.delay
    }

    /// Returns [`PrefetchMode::Deferred`] while debouncing, else [`PrefetchMode::Enabled`].
    pub fn prefetch_mode(&self, now: Instant) -> PrefetchMode {
        if self.is_debouncing(now) {
            PrefetchMode::Deferred
        } else {
            PrefetchMode::Enabled
        }
    }

    /// Consumes and returns `true` once the settle window has elapsed and crisp tiles should run.
    pub fn take_ready_reraster(&mut self, now: Instant) -> bool {
        let Some(last) = self.last_tick_at else {
            return false;
        };
        if self.pending_reraster && now.saturating_duration_since(last) >= self.delay {
            self.pending_reraster = false;
            self.last_tick_at = None;
            return true;
        }
        false
    }

    /// Immediately clears any pending debounce window (e.g., on tab switch or document close).
    pub fn reset(&mut self) {
        self.last_tick_at = None;
        self.pending_reraster = false;
    }
}

/// Applies a cursor-anchored wheel zoom step to `workspace` and returns `true` if zoom changed.
pub fn apply_wheel_zoom_to_workspace(
    workspace: &mut WorkspaceState,
    pane: PaneId,
    vp_w: f32,
    vp_h: f32,
    delta_y: f32,
    cx: f32,
    cy: f32,
) -> bool {
    let Some((old_pct, old_horiz, old_vert)) = workspace
        .tab_for_pane(pane)
        .map(|t| (t.effective_zoom_pct, t.scroll_x_px, t.scroll_y_px))
    else {
        return false;
    };
    let new_pct = compute_wheel_zoom_pct(old_pct, delta_y);
    if new_pct == old_pct {
        return false;
    }
    let (nx, ny) = cursor_anchored_scroll(old_horiz, old_vert, old_pct, new_pct, cx, cy);
    workspace.set_pane_zoom(pane, ZoomMode::CustomPct(new_pct), vp_w, vp_h);
    if let Some(tab) = workspace.tab_for_pane_mut(pane) {
        tab.scroll_x_px = nx;
        tab.scroll_y_px = ny;
    }
    true
}

/// Applies a cursor-anchored pinch zoom scale factor to `workspace`, returning `true` if changed.
pub fn apply_pinch_zoom_to_workspace(
    workspace: &mut WorkspaceState,
    pane: PaneId,
    scale_factor: f32,
    anchor_x: f32,
    anchor_y: f32,
) -> bool {
    let Some((cur_pct, sx, sy)) = workspace
        .tab_for_pane(pane)
        .map(|t| (t.effective_zoom_pct, t.scroll_x_px, t.scroll_y_px))
    else {
        return false;
    };
    let next_zoom = if scale_factor.is_finite() && scale_factor > 0.0 {
        let raw_pct = (f32::from(cur_pct) * scale_factor).round();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped strictly to MIN_ZOOM_PCT..=MAX_ZOOM_PCT"
        )]
        {
            raw_pct.clamp(f32::from(MIN_ZOOM_PCT), f32::from(MAX_ZOOM_PCT)) as u16
        }
    } else {
        return false;
    };
    if next_zoom == cur_pct {
        return false;
    }
    let (nx, ny) = cursor_anchored_scroll(sx, sy, cur_pct, next_zoom, anchor_x, anchor_y);
    if let Some(tab) = workspace.tab_for_pane_mut(pane) {
        tab.effective_zoom_pct = next_zoom;
        tab.zoom = ZoomMode::CustomPct(next_zoom);
        tab.scroll_x_px = nx;
        tab.scroll_y_px = ny;
    }
    true
}

/// Outcome of a discrete page/viewport scroll step (`PageUp`, `PageDown`, `Home`, `End`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScrollStepAction {
    /// Scroll vertically within the current page to `scroll_y_px`.
    ScrollToY(f32),
    /// Jump to `page_index` (`record_history == true` for `Home` / `End`).
    JumpToPage {
        /// Zero-based destination page index.
        page_index: PageIndex,
        /// Whether to push a navigation history entry.
        record_history: bool,
    },
    /// No-op (unrecognized step code).
    None,
}

/// Resolves a discrete page scroll command against reading mode and viewport metrics.
pub fn resolve_page_scroll_step(
    step: i32,
    mode: ReadingMode,
    cur_pg: PageIndex,
    page_count: u32,
    cur_sy: f32,
    vp_h: f32,
    content_h: f32,
) -> ScrollStepAction {
    let max_scroll = (content_h - vp_h).max(0.0);
    match step {
        0 => {
            if mode == ReadingMode::SinglePage || cur_sy <= 0.5 {
                ScrollStepAction::JumpToPage {
                    page_index: cur_pg.saturating_sub(1),
                    record_history: false,
                }
            } else {
                ScrollStepAction::ScrollToY((cur_sy - vp_h * 0.85).max(0.0))
            }
        }
        1 => {
            if mode == ReadingMode::SinglePage || cur_sy >= max_scroll - 0.5 {
                ScrollStepAction::JumpToPage {
                    page_index: cur_pg.saturating_add(1).min(page_count.saturating_sub(1)),
                    record_history: false,
                }
            } else {
                ScrollStepAction::ScrollToY((cur_sy + vp_h * 0.85).min(max_scroll))
            }
        }
        2 => ScrollStepAction::JumpToPage {
            page_index: 0,
            record_history: true,
        },
        3 => ScrollStepAction::JumpToPage {
            page_index: page_count.saturating_sub(1),
            record_history: true,
        },
        _ => ScrollStepAction::None,
    }
}

/// Starts or restarts a single-shot `100 ms` Slint settle timer to trigger crisp tile re-raster
/// without reallocating a new timer on every rapid wheel/pinch tick.
pub fn arm_zoom_settle_timer(slot: &mut Option<slint::Timer>, on_settle: impl Fn() + 'static) {
    if let Some(ref existing) = *slot {
        existing.restart();
        return;
    }
    let timer = slint::Timer::default();
    timer.start(
        slint::TimerMode::SingleShot,
        Duration::from_millis(ZOOM_DEBOUNCE_DELAY_MS),
        on_settle,
    );
    *slot = Some(timer);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheel_zoom_steps_and_clamps_within_bounds() {
        let up = compute_wheel_zoom_pct(100, 1.0);
        assert_eq!(up, 112);
        let down = compute_wheel_zoom_pct(112, -1.0);
        assert_eq!(down, 100);
        assert_eq!(compute_wheel_zoom_pct(MAX_ZOOM_PCT, 1.0), MAX_ZOOM_PCT);
        assert_eq!(compute_wheel_zoom_pct(MIN_ZOOM_PCT, -1.0), MIN_ZOOM_PCT);
        assert_eq!(compute_wheel_zoom_pct(125, 0.0), 125);
        assert_eq!(compute_wheel_zoom_pct(125, f32::NAN), 125);
    }

    #[test]
    fn cursor_anchored_scroll_preserves_pointer_document_coordinate() {
        let old_horiz = 180.0_f32;
        let old_vert = 420.0_f32;
        let cursor_col = 310.0_f32;
        let cursor_row = 240.0_f32;
        let old_zoom = 100_u16;
        let new_zoom = 175_u16;

        let (new_horiz, new_vert) = cursor_anchored_scroll(
            old_horiz, old_vert, old_zoom, new_zoom, cursor_col, cursor_row,
        );

        let col_before = (old_horiz + cursor_col) / (f32::from(old_zoom) / 100.0);
        let col_after = (new_horiz + cursor_col) / (f32::from(new_zoom) / 100.0);
        let row_before = (old_vert + cursor_row) / (f32::from(old_zoom) / 100.0);
        let row_after = (new_vert + cursor_row) / (f32::from(new_zoom) / 100.0);

        assert!((col_before - col_after).abs() < 0.05);
        assert!((row_before - row_after).abs() < 0.05);
    }

    #[test]
    fn debounce_defers_crisp_reraster_until_100ms_settle() {
        let t0 = Instant::now();
        let mut state = ZoomDebounceState::default();
        assert!(!state.is_debouncing(t0));
        assert!(!state.take_ready_reraster(t0));

        state.record_zoom_tick(t0);
        assert!(state.is_debouncing(t0 + Duration::from_millis(50)));
        assert!(!state.take_ready_reraster(t0 + Duration::from_millis(90)));

        // Coalesce second tick at +60ms
        let t1 = t0 + Duration::from_millis(60);
        state.record_zoom_tick(t1);
        assert!(state.is_debouncing(t0 + Duration::from_millis(120)));
        assert!(state.take_ready_reraster(t1 + Duration::from_millis(100)));
        assert!(!state.is_debouncing(t1 + Duration::from_millis(100)));
        assert!(!state.take_ready_reraster(t1 + Duration::from_millis(200)));
    }

    #[test]
    fn dpi_scaling_preserves_125_and_150_percent_ratios() {
        assert!((logical_to_physical_px(400.0, 1.25) - 500.0).abs() < 1e-4);
        assert!((logical_to_physical_px(400.0, 1.50) - 600.0).abs() < 1e-4);
        assert_eq!(logical_to_physical_px(400.0, -1.0), 0.0);
        assert_eq!(logical_to_physical_px(f32::NAN, 1.25), 0.0);
    }
}
