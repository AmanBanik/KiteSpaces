//! Runtime performance telemetry, prefetch deduplication, and GPU texture caps.
//!
//! Eliminates the idle `sync_ui` ↔ `prefetch_window_async` ↔ `notify_damage` repaint storm
//! and bounds live GPU/CPU `SharedPixelBuffer` memory strictly below the `500 MB` OS RSS cap.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use kite_core_types::{DocId, PageIndex, RenderPreset};
use slint::{ComponentHandle, Image, RenderingState};

use crate::startup::StartupTimer;
use crate::MainWindow;

/// Hard maximum number of cached live Pin Snippet textures (CPU `SharedPixelBuffer` + shared-iGPU
/// DX12 texture: `3 × ~960px` caps sustained cost to `<= ~21 MiB` on unified-memory laptops).
pub const MAX_PIN_IMAGES_CACHED: usize = 3;

/// Deduplication key for background `viewport ± radius` tile prefetch dispatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefetchKey {
    /// Document identifier.
    pub doc_id: DocId,
    /// Minimum visible zero-based page index.
    pub min_page: PageIndex,
    /// Maximum visible zero-based page index.
    pub max_page: PageIndex,
    /// Effective zoom percentage.
    pub zoom_pct: u16,
    /// PDF rendering preset.
    pub preset: RenderPreset,
}

/// Tracks the last dispatched [`PrefetchKey`] per viewport pane so idle frames never
/// re-submit identical `prefetch_window_async` requests to the `PDFium` worker.
#[derive(Debug, Default, Clone, Copy)]
pub struct PrefetchTracker {
    last: [Option<PrefetchKey>; 2],
}

impl PrefetchTracker {
    /// Returns `true` and records `key` if it differs from the last dispatch for `pane_idx`.
    pub fn should_dispatch(&mut self, pane_idx: usize, key: PrefetchKey) -> bool {
        let Some(slot) = self.last.get_mut(pane_idx) else {
            return false;
        };
        if *slot == Some(key) {
            return false;
        }
        *slot = Some(key);
        true
    }

    /// Clears the recorded key for a single pane (call on tab switch or document close).
    pub fn invalidate(&mut self, pane_idx: usize) {
        if let Some(slot) = self.last.get_mut(pane_idx) {
            *slot = None;
        }
    }

    /// Clears all recorded keys (call on Split View toggle or cache clear).
    pub fn invalidate_all(&mut self) {
        self.last = [None, None];
    }
}

/// Evicts orphaned or excess pin snippet GPU textures, keeping only active IDs up to
/// [`MAX_PIN_IMAGES_CACHED`].
pub fn enforce_pin_image_cap<S: std::hash::BuildHasher>(
    pin_images: &mut HashMap<u64, Image, S>,
    active_pin_ids: &[u64],
) {
    let keep_from = active_pin_ids.len().saturating_sub(MAX_PIN_IMAGES_CACHED);
    let kept = &active_pin_ids[keep_from..];
    pin_images.retain(|id, _| kept.contains(id));
}

/// Installs a one-shot rendering notifier to pinpoint Windows DX12 / `femtovg` shader-compile
/// vs first-frame paint latency inside `%TEMP%\kitespaces_startup.log`.
pub fn install_startup_render_notifier(window: &MainWindow, timer: StartupTimer) {
    let logged_setup = Arc::new(AtomicBool::new(false));
    let logged_before = Arc::new(AtomicBool::new(false));
    let logged_after = Arc::new(AtomicBool::new(false));

    let _ = window
        .window()
        .set_rendering_notifier(move |state, _api| match state {
            RenderingState::RenderingSetup if !logged_setup.swap(true, Ordering::AcqRel) => {
                timer.mark("render: setup_complete");
            }
            RenderingState::BeforeRendering if !logged_before.swap(true, Ordering::AcqRel) => {
                timer.mark("render: first_before");
            }
            RenderingState::AfterRendering if !logged_after.swap(true, Ordering::AcqRel) => {
                timer.mark("render: first_after");
            }
            _ => {}
        });
}

thread_local! {
    /// Two-slot recent `PrefetchKey` ring for passive deduplication inside `compositor.rs`
    /// so Split View panes with independent `(doc_id, page, zoom, preset)` never thrash each
    /// other's dedup entry (prevents `sync_ui -> prefetch_window_async -> notify_damage` storms).
    static LAST_COMPOSITOR_PREFETCH: Cell<[Option<PrefetchKey>; 2]> = const { Cell::new([None, None]) };
}

/// Returns `true` only when `key` is absent from the 2-slot compositor prefetch cache.
pub fn should_dispatch_compositor_prefetch(key: PrefetchKey) -> bool {
    LAST_COMPOSITOR_PREFETCH.with(|cell| {
        let slots = cell.get();
        if slots[0] == Some(key) || slots[1] == Some(key) {
            return false;
        }
        cell.set([Some(key), slots[0]]);
        true
    })
}

/// Clears compositor prefetch deduplication state (call on tab switch, Split toggle, or close).
pub fn reset_compositor_prefetch_dedup() {
    LAST_COMPOSITOR_PREFETCH.with(|cell| cell.set([None, None]));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefetch_tracker_deduplicates_idle_frames_and_invalidates_on_change() {
        let mut tracker = PrefetchTracker::default();
        let k1 = PrefetchKey {
            doc_id: 1,
            min_page: 0,
            max_page: 1,
            zoom_pct: 100,
            preset: RenderPreset::TypedAcademic,
        };
        let k2 = PrefetchKey {
            zoom_pct: 125,
            ..k1
        };

        assert!(tracker.should_dispatch(0, k1));
        assert!(!tracker.should_dispatch(0, k1), "identical key must skip");
        assert!(tracker.should_dispatch(0, k2), "zoom change must dispatch");
        assert!(tracker.should_dispatch(1, k1), "pane 1 tracked separately");
        tracker.invalidate(0);
        assert!(
            tracker.should_dispatch(0, k2),
            "invalidated pane re-dispatches"
        );
    }

    #[test]
    fn enforce_pin_image_cap_retains_only_most_recent_active_pins() {
        let mut map: HashMap<u64, Image> = (1..=10).map(|id| (id, Image::default())).collect();
        let active: Vec<u64> = (1..=10).collect();
        enforce_pin_image_cap(&mut map, &active);
        assert_eq!(map.len(), MAX_PIN_IMAGES_CACHED);
        for kept_id in 8..=10 {
            assert!(map.contains_key(&kept_id));
        }
        assert!(!map.contains_key(&1));
    }

    #[test]
    fn compositor_prefetch_dedup_keeps_two_split_pane_keys() {
        reset_compositor_prefetch_dedup();
        let pane_a = PrefetchKey {
            doc_id: 1,
            min_page: 0,
            max_page: 1,
            zoom_pct: 100,
            preset: RenderPreset::TypedAcademic,
        };
        let pane_b = PrefetchKey {
            doc_id: 2,
            min_page: 4,
            max_page: 5,
            zoom_pct: 125,
            preset: RenderPreset::ScannedNotes,
        };

        assert!(should_dispatch_compositor_prefetch(pane_a));
        assert!(should_dispatch_compositor_prefetch(pane_b));
        assert!(!should_dispatch_compositor_prefetch(pane_a));
        assert!(!should_dispatch_compositor_prefetch(pane_b));
        reset_compositor_prefetch_dedup();
        assert!(should_dispatch_compositor_prefetch(pane_a));
    }
}
