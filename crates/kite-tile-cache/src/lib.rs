#![forbid(unsafe_code)]

//! Bounded `512x512` sliding-window FIFO tile cache and priority scheduling queue for `KitePDF`.
//!
//! Guarantees decoded RGBA8 tile memory never exceeds the configured byte budget
//! (`48 MiB` default, `32–128 MiB` user-tunable) regardless of total document page count.

pub mod governor;
pub mod queue;

use std::collections::{HashMap, VecDeque};

pub use governor::{
    adaptive_tile_budget_bytes, quantize_zoom_bucket, FilteredTileKey, GovernedJob,
    LowResMipmapCache, MemoryGovernor, MipmapBitmap, MipmapKey, OutgoingTabVisibility,
    PageDarkMode, ViewportGeneration, GOVERNOR_DEFAULT_ACTIVE_BUDGET_BYTES,
    GOVERNOR_HIGH_RAM_ACTIVE_BUDGET_BYTES, GOVERNOR_LOW_RAM_ACTIVE_BUDGET_BYTES,
    GOVERNOR_SPLIT_PANE_MIN_BYTES, MIPMAP_CACHE_MAX_BYTES, MIPMAP_TARGET_WIDTH_PX,
};
pub use kite_core_types::{
    CacheConfig, DocId, PageIndex, RenderPreset, RenderRequest, TileBitmap, TileKey, TilePriority,
    TILE_BYTES_RGBA8, TILE_SIZE_PX,
};
pub use queue::TilePriorityQueue;

/// Runtime telemetry snapshot for [`SlidingWindowTileCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    /// Number of tile bitmaps currently resident in the cache.
    pub resident_tiles: usize,
    /// Total byte footprint of all resident tile bitmaps.
    pub current_bytes: usize,
    /// Configured hard upper bound on resident tile bytes.
    pub max_bytes: usize,
    /// Cumulative number of cache hits recorded by [`SlidingWindowTileCache::get`].
    pub hits: u64,
    /// Cumulative number of cache misses recorded by [`SlidingWindowTileCache::get`].
    pub misses: u64,
    /// Cumulative number of tiles evicted by FIFO capacity, window, zoom, or tab shedding.
    pub evictions: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvictionAccounting {
    Record,
    Skip,
}

/// Bounded sliding-window FIFO pool for decoded `512x512` RGBA8 page tiles.
///
/// Enforces a strict byte cap (`max_bytes >= TILE_BYTES_RGBA8`) via deterministic
/// FIFO eviction, plus immediate release for pages leaving the active sliding
/// window, stale-scale zoom tiles, and background document tabs.
#[derive(Debug)]
pub struct SlidingWindowTileCache {
    max_bytes: usize,
    current_bytes: usize,
    entries: HashMap<TileKey, TileBitmap>,
    fifo_order: VecDeque<TileKey>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl Default for SlidingWindowTileCache {
    fn default() -> Self {
        Self::from_config(CacheConfig::default())
    }
}

impl SlidingWindowTileCache {
    /// Creates a new bounded tile cache with capacity `max_bytes`, clamped upward
    /// to at least [`TILE_BYTES_RGBA8`] (`1 MiB`) so one full tile always fits.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(TILE_BYTES_RGBA8),
            current_bytes: 0,
            entries: HashMap::new(),
            fifo_order: VecDeque::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Creates a new bounded tile cache from a [`CacheConfig`].
    pub fn from_config(config: CacheConfig) -> Self {
        Self::new(config.max_bytes)
    }

    /// Returns the total byte footprint of all currently resident tiles.
    pub fn current_bytes(&self) -> usize {
        self.current_bytes
    }

    /// Returns the hard upper byte cap configured for this cache.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Returns the number of tiles currently stored in the cache.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no tiles are currently stored in the cache.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns a point-in-time telemetry snapshot of cache occupancy and hit/eviction counters.
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            resident_tiles: self.entries.len(),
            current_bytes: self.current_bytes,
            max_bytes: self.max_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }

    /// Looks up a cached tile and updates `hits` or `misses` counters.
    pub fn get(&mut self, key: &TileKey) -> Option<&TileBitmap> {
        if let Some(bitmap) = self.entries.get(key) {
            self.hits = self.hits.saturating_add(1);
            Some(bitmap)
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    /// Looks up a cached tile without modifying `hits` or `misses` statistics.
    pub fn peek(&self, key: &TileKey) -> Option<&TileBitmap> {
        self.entries.get(key)
    }

    /// Inserts `bitmap` under `key`, evicting oldest FIFO entries as needed to stay
    /// within `max_bytes`.
    ///
    /// Returns `false` without mutating the cache if `bitmap.byte_len() > self.max_bytes`.
    /// Existing entries for `key` are replaced cleanly and moved to the back of the FIFO queue.
    /// Does not evict tiles at other zoom scales on the same page so callers can preserve
    /// fallback tiles during progressive pinch-zoom rendering.
    pub fn insert(&mut self, key: TileKey, bitmap: TileBitmap) -> bool {
        let incoming = bitmap.byte_len();
        if incoming > self.max_bytes {
            return false;
        }

        if let Some(prev) = self.entries.remove(&key) {
            self.current_bytes = self.current_bytes.saturating_sub(prev.byte_len());
            self.fifo_order.retain(|k| k != &key);
        }

        while self.current_bytes.saturating_add(incoming) > self.max_bytes {
            let Some(oldest_key) = self.fifo_order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest_key) {
                self.current_bytes = self.current_bytes.saturating_sub(evicted.byte_len());
                self.evictions = self.evictions.saturating_add(1);
            }
        }

        self.current_bytes = self.current_bytes.saturating_add(incoming);
        self.entries.insert(key, bitmap);
        self.fifo_order.push_back(key);
        true
    }

    /// Atomically evicts stale-zoom tiles on `(key.doc_id, key.page_index)` matching
    /// `key.preset` (any `zoom_pct != key.zoom_pct`) and inserts the new high-resolution `bitmap`.
    ///
    /// Tiles belonging to other [`RenderPreset`]s are preserved so switching presets does
    /// not discard cached tiles from the previous preset.
    /// Returns `false` without evicting fallback tiles if `bitmap.byte_len() > self.max_bytes`.
    pub fn insert_and_replace_stale_zoom(&mut self, key: TileKey, bitmap: TileBitmap) -> bool {
        if bitmap.byte_len() > self.max_bytes {
            return false;
        }
        let _ =
            self.evict_stale_zoom_for_preset(key.doc_id, key.page_index, key.zoom_pct, key.preset);
        self.insert(key, bitmap)
    }

    /// Returns any resident tiles on `(doc_id, page_index)` rendered at a zoom scale
    /// other than `target_zoom_pct`, in deterministic FIFO order.
    ///
    /// Used as temporary scaled fallback while target-zoom tiles are rasterizing
    /// during active pinch-zoom.
    pub fn get_stale_fallback_for_page(
        &self,
        doc_id: DocId,
        page_index: PageIndex,
        target_zoom_pct: u16,
    ) -> Vec<(TileKey, &TileBitmap)> {
        self.fifo_order
            .iter()
            .filter(|key| {
                key.doc_id == doc_id
                    && key.page_index == page_index
                    && key.zoom_pct != target_zoom_pct
            })
            .filter_map(|key| self.entries.get(key).map(|bmp| (*key, bmp)))
            .collect()
    }

    /// Returns resident tiles on `(doc_id, page_index)` matching `preset` rendered at a
    /// zoom scale other than `target_zoom_pct`, in deterministic FIFO order.
    pub fn get_stale_fallback_for_page_preset(
        &self,
        doc_id: DocId,
        page_index: PageIndex,
        target_zoom_pct: u16,
        preset: RenderPreset,
    ) -> Vec<(TileKey, &TileBitmap)> {
        self.fifo_order
            .iter()
            .filter(|key| {
                key.doc_id == doc_id
                    && key.page_index == page_index
                    && key.preset == preset
                    && key.zoom_pct != target_zoom_pct
            })
            .filter_map(|key| self.entries.get(key).map(|bmp| (*key, bmp)))
            .collect()
    }

    /// Evicts all tiles on `(doc_id, page_index)` whose `zoom_pct` differs from `keep_zoom_pct`.
    ///
    /// Returns the number of evicted tiles.
    pub fn evict_stale_zoom(
        &mut self,
        doc_id: DocId,
        page_index: PageIndex,
        keep_zoom_pct: u16,
    ) -> usize {
        self.retain_where(
            |key| {
                !(key.doc_id == doc_id
                    && key.page_index == page_index
                    && key.zoom_pct != keep_zoom_pct)
            },
            EvictionAccounting::Record,
        )
    }

    /// Evicts tiles on `(doc_id, page_index)` matching `preset` whose `zoom_pct` differs
    /// from `keep_zoom_pct`, preserving tiles rendered with other presets.
    ///
    /// Returns the number of evicted tiles.
    pub fn evict_stale_zoom_for_preset(
        &mut self,
        doc_id: DocId,
        page_index: PageIndex,
        keep_zoom_pct: u16,
        preset: RenderPreset,
    ) -> usize {
        self.retain_where(
            |key| {
                !(key.doc_id == doc_id
                    && key.page_index == page_index
                    && key.preset == preset
                    && key.zoom_pct != keep_zoom_pct)
            },
            EvictionAccounting::Record,
        )
    }

    /// Immediately evicts all tiles for `doc_id` outside the page window
    /// `[min_visible_page - radius, max_visible_page + radius]`.
    ///
    /// Returns the number of evicted tiles.
    pub fn evict_outside_window(
        &mut self,
        doc_id: DocId,
        min_visible_page: PageIndex,
        max_visible_page: PageIndex,
        radius: u32,
    ) -> usize {
        let (min_page, max_page) = if min_visible_page <= max_visible_page {
            (min_visible_page, max_visible_page)
        } else {
            (max_visible_page, min_visible_page)
        };
        let low = min_page.saturating_sub(radius);
        let high = max_page.saturating_add(radius);

        self.retain_where(
            |key| key.doc_id != doc_id || (key.page_index >= low && key.page_index <= high),
            EvictionAccounting::Record,
        )
    }

    /// Aggressively sheds tiles belonging to an inactive document tab.
    ///
    /// Drops all tiles for `doc_id` except optionally one `(0, 0)` tile on
    /// `keep_thumbnail_page` (preferring the lowest zoom scale if multiple exist).
    /// Returns the number of evicted tiles.
    pub fn shed_inactive_doc(
        &mut self,
        doc_id: DocId,
        keep_thumbnail_page: Option<PageIndex>,
    ) -> usize {
        let keep_key = keep_thumbnail_page.and_then(|page| {
            self.fifo_order
                .iter()
                .filter(|key| {
                    key.doc_id == doc_id
                        && key.page_index == page
                        && key.tile_x == 0
                        && key.tile_y == 0
                })
                .min_by_key(|key| key.zoom_pct)
                .copied()
        });

        self.retain_where(
            |key| key.doc_id != doc_id || Some(*key) == keep_key,
            EvictionAccounting::Record,
        )
    }

    /// Removes all resident tiles associated with `doc_id` (e.g., when closing a tab).
    ///
    /// Returns the number of removed tiles.
    pub fn remove_doc(&mut self, doc_id: DocId) -> usize {
        self.retain_where(|key| key.doc_id != doc_id, EvictionAccounting::Skip)
    }

    /// Drops all resident tiles, shrinks backing allocations, and resets `current_bytes` to zero.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.entries.shrink_to_fit();
        self.fifo_order.clear();
        self.fifo_order.shrink_to_fit();
        self.current_bytes = 0;
    }

    fn retain_where<F>(&mut self, mut keep: F, accounting: EvictionAccounting) -> usize
    where
        F: FnMut(&TileKey) -> bool,
    {
        let mut removed = 0usize;
        self.fifo_order.retain(|key| {
            if keep(key) {
                true
            } else {
                if let Some(evicted) = self.entries.remove(key) {
                    self.current_bytes = self.current_bytes.saturating_sub(evicted.byte_len());
                    removed = removed.saturating_add(1);
                }
                false
            }
        });
        if accounting == EvictionAccounting::Record {
            self.evictions = self
                .evictions
                .saturating_add(u64::try_from(removed).unwrap_or(u64::MAX));
        }
        removed
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn make_key(doc_id: DocId, page_index: PageIndex, tile_x: u16, zoom_pct: u16) -> TileKey {
        make_key_with_preset(
            doc_id,
            page_index,
            tile_x,
            zoom_pct,
            RenderPreset::TypedAcademic,
        )
    }

    fn make_key_with_preset(
        doc_id: DocId,
        page_index: PageIndex,
        tile_x: u16,
        zoom_pct: u16,
        preset: RenderPreset,
    ) -> TileKey {
        TileKey {
            doc_id,
            page_index,
            tile_x,
            tile_y: 0,
            zoom_pct,
            preset,
        }
    }

    fn make_bitmap(width: u32, height: u32, fill: u8) -> TileBitmap {
        let len = usize::try_from(width)
            .expect("width fits usize")
            .checked_mul(usize::try_from(height).expect("height fits usize"))
            .and_then(|px| px.checked_mul(4))
            .expect("pixel byte length does not overflow");
        TileBitmap::new(width, height, vec![fill; len]).expect("valid test tile dimensions")
    }

    fn full_tile(fill: u8) -> TileBitmap {
        make_bitmap(TILE_SIZE_PX, TILE_SIZE_PX, fill)
    }

    #[test]
    fn clamps_minimum_capacity_and_constructs_from_config() {
        let small = SlidingWindowTileCache::new(128);
        assert_eq!(
            small.max_bytes(),
            TILE_BYTES_RGBA8,
            "cache capacity below 1 MiB must clamp up to TILE_BYTES_RGBA8"
        );

        let cfg = CacheConfig::from_user_mib(64, 2);
        let configured = SlidingWindowTileCache::from_config(cfg);
        assert_eq!(
            configured.max_bytes(),
            64 * 1024 * 1024,
            "config budget should apply"
        );
        assert!(configured.is_empty(), "new cache must start empty");
    }

    #[test]
    fn enforces_fifo_eviction_and_tracks_stats() {
        let mut cache = SlidingWindowTileCache::new(3 * TILE_BYTES_RGBA8);

        for page in 0..6 {
            let inserted = cache.insert(
                make_key(1, page, 0, 100),
                full_tile(u8::try_from(page).unwrap_or(0)),
            );
            assert!(inserted, "valid 1 MiB tile must insert cleanly");
            assert!(
                cache.current_bytes() <= 3 * TILE_BYTES_RGBA8,
                "resident bytes must never exceed max_bytes"
            );
        }

        assert_eq!(cache.len(), 3, "only 3 newest tiles should remain resident");

        // Oldest pages 0, 1, 2 should have been FIFO-evicted; 3, 4, 5 remain
        assert!(
            cache.get(&make_key(1, 0, 0, 100)).is_none(),
            "page 0 should be evicted"
        );
        assert!(
            cache.get(&make_key(1, 3, 0, 100)).is_some(),
            "page 3 should be resident"
        );
        assert!(
            cache.peek(&make_key(1, 1, 0, 100)).is_none(),
            "peek does not count as miss"
        );

        let stats = cache.stats();
        assert_eq!(stats.resident_tiles, 3, "resident_tiles mismatch");
        assert_eq!(
            stats.current_bytes,
            3 * TILE_BYTES_RGBA8,
            "current_bytes mismatch"
        );
        assert_eq!(stats.max_bytes, 3 * TILE_BYTES_RGBA8, "max_bytes mismatch");
        assert_eq!(stats.hits, 1, "expected 1 hit from get");
        assert_eq!(stats.misses, 1, "expected 1 miss from get (peek excluded)");
        assert_eq!(stats.evictions, 3, "expected 3 FIFO capacity evictions");
    }

    #[test]
    fn replaces_existing_key_cleanly_without_double_counting_bytes() {
        let mut cache = SlidingWindowTileCache::new(2 * TILE_BYTES_RGBA8);
        let k0 = make_key(1, 0, 0, 100);
        let k1 = make_key(1, 0, 1, 100);

        assert!(cache.insert(k0, full_tile(1)), "insert k0");
        assert!(cache.insert(k1, full_tile(2)), "insert k1");
        assert_eq!(
            cache.current_bytes(),
            2 * TILE_BYTES_RGBA8,
            "cache should be full"
        );

        // Replacing k0 moves it to back of FIFO without evicting k1
        assert!(cache.insert(k0, full_tile(99)), "replace k0");
        assert_eq!(cache.len(), 2, "both k0 and k1 must still fit");
        assert_eq!(
            cache.current_bytes(),
            2 * TILE_BYTES_RGBA8,
            "no double-counted bytes"
        );
        assert_eq!(
            cache.peek(&k0).map(|b| b.rgba()[0]),
            Some(99),
            "k0 bitmap must have updated pixels"
        );
        assert_eq!(
            cache.stats().evictions,
            0,
            "replacing same key is not an eviction"
        );

        // Next insert must evict k1 (now oldest), keeping updated k0
        let k2 = make_key(1, 0, 2, 100);
        assert!(cache.insert(k2, full_tile(3)), "insert k2");
        assert!(
            cache.peek(&k1).is_none(),
            "k1 should be evicted first after k0 moved to back"
        );
        assert!(
            cache.peek(&k0).is_some(),
            "updated k0 should remain resident"
        );
    }

    #[test]
    fn supports_zoom_fallback_and_explicit_or_atomic_stale_eviction() {
        let mut cache = SlidingWindowTileCache::new(8 * TILE_BYTES_RGBA8);
        let old_a = make_key(1, 2, 0, 100);
        let old_b = make_key(1, 2, 1, 100);
        let other_page = make_key(1, 3, 0, 100);

        assert!(
            cache.insert(old_a, make_bitmap(256, 256, 1)),
            "insert old_a"
        );
        assert!(
            cache.insert(old_b, make_bitmap(256, 256, 2)),
            "insert old_b"
        );
        assert!(
            cache.insert(other_page, make_bitmap(256, 256, 3)),
            "insert other_page"
        );

        // Progressive insert at 150% preserves 100% fallback tiles on page 2
        let new_a = make_key(1, 2, 0, 150);
        assert!(
            cache.insert(new_a, make_bitmap(256, 256, 4)),
            "insert new_a"
        );

        let fallback = cache.get_stale_fallback_for_page(1, 2, 150);
        assert_eq!(
            fallback.len(),
            2,
            "both 100% fallback tiles must remain during progressive zoom"
        );
        assert_eq!(
            fallback[0].0, old_a,
            "fallback order should be deterministic FIFO"
        );
        assert_eq!(fallback[1].0, old_b, "second fallback tile matches");

        // Explicit stale-zoom eviction removes 100% tiles on page 2, leaving 150% and page 3
        let evicted = cache.evict_stale_zoom(1, 2, 150);
        assert_eq!(evicted, 2, "expected 2 stale zoom tiles evicted on page 2");
        assert!(cache.peek(&new_a).is_some(), "new 150% tile must remain");
        assert!(
            cache.peek(&other_page).is_some(),
            "page 3 must be untouched"
        );
        assert!(
            cache.get_stale_fallback_for_page(1, 2, 150).is_empty(),
            "no stale fallback tiles should remain on page 2"
        );

        // Atomic insert_and_replace_stale_zoom drops 150% tile when 200% arrives
        let zoom_200 = make_key(1, 2, 0, 200);
        assert!(
            cache.insert_and_replace_stale_zoom(zoom_200, make_bitmap(256, 256, 5)),
            "atomic zoom replacement must succeed"
        );
        assert!(
            cache.peek(&new_a).is_none(),
            "150% tile must be evicted by 200% replacement"
        );
        assert!(
            cache.peek(&zoom_200).is_some(),
            "200% tile must be resident"
        );
    }

    #[test]
    fn atomic_zoom_replacement_frees_stale_bytes_before_fifo_eviction() {
        let mut cache = SlidingWindowTileCache::new(2 * TILE_BYTES_RGBA8);
        let page0 = make_key(1, 0, 0, 100);
        let page1_old = make_key(1, 1, 0, 100);
        let page1_new = make_key(1, 1, 0, 150);

        assert!(cache.insert(page0, full_tile(1)), "insert page0");
        assert!(cache.insert(page1_old, full_tile(2)), "insert page1_old");

        assert!(
            cache.insert_and_replace_stale_zoom(page1_new, full_tile(3)),
            "atomic replacement should succeed"
        );
        assert!(
            cache.peek(&page0).is_some(),
            "page0 must NOT be FIFO-evicted when stale zoom on page1 frees space first"
        );
        assert!(
            cache.peek(&page1_old).is_none(),
            "page1_old must be evicted"
        );
        assert!(
            cache.peek(&page1_new).is_some(),
            "page1_new must be resident"
        );
    }

    #[test]
    fn handles_window_boundary_saturation_and_inverted_range() {
        let mut cache = SlidingWindowTileCache::new(4 * TILE_BYTES_RGBA8);
        let p0 = make_key(1, 0, 0, 100);
        let p2 = make_key(1, 2, 0, 100);
        let p_max = make_key(1, u32::MAX, 0, 100);

        assert!(cache.insert(p0, make_bitmap(32, 32, 1)), "insert page 0");
        assert!(cache.insert(p2, make_bitmap(32, 32, 2)), "insert page 2");
        assert!(
            cache.insert(p_max, make_bitmap(32, 32, 3)),
            "insert u32::MAX"
        );

        // Inverted range (2, 0) with radius 2 should still keep 0..=4 and drop u32::MAX
        let evicted = cache.evict_outside_window(1, 2, 0, 2);
        assert_eq!(evicted, 1, "only u32::MAX should be outside [0, 4]");
        assert!(
            cache.peek(&p0).is_some(),
            "page 0 retained at lower saturation"
        );
        assert!(cache.peek(&p2).is_some(), "page 2 retained");
        assert!(cache.peek(&p_max).is_none(), "u32::MAX evicted");
    }

    #[test]
    fn evicts_outside_window_and_sheds_inactive_doc_tabs() {
        let mut cache = SlidingWindowTileCache::new(16 * TILE_BYTES_RGBA8);
        for page in 0..7 {
            assert!(
                cache.insert(make_key(1, page, 0, 100), make_bitmap(64, 64, 1)),
                "doc1 tile"
            );
        }
        assert!(
            cache.insert(make_key(2, 0, 0, 100), make_bitmap(64, 64, 2)),
            "doc2 page 0 (0,0)"
        );
        assert!(
            cache.insert(make_key(2, 0, 1, 100), make_bitmap(64, 64, 2)),
            "doc2 page 0 (1,0)"
        );
        assert!(
            cache.insert(make_key(2, 4, 0, 100), make_bitmap(64, 64, 2)),
            "doc2 page 4 (0,0)"
        );
        assert!(
            cache.insert(make_key(2, 4, 0, 150), make_bitmap(64, 64, 2)),
            "doc2 page 4 (0,0) 150%"
        );

        // Doc 1 visible [3, 3] with radius 2 -> keep 1..=5, evict 0 and 6
        let evicted_win = cache.evict_outside_window(1, 3, 3, 2);
        assert_eq!(evicted_win, 2, "pages 0 and 6 of doc 1 should be evicted");
        assert!(
            cache.peek(&make_key(1, 0, 0, 100)).is_none(),
            "page 0 evicted"
        );
        assert!(
            cache.peek(&make_key(1, 1, 0, 100)).is_some(),
            "page 1 retained"
        );
        assert!(
            cache.peek(&make_key(1, 5, 0, 100)).is_some(),
            "page 5 retained"
        );
        assert!(
            cache.peek(&make_key(1, 6, 0, 100)).is_none(),
            "page 6 evicted"
        );

        // Shed inactive doc 2 keeping page 4 thumbnail (0,0) -> keeps only lowest-zoom (4,0,0,100)
        let shed = cache.shed_inactive_doc(2, Some(4));
        assert_eq!(shed, 3, "should shed 3 non-thumbnail tiles of doc 2");
        assert!(
            cache.peek(&make_key(2, 4, 0, 100)).is_some(),
            "thumbnail (0,0) tile on page 4 must survive shedding"
        );
        assert!(
            cache.peek(&make_key(2, 4, 0, 150)).is_none(),
            "duplicate zoom thumbnail should also be shed"
        );

        // Shed doc 2 completely with None
        let shed_all = cache.shed_inactive_doc(2, None);
        assert_eq!(shed_all, 1, "remaining doc 2 thumbnail should be shed");
        assert_eq!(
            cache.remove_doc(1),
            5,
            "remove_doc should drop remaining 5 doc 1 tiles"
        );
        assert!(cache.is_empty(), "cache should now be empty");
        assert_eq!(
            cache.current_bytes(),
            0,
            "current_bytes must be 0 when empty"
        );
    }

    #[test]
    fn different_presets_coexist_and_evict_stale_zoom_independently() {
        let mut cache = SlidingWindowTileCache::new(8 * TILE_BYTES_RGBA8);
        let typed_100 = make_key_with_preset(1, 0, 0, 100, RenderPreset::TypedAcademic);
        let slides_100 = make_key_with_preset(1, 0, 0, 100, RenderPreset::PresentationGraphics);
        let scan_100 = make_key_with_preset(1, 0, 0, 100, RenderPreset::ScannedNotes);

        assert!(cache.insert(typed_100, make_bitmap(64, 64, 11)));
        assert!(cache.insert(slides_100, make_bitmap(64, 64, 22)));
        assert!(cache.insert(scan_100, make_bitmap(64, 64, 33)));
        assert_eq!(
            cache.len(),
            3,
            "distinct presets at same coords must coexist"
        );
        assert_eq!(cache.peek(&typed_100).map(|b| b.rgba()[0]), Some(11));
        assert_eq!(cache.peek(&slides_100).map(|b| b.rgba()[0]), Some(22));
        assert_eq!(cache.peek(&scan_100).map(|b| b.rgba()[0]), Some(33));

        // Zooming TypedAcademic to 150% evicts only TypedAcademic@100%, keeping other presets.
        let typed_150 = make_key_with_preset(1, 0, 0, 150, RenderPreset::TypedAcademic);
        assert!(cache.insert_and_replace_stale_zoom(typed_150, make_bitmap(64, 64, 44)));
        assert!(
            cache.peek(&typed_100).is_none(),
            "stale TypedAcademic@100% evicted"
        );
        assert!(
            cache.peek(&typed_150).is_some(),
            "new TypedAcademic@150% resident"
        );
        assert!(
            cache.peek(&slides_100).is_some(),
            "PresentationGraphics@100% preserved"
        );
        assert!(
            cache.peek(&scan_100).is_some(),
            "ScannedNotes@100% preserved"
        );

        // Preset-filtered fallback only returns stale tiles for that preset.
        let slides_fb =
            cache.get_stale_fallback_for_page_preset(1, 0, 150, RenderPreset::PresentationGraphics);
        assert_eq!(slides_fb.len(), 1);
        assert_eq!(slides_fb[0].0, slides_100);
        assert!(
            cache
                .get_stale_fallback_for_page_preset(1, 0, 150, RenderPreset::TypedAcademic)
                .is_empty(),
            "TypedAcademic@100% was already evicted"
        );
    }

    #[test]
    fn clear_resets_occupancy_and_bytes() {
        let mut cache = SlidingWindowTileCache::new(4 * TILE_BYTES_RGBA8);
        assert!(
            cache.insert(make_key(1, 0, 0, 100), full_tile(7)),
            "insert tile"
        );
        assert_eq!(cache.len(), 1, "1 tile resident");
        cache.clear();
        assert!(cache.is_empty(), "clear must empty cache");
        assert_eq!(cache.current_bytes(), 0, "clear must reset current_bytes");
    }

    proptest! {
        #[test]
        #[cfg_attr(
            miri,
            ignore = "proptest uses OS env/fs calls unsupported under Miri isolation"
        )]
        fn prop_never_exceeds_byte_budget(
            cap_tiles in 1usize..=8,
            ops in prop::collection::vec((0u64..=2, 0u32..=12, 0u16..=3, 1u32..=512), 1..100)
        ) {
            let max_bytes = cap_tiles * TILE_BYTES_RGBA8;
            let mut cache = SlidingWindowTileCache::new(max_bytes);
            for (doc_id, page, tile_x, edge) in ops {
                let key = make_key(doc_id, page, tile_x, 100);
                let bmp = make_bitmap(edge, edge, 42);
                let expected_ok = bmp.byte_len() <= cache.max_bytes();
                let inserted = cache.insert(key, bmp);
                prop_assert_eq!(inserted, expected_ok);
                prop_assert!(cache.current_bytes() <= cache.max_bytes());
                prop_assert_eq!(cache.len(), cache.stats().resident_tiles);
            }
        }
    }
}
