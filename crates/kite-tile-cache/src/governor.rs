//! Strict `< 500 MB` multi-tab memory governor, low-resolution page mipmap cache,
//! worker-baked CV `TileKey` descriptor, and `viewport_gen` stale-job cancellation gate.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use kite_core_types::{DocId, PageIndex, RenderPreset, TileKey, TilePriority};

use crate::SlidingWindowTileCache;

/// Default active-tab tile pool budget (`64 MiB`) — tightened in `M6.5-C` Task #0
/// so 5 tabs + Split View + high zoom remain strictly `< 500 MB` total OS RSS.
pub const GOVERNOR_DEFAULT_ACTIVE_BUDGET_BYTES: usize = 64 * 1024 * 1024;

/// High-RAM (`>= 16 GiB`) active-tab tile pool ceiling (`72 MiB`).
pub const GOVERNOR_HIGH_RAM_ACTIVE_BUDGET_BYTES: usize = 72 * 1024 * 1024;

/// Low-RAM (`<= 8 GiB` / mobile) active-tab tile pool cap (`40 MiB`).
pub const GOVERNOR_LOW_RAM_ACTIVE_BUDGET_BYTES: usize = 40 * 1024 * 1024;

/// Hard upper bound on the cross-tab low-resolution mipmap cache (`16 MiB`).
pub const MIPMAP_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;

/// Minimum per-pane tile budget floor in Split View (`28 MiB`).
pub const GOVERNOR_SPLIT_PANE_MIN_BYTES: usize = 28 * 1024 * 1024;

/// Target width in pixels for lightweight page mipmaps (`~0.25 MiB/page`).
pub const MIPMAP_TARGET_WIDTH_PX: u32 = 350;

/// Quantizes `zoom_pct` into a discrete bucket key so nearby zoom ticks share or evict cleanly.
pub fn quantize_zoom_bucket(zoom_pct: u16) -> u16 {
    if zoom_pct <= 50 {
        return zoom_pct;
    }
    ((zoom_pct.saturating_add(2)) / 5) * 5
}

/// Computes the adaptive active-tab tile pool byte budget from host physical memory.
pub fn adaptive_tile_budget_bytes(total_ram_bytes: Option<u64>) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    match total_ram_bytes {
        Some(bytes) if bytes >= 16 * GIB => GOVERNOR_HIGH_RAM_ACTIVE_BUDGET_BYTES,
        Some(bytes) if bytes <= 8 * GIB => GOVERNOR_LOW_RAM_ACTIVE_BUDGET_BYTES,
        _ => GOVERNOR_DEFAULT_ACTIVE_BUDGET_BYTES,
    }
}

/// Extended worker-baked CV tile key matching
/// `(doc_id, page, tx, ty, zoom_bucket, preset, clean_level, pg_dark)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FilteredTileKey {
    /// Owning document identifier.
    pub doc_id: DocId,
    /// Zero-based page index.
    pub page_index: PageIndex,
    /// Zero-based horizontal tile index.
    pub tile_x: u16,
    /// Zero-based vertical tile index.
    pub tile_y: u16,
    /// Quantized zoom bucket percentage.
    pub zoom_bucket: u16,
    /// PDF rendering optimization preset.
    pub preset: RenderPreset,
    /// Scan cleanup strength (`0` = off, `1+` = worker-baked deskew/whitening level).
    pub clean_level: u8,
    /// Diagram-preserving page dark mode flag (`true` = worker-baked dark mode).
    pub pg_dark: bool,
}

/// Diagram-preserving page dark mode state for worker-baked CV keys.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageDarkMode {
    /// Original light/scanned page tones.
    Off,
    /// Diagram-preserving dark mode baked into tile pixels.
    On,
}

impl PageDarkMode {
    /// Returns `true` when page dark mode is active.
    pub fn is_enabled(self) -> bool {
        matches!(self, Self::On)
    }
}

/// Whether the outgoing tab remains visible inside a split pane after a tab switch.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutgoingTabVisibility {
    /// Outgoing tab is no longer visible in any pane and its high-DPI tiles may be shed.
    Hidden,
    /// Outgoing tab is still visible in the opposite split pane and keeps its tiles.
    VisibleInSplit,
}

impl FilteredTileKey {
    /// Builds a [`FilteredTileKey`] from a base [`TileKey`] and worker CV filter parameters.
    pub fn from_tile_key(key: TileKey, clean_level: u8, pg_dark: PageDarkMode) -> Self {
        Self {
            doc_id: key.doc_id,
            page_index: key.page_index,
            tile_x: key.tile_x,
            tile_y: key.tile_y,
            zoom_bucket: quantize_zoom_bucket(key.zoom_pct),
            preset: key.preset,
            clean_level,
            pg_dark: pg_dark.is_enabled(),
        }
    }
}

/// Thread-safe monotonic viewport generation counter for cancelling stale tile jobs.
#[derive(Debug, Clone)]
pub struct ViewportGeneration {
    counter: Arc<AtomicU64>,
}

impl Default for ViewportGeneration {
    fn default() -> Self {
        Self::new()
    }
}

impl ViewportGeneration {
    /// Creates a new generation counter initialized to `1`.
    pub fn new() -> Self {
        Self {
            counter: Arc::new(AtomicU64::new(1)),
        }
    }

    /// Returns the latest active viewport generation.
    pub fn current(&self) -> u64 {
        self.counter.load(Ordering::Acquire)
    }

    /// Advances the generation counter (called on scroll, zoom, or tab switch) and returns
    /// the newly active generation.
    pub fn bump(&self) -> u64 {
        self.counter
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1)
    }

    /// Returns `true` when `job_gen` is strictly older than the active viewport generation.
    pub fn is_stale(&self, job_gen: u64) -> bool {
        job_gen < self.current()
    }
}

/// Lightweight generation-stamped scheduling item used by worker queues.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GovernedJob {
    /// Extended CV-aware tile key.
    pub key: FilteredTileKey,
    /// Scheduling lane (`Visible > Mipmap > PrefetchNear > PrefetchOuter`).
    pub priority: TilePriority,
    /// Viewport generation active when this job was enqueued.
    pub viewport_gen: u64,
}

impl GovernedJob {
    /// Returns `true` if this job should be discarded before invoking `PDFium`.
    pub fn should_drop(&self, active_gen: u64) -> bool {
        self.viewport_gen < active_gen && self.priority != TilePriority::Mipmap
    }
}

/// Unique key identifying a low-resolution page preview mipmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MipmapKey {
    /// Owning document identifier.
    pub doc_id: DocId,
    /// Zero-based page index.
    pub page_index: PageIndex,
    /// Scan cleanup strength (`0` = off).
    pub clean_level: u8,
    /// Diagram-preserving page dark mode flag.
    pub pg_dark: bool,
}

/// Validated low-resolution RGBA8 page preview (`~350 px` wide, `~0.25 MiB/page`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MipmapBitmap {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl MipmapBitmap {
    /// Constructs a validated RGBA8 mipmap, returning `None` on zero dimensions or stride mismatch.
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let expected = usize::try_from(width)
            .ok()?
            .checked_mul(usize::try_from(height).ok()?)?
            .checked_mul(4)?;
        if rgba.len() != expected {
            return None;
        }
        Some(Self {
            width,
            height,
            rgba,
        })
    }

    /// Returns mipmap width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Returns mipmap height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns tightly packed RGBA8 bytes (`width * height * 4`).
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    /// Returns exact byte footprint.
    pub fn byte_len(&self) -> usize {
        self.rgba.len()
    }
}

/// Cross-tab FIFO-bounded low-resolution page mipmap cache (`<= 24 MiB`).
#[derive(Debug)]
pub struct LowResMipmapCache {
    max_bytes: usize,
    current_bytes: usize,
    entries: HashMap<MipmapKey, MipmapBitmap>,
    fifo: VecDeque<MipmapKey>,
}

impl Default for LowResMipmapCache {
    fn default() -> Self {
        Self::new(MIPMAP_CACHE_MAX_BYTES)
    }
}

impl LowResMipmapCache {
    /// Creates a new mipmap cache capped at `max_bytes` (clamped at most to [`MIPMAP_CACHE_MAX_BYTES`]).
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.clamp(4, MIPMAP_CACHE_MAX_BYTES),
            current_bytes: 0,
            entries: HashMap::new(),
            fifo: VecDeque::new(),
        }
    }

    /// Returns current resident mipmap bytes.
    pub fn current_bytes(&self) -> usize {
        self.current_bytes
    }

    /// Returns configured maximum byte cap (`<= 24 MiB`).
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Returns number of cached page mipmaps.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no mipmaps are cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up a cached mipmap without mutating eviction order.
    pub fn get(&self, key: &MipmapKey) -> Option<&MipmapBitmap> {
        self.entries.get(key)
    }

    /// Inserts a mipmap, evicting oldest entries via FIFO until `current_bytes <= max_bytes`.
    pub fn insert(&mut self, key: MipmapKey, bitmap: MipmapBitmap) -> bool {
        let incoming = bitmap.byte_len();
        if incoming > self.max_bytes {
            return false;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.current_bytes = self.current_bytes.saturating_sub(prev.byte_len());
            self.fifo.retain(|k| k != &key);
        }
        while self.current_bytes.saturating_add(incoming) > self.max_bytes {
            let Some(oldest) = self.fifo.pop_front() else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest) {
                self.current_bytes = self.current_bytes.saturating_sub(evicted.byte_len());
            }
        }
        self.current_bytes = self.current_bytes.saturating_add(incoming);
        self.entries.insert(key, bitmap);
        self.fifo.push_back(key);
        true
    }

    /// Removes all mipmaps belonging to `doc_id` (e.g., when closing a tab).
    pub fn remove_doc(&mut self, doc_id: DocId) -> usize {
        let mut removed = 0usize;
        self.fifo.retain(|key| {
            if key.doc_id == doc_id {
                if let Some(evicted) = self.entries.remove(key) {
                    self.current_bytes = self.current_bytes.saturating_sub(evicted.byte_len());
                    removed = removed.saturating_add(1);
                }
                false
            } else {
                true
            }
        });
        removed
    }

    /// Clears all resident mipmaps.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.fifo.clear();
        self.current_bytes = 0;
    }
}

/// Coordinates active-tab tile pool budgets, immediate tab-switch eviction,
/// cross-tab low-res mipmap retention, and `viewport_gen` cancellation.
#[derive(Debug)]
pub struct MemoryGovernor {
    active_budget_bytes: usize,
    mipmaps: LowResMipmapCache,
    viewport_gen: ViewportGeneration,
}

impl Default for MemoryGovernor {
    fn default() -> Self {
        Self::new(None)
    }
}

impl MemoryGovernor {
    /// Creates a [`MemoryGovernor`] tuned to `total_ram_bytes` (`None` -> `96 MiB` default).
    pub fn new(total_ram_bytes: Option<u64>) -> Self {
        Self {
            active_budget_bytes: adaptive_tile_budget_bytes(total_ram_bytes),
            mipmaps: LowResMipmapCache::default(),
            viewport_gen: ViewportGeneration::new(),
        }
    }

    /// Returns the active-tab high-DPI tile pool budget in bytes.
    pub fn active_budget_bytes(&self) -> usize {
        self.active_budget_bytes
    }

    /// Returns the per-pane tile budget when Split View is active (halved, floored at `28 MiB`),
    /// preventing dual high-zoom panes + 5 tabs from exceeding the `500 MB` OS RSS ceiling.
    pub fn effective_pane_budget(&self, split_visibility: OutgoingTabVisibility) -> usize {
        match split_visibility {
            OutgoingTabVisibility::VisibleInSplit => {
                (self.active_budget_bytes / 2).max(GOVERNOR_SPLIT_PANE_MIN_BYTES)
            }
            OutgoingTabVisibility::Hidden => self.active_budget_bytes,
        }
    }

    /// Returns the shared [`ViewportGeneration`] handle.
    pub fn viewport_gen(&self) -> ViewportGeneration {
        self.viewport_gen.clone()
    }

    /// Returns immutable access to the cross-tab [`LowResMipmapCache`].
    pub fn mipmaps(&self) -> &LowResMipmapCache {
        &self.mipmaps
    }

    /// Returns mutable access to the cross-tab [`LowResMipmapCache`].
    pub fn mipmaps_mut(&mut self) -> &mut LowResMipmapCache {
        &mut self.mipmaps
    }

    /// Handles a tab switch by bumping `viewport_gen` and immediately shedding the outgoing
    /// tab's high-DPI `512x512` tile pool while retaining its low-res mipmaps for `< 20 ms` restore.
    ///
    /// Returns `(new_generation, evicted_tile_count)`.
    pub fn on_tab_switch(
        &self,
        tile_cache: &mut SlidingWindowTileCache,
        outgoing_doc_id: Option<DocId>,
        visibility: OutgoingTabVisibility,
    ) -> (u64, usize) {
        let next_gen = self.viewport_gen.bump();
        let evicted = match (outgoing_doc_id, visibility) {
            (Some(doc_id), OutgoingTabVisibility::Hidden) => {
                tile_cache.shed_inactive_doc(doc_id, None)
            }
            _ => 0,
        };
        (next_gen, evicted)
    }

    /// Cleans up all high-DPI tiles and mipmaps when a document tab is permanently closed.
    pub fn on_doc_closed(&mut self, tile_cache: &mut SlidingWindowTileCache, doc_id: DocId) {
        let _ = tile_cache.remove_doc(doc_id);
        let _ = self.mipmaps.remove_doc(doc_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TILE_SIZE_PX;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn solid_mipmap(w: u32, h: u32, val: u8) -> MipmapBitmap {
        let len = (w as usize) * (h as usize) * 4;
        MipmapBitmap::new(w, h, vec![val; len]).expect("valid mipmap")
    }

    #[test]
    fn adaptive_budgets_match_ram_tiers() {
        assert_eq!(
            adaptive_tile_budget_bytes(None),
            GOVERNOR_DEFAULT_ACTIVE_BUDGET_BYTES
        );
        assert_eq!(
            adaptive_tile_budget_bytes(Some(16 * GIB)),
            GOVERNOR_HIGH_RAM_ACTIVE_BUDGET_BYTES
        );
        assert_eq!(
            adaptive_tile_budget_bytes(Some(32 * GIB)),
            GOVERNOR_HIGH_RAM_ACTIVE_BUDGET_BYTES
        );
        assert_eq!(
            adaptive_tile_budget_bytes(Some(8 * GIB)),
            GOVERNOR_LOW_RAM_ACTIVE_BUDGET_BYTES
        );
        assert_eq!(
            adaptive_tile_budget_bytes(Some(4 * GIB)),
            GOVERNOR_LOW_RAM_ACTIVE_BUDGET_BYTES
        );
    }

    #[test]
    fn mipmap_cache_enforces_24_mib_cap_and_fifo_eviction() {
        let cache = LowResMipmapCache::new(64 * 1024 * 1024);
        assert_eq!(
            cache.max_bytes(),
            MIPMAP_CACHE_MAX_BYTES,
            "mipmap cap must never exceed 24 MiB"
        );

        let mut tiny = LowResMipmapCache::new(200);
        assert!(tiny.insert(
            MipmapKey {
                doc_id: 1,
                page_index: 0,
                clean_level: 0,
                pg_dark: false
            },
            solid_mipmap(5, 5, 1) // 100 bytes
        ));
        assert!(tiny.insert(
            MipmapKey {
                doc_id: 1,
                page_index: 1,
                clean_level: 0,
                pg_dark: false
            },
            solid_mipmap(5, 5, 2) // 100 bytes
        ));
        assert!(tiny.insert(
            MipmapKey {
                doc_id: 2,
                page_index: 0,
                clean_level: 0,
                pg_dark: true
            },
            solid_mipmap(5, 5, 3) // evicts (1, 0)
        ));
        assert!(tiny
            .get(&MipmapKey {
                doc_id: 1,
                page_index: 0,
                clean_level: 0,
                pg_dark: false
            })
            .is_none());
        assert!(tiny
            .get(&MipmapKey {
                doc_id: 1,
                page_index: 1,
                clean_level: 0,
                pg_dark: false
            })
            .is_some());
        assert!(tiny.current_bytes() <= tiny.max_bytes());
        assert_eq!(tiny.remove_doc(1), 1);
        assert_eq!(tiny.len(), 1);
    }

    #[test]
    fn mipmap_bitmap_rejects_stride_mismatch() {
        assert!(MipmapBitmap::new(0, 10, Vec::new()).is_none());
        assert!(MipmapBitmap::new(10, 10, vec![0_u8; 10 * 10 * 4 - 1]).is_none());
    }

    #[test]
    fn viewport_gen_cancels_stale_non_mipmap_jobs_and_evicts_on_tab_switch() {
        let mut gov = MemoryGovernor::new(Some(16 * GIB));
        let mut tile_cache = SlidingWindowTileCache::new(gov.active_budget_bytes());

        let k1 = TileKey {
            doc_id: 1,
            page_index: 0,
            tile_x: 0,
            tile_y: 0,
            zoom_pct: 100,
            preset: RenderPreset::TypedAcademic,
        };
        let bmp = crate::TileBitmap::new(
            TILE_SIZE_PX,
            TILE_SIZE_PX,
            vec![0_u8; crate::TILE_BYTES_RGBA8],
        )
        .expect("tile");
        assert!(tile_cache.insert(k1, bmp));
        assert!(gov.mipmaps_mut().insert(
            MipmapKey {
                doc_id: 1,
                page_index: 0,
                clean_level: 0,
                pg_dark: false
            },
            solid_mipmap(32, 32, 7)
        ));

        let g1 = gov.viewport_gen().current();
        let stale_vis = GovernedJob {
            key: FilteredTileKey::from_tile_key(k1, 0, PageDarkMode::Off),
            priority: TilePriority::Visible,
            viewport_gen: g1,
        };
        let mip_job = GovernedJob {
            key: FilteredTileKey::from_tile_key(k1, 0, PageDarkMode::Off),
            priority: TilePriority::Mipmap,
            viewport_gen: g1,
        };

        let (g2, evicted) =
            gov.on_tab_switch(&mut tile_cache, Some(1), OutgoingTabVisibility::Hidden);
        assert!(g2 > g1);
        assert_eq!(evicted, 1, "outgoing tab high-DPI tiles evicted on switch");
        assert!(tile_cache.is_empty());
        assert!(
            gov.mipmaps()
                .get(&MipmapKey {
                    doc_id: 1,
                    page_index: 0,
                    clean_level: 0,
                    pg_dark: false
                })
                .is_some(),
            "low-res mipmap retained across tab switch for instant restore"
        );
        assert!(stale_vis.should_drop(g2));
        assert!(
            !mip_job.should_drop(g2),
            "low-res mipmap background job survives generation bump"
        );

        gov.on_doc_closed(&mut tile_cache, 1);
        assert!(gov.mipmaps().is_empty());
    }

    #[test]
    fn filtered_tile_key_distinguishes_cv_filters_and_zoom_bucket() {
        let base = TileKey {
            doc_id: 1,
            page_index: 3,
            tile_x: 1,
            tile_y: 2,
            zoom_pct: 102,
            preset: RenderPreset::ScannedNotes,
        };
        let k_a = FilteredTileKey::from_tile_key(base, 0, PageDarkMode::Off);
        let k_b = FilteredTileKey::from_tile_key(
            TileKey {
                zoom_pct: 100,
                ..base
            },
            0,
            PageDarkMode::Off,
        );
        let k_clean = FilteredTileKey::from_tile_key(base, 1, PageDarkMode::Off);
        let k_dark = FilteredTileKey::from_tile_key(base, 0, PageDarkMode::On);
        assert_eq!(k_a, k_b, "102% and 100% map to same 5% zoom bucket");
        assert_ne!(k_a, k_clean);
        assert_ne!(k_a, k_dark);
        assert_ne!(k_clean, k_dark);
    }

    #[test]
    fn priority_lanes_order_visible_before_mipmap_before_prefetch() {
        assert!(TilePriority::Visible < TilePriority::Mipmap);
        assert!(TilePriority::Mipmap < TilePriority::PrefetchNear);
        assert!(TilePriority::PrefetchNear < TilePriority::PrefetchOuter);
    }
}
