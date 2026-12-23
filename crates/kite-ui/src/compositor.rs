//! Damage-driven page layout calculation, visible `512x512` tile composition,
//! and high-DPI Exam-Mode Pin Snippet bitmap capture.

use std::collections::{HashMap, VecDeque};

use image::RgbaImage;
use kite_core_types::{
    DocId, EngineError, PageIndex, PageMetrics, PageRectPt, ReadingMode, RenderPreset,
    RenderRequest, TileBitmap, TileKey, TilePriority, MAX_ZOOM_PCT, MIN_ZOOM_PCT, TILE_SIZE_PX,
};
use kite_ml::{deskew_image, diagram_preserving_dark_mode, enhance_scanned_page};
use kite_pdf_engine::{validate_rgba_stride, PdfEngine};
use kite_tile_cache::{FilteredTileKey, PageDarkMode};
use slint::{Image, Rgba8Pixel, SharedPixelBuffer};

use crate::UiError;

/// Spacing between adjacent pages and canvas edges in logical pixels.
pub const PAGE_GAP_PX: f32 = 16.0;

/// Visible viewport rectangle in document-canvas pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportWindow {
    /// Horizontal scroll offset in device-independent pixels.
    pub scroll_x_px: f32,
    /// Vertical scroll offset in device-independent pixels.
    pub scroll_y_px: f32,
    /// Visible viewport width in device-independent pixels.
    pub width_px: f32,
    /// Visible viewport height in device-independent pixels.
    pub height_px: f32,
}

/// Per-pass rendering configuration for [`compose_visible_tiles_in_viewport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileComposeConfig {
    /// Effective zoom percentage clamped to `MIN_ZOOM_PCT..=MAX_ZOOM_PCT`.
    pub zoom_pct: u16,
    /// Document rendering optimization preset.
    pub preset: RenderPreset,
    /// Clockwise page rotation in 90-degree increments (`0..4`).
    pub rotation_steps_cw: u8,
    /// Optional pure-Rust classical CV filters applied per visible tile.
    pub filters: TileFilterOptions,
}

impl Default for TileComposeConfig {
    fn default() -> Self {
        Self {
            zoom_pct: 100,
            preset: RenderPreset::default(),
            rotation_steps_cw: 0,
            filters: TileFilterOptions::default(),
        }
    }
}

/// Returns the maximum horizontal canvas extent in logical pixels across `layouts`,
/// including the trailing [`PAGE_GAP_PX`] margin.
pub fn max_content_width_px(layouts: &[PageLayoutRect]) -> f32 {
    layouts
        .iter()
        .map(|r| r.x_px + r.width_px + PAGE_GAP_PX)
        .fold(0.0_f32, f32::max)
}

/// Target zoom percentage (`250%`) used to capture crisp Exam-Mode Pin Snippet crops.
const PIN_CAPTURE_ZOOM_PCT: u16 = 250;

/// Maximum pixel dimension along either edge for a captured Pin Snippet bitmap
/// (`960 px` caps each raw buffer to `<= 3.5 MiB`, saving 44% RAM vs `1280 px`).
const MAX_PIN_CAPTURE_EDGE_PX: u32 = 960;

/// Laid-out page rectangle in document-canvas pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageLayoutRect {
    /// Zero-based PDF page index.
    pub page_index: PageIndex,
    /// Left edge of the page card in canvas pixels.
    pub x_px: f32,
    /// Top edge of the page card in canvas pixels.
    pub y_px: f32,
    /// Page display width in canvas pixels.
    pub width_px: f32,
    /// Page display height in canvas pixels.
    pub height_px: f32,
    /// Effective scale factor in pixels per PostScript point.
    pub scale_px_per_pt: f32,
}

/// Composed visible `512x512` (or clipped edge) tile ready for Slint rendering.
#[derive(Debug, Clone)]
pub struct ComposedTile {
    /// Cache key identifying the tile coordinates and zoom scale.
    pub key: TileKey,
    /// Left edge in canvas pixels.
    pub x_px: f32,
    /// Top edge in canvas pixels.
    pub y_px: f32,
    /// Tile width in canvas pixels.
    pub width_px: f32,
    /// Tile height in canvas pixels.
    pub height_px: f32,
    /// GPU/RGBA8 image handle passed directly to Slint `Image` quads.
    pub image: Image,
}

/// Computes canvas page rectangles for all pages, using `focused_page` and `canvas_height_px`
/// when `mode` is [`ReadingMode::SinglePage`] to isolate a single centered page.
pub fn compute_page_layouts_for_view(
    pages: &[PageMetrics],
    mode: ReadingMode,
    zoom_pct: u16,
    rotation_steps_cw: u8,
    canvas_width_px: f32,
    canvas_height_px: f32,
    focused_page: PageIndex,
) -> (Vec<PageLayoutRect>, f32) {
    if mode != ReadingMode::SinglePage || pages.is_empty() {
        return compute_page_layouts(pages, mode, zoom_pct, rotation_steps_cw, canvas_width_px);
    }

    let clamped_zoom = zoom_pct.clamp(MIN_ZOOM_PCT, MAX_ZOOM_PCT);
    let scale = f32::from(clamped_zoom) / 100.0;
    let safe_vp_w = if canvas_width_px.is_finite() {
        canvas_width_px.max(1.0)
    } else {
        1.0
    };
    let safe_vp_h = if canvas_height_px.is_finite() {
        canvas_height_px.max(1.0)
    } else {
        1.0
    };

    let page = pages
        .iter()
        .find(|p| p.page_index == focused_page)
        .copied()
        .unwrap_or(pages[0]);
    let (w_px, h_px) = oriented_pixel_size(page, scale, rotation_steps_cw);
    let x_px = ((safe_vp_w - w_px) * 0.5).max(PAGE_GAP_PX);
    let y_px = ((safe_vp_h - h_px) * 0.5).max(PAGE_GAP_PX);
    let total_h = (y_px + h_px + PAGE_GAP_PX).max(safe_vp_h);

    (
        vec![PageLayoutRect {
            page_index: page.page_index,
            x_px,
            y_px,
            width_px: w_px,
            height_px: h_px,
            scale_px_per_pt: scale,
        }],
        total_h,
    )
}

/// Computes canvas positions for all `pages` according to `mode`, `zoom_pct`,
/// clockwise `rotation_steps_cw`, and `viewport_w_px`, returning `(rects, total_content_height_px)`.
pub fn compute_page_layouts(
    pages: &[PageMetrics],
    mode: ReadingMode,
    zoom_pct: u16,
    rotation_steps_cw: u8,
    viewport_w_px: f32,
) -> (Vec<PageLayoutRect>, f32) {
    if pages.is_empty() {
        return (Vec::new(), 0.0);
    }

    let clamped_zoom = zoom_pct.clamp(MIN_ZOOM_PCT, MAX_ZOOM_PCT);
    let scale = f32::from(clamped_zoom) / 100.0;
    let safe_vp_w = if viewport_w_px.is_finite() {
        viewport_w_px.max(1.0)
    } else {
        1.0
    };

    let mut rects = Vec::with_capacity(pages.len());
    let mut cursor_y = PAGE_GAP_PX;

    match mode {
        ReadingMode::Continuous | ReadingMode::SinglePage => {
            for page in pages {
                let (w_px, h_px) = oriented_pixel_size(*page, scale, rotation_steps_cw);
                let x_px = ((safe_vp_w - w_px) * 0.5).max(PAGE_GAP_PX);
                rects.push(PageLayoutRect {
                    page_index: page.page_index,
                    x_px,
                    y_px: cursor_y,
                    width_px: w_px,
                    height_px: h_px,
                    scale_px_per_pt: scale,
                });
                cursor_y += h_px + PAGE_GAP_PX;
            }
        }
        ReadingMode::TwoPageSpread | _ => {
            let mut idx = 0usize;
            while idx < pages.len() {
                let left = pages[idx];
                let (lw, lh) = oriented_pixel_size(left, scale, rotation_steps_cw);
                let right_opt = pages.get(idx + 1).copied();

                if let Some(right) = right_opt {
                    let (rw, rh) = oriented_pixel_size(right, scale, rotation_steps_cw);
                    let row_h = lh.max(rh);
                    let spread_w = lw + PAGE_GAP_PX + rw;
                    let start_x = ((safe_vp_w - spread_w) * 0.5).max(PAGE_GAP_PX);

                    rects.push(PageLayoutRect {
                        page_index: left.page_index,
                        x_px: start_x,
                        y_px: cursor_y + (row_h - lh) * 0.5,
                        width_px: lw,
                        height_px: lh,
                        scale_px_per_pt: scale,
                    });
                    rects.push(PageLayoutRect {
                        page_index: right.page_index,
                        x_px: start_x + lw + PAGE_GAP_PX,
                        y_px: cursor_y + (row_h - rh) * 0.5,
                        width_px: rw,
                        height_px: rh,
                        scale_px_per_pt: scale,
                    });
                    cursor_y += row_h + PAGE_GAP_PX;
                    idx += 2;
                } else {
                    let x_px = ((safe_vp_w - lw) * 0.5).max(PAGE_GAP_PX);
                    rects.push(PageLayoutRect {
                        page_index: left.page_index,
                        x_px,
                        y_px: cursor_y,
                        width_px: lw,
                        height_px: lh,
                        scale_px_per_pt: scale,
                    });
                    cursor_y += lh + PAGE_GAP_PX;
                    idx += 1;
                }
            }
        }
    }

    (rects, cursor_y.max(PAGE_GAP_PX))
}

/// Composes visible `512x512` PDF tiles intersecting `[scroll_y_px, scroll_y_px + viewport_h_px]`
/// and triggers bounded `viewport ± 2` prefetching on `engine`.
///
/// # Errors
/// Returns [`UiError::Engine`] if `PDFium` fails to rasterize a visible tile or `doc_id` is invalid.
pub fn compose_visible_tiles(
    engine: &PdfEngine,
    doc_id: DocId,
    layouts: &[PageLayoutRect],
    scroll_y_px: f32,
    viewport_h_px: f32,
    zoom_pct: u16,
    preset: RenderPreset,
) -> Result<Vec<ComposedTile>, UiError> {
    compose_visible_tiles_with_rotation(
        engine,
        doc_id,
        layouts,
        scroll_y_px,
        viewport_h_px,
        zoom_pct,
        preset,
        0,
    )
}

/// Default maximum number of rotated and CV-filtered Slint [`Image`] handles cached in memory.
/// Tightened (`12` single / `8` Split) to keep 5-tab + Split View + Pin RSS strictly `< 500 MB`.
pub const DEFAULT_TILE_IMAGE_CACHE_ENTRIES: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ProcessedTileKey {
    filtered: FilteredTileKey,
    rotation_steps_cw: u8,
}

impl ProcessedTileKey {
    fn from_tile(tile: TileKey, rotation_steps_cw: u8, filters: TileFilterOptions) -> Self {
        let dark = if filters.page_dark_mode {
            PageDarkMode::On
        } else {
            PageDarkMode::Off
        };
        let clean_level = u8::from(filters.scan_clean);
        Self {
            filtered: FilteredTileKey::from_tile_key(tile, clean_level, dark),
            rotation_steps_cw: rotation_steps_cw % 4,
        }
    }
}

/// Bounded FIFO cache for rotated and CV-filtered Slint [`Image`] tile textures.
///
/// Prevents per-frame recomputation of `deskew_image`, `enhance_scanned_page`,
/// `diagram_preserving_dark_mode`, and CPU pixel rotation across steady pan/scroll ticks.
#[derive(Debug)]
pub struct TileImageCache {
    max_entries: usize,
    entries: HashMap<ProcessedTileKey, Image>,
    fifo: VecDeque<ProcessedTileKey>,
}

impl Default for TileImageCache {
    fn default() -> Self {
        Self::new(DEFAULT_TILE_IMAGE_CACHE_ENTRIES)
    }
}

impl TileImageCache {
    /// Constructs a bounded [`TileImageCache`] retaining up to `max_entries` Slint images.
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: HashMap::new(),
            fifo: VecDeque::new(),
        }
    }

    /// Returns the number of cached processed tile images.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no processed tile images are cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Drops every cached Slint [`Image`] and shrinks backing map/deque allocations.
    pub fn clear_and_shrink(&mut self) {
        self.entries.clear();
        self.entries.shrink_to_fit();
        self.fifo.clear();
        self.fifo.shrink_to_fit();
    }

    /// Evicts cached images for `doc_id` outside `[min_visible - radius, max_visible + radius]`.
    pub fn evict_outside_window(
        &mut self,
        doc_id: DocId,
        min_visible: PageIndex,
        max_visible: PageIndex,
        radius: u32,
    ) {
        let low = min_visible.saturating_sub(radius);
        let high = max_visible.saturating_add(radius);
        let entries = &mut self.entries;
        self.fifo.retain(|k| {
            let keep = k.filtered.doc_id != doc_id
                || (k.filtered.page_index >= low && k.filtered.page_index <= high);
            if !keep {
                entries.remove(k);
            }
            keep
        });
    }

    /// Removes all cached images associated with `doc_id`.
    pub fn remove_doc(&mut self, doc_id: DocId) {
        let entries = &mut self.entries;
        self.fifo.retain(|k| {
            let keep = k.filtered.doc_id != doc_id;
            if !keep {
                entries.remove(k);
            }
            keep
        });
    }

    /// Clears all cached processed tile images.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.fifo.clear();
    }

    /// Permanently updates `max_entries` and immediately evicts oldest entries down to the cap.
    pub fn set_max_entries(&mut self, max_entries: usize) {
        let cap = max_entries.max(1);
        self.max_entries = cap;
        while self.fifo.len() > cap {
            let Some(oldest) = self.fifo.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
    }

    /// Trims cached Slint images down to `max_entries` using FIFO eviction (used on Split View).
    pub fn evict_to_max(&mut self, max_entries: usize) {
        self.set_max_entries(max_entries);
    }

    /// Finds any cached processed image for `(doc_id, page_index, tile_x, tile_y, rot, filters)`
    /// regardless of zoom bucket — used during `PrefetchMode::Deferred` zoom ticks so `PgDark`
    /// zooms smoothly without running CPU inversion on the UI thread.
    fn find_any_zoom_variant(
        &self,
        tile: TileKey,
        rot: u8,
        filters: TileFilterOptions,
    ) -> Option<Image> {
        let clean_level = u8::from(filters.scan_clean);
        let pg_dark = filters.page_dark_mode;
        let rot_norm = rot % 4;
        self.entries
            .iter()
            .find(|(k, _)| {
                k.filtered.doc_id == tile.doc_id
                    && k.filtered.page_index == tile.page_index
                    && k.filtered.tile_x == tile.tile_x
                    && k.filtered.tile_y == tile.tile_y
                    && k.filtered.preset == tile.preset
                    && k.filtered.clean_level == clean_level
                    && k.filtered.pg_dark == pg_dark
                    && k.rotation_steps_cw == rot_norm
            })
            .map(|(_, img)| img.clone())
    }

    fn get_or_insert_with(
        &mut self,
        key: ProcessedTileKey,
        build: impl FnOnce() -> Image,
    ) -> Image {
        if let Some(existing) = self.entries.get(&key) {
            return existing.clone();
        }
        let image = build();
        while self.fifo.len() >= self.max_entries {
            let Some(oldest) = self.fifo.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
        self.entries.insert(key, image.clone());
        self.fifo.push_back(key);
        image
    }
}

/// Optional pure-Rust classical CV filters applied per visible tile during composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TileFilterOptions {
    /// Gamma contrast + neutral background whitening for faint/dingy scanned notes.
    pub scan_clean: bool,
    /// Diagram-preserving dark-mode luminance inversion for comfortable night reading.
    pub page_dark_mode: bool,
}

/// Composes visible `512x512` PDF tiles while applying `rotation_steps_cw` (`0..4`)
/// clockwise rotation in `90°` increments.
///
/// # Errors
/// Returns [`UiError::Engine`] if `PDFium` fails to rasterize a visible tile or `doc_id` is invalid.
#[expect(
    clippy::too_many_arguments,
    reason = "compositor pass requires explicit viewport, zoom, preset, and rotation parameters"
)]
pub fn compose_visible_tiles_with_rotation(
    engine: &PdfEngine,
    doc_id: DocId,
    layouts: &[PageLayoutRect],
    scroll_y_px: f32,
    viewport_h_px: f32,
    zoom_pct: u16,
    preset: RenderPreset,
    rotation_steps_cw: u8,
) -> Result<Vec<ComposedTile>, UiError> {
    compose_visible_tiles_with_filters(
        engine,
        doc_id,
        layouts,
        scroll_y_px,
        viewport_h_px,
        zoom_pct,
        preset,
        rotation_steps_cw,
        TileFilterOptions::default(),
    )
}

/// Composes visible `512x512` PDF tiles with rotation and pure-Rust CV filters.
///
/// # Errors
/// Returns [`UiError::Engine`] if `PDFium` fails to rasterize a visible tile or `doc_id` is invalid.
#[expect(
    clippy::too_many_arguments,
    reason = "compositor pass requires explicit viewport, zoom, preset, rotation, and CV filter options"
)]
pub fn compose_visible_tiles_with_filters(
    engine: &PdfEngine,
    doc_id: DocId,
    layouts: &[PageLayoutRect],
    scroll_y_px: f32,
    viewport_h_px: f32,
    zoom_pct: u16,
    preset: RenderPreset,
    rotation_steps_cw: u8,
    filters: TileFilterOptions,
) -> Result<Vec<ComposedTile>, UiError> {
    compose_visible_tiles_in_viewport(
        engine,
        doc_id,
        layouts,
        ViewportWindow {
            scroll_x_px: 0.0,
            scroll_y_px,
            width_px: f32::MAX,
            height_px: viewport_h_px,
        },
        TileComposeConfig {
            zoom_pct,
            preset,
            rotation_steps_cw,
            filters,
        },
    )
}

#[derive(Clone, Copy)]
struct TileCullRect {
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
}

fn image_for_tile(
    bitmap: &TileBitmap,
    key: TileKey,
    rot: u8,
    filters: TileFilterOptions,
    prefetch: PrefetchMode,
    mut image_cache: Option<&mut TileImageCache>,
) -> Image {
    let processed_key = ProcessedTileKey::from_tile(key, rot, filters);
    if let Some(ref mut cache) = image_cache {
        if let Some(hit) = cache.entries.get(&processed_key) {
            return hit.clone();
        }
        // During active zoom debounce ticks, avoid running CPU CV filters (`PgDark`/`Clean`)
        // synchronously on the UI thread; reuse any cached inverted tile for this slot instead.
        if prefetch == PrefetchMode::Deferred && (filters.page_dark_mode || filters.scan_clean) {
            if let Some(prev) = cache.find_any_zoom_variant(key, rot, filters) {
                return prev;
            }
            return bitmap_to_rotated_slint_image(bitmap, rot);
        }
        cache.get_or_insert_with(processed_key, || {
            bitmap_to_filtered_rotated_slint_image(bitmap, rot, filters)
        })
    } else if prefetch == PrefetchMode::Deferred && (filters.page_dark_mode || filters.scan_clean) {
        bitmap_to_rotated_slint_image(bitmap, rot)
    } else {
        bitmap_to_filtered_rotated_slint_image(bitmap, rot, filters)
    }
}

struct PageComposeCtx<'a> {
    engine: &'a PdfEngine,
    doc_id: DocId,
    layout: &'a PageLayoutRect,
    cull: TileCullRect,
    config: TileComposeConfig,
    prefetch: PrefetchMode,
}

struct MissedTileSpec {
    key: TileKey,
    x_px: f32,
    y_px: f32,
    width_px: u32,
    height_px: u32,
}

fn push_stale_fallback_tiles(
    ctx: &PageComposeCtx<'_>,
    raw_page_px: (u32, u32),
    image_cache: &mut Option<&mut TileImageCache>,
    tiles: &mut Vec<ComposedTile>,
) -> Result<bool, UiError> {
    let (raw_px_w, raw_px_h) = raw_page_px;
    let rot = ctx.config.rotation_steps_cw % 4;
    let stale = ctx.engine.get_stale_fallback_tiles(
        ctx.doc_id,
        ctx.layout.page_index,
        ctx.config.zoom_pct,
        ctx.config.preset,
    )?;
    if stale.is_empty() {
        return Ok(false);
    }

    let mut emitted_any = false;
    for (stale_key, stale_bmp) in stale {
        let zoom_ratio = f32::from(ctx.config.zoom_pct) / f32::from(stale_key.zoom_pct.max(1));
        if !zoom_ratio.is_finite() || zoom_ratio <= 0.0 {
            continue;
        }
        let stale_raw_w = positive_rounded_u32(u32_to_f32_px(raw_px_w) / zoom_ratio);
        let stale_raw_h = positive_rounded_u32(u32_to_f32_px(raw_px_h) / zoom_ratio);
        let stale_raw_x = u32::from(stale_key.tile_x).saturating_mul(TILE_SIZE_PX);
        let stale_raw_y = u32::from(stale_key.tile_y).saturating_mul(TILE_SIZE_PX);
        let (stale_disp_x, stale_disp_y, stale_disp_w, stale_disp_h) = rotated_subrect(
            stale_raw_x,
            stale_raw_y,
            stale_bmp.width(),
            stale_bmp.height(),
            stale_raw_w,
            stale_raw_h,
            rot,
        );

        let disp_total_w = if rot % 2 == 1 {
            u32_to_f32_px(stale_raw_h)
        } else {
            u32_to_f32_px(stale_raw_w)
        };
        let disp_total_h = if rot % 2 == 1 {
            u32_to_f32_px(stale_raw_w)
        } else {
            u32_to_f32_px(stale_raw_h)
        };
        let scale_x = ctx.layout.width_px / disp_total_w.max(1.0);
        let scale_y = ctx.layout.height_px / disp_total_h.max(1.0);

        let screen_left = ctx.layout.x_px + u32_to_f32_px(stale_disp_x) * scale_x;
        let screen_top = ctx.layout.y_px + u32_to_f32_px(stale_disp_y) * scale_y;
        let width_px = u32_to_f32_px(stale_disp_w) * scale_x;
        let height_px = u32_to_f32_px(stale_disp_h) * scale_y;
        if screen_top + height_px <= ctx.cull.top
            || screen_top >= ctx.cull.bottom
            || screen_left + width_px <= ctx.cull.left
            || screen_left >= ctx.cull.right
        {
            continue;
        }

        let image = image_for_tile(
            &stale_bmp,
            stale_key,
            rot,
            ctx.config.filters,
            ctx.prefetch,
            image_cache.as_deref_mut(),
        );
        tiles.push(ComposedTile {
            key: stale_key,
            x_px: screen_left,
            y_px: screen_top,
            width_px,
            height_px,
            image,
        });
        emitted_any = true;
    }

    Ok(emitted_any)
}

fn render_missed_tiles_sync(
    ctx: &PageComposeCtx<'_>,
    missed: Vec<MissedTileSpec>,
    image_cache: &mut Option<&mut TileImageCache>,
    tiles: &mut Vec<ComposedTile>,
) -> Result<(), UiError> {
    let rot = ctx.config.rotation_steps_cw % 4;
    for spec in missed {
        let bitmap = ctx.engine.get_or_render_tile(RenderRequest {
            key: spec.key,
            priority: TilePriority::Visible,
            preset: ctx.config.preset,
        })?;
        let image = image_for_tile(
            &bitmap,
            spec.key,
            rot,
            ctx.config.filters,
            ctx.prefetch,
            image_cache.as_deref_mut(),
        );
        tiles.push(ComposedTile {
            key: spec.key,
            x_px: spec.x_px,
            y_px: spec.y_px,
            width_px: u32_to_f32_px(spec.width_px),
            height_px: u32_to_f32_px(spec.height_px),
            image,
        });
    }
    Ok(())
}

fn compose_layout_tiles(
    ctx: &PageComposeCtx<'_>,
    mut image_cache: Option<&mut TileImageCache>,
    tiles: &mut Vec<ComposedTile>,
) -> Result<(), UiError> {
    let rot = ctx.config.rotation_steps_cw % 4;
    let disp_px_w = positive_rounded_u32(ctx.layout.width_px);
    let disp_px_h = positive_rounded_u32(ctx.layout.height_px);
    let (raw_px_w, raw_px_h) = if rot % 2 == 1 {
        (disp_px_h, disp_px_w)
    } else {
        (disp_px_w, disp_px_h)
    };

    let cols = raw_px_w.div_ceil(TILE_SIZE_PX);
    let rows = raw_px_h.div_ceil(TILE_SIZE_PX);
    let mut cached_hits: Vec<ComposedTile> = Vec::new();
    let mut missed_tiles: Vec<MissedTileSpec> = Vec::new();

    for row in 0..rows {
        let Ok(row_u16) = u16::try_from(row) else {
            break;
        };
        for col in 0..cols {
            let Ok(col_u16) = u16::try_from(col) else {
                break;
            };

            let raw_x = col * TILE_SIZE_PX;
            let raw_y = row * TILE_SIZE_PX;
            let raw_w = (raw_px_w - raw_x).min(TILE_SIZE_PX);
            let raw_h = (raw_px_h - raw_y).min(TILE_SIZE_PX);
            let (disp_x, disp_y, disp_w, disp_h) =
                rotated_subrect(raw_x, raw_y, raw_w, raw_h, raw_px_w, raw_px_h, rot);

            let tile_screen_left = ctx.layout.x_px + u32_to_f32_px(disp_x);
            let tile_screen_right = tile_screen_left + u32_to_f32_px(disp_w);
            let tile_screen_top = ctx.layout.y_px + u32_to_f32_px(disp_y);
            let tile_screen_bottom = tile_screen_top + u32_to_f32_px(disp_h);
            if tile_screen_bottom <= ctx.cull.top
                || tile_screen_top >= ctx.cull.bottom
                || tile_screen_right <= ctx.cull.left
                || tile_screen_left >= ctx.cull.right
            {
                continue;
            }

            let key = TileKey {
                doc_id: ctx.doc_id,
                page_index: ctx.layout.page_index,
                tile_x: col_u16,
                tile_y: row_u16,
                zoom_pct: ctx.config.zoom_pct,
                preset: ctx.config.preset,
            };

            if let Some(bitmap) = ctx.engine.try_get_cached_tile(&key)? {
                let image = image_for_tile(
                    &bitmap,
                    key,
                    rot,
                    ctx.config.filters,
                    ctx.prefetch,
                    image_cache.as_deref_mut(),
                );
                cached_hits.push(ComposedTile {
                    key,
                    x_px: tile_screen_left,
                    y_px: tile_screen_top,
                    width_px: u32_to_f32_px(disp_w),
                    height_px: u32_to_f32_px(disp_h),
                    image,
                });
            } else {
                missed_tiles.push(MissedTileSpec {
                    key,
                    x_px: tile_screen_left,
                    y_px: tile_screen_top,
                    width_px: disp_w,
                    height_px: disp_h,
                });
            }
        }
    }

    if !missed_tiles.is_empty()
        && !push_stale_fallback_tiles(ctx, (raw_px_w, raw_px_h), &mut image_cache, tiles)?
    {
        render_missed_tiles_sync(ctx, missed_tiles, &mut image_cache, tiles)?;
    }

    tiles.extend(cached_hits);
    Ok(())
}

/// Composes visible `512x512` PDF tiles intersecting the 2D `viewport` window,
/// culling off-screen pages and off-screen tile columns/rows before rasterization.
///
/// Reuses filtered/rotated Slint [`Image`] handles from `image_cache` on repeat frames,
/// renders scaled stale-zoom fallback tiles during active zoom without blocking, and triggers
/// non-blocking `viewport ± 2` background prefetching.
///
/// # Errors
/// Returns [`UiError::Engine`] if `PDFium` fails to rasterize a visible tile or `doc_id` is invalid.
/// Whether a compositor pass schedules asynchronous `viewport ± 2` background prefetching.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefetchMode {
    /// Normal steady-state rendering: evict out-of-window tiles and enqueue background prefetch.
    Enabled,
    /// Active zoom gesture debounce: serve instant GPU-scaled cached/stale tiles without prefetch.
    Deferred,
}

/// Composes visible `512x512` PDF tiles with explicit debounce control: when `prefetch`
/// is [`PrefetchMode::Deferred`] (during active `Ctrl+Scroll`/pinch gestures), serves instant
/// GPU-scaled cached or stale-zoom fallback tiles without queuing fresh `PDFium` prefetch work.
///
/// # Errors
/// Returns [`UiError::Engine`] if `PDFium` fails to rasterize a visible tile or `doc_id` is invalid.
pub fn compose_visible_tiles_in_viewport_debounced(
    engine: &PdfEngine,
    doc_id: DocId,
    layouts: &[PageLayoutRect],
    viewport: ViewportWindow,
    config: TileComposeConfig,
    image_cache: &mut TileImageCache,
    prefetch: PrefetchMode,
) -> Result<Vec<ComposedTile>, UiError> {
    compose_visible_tiles_inner(
        engine,
        doc_id,
        layouts,
        viewport,
        config,
        Some(image_cache),
        prefetch,
    )
}

/// Composes visible `512x512` PDF tiles with `image_cache` reuse and async `viewport ± 2` prefetch.
///
/// # Errors
/// Returns [`UiError::Engine`] if `PDFium` fails to rasterize a visible tile or `doc_id` is invalid.
pub fn compose_visible_tiles_in_viewport_cached(
    engine: &PdfEngine,
    doc_id: DocId,
    layouts: &[PageLayoutRect],
    viewport: ViewportWindow,
    config: TileComposeConfig,
    image_cache: &mut TileImageCache,
) -> Result<Vec<ComposedTile>, UiError> {
    compose_visible_tiles_inner(
        engine,
        doc_id,
        layouts,
        viewport,
        config,
        Some(image_cache),
        PrefetchMode::Enabled,
    )
}

/// Composes visible `512x512` PDF tiles intersecting the 2D `viewport` window,
/// culling off-screen pages and off-screen tile columns/rows before rasterization.
///
/// Emits [`ComposedTile::x_px`] and [`ComposedTile::y_px`] in document-canvas coordinates
/// (subtracting `scroll_x_px` / `scroll_y_px` is handled by the Slint viewport surface).
///
/// # Errors
/// Returns [`UiError::Engine`] if `PDFium` fails to rasterize a visible tile or `doc_id` is invalid.
pub fn compose_visible_tiles_in_viewport(
    engine: &PdfEngine,
    doc_id: DocId,
    layouts: &[PageLayoutRect],
    viewport: ViewportWindow,
    config: TileComposeConfig,
) -> Result<Vec<ComposedTile>, UiError> {
    compose_visible_tiles_inner(
        engine,
        doc_id,
        layouts,
        viewport,
        config,
        None,
        PrefetchMode::Enabled,
    )
}

fn compose_visible_tiles_inner(
    engine: &PdfEngine,
    doc_id: DocId,
    layouts: &[PageLayoutRect],
    viewport: ViewportWindow,
    config: TileComposeConfig,
    mut image_cache: Option<&mut TileImageCache>,
    prefetch: PrefetchMode,
) -> Result<Vec<ComposedTile>, UiError> {
    if layouts.is_empty()
        || !viewport.width_px.is_finite()
        || viewport.width_px <= 0.0
        || !viewport.height_px.is_finite()
        || viewport.height_px <= 0.0
    {
        return Ok(Vec::new());
    }

    let safe_scroll_x = if viewport.scroll_x_px.is_finite() {
        viewport.scroll_x_px.max(0.0)
    } else {
        0.0
    };
    let safe_scroll_y = if viewport.scroll_y_px.is_finite() {
        viewport.scroll_y_px.max(0.0)
    } else {
        0.0
    };
    let cull = TileCullRect {
        left: safe_scroll_x,
        right: if viewport.width_px >= f32::MAX - safe_scroll_x {
            f32::MAX
        } else {
            safe_scroll_x + viewport.width_px
        },
        top: safe_scroll_y,
        bottom: if viewport.height_px >= f32::MAX - safe_scroll_y {
            f32::MAX
        } else {
            safe_scroll_y + viewport.height_px
        },
    };

    let mut tiles = Vec::new();
    let mut min_vis: Option<PageIndex> = None;
    let mut max_vis: Option<PageIndex> = None;

    for layout in layouts {
        if layout.y_px + layout.height_px <= cull.top
            || layout.y_px >= cull.bottom
            || layout.x_px + layout.width_px <= cull.left
            || layout.x_px >= cull.right
        {
            continue;
        }

        min_vis = Some(min_vis.map_or(layout.page_index, |m| m.min(layout.page_index)));
        max_vis = Some(max_vis.map_or(layout.page_index, |m| m.max(layout.page_index)));
        compose_layout_tiles(
            &PageComposeCtx {
                engine,
                doc_id,
                layout,
                cull,
                config,
                prefetch,
            },
            image_cache.as_deref_mut(),
            &mut tiles,
        )?;
    }

    if let (Some(min_p), Some(max_p)) = (min_vis, max_vis) {
        if prefetch == PrefetchMode::Enabled {
            let key = crate::perf_state::PrefetchKey {
                doc_id,
                min_page: min_p,
                max_page: max_p,
                zoom_pct: config.zoom_pct,
                preset: config.preset,
            };
            // Deduplicate identical viewport states so idle frames NEVER loop
            // `sync_ui -> prefetch_window_async -> notify_damage -> tile_cache_damaged`.
            if crate::perf_state::should_dispatch_compositor_prefetch(key) {
                let _ = engine.evict_outside_window(doc_id, min_p, max_p);
                if let Some(cache) = image_cache {
                    cache.evict_outside_window(doc_id, min_p, max_p, 1);
                }
                let _ = engine.prefetch_window_async(
                    doc_id,
                    min_p,
                    max_p,
                    config.zoom_pct,
                    config.preset,
                );
            }
        }
    }

    Ok(tiles)
}

/// Captures a high-DPI (`250%`) cropped raw RGBA8 buffer for pin snippets or on-demand OCR.
///
/// Captures a high-DPI (`250%`) cropped RGBA region, optionally applying clockwise page
/// rotation, scan deskew/cleanup, and diagram-preserving page dark mode.
///
/// # Errors
/// Returns [`UiError::InvalidPinRegion`] if `region_pt` is empty or non-finite,
/// or [`UiError::Engine`] if `PDFium` fails to rasterize an intersecting tile.
pub fn capture_region_rgba_with_options(
    engine: &PdfEngine,
    doc_id: DocId,
    page_index: PageIndex,
    region_pt: PageRectPt,
    preset: RenderPreset,
    rotation_steps_cw: u8,
    filters: TileFilterOptions,
) -> Result<(Vec<u8>, u32, u32), UiError> {
    if !region_pt.left.is_finite()
        || !region_pt.top.is_finite()
        || !region_pt.right.is_finite()
        || !region_pt.bottom.is_finite()
        || region_pt.right <= region_pt.left
        || region_pt.bottom <= region_pt.top
    {
        return Err(UiError::InvalidPinRegion);
    }

    let scale = f32::from(PIN_CAPTURE_ZOOM_PCT) / 100.0;
    let px_left = positive_floor_u32(region_pt.left.max(0.0) * scale);
    let px_top = positive_floor_u32(region_pt.top.max(0.0) * scale);
    let px_right = positive_ceil_u32(region_pt.right.max(0.0) * scale).max(px_left + 1);
    let px_bottom = positive_ceil_u32(region_pt.bottom.max(0.0) * scale).max(px_top + 1);

    let crop_w = (px_right - px_left).clamp(1, MAX_PIN_CAPTURE_EDGE_PX);
    let crop_h = (px_bottom - px_top).clamp(1, MAX_PIN_CAPTURE_EDGE_PX);
    let crop_right = px_left + crop_w;
    let crop_bottom = px_top + crop_h;

    let col_start = px_left / TILE_SIZE_PX;
    let col_end = (crop_right - 1) / TILE_SIZE_PX;
    let row_start = px_top / TILE_SIZE_PX;
    let row_end = (crop_bottom - 1) / TILE_SIZE_PX;

    let mut out = vec![255_u8; (crop_w as usize) * (crop_h as usize) * 4];

    for row in row_start..=row_end {
        let Ok(row_u16) = u16::try_from(row) else {
            break;
        };
        for col in col_start..=col_end {
            let Ok(col_u16) = u16::try_from(col) else {
                break;
            };

            let req = RenderRequest {
                key: TileKey {
                    doc_id,
                    page_index,
                    tile_x: col_u16,
                    tile_y: row_u16,
                    zoom_pct: PIN_CAPTURE_ZOOM_PCT,
                    preset,
                },
                priority: TilePriority::Visible,
                preset,
            };

            let bitmap = match engine.render_tile_uncached(req) {
                Ok(bmp) => bmp,
                Err(EngineError::InvalidBitmapDimensions { .. }) => continue,
                Err(err) => return Err(UiError::Engine(err)),
            };

            let tile_left = col * TILE_SIZE_PX;
            let tile_top = row * TILE_SIZE_PX;
            let tile_right = tile_left + bitmap.width();
            let tile_bottom = tile_top + bitmap.height();

            let copy_left = px_left.max(tile_left);
            let copy_top = px_top.max(tile_top);
            let copy_right = crop_right.min(tile_right);
            let copy_bottom = crop_bottom.min(tile_bottom);

            if copy_left >= copy_right || copy_top >= copy_bottom {
                continue;
            }

            let span_px = (copy_right - copy_left) as usize;
            let src = bitmap.rgba();
            let src_stride = bitmap.width() as usize * 4;
            let dst_stride = crop_w as usize * 4;

            for y in copy_top..copy_bottom {
                let src_row = (y - tile_top) as usize;
                let src_col = (copy_left - tile_left) as usize;
                let dst_row = (y - px_top) as usize;
                let dst_col = (copy_left - px_left) as usize;

                let src_off = src_row * src_stride + src_col * 4;
                let dst_off = dst_row * dst_stride + dst_col * 4;
                let byte_len = span_px * 4;
                out[dst_off..dst_off + byte_len].copy_from_slice(&src[src_off..src_off + byte_len]);
            }
        }
    }

    let (mut oriented, out_w, out_h) = if rotation_steps_cw.is_multiple_of(4) {
        (out, crop_w, crop_h)
    } else {
        rotate_rgba_buffer(&out, crop_w, crop_h, rotation_steps_cw)
    };
    if filters.scan_clean || filters.page_dark_mode {
        oriented = apply_capture_filters(oriented, out_w, out_h, filters)?;
    }

    Ok((oriented, out_w, out_h))
}

fn apply_capture_filters(
    oriented: Vec<u8>,
    out_w: u32,
    out_h: u32,
    filters: TileFilterOptions,
) -> Result<Vec<u8>, UiError> {
    let Some(mut img) = RgbaImage::from_raw(out_w, out_h, oriented) else {
        return Err(UiError::InvalidPinRegion);
    };
    if filters.scan_clean {
        if let Ok(deskewed) = deskew_image(&img, 10.0) {
            img = deskewed;
        }
        if let Ok(cleaned) = enhance_scanned_page(&img, 1.25, 228) {
            img = cleaned;
        }
    }
    if filters.page_dark_mode {
        if let Ok(dark) = diagram_preserving_dark_mode(&img) {
            img = dark;
        }
    }
    Ok(img.into_raw())
}

/// Captures a high-DPI (`250%`) cropped RGBA region from `engine`.
///
/// # Errors
/// Returns [`UiError::InvalidPinRegion`] if `region_pt` is empty or non-finite,
/// or [`UiError::Engine`] if `PDFium` fails to rasterize an intersecting tile.
pub fn capture_region_rgba(
    engine: &PdfEngine,
    doc_id: DocId,
    page_index: PageIndex,
    region_pt: PageRectPt,
    preset: RenderPreset,
) -> Result<(Vec<u8>, u32, u32), UiError> {
    capture_region_rgba_with_options(
        engine,
        doc_id,
        page_index,
        region_pt,
        preset,
        0,
        TileFilterOptions::default(),
    )
}

/// Captures a high-DPI (`250%`) cropped image for an Exam-Mode Pin Snippet card, applying
/// page rotation and active visual filters.
///
/// # Errors
/// Returns [`UiError::InvalidPinRegion`] if `region_pt` is empty or non-finite,
/// or [`UiError::Engine`] if `PDFium` fails to rasterize an intersecting tile.
pub fn capture_pin_snippet_with_options(
    engine: &PdfEngine,
    doc_id: DocId,
    page_index: PageIndex,
    region_pt: PageRectPt,
    preset: RenderPreset,
    rotation_steps_cw: u8,
    filters: TileFilterOptions,
) -> Result<Image, UiError> {
    let (out, crop_w, crop_h) = capture_region_rgba_with_options(
        engine,
        doc_id,
        page_index,
        region_pt,
        preset,
        rotation_steps_cw,
        filters,
    )?;
    let Some(img) = validated_slint_image(&out, crop_w, crop_h) else {
        return Err(UiError::InvalidPinRegion);
    };
    Ok(img)
}

/// Captures a high-DPI (`250%`) cropped image for an Exam-Mode Pin Snippet card.
///
/// # Errors
/// Returns [`UiError::InvalidPinRegion`] if `region_pt` is empty or non-finite,
/// or [`UiError::Engine`] if `PDFium` fails to rasterize an intersecting tile.
pub fn capture_pin_snippet(
    engine: &PdfEngine,
    doc_id: DocId,
    page_index: PageIndex,
    region_pt: PageRectPt,
    preset: RenderPreset,
) -> Result<Image, UiError> {
    capture_pin_snippet_with_options(
        engine,
        doc_id,
        page_index,
        region_pt,
        preset,
        0,
        TileFilterOptions::default(),
    )
}

fn bitmap_to_filtered_rotated_slint_image(
    bitmap: &TileBitmap,
    rotation_steps_cw: u8,
    filters: TileFilterOptions,
) -> Image {
    if !filters.scan_clean && !filters.page_dark_mode {
        return bitmap_to_rotated_slint_image(bitmap, rotation_steps_cw);
    }

    let Some(mut img) =
        RgbaImage::from_raw(bitmap.width(), bitmap.height(), bitmap.rgba().to_vec())
    else {
        return bitmap_to_rotated_slint_image(bitmap, rotation_steps_cw);
    };

    if filters.scan_clean {
        if let Ok(deskewed) = deskew_image(&img, 10.0) {
            img = deskewed;
        }
        if let Ok(cleaned) = enhance_scanned_page(&img, 1.25, 228) {
            img = cleaned;
        }
    }
    if filters.page_dark_mode {
        if let Ok(dark) = diagram_preserving_dark_mode(&img) {
            img = dark;
        }
    }

    let filtered_bitmap = TileBitmap::new(img.width(), img.height(), img.into_raw());
    match filtered_bitmap {
        Ok(bmp) => bitmap_to_rotated_slint_image(&bmp, rotation_steps_cw),
        Err(_) => bitmap_to_rotated_slint_image(bitmap, rotation_steps_cw),
    }
}

fn rotate_rgba_buffer(
    src: &[u8],
    width: u32,
    height: u32,
    rotation_steps_cw: u8,
) -> (Vec<u8>, u32, u32) {
    let rot = rotation_steps_cw % 4;
    if rot == 0 {
        return (src.to_vec(), width, height);
    }

    let w = width as usize;
    let h = height as usize;
    let (out_w, out_h) = if rot % 2 == 1 {
        (height, width)
    } else {
        (width, height)
    };
    let mut rotated = vec![0_u8; w * h * 4];

    for y in 0..h {
        for x in 0..w {
            let (nx, ny, stride) = match rot {
                1 => (h - 1 - y, x, h),
                2 => (w - 1 - x, h - 1 - y, w),
                3 => (y, w - 1 - x, h),
                _ => (x, y, w),
            };
            let src_idx = (y * w + x) * 4;
            let dst_idx = (ny * stride + nx) * 4;
            rotated[dst_idx..dst_idx + 4].copy_from_slice(&src[src_idx..src_idx + 4]);
        }
    }

    (rotated, out_w, out_h)
}

/// Validates `rgba.len() == width * height * 4` and non-zero dimensions before uploading
/// into a Slint [`SharedPixelBuffer`], preventing horizontal pixel tearing (`OBS-055`).
pub fn validated_slint_image(rgba: &[u8], width: u32, height: u32) -> Option<Image> {
    validate_rgba_stride(width, height, rgba.len())?;
    let buf = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(rgba, width, height);
    Some(Image::from_rgba8(buf))
}

/// Converts a [`TileBitmap`] into a Slint [`Image`], optionally rotating pixels clockwise
/// by `90° * (rotation_steps_cw % 4)`.
pub fn bitmap_to_rotated_slint_image(bitmap: &TileBitmap, rotation_steps_cw: u8) -> Image {
    let rot = rotation_steps_cw % 4;
    if rot == 0 {
        return validated_slint_image(bitmap.rgba(), bitmap.width(), bitmap.height())
            .unwrap_or_default();
    }

    let (rotated, out_w, out_h) = rotate_rgba_buffer(
        bitmap.rgba(),
        bitmap.width(),
        bitmap.height(),
        rotation_steps_cw,
    );
    validated_slint_image(&rotated, out_w, out_h).unwrap_or_default()
}

fn oriented_pixel_size(page: PageMetrics, scale: f32, rotation_steps_cw: u8) -> (f32, f32) {
    let raw_w = (page.width_pt * scale).round().max(1.0);
    let raw_h = (page.height_pt * scale).round().max(1.0);
    if rotation_steps_cw % 2 == 1 {
        (raw_h, raw_w)
    } else {
        (raw_w, raw_h)
    }
}

fn rotated_subrect(
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    total_w: u32,
    total_h: u32,
    rot: u8,
) -> (u32, u32, u32, u32) {
    match rot % 4 {
        1 => (total_h.saturating_sub(y + h), x, h, w),
        2 => (
            total_w.saturating_sub(x + w),
            total_h.saturating_sub(y + h),
            w,
            h,
        ),
        3 => (y, total_w.saturating_sub(x + w), h, w),
        _ => (x, y, w, h),
    }
}

fn u32_to_f32_px(val: u32) -> f32 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "page and tile pixel coordinates are <= 1_000_000, exact in f32 mantissa"
    )]
    let out = val as f32;
    out
}

fn positive_rounded_u32(val: f32) -> u32 {
    if !val.is_finite() {
        return 1;
    }
    let clamped = val.round().clamp(1.0, 1_000_000.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped is verified finite within 1.0..=1_000_000.0"
    )]
    let out = clamped as u32;
    out
}

fn positive_floor_u32(val: f32) -> u32 {
    if !val.is_finite() {
        return 0;
    }
    let clamped = val.floor().clamp(0.0, 1_000_000.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped is verified finite within 0.0..=1_000_000.0"
    )]
    let out = clamped as u32;
    out
}

fn positive_ceil_u32(val: f32) -> u32 {
    if !val.is_finite() {
        return 1;
    }
    let clamped = val.ceil().clamp(1.0, 1_000_000.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped is verified finite within 1.0..=1_000_000.0"
    )]
    let out = clamped as u32;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_pages(count: u32) -> Vec<PageMetrics> {
        (0..count)
            .map(|page_index| PageMetrics {
                page_index,
                width_pt: 595.0,
                height_pt: 842.0,
                rotation_deg: 0,
            })
            .collect()
    }

    #[test]
    fn continuous_layout_stacks_pages_with_16px_gaps() {
        let pages = sample_pages(3);
        let (rects, total_h) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 0, 900.0);
        assert_eq!(rects.len(), 3);
        assert!((rects[0].y_px - PAGE_GAP_PX).abs() < 0.01);
        assert!((rects[1].y_px - (PAGE_GAP_PX + 842.0 + PAGE_GAP_PX)).abs() < 0.01);
        assert!(total_h > rects[2].y_px + rects[2].height_px);
    }

    #[test]
    fn two_page_spread_places_facing_pages_side_by_side() {
        let pages = sample_pages(3);
        let (rects, _) = compute_page_layouts(&pages, ReadingMode::TwoPageSpread, 100, 0, 1400.0);
        assert_eq!(rects.len(), 3);
        assert!((rects[0].y_px - rects[1].y_px).abs() < 0.01);
        assert!(rects[1].x_px > rects[0].x_px + rects[0].width_px);
        assert!(rects[2].y_px > rects[0].y_px + rects[0].height_px);
    }

    #[test]
    fn rotation_swaps_page_layout_dimensions() {
        let pages = sample_pages(1);
        let (rects, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 1, 1000.0);
        assert_eq!(rects.len(), 1);
        assert!((rects[0].width_px - 842.0).abs() < 0.01);
        assert!((rects[0].height_px - 595.0).abs() < 0.01);
    }

    #[test]
    fn single_page_view_isolates_and_centers_focused_page() {
        let pages = sample_pages(4);
        let (rects, total_h) = compute_page_layouts_for_view(
            &pages,
            ReadingMode::SinglePage,
            100,
            0,
            1200.0,
            1100.0,
            2,
        );
        assert_eq!(rects.len(), 1);
        assert_eq!(rects[0].page_index, 2);
        assert!((rects[0].y_px - (1100.0 - 842.0) * 0.5).abs() < 0.01);
        assert!(total_h >= 1100.0 - 0.01);
    }

    #[test]
    fn max_content_width_tracks_zoomed_canvas_extent() {
        let pages = sample_pages(2);
        let (rects, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 200, 0, 800.0);
        // At 200% zoom, 595pt = 1190px; x_px clamps to PAGE_GAP_PX (16px).
        let expected_w = PAGE_GAP_PX + 1190.0 + PAGE_GAP_PX;
        assert!(
            (max_content_width_px(&rects) - expected_w).abs() < 0.01,
            "content width equals left margin + page width + right margin"
        );
        assert!(
            max_content_width_px(&[]).abs() < f32::EPSILON,
            "empty layout yields 0 width"
        );
    }

    fn build_single_page_pdf(width_pt: i64, height_pt: i64) -> Vec<u8> {
        use lopdf::{dictionary, Document, Object};

        let mut doc = Document::with_version("1.7");
        let root_pages_id = doc.new_object_id();
        let content_id = doc.add_object(lopdf::Stream::new(dictionary! {}, Vec::new()));
        let single_page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => root_pages_id,
            "MediaBox" => vec![0.into(), 0.into(), width_pt.into(), height_pt.into()],
            "Contents" => content_id,
        });
        doc.objects.insert(
            root_pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => vec![single_page_id.into()],
                "Count" => 1,
            }),
        );
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => root_pages_id,
        });
        doc.trailer.set("Root", catalog_id);
        let mut out = Vec::new();
        let _ = doc.save_to(&mut out);
        out
    }

    #[test]
    fn viewport_culls_offscreen_horizontal_tile_columns() {
        use kite_pdf_engine::PdfEngineConfig;

        let engine = PdfEngine::new(PdfEngineConfig::default()).expect("init PdfEngine");
        let (doc_id, _meta, pages) = engine
            .open_bytes(build_single_page_pdf(600, 800), None)
            .expect("open synthetic pdf");
        // At 200% zoom: 1200x1600 px -> 3 columns (0: [16..528), 1: [528..1040), 2: [1040..1216)).
        let (layouts, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 200, 0, 500.0);
        let cfg = TileComposeConfig {
            zoom_pct: 200,
            preset: RenderPreset::TypedAcademic,
            rotation_steps_cw: 0,
            filters: TileFilterOptions::default(),
        };

        let left_tiles = compose_visible_tiles_in_viewport(
            &engine,
            doc_id,
            &layouts,
            ViewportWindow {
                scroll_x_px: 0.0,
                scroll_y_px: 0.0,
                width_px: 500.0,
                height_px: 500.0,
            },
            cfg,
        )
        .expect("compose left viewport");
        assert!(!left_tiles.is_empty(), "left column should be rendered");
        assert!(
            left_tiles.iter().all(|t| t.key.tile_x == 0),
            "only tile column 0 intersects [0..500)"
        );

        let mid_tiles = compose_visible_tiles_in_viewport(
            &engine,
            doc_id,
            &layouts,
            ViewportWindow {
                scroll_x_px: 600.0,
                scroll_y_px: 0.0,
                width_px: 400.0,
                height_px: 500.0,
            },
            cfg,
        )
        .expect("compose middle viewport");
        assert!(!mid_tiles.is_empty(), "middle column should be rendered");
        assert!(
            mid_tiles.iter().all(|t| t.key.tile_x == 1),
            "only tile column 1 intersects [600..1000)"
        );

        let offscreen_tiles = compose_visible_tiles_in_viewport(
            &engine,
            doc_id,
            &layouts,
            ViewportWindow {
                scroll_x_px: 2000.0,
                scroll_y_px: 0.0,
                width_px: 400.0,
                height_px: 500.0,
            },
            cfg,
        )
        .expect("compose offscreen viewport");
        assert!(
            offscreen_tiles.is_empty(),
            "offscreen horizontal scroll culls entire page"
        );
    }

    #[test]
    fn tile_image_cache_caches_filtered_deskewed_and_rotated_images() {
        use kite_pdf_engine::PdfEngineConfig;

        let engine = PdfEngine::new(PdfEngineConfig::default()).expect("init PdfEngine");
        let (doc_id, _meta, pages) = engine
            .open_bytes(build_single_page_pdf(600, 800), None)
            .expect("open synthetic pdf");
        let (layouts, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 1, 900.0);
        let vp = ViewportWindow {
            scroll_x_px: 0.0,
            scroll_y_px: 0.0,
            width_px: 900.0,
            height_px: 700.0,
        };
        let cfg = TileComposeConfig {
            zoom_pct: 100,
            preset: RenderPreset::ScannedNotes,
            rotation_steps_cw: 1,
            filters: TileFilterOptions {
                scan_clean: true,
                page_dark_mode: true,
            },
        };
        let mut cache = TileImageCache::new(8);

        let first = compose_visible_tiles_in_viewport_cached(
            &engine, doc_id, &layouts, vp, cfg, &mut cache,
        )
        .expect("compose cached filtered tiles");
        assert!(!first.is_empty(), "filtered composition yields tiles");
        let cached_after_first = cache.len();
        assert_eq!(cached_after_first, first.len());

        let second = compose_visible_tiles_in_viewport_cached(
            &engine, doc_id, &layouts, vp, cfg, &mut cache,
        )
        .expect("compose cached hit pass");
        assert_eq!(second.len(), first.len());
        assert_eq!(
            cache.len(),
            cached_after_first,
            "second pass hits TileImageCache cleanly without duplicate insertions"
        );
    }

    #[test]
    fn validated_slint_image_rejects_stride_mismatch_without_tearing() {
        assert!(validated_slint_image(&[], 0, 10).is_none());
        assert!(validated_slint_image(&[0_u8; 4 * 4 * 4 - 1], 4, 4).is_none());
        assert!(validated_slint_image(&[255_u8; 4 * 4 * 4], 4, 4).is_some());
        assert_eq!(
            kite_tile_cache::quantize_zoom_bucket(102),
            kite_tile_cache::quantize_zoom_bucket(100)
        );
    }

    #[test]
    fn processed_tile_key_shares_zoom_bucket_and_separates_cv_filters() {
        let k1 = TileKey {
            doc_id: 1,
            page_index: 2,
            tile_x: 0,
            tile_y: 1,
            zoom_pct: 100,
            preset: RenderPreset::ScannedNotes,
        };
        let k2 = TileKey {
            zoom_pct: 102,
            ..k1
        };
        let base_f = TileFilterOptions::default();
        let clean_f = TileFilterOptions {
            scan_clean: true,
            page_dark_mode: false,
        };
        let dark_f = TileFilterOptions {
            scan_clean: false,
            page_dark_mode: true,
        };
        assert_eq!(
            ProcessedTileKey::from_tile(k1, 0, base_f),
            ProcessedTileKey::from_tile(k2, 0, base_f)
        );
        assert_ne!(
            ProcessedTileKey::from_tile(k1, 0, base_f),
            ProcessedTileKey::from_tile(k1, 0, clean_f)
        );
        assert_ne!(
            ProcessedTileKey::from_tile(k1, 0, base_f),
            ProcessedTileKey::from_tile(k1, 0, dark_f)
        );
    }

    #[test]
    fn uncached_pin_capture_preserves_100_pct_viewport_cache() {
        use kite_pdf_engine::PdfEngineConfig;

        let engine = PdfEngine::new(PdfEngineConfig::default()).expect("init PdfEngine");
        let (doc_id, _meta, pages) = engine
            .open_bytes(build_single_page_pdf(600, 800), None)
            .expect("open synthetic pdf");
        let vp = ViewportWindow {
            scroll_x_px: 0.0,
            scroll_y_px: 0.0,
            width_px: 900.0,
            height_px: 900.0,
        };
        let mut img_cache = TileImageCache::default();
        let (layouts_100, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 0, 900.0);
        let cfg_100 = TileComposeConfig {
            zoom_pct: 100,
            preset: RenderPreset::TypedAcademic,
            rotation_steps_cw: 0,
            filters: TileFilterOptions::default(),
        };
        let tiles_100 = compose_visible_tiles_in_viewport_cached(
            &engine,
            doc_id,
            &layouts_100,
            vp,
            cfg_100,
            &mut img_cache,
        )
        .expect("compose initial 100% tiles");
        assert!(!tiles_100.is_empty());

        let _ = capture_region_rgba_with_options(
            &engine,
            doc_id,
            0,
            PageRectPt {
                left: 20.0,
                top: 20.0,
                right: 180.0,
                bottom: 180.0,
            },
            RenderPreset::TypedAcademic,
            0,
            TileFilterOptions::default(),
        )
        .expect("uncached 250% capture succeeds");

        for tile in &tiles_100 {
            assert!(
                engine
                    .try_get_cached_tile(&tile.key)
                    .expect("cache lock")
                    .is_some(),
                "uncached 250% capture must preserve 100% viewport tile {:?}",
                tile.key
            );
        }
    }

    #[test]
    fn active_zoom_serves_stale_fallback_and_fires_async_damage() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        use kite_pdf_engine::PdfEngineConfig;

        let engine = PdfEngine::new(PdfEngineConfig::default()).expect("init PdfEngine");
        let (doc_id, _meta, pages) = engine
            .open_bytes(build_single_page_pdf(600, 800), None)
            .expect("open synthetic pdf");

        let damage_hits = Arc::new(AtomicUsize::new(0));
        let counter_clone = Arc::clone(&damage_hits);
        engine.set_damage_callback(Some(Arc::new(move || {
            counter_clone.fetch_add(1, Ordering::Relaxed);
        })));

        let vp = ViewportWindow {
            scroll_x_px: 0.0,
            scroll_y_px: 0.0,
            width_px: 900.0,
            height_px: 900.0,
        };
        let mut img_cache = TileImageCache::default();

        let (layouts_100, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 0, 900.0);
        let cfg_100 = TileComposeConfig {
            zoom_pct: 100,
            preset: RenderPreset::TypedAcademic,
            rotation_steps_cw: 0,
            filters: TileFilterOptions::default(),
        };
        let tiles_100 = compose_visible_tiles_in_viewport_cached(
            &engine,
            doc_id,
            &layouts_100,
            vp,
            cfg_100,
            &mut img_cache,
        )
        .expect("compose initial 100% tiles");

        let (layouts_150, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 150, 0, 900.0);
        let cfg_150 = TileComposeConfig {
            zoom_pct: 150,
            preset: RenderPreset::TypedAcademic,
            rotation_steps_cw: 0,
            filters: TileFilterOptions::default(),
        };
        let fallback_pass = compose_visible_tiles_in_viewport_cached(
            &engine,
            doc_id,
            &layouts_150,
            vp,
            cfg_150,
            &mut img_cache,
        )
        .expect("active zoom returns fallback tiles");
        assert_eq!(fallback_pass.len(), tiles_100.len());
        assert!(fallback_pass.iter().all(|t| t.key.zoom_pct == 100));

        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline && damage_hits.load(Ordering::Relaxed) == 0 {
            std::thread::sleep(Duration::from_millis(10));
        }

        let crisp_pass = compose_visible_tiles_in_viewport_cached(
            &engine,
            doc_id,
            &layouts_150,
            vp,
            cfg_150,
            &mut img_cache,
        )
        .expect("recompose crisp 150% tiles");
        assert!(
            crisp_pass.iter().all(|t| t.key.zoom_pct == 150),
            "after async damage wakeup, crisp 150% tiles replace fallback"
        );
    }
}
