#![forbid(unsafe_code)]

//! Shared domain types, tile geometry contracts, and typed errors for `KitePDF`.
//!
//! All pure-Rust crates (`kite-tile-cache`, `kite-sketch`, `kite-crypto`, `kite-utils`,
//! `kite-ml`) and the FFI boundary (`kite-pdf-engine`) communicate strictly through these
//! contracts so parallel modules stay decoupled.

use thiserror::Error;

/// Standard tile edge length in device/screen pixels.
pub const TILE_SIZE_PX: u32 = 512;

/// Byte footprint of a full `512x512` RGBA8 tile (`1 MiB`).
pub const TILE_BYTES_RGBA8: usize = 512 * 512 * 4;

/// Default bounded tile-pool RAM/VRAM cap (`48 MiB` = 48 full tiles).
pub const DEFAULT_CACHE_BUDGET_BYTES: usize = 48 * 1024 * 1024;

/// Minimum user-configurable tile cache budget (`32 MiB`).
pub const MIN_CACHE_BUDGET_BYTES: usize = 32 * 1024 * 1024;

/// Maximum user-configurable tile cache budget (`128 MiB`).
pub const MAX_CACHE_BUDGET_BYTES: usize = 128 * 1024 * 1024;

/// Default sliding-window radius around the visible page range (`viewport ± 2 pages`).
pub const DEFAULT_WINDOW_RADIUS: u32 = 2;

/// Minimum supported zoom percentage (`10%`).
pub const MIN_ZOOM_PCT: u16 = 10;

/// Maximum supported zoom percentage (`600%`).
pub const MAX_ZOOM_PCT: u16 = 600;

/// Opaque session-unique identifier for an opened PDF document.
pub type DocId = u64;

/// Zero-based page index within a document.
pub type PageIndex = u32;

/// Unique cache key identifying a single `512x512` tile at a quantized zoom scale and render preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileKey {
    /// Owning document identifier.
    pub doc_id: DocId,
    /// Zero-based page index.
    pub page_index: PageIndex,
    /// Zero-based horizontal tile coordinate on the page at `zoom_pct`.
    pub tile_x: u16,
    /// Zero-based vertical tile coordinate on the page at `zoom_pct`.
    pub tile_y: u16,
    /// Quantized zoom percentage (e.g., `100` for `100%`, up to `600`).
    pub zoom_pct: u16,
    /// Rendering optimization preset (`TypedAcademic`, `PresentationGraphics`, `ScannedNotes`).
    pub preset: RenderPreset,
}

/// Decoded RGBA8 pixel payload for a single tile (up to `512x512 px`).
///
/// Edge tiles on the right or bottom boundary of a page may be smaller than `512x512`
/// to avoid wasting memory on padding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileBitmap {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl TileBitmap {
    /// Constructs a validated RGBA8 tile bitmap.
    ///
    /// # Errors
    /// Returns [`EngineError::InvalidBitmapDimensions`] if `width` or `height` is zero,
    /// exceeds [`TILE_SIZE_PX`], or `rgba.len() != width * height * 4`.
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, EngineError> {
        if width == 0 || height == 0 || width > TILE_SIZE_PX || height > TILE_SIZE_PX {
            return Err(EngineError::InvalidBitmapDimensions {
                width,
                height,
                actual_bytes: rgba.len(),
            });
        }
        let expected_bytes = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|px| px.checked_mul(4));
        if expected_bytes != Some(rgba.len()) {
            return Err(EngineError::InvalidBitmapDimensions {
                width,
                height,
                actual_bytes: rgba.len(),
            });
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    /// Returns the tile width in pixels (`1..=512`).
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Returns the tile height in pixels (`1..=512`).
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns the raw RGBA8 pixel slice (`width * height * 4` bytes).
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    /// Consumes the bitmap and returns its underlying RGBA8 pixel buffer.
    pub fn into_rgba(self) -> Vec<u8> {
        self.rgba
    }

    /// Returns the exact heap byte footprint of the pixel buffer.
    pub fn byte_len(&self) -> usize {
        self.rgba.len()
    }
}

/// Configuration for [`crate`] tile pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheConfig {
    /// Hard upper bound on resident RGBA8 tile bytes.
    pub max_bytes: usize,
    /// Number of pages retained on either side of the visible viewport.
    pub window_radius: u32,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_CACHE_BUDGET_BYTES,
            window_radius: DEFAULT_WINDOW_RADIUS,
        }
    }
}

impl CacheConfig {
    /// Builds a user-tunable configuration, clamping `budget_mib` to `32..=128 MiB`.
    pub fn from_user_mib(budget_mib: usize, window_radius: u32) -> Self {
        let requested_bytes = budget_mib.saturating_mul(1024 * 1024);
        let max_bytes = requested_bytes.clamp(MIN_CACHE_BUDGET_BYTES, MAX_CACHE_BUDGET_BYTES);
        Self {
            max_bytes,
            window_radius,
        }
    }
}

/// Document-type rendering preset controlling `PDFium` hinting and resampling.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RenderPreset {
    /// Crisp subpixel/grayscale text hinting and sharp vector curves for LaTeX/academic PDFs.
    #[default]
    TypedAcademic,
    /// High-quality image resampling preserving slide graphics and embedded color profiles.
    PresentationGraphics,
    /// Balanced base rasterization suitable for downstream pure-Rust scan enhancement.
    ScannedNotes,
}

/// Scheduling priority for queued tile rasterization jobs.
///
/// Strict ordering: `Visible` > `Mipmap` > `PrefetchNear` > `PrefetchOuter`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TilePriority {
    /// Currently intersects the active viewport; rasterized immediately.
    Visible = 0,
    /// Lightweight low-resolution page preview (`~350 px` wide) for instant zoom/tab restore.
    Mipmap = 1,
    /// Lies within `±1` page of the viewport.
    PrefetchNear = 2,
    /// Lies within `±2` pages of the viewport.
    PrefetchOuter = 3,
}

/// Work descriptor submitted to the background PDF rasterization worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RenderRequest {
    /// Target tile coordinates and zoom scale.
    pub key: TileKey,
    /// Queue priority relative to the current viewport.
    pub priority: TilePriority,
    /// Rendering optimization preset.
    pub preset: RenderPreset,
}

/// Physical dimensions and intrinsic rotation of a PDF page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageMetrics {
    /// Zero-based page index.
    pub page_index: PageIndex,
    /// Effective display width in PostScript points (`1 pt = 1/72 in`).
    pub width_pt: f32,
    /// Effective display height in PostScript points (`1 pt = 1/72 in`).
    pub height_pt: f32,
    /// Intrinsic page rotation in degrees (`0`, `90`, `180`, `270`).
    pub rotation_deg: u16,
}

/// Axis-aligned rectangle in top-down PDF points (`(0, 0)` at top-left of the page).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageRectPt {
    /// Left edge in points.
    pub left: f32,
    /// Top edge in points.
    pub top: f32,
    /// Right edge in points.
    pub right: f32,
    /// Bottom edge in points.
    pub bottom: f32,
}

/// Extracted character together with its bounding box in top-down PDF points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextCharBox {
    /// Decoded Unicode scalar value.
    pub ch: char,
    /// Character bounding rectangle in top-down page points.
    pub bounds_pt: PageRectPt,
}

/// A full-text search match on a specific page with highlight boxes.
#[derive(Debug, Clone, PartialEq)]
pub struct TextSearchHit {
    /// Zero-based page index containing the match.
    pub page_index: PageIndex,
    /// Context snippet surrounding the matched query.
    pub snippet: String,
    /// Bounding boxes covering the matched characters on the page.
    pub rects_pt: Vec<PageRectPt>,
}

/// Hierarchical bookmark / outline tree entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutlineNode {
    /// Display title of the bookmark.
    pub title: String,
    /// Destination zero-based page index, if resolved.
    pub page_index: Option<PageIndex>,
    /// Nested child outline entries.
    pub children: Vec<OutlineNode>,
}

/// Target destination for a clickable hyperlink annotation on a PDF page.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PdfLinkTarget {
    /// Internal navigation link pointing to a zero-based page index in the same document.
    Page(PageIndex),
    /// External URI link (e.g., `https://...`, `http://...`, `mailto:...`).
    Uri(String),
}

/// Clickable hyperlink region on a PDF page in top-down page points.
#[derive(Debug, Clone, PartialEq)]
pub struct PdfPageLink {
    /// Hit-test bounding rectangle in top-down PDF points.
    pub bounds_pt: PageRectPt,
    /// Resolved internal page destination or external URI target.
    pub target: PdfLinkTarget,
}

/// High-level document metadata extracted on open.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DocumentMetadata {
    /// Document title, if present.
    pub title: Option<String>,
    /// Document author, if present.
    pub author: Option<String>,
    /// Document subject, if present.
    pub subject: Option<String>,
    /// Creator application, if present.
    pub creator: Option<String>,
    /// PDF producer, if present.
    pub producer: Option<String>,
    /// Total number of pages in the document.
    pub page_count: u32,
}

/// Page layout mode inside a workspace reading pane.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ReadingMode {
    /// Vertically scrolling continuous stack of pages.
    #[default]
    Continuous,
    /// One page centered in the pane at a time.
    SinglePage,
    /// Two facing pages side by side (spread view).
    TwoPageSpread,
}

/// Zoom policy inside a workspace reading pane.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ZoomMode {
    /// Explicit quantized zoom percentage clamped to `MIN_ZOOM_PCT..=MAX_ZOOM_PCT`.
    CustomPct(u16),
    /// Automatically scale the active page to match pane viewport width.
    FitWidth,
    /// Automatically scale the active page so the entire page fits within the pane.
    FitPage,
}

impl Default for ZoomMode {
    fn default() -> Self {
        Self::CustomPct(100)
    }
}

/// Split-pane divider orientation when two reading panes are open.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SplitOrientation {
    /// Side-by-side left and right panes.
    #[default]
    Horizontal,
    /// Stacked top and bottom panes.
    Vertical,
}

/// Source specification for an Exam-Mode floating Pin Snippet card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PinSnippetSpec {
    /// Session-unique snippet identifier.
    pub id: u64,
    /// Source document identifier.
    pub doc_id: DocId,
    /// Zero-based source page index.
    pub page_index: PageIndex,
    /// Cropped region in top-down PDF points.
    pub region_pt: PageRectPt,
    /// Card opacity in `0.2..=1.0`.
    pub opacity: f32,
}

/// Two-dimensional point in top-down PDF page points (`(0, 0)` at top-left).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point2D {
    /// Horizontal coordinate in points.
    pub x: f32,
    /// Vertical coordinate in points.
    pub y: f32,
}

/// Unpremultiplied 8-bit RGBA color value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rgba8 {
    /// Red channel (`0..=255`).
    pub r: u8,
    /// Green channel (`0..=255`).
    pub g: u8,
    /// Blue channel (`0..=255`).
    pub b: u8,
    /// Alpha channel (`0..=255`).
    pub a: u8,
}

impl Rgba8 {
    /// Constructs an RGBA color from components.
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Returns normalized floating-point RGBA channels in `0.0..=1.0`.
    pub fn to_f32_array(self) -> [f32; 4] {
        [
            f32::from(self.r) / 255.0,
            f32::from(self.g) / 255.0,
            f32::from(self.b) / 255.0,
            f32::from(self.a) / 255.0,
        ]
    }
}

/// Hardware pointer source for 2-in-1 touch/stylus separation and palm rejection.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PointerKind {
    /// Standard mouse pointer.
    #[default]
    Mouse,
    /// Finger touch contact (kinetic pan / pinch-zoom when stylus is inactive).
    Touch,
    /// Active stylus nib (immediate low-latency ink / shape drawing).
    PenNib,
    /// Active stylus barrel button (contextual radial pie menu trigger).
    PenBarrel,
    /// Inverted stylus tail eraser (deletes intersecting strokes).
    PenEraser,
}

/// Active interactive tool selected in the Sketch-Vector toolbar or radial pie menu.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SketchTool {
    /// Navigation, scroll, and Exam-Mode Pin Lasso (non-annotating mode).
    #[default]
    Pan,
    /// Pressure-sensitive freehand ink.
    Ink,
    /// Single- or double-headed sketchy arrow.
    Arrow,
    /// Sketchy rectangle or rounded box.
    Box,
    /// Sketchy diamond.
    Diamond,
    /// Sketchy ellipse.
    Ellipse,
    /// Hand-lettered or `Roboto` text callout.
    Text,
    /// Region lasso (Exam-Mode Pin Snippet or future selection OCR).
    Lasso,
    /// Stroke eraser.
    Eraser,
}

/// Typed errors returned across `KitePDF`'s core engine and tile cache boundaries.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum EngineError {
    /// Provided tile dimensions or pixel buffer length violated [`TILE_SIZE_PX`] invariants.
    #[error("invalid tile bitmap ({width}x{height}, {actual_bytes} bytes)")]
    InvalidBitmapDimensions {
        /// Width passed to [`TileBitmap::new`].
        width: u32,
        /// Height passed to [`TileBitmap::new`].
        height: u32,
        /// Byte length of the pixel buffer.
        actual_bytes: usize,
    },

    /// Requested zoom scale fell outside `[MIN_ZOOM_PCT, MAX_ZOOM_PCT]`.
    #[error("unsupported zoom percentage {zoom_pct}% (allowed {MIN_ZOOM_PCT}..={MAX_ZOOM_PCT}%)")]
    UnsupportedZoom {
        /// Requested zoom percentage.
        zoom_pct: u16,
    },

    /// Page index exceeded `page_count`.
    #[error("page index {page_index} out of bounds (total pages: {page_count})")]
    InvalidPageIndex {
        /// Requested zero-based page index.
        page_index: PageIndex,
        /// Document page count.
        page_count: u32,
    },

    /// Document requires a password or the supplied password was rejected.
    #[error("document is encrypted or password was rejected")]
    EncryptedDocument,

    /// `PDFium` dynamic library could not be located or loaded.
    #[error("failed to load PDFium library: {reason}")]
    PdfiumLoad {
        /// Diagnostic failure description.
        reason: String,
    },

    /// Input bytes or file did not represent a valid or non-corrupt PDF.
    #[error("malformed or unreadable PDF document: {reason}")]
    MalformedDocument {
        /// Underlying parser or `PDFium` diagnostic message.
        reason: String,
    },

    /// Requested document handle is no longer registered in the engine.
    #[error("unknown document id {doc_id}")]
    UnknownDocument {
        /// Missing document identifier.
        doc_id: DocId,
    },

    /// Background worker channel closed unexpectedly.
    #[error("PDF worker thread is unavailable")]
    WorkerDisconnected,

    /// Underlying filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
