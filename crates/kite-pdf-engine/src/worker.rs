//! Dedicated single-thread `PDFium` worker pool and thread-safe [`PdfEngine`] handle.
//!
//! `PDFium`'s C++ internals and `PdfDocument` handles remain strictly confined to the
//! worker thread. Callers interact through [`PdfEngine`] (`Send + Sync`), hitting the
//! shared [`SlidingWindowTileCache`] directly on cache hits and dispatching misses,
//! document lifecycle, text extraction, search, and outline queries over bounded channels.

use std::collections::HashMap;
use std::fs;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};

use crossbeam_channel::{select, unbounded, Receiver, Sender};
use kite_core_types::{
    CacheConfig, DocId, DocumentMetadata, EngineError, OutlineNode, PageIndex, PageMetrics,
    PdfPageLink, RenderPreset, RenderRequest, TextCharBox, TextSearchHit, TileBitmap, TileKey,
    TilePriority, MAX_ZOOM_PCT, MIN_ZOOM_PCT, TILE_SIZE_PX,
};
use kite_tile_cache::{CacheStats, SlidingWindowTileCache, TilePriorityQueue, ViewportGeneration};
use pdfium_render::prelude::{
    PdfBitmap, PdfBitmapFormat, PdfColor, PdfDocument, PdfDocumentMetadataTagType, PdfPage,
    PdfPageIndex, PdfPageRenderRotation, PdfRenderConfig, Pdfium, PdfiumError, PdfiumInternalError,
    Pixels,
};
use tracing::{debug, warn};
use zeroize::Zeroizing;

use crate::outline::extract_outline_tree;
use crate::pdfium_loader::load_pdfium;
use crate::pool::should_drop_stale_job;
use crate::text::{
    extract_page_links_from_page, extract_page_text_from_page, search_document_text,
};

const MAX_PAGE_DIMENSION_PT: f32 = 144_000.0;
const MAX_PAGE_PIXEL_EXTENT: u32 = 1_000_000;

/// Startup configuration for [`PdfEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PdfEngineConfig {
    /// Bounded tile cache memory cap and sliding-window page radius.
    pub cache_config: CacheConfig,
    /// Optional explicit directory or shared-library path for `PDFium` discovery.
    pub pdfium_dir: Option<PathBuf>,
}

#[derive(Debug)]
struct OpenDocument<'a> {
    document: PdfDocument<'a>,
    metadata: DocumentMetadata,
    metrics: Vec<PageMetrics>,
}

type DamageCallback = Arc<dyn Fn() + Send + Sync>;

/// Thread-safe handle to `KitePDF`'s `PDFium` rendering worker and bounded tile cache.
#[derive(Debug, Clone)]
pub struct PdfEngine {
    inner: Arc<PdfEngineInner>,
}

struct PdfEngineInner {
    cache: Arc<Mutex<SlidingWindowTileCache>>,
    cache_config: CacheConfig,
    damage_callback: Arc<Mutex<Option<DamageCallback>>>,
    viewport_gen: ViewportGeneration,
    urgent_tx: Option<Sender<UrgentCommand>>,
    prefetch_tx: Option<Sender<PrefetchCommand>>,
    worker_thread: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for PdfEngineInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let has_damage_callback = self
            .damage_callback
            .lock()
            .is_ok_and(|guard| guard.is_some());
        f.debug_struct("PdfEngineInner")
            .field("cache", &self.cache)
            .field("cache_config", &self.cache_config)
            .field("has_damage_callback", &has_damage_callback)
            .finish_non_exhaustive()
    }
}

impl Drop for PdfEngineInner {
    fn drop(&mut self) {
        if let Some(tx) = self.urgent_tx.take() {
            let _ = tx.send(UrgentCommand::Shutdown);
        }
        drop(self.prefetch_tx.take());
        if let Some(handle) = self.worker_thread.take() {
            let _ = handle.join();
        }
    }
}

type OpenDocumentReply = Sender<Result<(DocId, DocumentMetadata, Vec<PageMetrics>), EngineError>>;

enum UrgentCommand {
    OpenFile {
        path: PathBuf,
        password: Option<Zeroizing<String>>,
        reply: OpenDocumentReply,
    },
    OpenBytes {
        bytes: Vec<u8>,
        password: Option<Zeroizing<String>>,
        reply: OpenDocumentReply,
    },
    CloseDocument {
        doc_id: DocId,
        reply: Sender<Result<(), EngineError>>,
    },
    RenderTile {
        req: RenderRequest,
        reply: Sender<Result<TileBitmap, EngineError>>,
    },
    RenderTileUncached {
        req: RenderRequest,
        reply: Sender<Result<TileBitmap, EngineError>>,
    },
    ExtractPageText {
        doc_id: DocId,
        page_index: PageIndex,
        reply: Sender<Result<Vec<TextCharBox>, EngineError>>,
    },
    ExtractPageLinks {
        doc_id: DocId,
        page_index: PageIndex,
        reply: Sender<Result<Vec<PdfPageLink>, EngineError>>,
    },
    SearchText {
        doc_id: DocId,
        query: String,
        max_hits: usize,
        reply: Sender<Result<Vec<TextSearchHit>, EngineError>>,
    },
    OutlineTree {
        doc_id: DocId,
        reply: Sender<Result<Vec<OutlineNode>, EngineError>>,
    },
    Shutdown,
}

struct PrefetchCommand {
    doc_id: DocId,
    min_visible_page: PageIndex,
    max_visible_page: PageIndex,
    zoom_pct: u16,
    preset: RenderPreset,
    viewport_gen: u64,
    reply: Option<Sender<Result<usize, EngineError>>>,
}

impl PdfEngine {
    /// Spawns the dedicated `PDFium` worker thread and initializes the bounded tile cache.
    ///
    /// # Errors
    /// Returns [`EngineError::PdfiumLoad`] if the `PDFium` dynamic library cannot be loaded,
    /// or [`EngineError::Io`] if the worker thread cannot be spawned.
    pub fn new(config: PdfEngineConfig) -> Result<Self, EngineError> {
        let cache = Arc::new(Mutex::new(SlidingWindowTileCache::from_config(
            config.cache_config,
        )));
        let damage_callback = Arc::new(Mutex::new(None));
        let viewport_gen = ViewportGeneration::new();
        let (urgent_tx, urgent_rx) = unbounded();
        let (prefetch_tx, prefetch_rx) = unbounded();
        let (ready_tx, ready_rx) = crossbeam_channel::bounded(1);

        let worker_cache = Arc::clone(&cache);
        let worker_damage_cb = Arc::clone(&damage_callback);
        let worker_viewport_gen = viewport_gen.clone();
        let cache_config = config.cache_config;
        let pdfium_dir = config.pdfium_dir;

        let handle = thread::Builder::new()
            .name(String::from("kite-pdfium-worker"))
            .spawn(move || {
                worker_main(WorkerBootstrap {
                    pdfium_dir: pdfium_dir.as_deref(),
                    cache: &worker_cache,
                    cache_config,
                    damage_callback: &worker_damage_cb,
                    viewport_gen: worker_viewport_gen,
                    ready_tx: &ready_tx,
                    urgent_rx: &urgent_rx,
                    prefetch_rx: &prefetch_rx,
                });
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                inner: Arc::new(PdfEngineInner {
                    cache,
                    cache_config,
                    damage_callback,
                    viewport_gen,
                    urgent_tx: Some(urgent_tx),
                    prefetch_tx: Some(prefetch_tx),
                    worker_thread: Some(handle),
                }),
            }),
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err(EngineError::WorkerDisconnected)
            }
        }
    }

    /// Registers or clears the damage callback invoked when background prefetch inserts tiles.
    ///
    /// The callback is invoked without holding the cache or callback mutexes.
    pub fn set_damage_callback(&self, cb: Option<Arc<dyn Fn() + Send + Sync>>) {
        if let Ok(mut guard) = self.inner.damage_callback.lock() {
            *guard = cb;
        }
    }

    /// Returns a clone of the shared [`ViewportGeneration`] counter used to cancel stale jobs.
    pub fn viewport_gen(&self) -> ViewportGeneration {
        self.inner.viewport_gen.clone()
    }

    /// Returns the currently active viewport generation.
    pub fn current_viewport_gen(&self) -> u64 {
        self.inner.viewport_gen.current()
    }

    /// Advances the viewport generation (call on scroll, zoom, or tab switch) so queued
    /// non-mipmap tile jobs are dropped before touching `PDFium`.
    pub fn bump_viewport_gen(&self) -> u64 {
        self.inner.viewport_gen.bump()
    }

    /// Opens a PDF file from disk, optionally decrypting it with `password`.
    ///
    /// # Errors
    /// Returns [`EngineError::Io`] if the file cannot be read,
    /// [`EngineError::EncryptedDocument`] if a password is required or incorrect,
    /// [`EngineError::MalformedDocument`] if the file is empty or corrupt,
    /// or [`EngineError::WorkerDisconnected`] if the worker thread stopped.
    pub fn open_file(
        &self,
        path: &Path,
        password: Option<&str>,
    ) -> Result<(DocId, DocumentMetadata, Vec<PageMetrics>), EngineError> {
        let secret = password.map(|raw| Zeroizing::new(raw.to_owned()));
        self.open_file_secret(path, secret)
    }

    /// Opens a PDF file from disk, optionally decrypting it with a [`Zeroizing<String>`]
    /// secret without downgrading it to a plain `&str` copy across the worker channel.
    ///
    /// # Errors
    /// Returns [`EngineError::Io`] if the file cannot be read,
    /// [`EngineError::EncryptedDocument`] if a password is required or incorrect,
    /// [`EngineError::MalformedDocument`] if the file is empty or corrupt,
    /// or [`EngineError::WorkerDisconnected`] if the worker thread stopped.
    pub fn open_file_secret(
        &self,
        path: &Path,
        password: Option<Zeroizing<String>>,
    ) -> Result<(DocId, DocumentMetadata, Vec<PageMetrics>), EngineError> {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.send_urgent(UrgentCommand::OpenFile {
            path: path.to_path_buf(),
            password,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::WorkerDisconnected)?
    }

    /// Opens a PDF from an in-memory byte vector, optionally decrypting it with `password`.
    ///
    /// # Errors
    /// Returns [`EngineError::EncryptedDocument`] if a password is required or incorrect,
    /// [`EngineError::MalformedDocument`] if the buffer is empty or corrupt,
    /// or [`EngineError::WorkerDisconnected`] if the worker thread stopped.
    pub fn open_bytes(
        &self,
        bytes: Vec<u8>,
        password: Option<&str>,
    ) -> Result<(DocId, DocumentMetadata, Vec<PageMetrics>), EngineError> {
        let secret = password.map(|raw| Zeroizing::new(raw.to_owned()));
        self.open_bytes_secret(bytes, secret)
    }

    /// Opens a PDF from an in-memory byte vector, optionally decrypting it with a
    /// [`Zeroizing<String>`] secret without downgrading it to a plain `&str` copy across the
    /// worker channel.
    ///
    /// # Errors
    /// Returns [`EngineError::EncryptedDocument`] if a password is required or incorrect,
    /// [`EngineError::MalformedDocument`] if the buffer is empty or corrupt,
    /// or [`EngineError::WorkerDisconnected`] if the worker thread stopped.
    pub fn open_bytes_secret(
        &self,
        bytes: Vec<u8>,
        password: Option<Zeroizing<String>>,
    ) -> Result<(DocId, DocumentMetadata, Vec<PageMetrics>), EngineError> {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.send_urgent(UrgentCommand::OpenBytes {
            bytes,
            password,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::WorkerDisconnected)?
    }

    /// Closes an opened document and purges its cached tiles.
    ///
    /// # Errors
    /// Returns [`EngineError::UnknownDocument`] if `doc_id` is not currently open,
    /// or [`EngineError::WorkerDisconnected`] if the worker thread stopped.
    pub fn close_document(&self, doc_id: DocId) -> Result<(), EngineError> {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.send_urgent(UrgentCommand::CloseDocument {
            doc_id,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::WorkerDisconnected)?
    }

    /// Returns the requested `512x512` (or clipped edge) tile from cache or rasterizes it on miss.
    ///
    /// # Errors
    /// Returns [`EngineError::UnsupportedZoom`] if `zoom_pct` is outside `10..=600`,
    /// [`EngineError::UnknownDocument`] if `doc_id` is not open,
    /// [`EngineError::InvalidPageIndex`] if `page_index` is out of bounds,
    /// [`EngineError::InvalidBitmapDimensions`] if the tile coordinate lies outside the page,
    /// or [`EngineError::MalformedDocument`] / [`EngineError::WorkerDisconnected`] on failure.
    pub fn get_or_render_tile(&self, req: RenderRequest) -> Result<TileBitmap, EngineError> {
        validate_zoom(req.key.zoom_pct)?;

        {
            let mut cache = self.lock_cache()?;
            if let Some(hit) = cache.get(&req.key) {
                return Ok(hit.clone());
            }
        }

        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.send_urgent(UrgentCommand::RenderTile {
            req,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::WorkerDisconnected)?
    }

    /// Looks up a cached tile without blocking on the `PDFium` worker thread.
    ///
    /// Updates cache hit/miss counters and returns a cloned [`TileBitmap`] if resident.
    ///
    /// # Errors
    /// Returns [`EngineError::WorkerDisconnected`] if the cache mutex was poisoned.
    pub fn try_get_cached_tile(&self, key: &TileKey) -> Result<Option<TileBitmap>, EngineError> {
        let mut cache = self.lock_cache()?;
        Ok(cache.get(key).cloned())
    }

    /// Returns cloned resident tiles for `(doc_id, page_index)` matching `preset` at any
    /// zoom scale other than `target_zoom_pct`, in deterministic FIFO order.
    ///
    /// # Errors
    /// Returns [`EngineError::WorkerDisconnected`] if the cache mutex was poisoned.
    pub fn get_stale_fallback_tiles(
        &self,
        doc_id: DocId,
        page_index: PageIndex,
        target_zoom_pct: u16,
        preset: RenderPreset,
    ) -> Result<Vec<(TileKey, TileBitmap)>, EngineError> {
        let cache = self.lock_cache()?;
        Ok(cache
            .get_stale_fallback_for_page_preset(doc_id, page_index, target_zoom_pct, preset)
            .into_iter()
            .map(|(k, bmp)| (k, bmp.clone()))
            .collect())
    }

    /// Returns the requested tile from cache if already resident (`peek`), or rasterizes it
    /// directly without inserting into the cache or evicting existing cached tiles.
    ///
    /// Useful for high-DPI export or offscreen rendering so active viewport tiles are never evicted.
    ///
    /// # Errors
    /// Returns [`EngineError::UnsupportedZoom`] if `zoom_pct` is outside `10..=600`,
    /// [`EngineError::UnknownDocument`] if `doc_id` is not open,
    /// [`EngineError::InvalidPageIndex`] if `page_index` is out of bounds,
    /// [`EngineError::InvalidBitmapDimensions`] if the tile coordinate lies outside the page,
    /// or [`EngineError::MalformedDocument`] / [`EngineError::WorkerDisconnected`] on failure.
    pub fn render_tile_uncached(&self, req: RenderRequest) -> Result<TileBitmap, EngineError> {
        validate_zoom(req.key.zoom_pct)?;

        {
            let cache = self.lock_cache()?;
            if let Some(hit) = cache.peek(&req.key) {
                return Ok(hit.clone());
            }
        }

        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.send_urgent(UrgentCommand::RenderTileUncached {
            req,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::WorkerDisconnected)?
    }

    /// Evicts tiles outside `viewport ± radius` and renders missing tiles within budget.
    ///
    /// Returns the number of newly rasterized tiles inserted into the cache.
    ///
    /// # Errors
    /// Returns [`EngineError::UnsupportedZoom`] if `zoom_pct` is outside `10..=600`,
    /// [`EngineError::UnknownDocument`] if `doc_id` is not open,
    /// [`EngineError::InvalidPageIndex`] if the visible range exceeds page bounds,
    /// or [`EngineError::WorkerDisconnected`] if the worker thread stopped.
    pub fn prefetch_window(
        &self,
        doc_id: DocId,
        min_visible_page: PageIndex,
        max_visible_page: PageIndex,
        zoom_pct: u16,
        preset: RenderPreset,
    ) -> Result<usize, EngineError> {
        validate_zoom(zoom_pct)?;

        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        let tx = self
            .inner
            .prefetch_tx
            .as_ref()
            .ok_or(EngineError::WorkerDisconnected)?;
        tx.send(PrefetchCommand {
            doc_id,
            min_visible_page,
            max_visible_page,
            zoom_pct,
            preset,
            viewport_gen: self.inner.viewport_gen.current(),
            reply: Some(reply_tx),
        })
        .map_err(|_| EngineError::WorkerDisconnected)?;

        reply_rx
            .recv()
            .map_err(|_| EngineError::WorkerDisconnected)?
    }

    /// Non-blocking variant of [`PdfEngine::prefetch_window`] that queues background
    /// prefetching and returns immediately without waiting on tile rasterization.
    ///
    /// Rapid calls coalesce to the latest viewport in the worker queue and notify the
    /// registered damage callback as new tiles enter the cache.
    ///
    /// # Errors
    /// Returns [`EngineError::UnsupportedZoom`] if `zoom_pct` is outside `10..=600`,
    /// or [`EngineError::WorkerDisconnected`] if the worker thread stopped.
    pub fn prefetch_window_async(
        &self,
        doc_id: DocId,
        min_visible_page: PageIndex,
        max_visible_page: PageIndex,
        zoom_pct: u16,
        preset: RenderPreset,
    ) -> Result<(), EngineError> {
        validate_zoom(zoom_pct)?;

        let tx = self
            .inner
            .prefetch_tx
            .as_ref()
            .ok_or(EngineError::WorkerDisconnected)?;
        tx.send(PrefetchCommand {
            doc_id,
            min_visible_page,
            max_visible_page,
            zoom_pct,
            preset,
            viewport_gen: self.inner.viewport_gen.current(),
            reply: None,
        })
        .map_err(|_| EngineError::WorkerDisconnected)
    }

    /// Immediately evicts all cached tiles for `doc_id` outside `[min - radius, max + radius]`.
    ///
    /// # Errors
    /// Returns [`EngineError::WorkerDisconnected`] if the cache mutex was poisoned.
    pub fn evict_outside_window(
        &self,
        doc_id: DocId,
        min_visible_page: PageIndex,
        max_visible_page: PageIndex,
    ) -> Result<usize, EngineError> {
        let mut cache = self.lock_cache()?;
        Ok(cache.evict_outside_window(
            doc_id,
            min_visible_page,
            max_visible_page,
            self.inner.cache_config.window_radius,
        ))
    }

    /// Aggressively sheds tiles belonging to an inactive document tab.
    ///
    /// Keeps at most one `(0, 0)` thumbnail tile on `keep_thumbnail_page` when `Some`.
    ///
    /// # Errors
    /// Returns [`EngineError::WorkerDisconnected`] if the cache mutex was poisoned.
    pub fn shed_inactive_doc(
        &self,
        doc_id: DocId,
        keep_thumbnail_page: Option<PageIndex>,
    ) -> Result<usize, EngineError> {
        let mut cache = self.lock_cache()?;
        Ok(cache.shed_inactive_doc(doc_id, keep_thumbnail_page))
    }

    /// Returns a point-in-time snapshot of [`SlidingWindowTileCache`] occupancy and counters.
    ///
    /// # Errors
    /// Returns [`EngineError::WorkerDisconnected`] if the cache mutex was poisoned.
    pub fn cache_stats(&self) -> Result<CacheStats, EngineError> {
        let cache = self.lock_cache()?;
        Ok(cache.stats())
    }

    /// Extracts all Unicode characters and their top-down bounding boxes from `page_index`.
    ///
    /// # Errors
    /// Returns [`EngineError::UnknownDocument`] if `doc_id` is not open,
    /// [`EngineError::InvalidPageIndex`] if `page_index >= page_count`,
    /// or [`EngineError::MalformedDocument`] / [`EngineError::WorkerDisconnected`] on failure.
    pub fn extract_page_text(
        &self,
        doc_id: DocId,
        page_index: PageIndex,
    ) -> Result<Vec<TextCharBox>, EngineError> {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.send_urgent(UrgentCommand::ExtractPageText {
            doc_id,
            page_index,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::WorkerDisconnected)?
    }

    /// Extracts all clickable hyperlink regions and resolved targets from `page_index`.
    ///
    /// # Errors
    /// Returns [`EngineError::UnknownDocument`] if `doc_id` is not open,
    /// [`EngineError::InvalidPageIndex`] if `page_index >= page_count`,
    /// or [`EngineError::MalformedDocument`] / [`EngineError::WorkerDisconnected`] on failure.
    pub fn extract_page_links(
        &self,
        doc_id: DocId,
        page_index: PageIndex,
    ) -> Result<Vec<PdfPageLink>, EngineError> {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.send_urgent(UrgentCommand::ExtractPageLinks {
            doc_id,
            page_index,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::WorkerDisconnected)?
    }

    /// Searches all pages in `doc_id` for `query`, returning up to `max_hits` results.
    ///
    /// # Errors
    /// Returns [`EngineError::UnknownDocument`] if `doc_id` is not open,
    /// or [`EngineError::MalformedDocument`] / [`EngineError::WorkerDisconnected`] on failure.
    pub fn search_text(
        &self,
        doc_id: DocId,
        query: &str,
        max_hits: usize,
    ) -> Result<Vec<TextSearchHit>, EngineError> {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.send_urgent(UrgentCommand::SearchText {
            doc_id,
            query: query.to_owned(),
            max_hits,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::WorkerDisconnected)?
    }

    /// Extracts the hierarchical bookmark / outline tree for `doc_id`.
    ///
    /// # Errors
    /// Returns [`EngineError::UnknownDocument`] if `doc_id` is not open,
    /// or [`EngineError::WorkerDisconnected`] if the worker thread stopped.
    pub fn outline_tree(&self, doc_id: DocId) -> Result<Vec<OutlineNode>, EngineError> {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.send_urgent(UrgentCommand::OutlineTree {
            doc_id,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::WorkerDisconnected)?
    }

    fn send_urgent(&self, cmd: UrgentCommand) -> Result<(), EngineError> {
        let tx = self
            .inner
            .urgent_tx
            .as_ref()
            .ok_or(EngineError::WorkerDisconnected)?;
        tx.send(cmd).map_err(|_| EngineError::WorkerDisconnected)
    }

    fn lock_cache(&self) -> Result<MutexGuard<'_, SlidingWindowTileCache>, EngineError> {
        self.inner
            .cache
            .lock()
            .map_err(|_| EngineError::WorkerDisconnected)
    }
}

struct WorkerBootstrap<'a> {
    pdfium_dir: Option<&'a Path>,
    cache: &'a Arc<Mutex<SlidingWindowTileCache>>,
    cache_config: CacheConfig,
    damage_callback: &'a Arc<Mutex<Option<DamageCallback>>>,
    viewport_gen: ViewportGeneration,
    ready_tx: &'a Sender<Result<(), EngineError>>,
    urgent_rx: &'a Receiver<UrgentCommand>,
    prefetch_rx: &'a Receiver<PrefetchCommand>,
}

fn worker_main(boot: WorkerBootstrap<'_>) {
    let WorkerBootstrap {
        pdfium_dir,
        cache,
        cache_config,
        damage_callback,
        viewport_gen,
        ready_tx,
        urgent_rx,
        prefetch_rx,
    } = boot;
    let pdfium = match load_pdfium(pdfium_dir) {
        Ok(instance) => {
            let _ = ready_tx.send(Ok(()));
            instance
        }
        Err(err) => {
            let _ = ready_tx.send(Err(err));
            return;
        }
    };

    let mut state = WorkerState {
        pdfium: &pdfium,
        docs: HashMap::new(),
        next_doc_id: 1,
        cache,
        cache_config,
        damage_callback,
        viewport_gen,
        priority_queue: TilePriorityQueue::new(),
    };

    loop {
        // Always drain urgent commands before accepting background prefetch work.
        while let Ok(cmd) = urgent_rx.try_recv() {
            if matches!(state.handle_urgent(cmd), ControlFlow::Break(())) {
                return;
            }
        }

        select! {
            recv(urgent_rx) -> msg => {
                if let Ok(cmd) = msg {
                    if matches!(state.handle_urgent(cmd), ControlFlow::Break(())) {
                        return;
                    }
                } else {
                    return;
                }
            }
            recv(prefetch_rx) -> msg => {
                if let Ok(cmd) = msg {
                    if matches!(state.handle_prefetch(cmd, urgent_rx, prefetch_rx), ControlFlow::Break(())) {
                        return;
                    }
                } else {
                    // Prefetch channel closed; continue draining urgent commands until shutdown.
                    while let Ok(cmd) = urgent_rx.recv() {
                        if matches!(state.handle_urgent(cmd), ControlFlow::Break(())) {
                            return;
                        }
                    }
                    return;
                }
            }
        }
    }
}

struct WorkerState<'p, 'c> {
    pdfium: &'p Pdfium,
    docs: HashMap<DocId, OpenDocument<'p>>,
    next_doc_id: DocId,
    cache: &'c Arc<Mutex<SlidingWindowTileCache>>,
    cache_config: CacheConfig,
    damage_callback: &'c Arc<Mutex<Option<DamageCallback>>>,
    viewport_gen: ViewportGeneration,
    priority_queue: TilePriorityQueue,
}

impl<'p> WorkerState<'p, '_> {
    fn notify_damage(&self) {
        let cb = self
            .damage_callback
            .lock()
            .ok()
            .and_then(|guard| guard.clone());
        if let Some(cb) = cb {
            cb();
        }
    }

    fn handle_urgent(&mut self, cmd: UrgentCommand) -> ControlFlow<()> {
        match cmd {
            UrgentCommand::OpenFile {
                path,
                password,
                reply,
            } => {
                let res = self.open_file_impl(&path, password);
                let _ = reply.send(res);
            }
            UrgentCommand::OpenBytes {
                bytes,
                password,
                reply,
            } => {
                let res = self.open_bytes_impl(bytes, password);
                let _ = reply.send(res);
            }
            UrgentCommand::CloseDocument { doc_id, reply } => {
                let res = self.close_document_impl(doc_id);
                let _ = reply.send(res);
            }
            UrgentCommand::RenderTile { req, reply } => {
                let res = self.render_and_cache_tile(req);
                let _ = reply.send(res);
            }
            UrgentCommand::RenderTileUncached { req, reply } => {
                let res = self.render_tile_unpacked(req);
                let _ = reply.send(res);
            }
            UrgentCommand::ExtractPageText {
                doc_id,
                page_index,
                reply,
            } => {
                let res = self.extract_page_text_impl(doc_id, page_index);
                let _ = reply.send(res);
            }
            UrgentCommand::ExtractPageLinks {
                doc_id,
                page_index,
                reply,
            } => {
                let res = self.extract_page_links_impl(doc_id, page_index);
                let _ = reply.send(res);
            }
            UrgentCommand::SearchText {
                doc_id,
                query,
                max_hits,
                reply,
            } => {
                let res = self.search_text_impl(doc_id, &query, max_hits);
                let _ = reply.send(res);
            }
            UrgentCommand::OutlineTree { doc_id, reply } => {
                let res = self.outline_tree_impl(doc_id);
                let _ = reply.send(res);
            }
            UrgentCommand::Shutdown => return ControlFlow::Break(()),
        }
        ControlFlow::Continue(())
    }

    fn drain_latest_prefetch(
        mut current: PrefetchCommand,
        prefetch_rx: &Receiver<PrefetchCommand>,
    ) -> PrefetchCommand {
        while let Ok(newer) = prefetch_rx.try_recv() {
            if let Some(reply) = current.reply.take() {
                let _ = reply.send(Ok(0));
            }
            current = newer;
        }
        current
    }

    fn handle_prefetch(
        &mut self,
        initial_cmd: PrefetchCommand,
        urgent_rx: &Receiver<UrgentCommand>,
        prefetch_rx: &Receiver<PrefetchCommand>,
    ) -> ControlFlow<()> {
        let mut cmd = Self::drain_latest_prefetch(initial_cmd, prefetch_rx);

        'batch: loop {
            let mut rendered = 0usize;
            let mut pending_prefetch_damage = false;

            if let Err(err) = self.enqueue_prefetch_requests(&cmd) {
                if let Some(reply) = cmd.reply.take() {
                    let _ = reply.send(Err(err));
                }
                return ControlFlow::Continue(());
            }

            while let Some(req) = self.priority_queue.pop_next() {
                // Yield immediately to any urgent request between single-tile rasterizations.
                while let Ok(urgent) = urgent_rx.try_recv() {
                    if matches!(self.handle_urgent(urgent), ControlFlow::Break(())) {
                        if pending_prefetch_damage {
                            self.notify_damage();
                        }
                        if let Some(reply) = cmd.reply.take() {
                            let _ = reply.send(Ok(rendered));
                        }
                        return ControlFlow::Break(());
                    }
                }

                // Coalesce if a newer viewport/zoom prefetch arrived mid-batch.
                if let Ok(newer) = prefetch_rx.try_recv() {
                    if pending_prefetch_damage {
                        self.notify_damage();
                    }
                    if let Some(reply) = cmd.reply.take() {
                        let _ = reply.send(Ok(rendered));
                    }
                    cmd = Self::drain_latest_prefetch(newer, prefetch_rx);
                    continue 'batch;
                }

                if !self.docs.contains_key(&req.key.doc_id) {
                    continue;
                }

                // Drop superseded non-mipmap prefetch work before invoking PDFium.
                if should_drop_stale_job(
                    cmd.viewport_gen,
                    self.viewport_gen.current(),
                    req.priority,
                ) {
                    continue;
                }

                let already_cached = if let Ok(guard) = self.cache.lock() {
                    guard.peek(&req.key).is_some()
                } else {
                    if let Some(reply) = cmd.reply.take() {
                        let _ = reply.send(Err(EngineError::WorkerDisconnected));
                    }
                    return ControlFlow::Break(());
                };
                if already_cached {
                    continue;
                }

                match self.render_tile_unpacked(req) {
                    Ok(bitmap) => {
                        let inserted = {
                            let Ok(mut guard) = self.cache.lock() else {
                                if let Some(reply) = cmd.reply.take() {
                                    let _ = reply.send(Err(EngineError::WorkerDisconnected));
                                }
                                return ControlFlow::Break(());
                            };
                            guard.insert_and_replace_stale_zoom(req.key, bitmap)
                        };
                        if inserted {
                            rendered = rendered.saturating_add(1);
                            // Only trigger UI damage callbacks for visible tiles; off-screen
                            // prefetch tiles populate the cache silently so idle/Split frames
                            // never enter a prefetch <-> damage <-> sync_ui spin loop.
                            if req.priority == TilePriority::Visible {
                                self.notify_damage();
                                pending_prefetch_damage = false;
                            }
                        }
                    }
                    Err(err) => {
                        warn!(
                            doc_id = req.key.doc_id,
                            page = req.key.page_index,
                            tile_x = req.key.tile_x,
                            tile_y = req.key.tile_y,
                            error = %err,
                            "prefetch tile rasterization skipped due to error"
                        );
                    }
                }
            }

            if pending_prefetch_damage {
                self.notify_damage();
            }
            if let Some(reply) = cmd.reply.take() {
                let _ = reply.send(Ok(rendered));
            }
            return ControlFlow::Continue(());
        }
    }

    fn open_file_impl(
        &mut self,
        path: &Path,
        password: Option<Zeroizing<String>>,
    ) -> Result<(DocId, DocumentMetadata, Vec<PageMetrics>), EngineError> {
        let meta = fs::metadata(path)?;
        if meta.len() == 0 {
            return Err(EngineError::MalformedDocument {
                reason: format!("PDF file '{}' is empty (0 bytes)", path.display()),
            });
        }

        let open_result = self
            .pdfium
            .load_pdf_from_file(path, password.as_deref().map(String::as_str));
        drop(password);
        let document = open_result.map_err(map_pdfium_open_error)?;

        self.register_document(document)
    }

    fn open_bytes_impl(
        &mut self,
        bytes: Vec<u8>,
        password: Option<Zeroizing<String>>,
    ) -> Result<(DocId, DocumentMetadata, Vec<PageMetrics>), EngineError> {
        if bytes.is_empty() {
            return Err(EngineError::MalformedDocument {
                reason: String::from("PDF byte buffer is empty (0 bytes)"),
            });
        }

        let open_result = self
            .pdfium
            .load_pdf_from_byte_vec(bytes, password.as_deref().map(String::as_str));
        drop(password);
        let document = open_result.map_err(map_pdfium_open_error)?;

        self.register_document(document)
    }

    fn register_document(
        &mut self,
        document: PdfDocument<'p>,
    ) -> Result<(DocId, DocumentMetadata, Vec<PageMetrics>), EngineError> {
        let pages = document.pages();
        let page_count =
            u32::try_from(pages.len()).map_err(|_| EngineError::MalformedDocument {
                reason: String::from("PDF reported negative page count"),
            })?;
        if page_count == 0 {
            return Err(EngineError::MalformedDocument {
                reason: String::from("PDF contains zero pages"),
            });
        }

        let mut metrics = Vec::with_capacity(usize::try_from(page_count).unwrap_or(0));
        for idx in 0..page_count {
            let pdf_idx =
                PdfPageIndex::try_from(idx).map_err(|_| EngineError::MalformedDocument {
                    reason: format!("page index {idx} exceeds PDFium range"),
                })?;
            let page = pages
                .get(pdf_idx)
                .map_err(|err| EngineError::MalformedDocument {
                    reason: format!("failed to inspect page {idx}: {err}"),
                })?;

            let width_pt = page.width().value;
            let height_pt = page.height().value;
            if !is_valid_page_dimension(width_pt) || !is_valid_page_dimension(height_pt) {
                return Err(EngineError::MalformedDocument {
                    reason: format!(
                        "page {idx} has out-of-range dimensions ({width_pt} x {height_pt} pt)"
                    ),
                });
            }

            let rotation_deg = match page.rotation() {
                Ok(PdfPageRenderRotation::None) | Err(_) => 0,
                Ok(PdfPageRenderRotation::Degrees90) => 90,
                Ok(PdfPageRenderRotation::Degrees180) => 180,
                Ok(PdfPageRenderRotation::Degrees270) => 270,
            };

            metrics.push(PageMetrics {
                page_index: idx,
                width_pt,
                height_pt,
                rotation_deg,
            });
        }

        let meta_collection = document.metadata();
        let metadata = DocumentMetadata {
            title: non_empty_tag(meta_collection, PdfDocumentMetadataTagType::Title),
            author: non_empty_tag(meta_collection, PdfDocumentMetadataTagType::Author),
            subject: non_empty_tag(meta_collection, PdfDocumentMetadataTagType::Subject),
            creator: non_empty_tag(meta_collection, PdfDocumentMetadataTagType::Creator),
            producer: non_empty_tag(meta_collection, PdfDocumentMetadataTagType::Producer),
            page_count,
        };

        let doc_id = self.next_doc_id;
        self.next_doc_id = self.next_doc_id.saturating_add(1);

        debug!(doc_id, page_count, "opened PDF document");
        let cloned_meta = metadata.clone();
        let cloned_metrics = metrics.clone();
        self.docs.insert(
            doc_id,
            OpenDocument {
                document,
                metadata,
                metrics,
            },
        );

        Ok((doc_id, cloned_meta, cloned_metrics))
    }

    fn close_document_impl(&mut self, doc_id: DocId) -> Result<(), EngineError> {
        if self.docs.remove(&doc_id).is_none() {
            return Err(EngineError::UnknownDocument { doc_id });
        }
        let _ = self.priority_queue.cancel_doc(doc_id);
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| EngineError::WorkerDisconnected)?;
        let _ = cache.remove_doc(doc_id);
        if self.docs.is_empty() {
            self.docs.shrink_to_fit();
            self.priority_queue.clear();
            cache.clear();
        }
        debug!(doc_id, "closed PDF document");
        Ok(())
    }

    fn render_and_cache_tile(&mut self, req: RenderRequest) -> Result<TileBitmap, EngineError> {
        // Re-check cache in case an earlier request populated it while queued.
        {
            let mut cache = self
                .cache
                .lock()
                .map_err(|_| EngineError::WorkerDisconnected)?;
            if let Some(hit) = cache.get(&req.key) {
                return Ok(hit.clone());
            }
        }

        let bitmap = self.render_tile_unpacked(req)?;
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| EngineError::WorkerDisconnected)?;
        let _ = cache.insert_and_replace_stale_zoom(req.key, bitmap.clone());
        Ok(bitmap)
    }

    fn render_tile_unpacked(&self, req: RenderRequest) -> Result<TileBitmap, EngineError> {
        let key = req.key;
        let doc = self
            .docs
            .get(&key.doc_id)
            .ok_or(EngineError::UnknownDocument { doc_id: key.doc_id })?;

        let page_count = doc.metadata.page_count;
        let metrics = doc
            .metrics
            .get(
                usize::try_from(key.page_index).map_err(|_| EngineError::InvalidPageIndex {
                    page_index: key.page_index,
                    page_count,
                })?,
            )
            .copied()
            .ok_or(EngineError::InvalidPageIndex {
                page_index: key.page_index,
                page_count,
            })?;

        let (page_px_w, page_px_h) = compute_page_pixel_size(metrics, key.zoom_pct)?;
        let sub = compute_tile_rect(page_px_w, page_px_h, key.tile_x, key.tile_y)?;

        let full_width =
            Pixels::try_from(page_px_w).map_err(|_| EngineError::MalformedDocument {
                reason: format!("page pixel width {page_px_w} overflows i32"),
            })?;
        let full_height =
            Pixels::try_from(page_px_h).map_err(|_| EngineError::MalformedDocument {
                reason: format!("page pixel height {page_px_h} overflows i32"),
            })?;
        let offset_left =
            Pixels::try_from(sub.origin_x).map_err(|_| EngineError::InvalidBitmapDimensions {
                width: sub.width,
                height: sub.height,
                actual_bytes: 0,
            })?;
        let offset_top =
            Pixels::try_from(sub.origin_y).map_err(|_| EngineError::InvalidBitmapDimensions {
                width: sub.width,
                height: sub.height,
                actual_bytes: 0,
            })?;
        let bitmap_width =
            Pixels::try_from(sub.width).map_err(|_| EngineError::InvalidBitmapDimensions {
                width: sub.width,
                height: sub.height,
                actual_bytes: 0,
            })?;
        let bitmap_height =
            Pixels::try_from(sub.height).map_err(|_| EngineError::InvalidBitmapDimensions {
                width: sub.width,
                height: sub.height,
                actual_bytes: 0,
            })?;

        let pdf_page_idx =
            PdfPageIndex::try_from(key.page_index).map_err(|_| EngineError::InvalidPageIndex {
                page_index: key.page_index,
                page_count,
            })?;
        let page = doc.document.pages().get(pdf_page_idx).map_err(|err| {
            EngineError::MalformedDocument {
                reason: format!("failed to load page {}: {err}", key.page_index),
            }
        })?;

        let byte_len = usize::try_from(sub.width)
            .ok()
            .and_then(|w| {
                usize::try_from(sub.height)
                    .ok()
                    .and_then(|h| w.checked_mul(h))
            })
            .and_then(|px| px.checked_mul(4))
            .ok_or(EngineError::InvalidBitmapDimensions {
                width: sub.width,
                height: sub.height,
                actual_bytes: 0,
            })?;

        let mut rgba = vec![0_u8; byte_len];
        let config =
            build_tile_render_config(full_width, full_height, offset_left, offset_top, key.preset);

        {
            let mut bitmap = PdfBitmap::from_bytes(
                bitmap_width,
                bitmap_height,
                PdfBitmapFormat::BGRA,
                rgba.as_mut_slice(),
            )
            .map_err(|err| EngineError::MalformedDocument {
                reason: format!("failed to allocate tile bitmap: {err}"),
            })?;

            page.render_into_bitmap_with_config(&mut bitmap, &config)
                .map_err(|err| EngineError::MalformedDocument {
                    reason: format!(
                        "failed to render page {} tile ({}, {}): {err}",
                        key.page_index, key.tile_x, key.tile_y
                    ),
                })?;
        }

        TileBitmap::new(sub.width, sub.height, rgba)
    }

    fn enqueue_prefetch_requests(&mut self, cmd: &PrefetchCommand) -> Result<(), EngineError> {
        let doc = self
            .docs
            .get(&cmd.doc_id)
            .ok_or(EngineError::UnknownDocument { doc_id: cmd.doc_id })?;
        let page_count = doc.metadata.page_count;

        let (min_vis, max_vis) = if cmd.min_visible_page <= cmd.max_visible_page {
            (cmd.min_visible_page, cmd.max_visible_page)
        } else {
            (cmd.max_visible_page, cmd.min_visible_page)
        };

        if min_vis >= page_count {
            return Err(EngineError::InvalidPageIndex {
                page_index: min_vis,
                page_count,
            });
        }
        let max_vis = max_vis.min(page_count - 1);
        let radius = self.cache_config.window_radius;
        let low = min_vis.saturating_sub(radius);
        let high = max_vis.saturating_add(radius).min(page_count - 1);

        let _ = self
            .priority_queue
            .cancel_outside_window(cmd.doc_id, min_vis, max_vis, radius);
        let _ =
            self.priority_queue
                .cancel_stale_scale_for_doc(cmd.doc_id, cmd.zoom_pct, cmd.preset);

        let max_budget = {
            let mut cache = self
                .cache
                .lock()
                .map_err(|_| EngineError::WorkerDisconnected)?;
            let _ = cache.evict_outside_window(cmd.doc_id, min_vis, max_vis, radius);
            cache.max_bytes()
        };

        let mut planned_pages: Vec<(TilePriority, PageIndex)> = Vec::new();
        for page_idx in low..=high {
            let priority = classify_page_priority(page_idx, min_vis, max_vis);
            planned_pages.push((priority, page_idx));
        }
        planned_pages.sort_by_key(|(priority, page_idx)| (*priority, *page_idx));

        let mut budget_used = 0usize;

        'outer: for (priority, page_idx) in planned_pages {
            let Some(metrics) = doc
                .metrics
                .get(usize::try_from(page_idx).unwrap_or(usize::MAX))
                .copied()
            else {
                continue;
            };
            let (page_px_w, page_px_h) = compute_page_pixel_size(metrics, cmd.zoom_pct)?;
            let (cols, rows) = tile_grid_counts(page_px_w, page_px_h)?;

            for tile_y in 0..rows {
                for tile_x in 0..cols {
                    let sub = compute_tile_rect(page_px_w, page_px_h, tile_x, tile_y)?;
                    let tile_bytes = usize::try_from(sub.width)
                        .ok()
                        .and_then(|w| {
                            usize::try_from(sub.height)
                                .ok()
                                .and_then(|h| w.checked_mul(h))
                        })
                        .and_then(|px| px.checked_mul(4))
                        .unwrap_or(usize::MAX);

                    if budget_used.saturating_add(tile_bytes) > max_budget {
                        break 'outer;
                    }

                    let key = TileKey {
                        doc_id: cmd.doc_id,
                        page_index: page_idx,
                        tile_x,
                        tile_y,
                        zoom_pct: cmd.zoom_pct,
                        preset: cmd.preset,
                    };

                    let is_resident = {
                        let cache = self
                            .cache
                            .lock()
                            .map_err(|_| EngineError::WorkerDisconnected)?;
                        cache.peek(&key).is_some()
                    };

                    budget_used = budget_used.saturating_add(tile_bytes);
                    if !is_resident {
                        self.priority_queue.push(RenderRequest {
                            key,
                            priority,
                            preset: cmd.preset,
                        });
                    }
                }
            }
        }

        Ok(())
    }

    fn load_document_page(
        &self,
        doc_id: DocId,
        page_index: PageIndex,
    ) -> Result<(u32, PdfPage<'_>), EngineError> {
        let doc = self
            .docs
            .get(&doc_id)
            .ok_or(EngineError::UnknownDocument { doc_id })?;
        let page_count = doc.metadata.page_count;
        if page_index >= page_count {
            return Err(EngineError::InvalidPageIndex {
                page_index,
                page_count,
            });
        }
        let pdf_idx =
            PdfPageIndex::try_from(page_index).map_err(|_| EngineError::InvalidPageIndex {
                page_index,
                page_count,
            })?;
        let page =
            doc.document
                .pages()
                .get(pdf_idx)
                .map_err(|err| EngineError::MalformedDocument {
                    reason: format!("failed to load page {page_index}: {err}"),
                })?;
        Ok((page_count, page))
    }

    fn extract_page_text_impl(
        &self,
        doc_id: DocId,
        page_index: PageIndex,
    ) -> Result<Vec<TextCharBox>, EngineError> {
        let (_, page) = self.load_document_page(doc_id, page_index)?;
        extract_page_text_from_page(&page)
    }

    fn extract_page_links_impl(
        &self,
        doc_id: DocId,
        page_index: PageIndex,
    ) -> Result<Vec<PdfPageLink>, EngineError> {
        let (page_count, page) = self.load_document_page(doc_id, page_index)?;
        extract_page_links_from_page(&page, page_count)
    }

    fn search_text_impl(
        &self,
        doc_id: DocId,
        query: &str,
        max_hits: usize,
    ) -> Result<Vec<TextSearchHit>, EngineError> {
        let doc = self
            .docs
            .get(&doc_id)
            .ok_or(EngineError::UnknownDocument { doc_id })?;
        search_document_text(&doc.document, query, max_hits)
    }

    fn outline_tree_impl(&self, doc_id: DocId) -> Result<Vec<OutlineNode>, EngineError> {
        let doc = self
            .docs
            .get(&doc_id)
            .ok_or(EngineError::UnknownDocument { doc_id })?;
        Ok(extract_outline_tree(&doc.document, doc.metadata.page_count))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TileSubRect {
    pub(crate) origin_x: u32,
    pub(crate) origin_y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

pub(crate) fn validate_zoom(zoom_pct: u16) -> Result<(), EngineError> {
    if !(MIN_ZOOM_PCT..=MAX_ZOOM_PCT).contains(&zoom_pct) {
        return Err(EngineError::UnsupportedZoom { zoom_pct });
    }
    Ok(())
}

pub(crate) fn is_valid_page_dimension(points: f32) -> bool {
    points.is_finite() && points > 0.0 && points <= MAX_PAGE_DIMENSION_PT
}

pub(crate) fn compute_page_pixel_size(
    metrics: PageMetrics,
    zoom_pct: u16,
) -> Result<(u32, u32), EngineError> {
    validate_zoom(zoom_pct)?;
    if !is_valid_page_dimension(metrics.width_pt) || !is_valid_page_dimension(metrics.height_pt) {
        return Err(EngineError::MalformedDocument {
            reason: format!(
                "invalid page metrics ({} x {} pt)",
                metrics.width_pt, metrics.height_pt
            ),
        });
    }

    let scale = f64::from(zoom_pct) / 100.0;
    let width_px =
        rounded_positive_f64_to_u32(f64::from(metrics.width_pt) * scale).ok_or_else(|| {
            EngineError::MalformedDocument {
                reason: String::from("scaled page width exceeds supported pixel range"),
            }
        })?;
    let height_px =
        rounded_positive_f64_to_u32(f64::from(metrics.height_pt) * scale).ok_or_else(|| {
            EngineError::MalformedDocument {
                reason: String::from("scaled page height exceeds supported pixel range"),
            }
        })?;
    Ok((width_px, height_px))
}

pub(crate) fn compute_tile_rect(
    page_px_w: u32,
    page_px_h: u32,
    tile_x: u16,
    tile_y: u16,
) -> Result<TileSubRect, EngineError> {
    let origin_x = u32::from(tile_x).saturating_mul(TILE_SIZE_PX);
    let origin_y = u32::from(tile_y).saturating_mul(TILE_SIZE_PX);
    if origin_x >= page_px_w || origin_y >= page_px_h {
        return Err(EngineError::InvalidBitmapDimensions {
            width: 0,
            height: 0,
            actual_bytes: 0,
        });
    }
    let width = (page_px_w - origin_x).min(TILE_SIZE_PX);
    let height = (page_px_h - origin_y).min(TILE_SIZE_PX);
    Ok(TileSubRect {
        origin_x,
        origin_y,
        width,
        height,
    })
}

pub(crate) fn tile_grid_counts(page_px_w: u32, page_px_h: u32) -> Result<(u16, u16), EngineError> {
    let cols = page_px_w.div_ceil(TILE_SIZE_PX);
    let rows = page_px_h.div_ceil(TILE_SIZE_PX);
    let cols_u16 = u16::try_from(cols).map_err(|_| EngineError::MalformedDocument {
        reason: format!("page tile column count {cols} exceeds u16"),
    })?;
    let rows_u16 = u16::try_from(rows).map_err(|_| EngineError::MalformedDocument {
        reason: format!("page tile row count {rows} exceeds u16"),
    })?;
    Ok((cols_u16, rows_u16))
}

fn rounded_positive_f64_to_u32(raw: f64) -> Option<u32> {
    if !raw.is_finite() {
        return None;
    }
    let rounded = raw.round().max(1.0);
    if rounded > f64::from(MAX_PAGE_PIXEL_EXTENT) {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "rounded is verified finite and clamped within 1.0..=MAX_PAGE_PIXEL_EXTENT"
    )]
    Some(rounded as u32)
}

fn classify_page_priority(
    page_idx: PageIndex,
    min_visible: PageIndex,
    max_visible: PageIndex,
) -> TilePriority {
    if page_idx >= min_visible && page_idx <= max_visible {
        TilePriority::Visible
    } else if page_idx.saturating_add(1) == min_visible || max_visible.saturating_add(1) == page_idx
    {
        TilePriority::PrefetchNear
    } else {
        TilePriority::PrefetchOuter
    }
}

fn build_tile_render_config(
    page_px_w: Pixels,
    page_px_h: Pixels,
    origin_x: Pixels,
    origin_y: Pixels,
    preset: RenderPreset,
) -> PdfRenderConfig {
    let config = PdfRenderConfig::new()
        .set_fixed_size(page_px_w, page_px_h)
        .set_origin(-origin_x, -origin_y)
        .clear_before_rendering(true)
        .set_clear_color(PdfColor::WHITE)
        .set_reverse_byte_order(true)
        .render_annotations(true)
        .set_text_smoothing(true)
        .set_path_smoothing(true)
        .set_image_smoothing(true);

    match preset {
        RenderPreset::TypedAcademic => config.use_lcd_text_rendering(true),
        RenderPreset::PresentationGraphics => {
            config.use_lcd_text_rendering(false).use_print_quality(true)
        }
        RenderPreset::ScannedNotes | _ => config.use_lcd_text_rendering(false),
    }
}

fn non_empty_tag(
    meta: &pdfium_render::prelude::PdfMetadata<'_>,
    tag: PdfDocumentMetadataTagType,
) -> Option<String> {
    meta.get(tag)
        .map(|item| item.value().trim().to_owned())
        .filter(|val| !val.is_empty())
}

fn map_pdfium_open_error(err: PdfiumError) -> EngineError {
    match err {
        PdfiumError::PdfiumLibraryInternalError(
            PdfiumInternalError::PasswordError | PdfiumInternalError::SecurityError,
        ) => EngineError::EncryptedDocument,
        PdfiumError::IoError(io_err) => EngineError::Io(io_err),
        other => EngineError::MalformedDocument {
            reason: other.to_string(),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use lopdf::dictionary;
    use lopdf::encryption::{EncryptionState, EncryptionVersion, Permissions};
    use lopdf::{Document, Object};

    use super::*;

    fn build_encrypted_sample_pdf(user_password: &str) -> Vec<u8> {
        let mut doc = Document::with_version("1.7");
        let page_tree_id = doc.new_object_id();
        let first_page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => page_tree_id,
            "MediaBox" => vec![0.into(), 0.into(), 300.into(), 400.into()],
        });
        doc.objects.insert(
            page_tree_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Count" => 1,
                "Kids" => vec![first_page_id.into()],
            }),
        );
        let cat_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => page_tree_id,
        });
        doc.trailer.set("Root", cat_id);
        doc.trailer.set(
            "ID",
            vec![
                Object::string_literal("0123456789abcdef"),
                Object::string_literal("0123456789abcdef"),
            ],
        );

        let enc_state = EncryptionState::try_from(EncryptionVersion::V2 {
            document: &doc,
            key_length: 128,
            owner_password: "owner_secret_password",
            user_password,
            permissions: Permissions::all(),
        })
        .expect("create encryption state");
        doc.encrypt(&enc_state).expect("encrypt sample pdf");

        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).expect("save encrypted sample pdf");
        bytes
    }

    #[test]
    fn open_bytes_secret_and_open_file_secret_unlock_encrypted_pdf() {
        let engine = PdfEngine::new(PdfEngineConfig::default()).expect("engine initializes");
        let enc_bytes = build_encrypted_sample_pdf("Secret9");

        assert!(matches!(
            engine.open_bytes_secret(
                enc_bytes.clone(),
                Some(Zeroizing::new(String::from("wrong")))
            ),
            Err(EngineError::EncryptedDocument)
        ));

        let (doc_bytes_id, meta_bytes, _) = engine
            .open_bytes_secret(
                enc_bytes.clone(),
                Some(Zeroizing::new(String::from("Secret9"))),
            )
            .expect("open_bytes_secret unlocks with Zeroizing password");
        assert_eq!(meta_bytes.page_count, 1);
        engine
            .close_document(doc_bytes_id)
            .expect("close bytes document");

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "kite_worker_secret_test_{}_{nonce}.pdf",
            std::process::id()
        ));
        fs::write(&path, &enc_bytes).expect("write encrypted pdf");

        let wrong_file = engine.open_file_secret(&path, Some(Zeroizing::new(String::from("bad"))));
        assert!(matches!(wrong_file, Err(EngineError::EncryptedDocument)));

        let (doc_file_id, meta_file, _) = engine
            .open_file_secret(&path, Some(Zeroizing::new(String::from("Secret9"))))
            .expect("open_file_secret unlocks with Zeroizing password");
        assert_eq!(meta_file.page_count, 1);
        engine
            .close_document(doc_file_id)
            .expect("close file document");

        let _ = fs::remove_file(&path);
    }
}
