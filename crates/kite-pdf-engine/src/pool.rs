//! Pure-Rust background post-processing worker pool for decoded PDF tiles.
//!
//! # `PDFium` Thread-Safety Finding (`M6.5-B` Safety Gate)
//! Per `pdfium-render-0.9.7/src/bindings/thread_safe.rs:4-6`:
//! > *"Pdfium itself is not thread-safe, so acquiring an exclusive lock on access to
//! > Pdfium is the only way to guarantee thread safety. We acquire the lock on the
//! > first call to FPDF_InitLibrary(), and release the lock on the last call to
//! > FPDF_DestroyLibrary()."*
//!
//! Consequently, all `FPDF_*` rasterization calls stay serialized on the single
//! `kite-pdfium-worker` thread (with fast pre-lock `viewport_gen` stale-job cancellation
//! before invoking `PDFium`), while heavy **pure-Rust post-processing** — stride
//! validation, rotation, `~350 px` low-res mipmap downscaling, and CV filters
//! (`Clean` / `PgDark`) — fans out across this bounded 2–3 thread pool.

use std::sync::Arc;
use std::thread::{self, JoinHandle};

use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use kite_core_types::{PageMetrics, TilePriority};
use kite_tile_cache::{FilteredTileKey, MipmapBitmap, PageDarkMode, ViewportGeneration};

/// Default number of pure-Rust post-processing worker threads.
pub const DEFAULT_POST_PROCESS_THREADS: usize = 2;

/// Maximum number of pure-Rust post-processing worker threads.
pub const MAX_POST_PROCESS_THREADS: usize = 3;

/// Optional worker-baked CV filter hook executed inside [`TilePostProcessPool`] threads.
///
/// Arguments: `(width, height, rgba_bytes, clean_level, page_dark_mode)`.
/// Returns filtered tightly packed RGBA8 bytes (`width * height * 4`) or `None` to keep input.
pub type TileFilterHook =
    Arc<dyn Fn(u32, u32, &[u8], u8, PageDarkMode) -> Option<Vec<u8>> + Send + Sync>;

/// Returns `true` when `job_gen` is strictly older than `active_gen` for non-mipmap lanes.
///
/// Called before touching `PDFium` or running CV filters so superseded scroll/zoom/tab jobs
/// are discarded immediately.
pub fn should_drop_stale_job(job_gen: u64, active_gen: u64, priority: TilePriority) -> bool {
    job_gen < active_gen && priority != TilePriority::Mipmap
}

/// Validates that `rgba_len` equals `width * height * 4` with non-zero dimensions and
/// no integer overflow. Returns the exact expected byte length on success.
pub fn validate_rgba_stride(width: u32, height: u32, rgba_len: usize) -> Option<usize> {
    if width == 0 || height == 0 {
        return None;
    }
    let expected = usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?
        .checked_mul(4)?;
    (rgba_len == expected).then_some(expected)
}

/// Rotates a validated tightly packed RGBA8 buffer clockwise by `90° * (rotation_steps_cw % 4)`.
///
/// Returns `None` if `src` fails strict stride validation.
pub fn rotate_rgba_buffer(
    src: &[u8],
    width: u32,
    height: u32,
    rotation_steps_cw: u8,
) -> Option<(Vec<u8>, u32, u32)> {
    validate_rgba_stride(width, height, src.len())?;
    let rot = rotation_steps_cw % 4;
    if rot == 0 {
        return Some((src.to_vec(), width, height));
    }

    let w = usize::try_from(width).ok()?;
    let h = usize::try_from(height).ok()?;
    let (out_w, out_h) = if rot % 2 == 1 {
        (height, width)
    } else {
        (width, height)
    };
    let mut rotated = vec![0_u8; src.len()];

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

    Some((rotated, out_w, out_h))
}

/// Downscales a tightly packed RGBA8 page bitmap to a lightweight preview mipmap targeting
/// `target_width_px` (typically [`MIPMAP_TARGET_WIDTH_PX`], `350 px`), preserving aspect ratio.
///
/// Uses box-averaged sampling per destination pixel to avoid aliasing on fine text/lines.
pub fn downscale_to_mipmap(
    rgba: &[u8],
    width: u32,
    height: u32,
    target_width_px: u32,
) -> Option<MipmapBitmap> {
    validate_rgba_stride(width, height, rgba.len())?;
    if target_width_px == 0 {
        return None;
    }

    if width <= target_width_px {
        return MipmapBitmap::new(width, height, rgba.to_vec());
    }

    let out_w = target_width_px;
    let out_h_u64 =
        (u64::from(height) * u64::from(out_w) + u64::from(width) / 2) / u64::from(width);
    let out_h = u32::try_from(out_h_u64.max(1)).ok()?;
    let src_w = usize::try_from(width).ok()?;
    let src_h = usize::try_from(height).ok()?;
    let dst_w = usize::try_from(out_w).ok()?;
    let dst_h = usize::try_from(out_h).ok()?;

    let mut out = vec![0_u8; dst_w.checked_mul(dst_h)?.checked_mul(4)?];

    for dy in 0..dst_h {
        let sy0 = (dy * src_h) / dst_h;
        let sy1 = (((dy + 1) * src_h) / dst_h).max(sy0 + 1).min(src_h);
        for dx in 0..dst_w {
            let sx0 = (dx * src_w) / dst_w;
            let sx1 = (((dx + 1) * src_w) / dst_w).max(sx0 + 1).min(src_w);

            let mut acc = [0_u64; 4];
            let mut count = 0_u64;
            for sy in sy0..sy1 {
                let row_off = sy * src_w * 4;
                for sx in sx0..sx1 {
                    let off = row_off + sx * 4;
                    acc[0] += u64::from(rgba[off]);
                    acc[1] += u64::from(rgba[off + 1]);
                    acc[2] += u64::from(rgba[off + 2]);
                    acc[3] += u64::from(rgba[off + 3]);
                    count += 1;
                }
            }
            let dst_off = (dy * dst_w + dx) * 4;
            if count > 0 {
                let half = count / 2;
                out[dst_off] = u8::try_from((acc[0] + half) / count).unwrap_or(255);
                out[dst_off + 1] = u8::try_from((acc[1] + half) / count).unwrap_or(255);
                out[dst_off + 2] = u8::try_from((acc[2] + half) / count).unwrap_or(255);
                out[dst_off + 3] = u8::try_from((acc[3] + half) / count).unwrap_or(255);
            }
        }
    }

    MipmapBitmap::new(out_w, out_h, out)
}

/// Checks whether a rendered tile bitmap's dimensions match the expected PDF aspect ratio
/// within a 2-pixel rounding tolerance (guards against horizontal pixel tearing).
pub fn aspect_matches_expected(
    actual_w: u32,
    actual_h: u32,
    expected_w: u32,
    expected_h: u32,
) -> bool {
    if actual_w == 0 || actual_h == 0 || expected_w == 0 || expected_h == 0 {
        return false;
    }
    actual_w.abs_diff(expected_w) <= 2 && actual_h.abs_diff(expected_h) <= 2
}

/// Work item submitted to [`TilePostProcessPool`] after `PDFium` rasterization completes.
#[derive(Debug)]
pub struct TilePostProcessRequest {
    /// Worker-baked CV tile key.
    pub key: FilteredTileKey,
    /// Scheduling priority lane.
    pub priority: TilePriority,
    /// Viewport generation active when this job was created.
    pub viewport_gen: u64,
    /// Raw tile width in pixels.
    pub width: u32,
    /// Raw tile height in pixels.
    pub height: u32,
    /// Raw tightly packed RGBA8 pixels.
    pub rgba: Vec<u8>,
    /// Clockwise rotation steps (`0..4`).
    pub rotation_steps_cw: u8,
    /// Optional low-res mipmap output target width (`Some(MIPMAP_TARGET_WIDTH_PX)` when requested).
    pub mipmap_target_width_px: Option<u32>,
}

/// Outcome returned from [`TilePostProcessPool`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TilePostProcessOutcome {
    /// Job was dropped before running CV/rotation because its `viewport_gen` became stale.
    DroppedStale,
    /// Input buffer failed strict `width * height * 4` stride validation.
    InvalidStride,
    /// Post-processed tile ready for upload / cache insertion.
    Ready {
        /// Key identifying the processed tile.
        key: FilteredTileKey,
        /// Final oriented width in pixels.
        width: u32,
        /// Final oriented height in pixels.
        height: u32,
        /// Validated tightly packed RGBA8 bytes.
        rgba: Vec<u8>,
        /// Optional downscaled mipmap bitmap.
        mipmap: Option<MipmapBitmap>,
    },
}

enum PoolMessage {
    Job {
        req: TilePostProcessRequest,
        reply: Sender<TilePostProcessOutcome>,
    },
    Shutdown,
}

/// Bounded 2–3 thread pure-Rust pool for CV filtering, rotation, stride checking, and mipmaps.
pub struct TilePostProcessPool {
    tx: Option<Sender<PoolMessage>>,
    workers: Vec<JoinHandle<()>>,
    viewport_gen: ViewportGeneration,
}

impl std::fmt::Debug for TilePostProcessPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TilePostProcessPool")
            .field("worker_count", &self.workers.len())
            .field("viewport_gen", &self.viewport_gen.current())
            .finish_non_exhaustive()
    }
}

impl Drop for TilePostProcessPool {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            for _ in 0..self.workers.len() {
                let _ = tx.send(PoolMessage::Shutdown);
            }
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl TilePostProcessPool {
    /// Spawns a bounded pool with `thread_count` clamped to `1..=MAX_POST_PROCESS_THREADS`.
    pub fn new(
        thread_count: usize,
        viewport_gen: ViewportGeneration,
        filter_hook: Option<&TileFilterHook>,
    ) -> Self {
        let count = thread_count.clamp(1, MAX_POST_PROCESS_THREADS);
        let (tx, rx) = unbounded::<PoolMessage>();
        let mut workers = Vec::with_capacity(count);

        for idx in 0..count {
            let worker_rx = rx.clone();
            let worker_gen = viewport_gen.clone();
            let worker_hook = filter_hook.cloned();
            let name = format!("kite-tile-post-{idx}");
            if let Ok(handle) = thread::Builder::new().name(name).spawn(move || {
                post_worker_main(&worker_rx, &worker_gen, worker_hook.as_ref());
            }) {
                workers.push(handle);
            }
        }

        Self {
            tx: Some(tx),
            workers,
            viewport_gen,
        }
    }

    /// Returns the number of live worker threads.
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// Submits a job and blocks until its outcome returns (returns `DroppedStale` if shut down).
    pub fn process_blocking(&self, req: TilePostProcessRequest) -> TilePostProcessOutcome {
        let Some(ref tx) = self.tx else {
            return TilePostProcessOutcome::DroppedStale;
        };
        if should_drop_stale_job(req.viewport_gen, self.viewport_gen.current(), req.priority) {
            return TilePostProcessOutcome::DroppedStale;
        }
        let (reply_tx, reply_rx) = bounded(1);
        if tx
            .send(PoolMessage::Job {
                req,
                reply: reply_tx,
            })
            .is_err()
        {
            return TilePostProcessOutcome::DroppedStale;
        }
        reply_rx
            .recv()
            .unwrap_or(TilePostProcessOutcome::DroppedStale)
    }

    /// Submits a job asynchronously and returns a receiver for its outcome.
    pub fn submit_async(
        &self,
        req: TilePostProcessRequest,
    ) -> Option<Receiver<TilePostProcessOutcome>> {
        let tx = self.tx.as_ref()?;
        if should_drop_stale_job(req.viewport_gen, self.viewport_gen.current(), req.priority) {
            let (reply_tx, reply_rx) = bounded(1);
            let _ = reply_tx.send(TilePostProcessOutcome::DroppedStale);
            return Some(reply_rx);
        }
        let (reply_tx, reply_rx) = bounded(1);
        tx.send(PoolMessage::Job {
            req,
            reply: reply_tx,
        })
        .ok()?;
        Some(reply_rx)
    }
}

fn post_worker_main(
    rx: &Receiver<PoolMessage>,
    viewport_gen: &ViewportGeneration,
    filter_hook: Option<&TileFilterHook>,
) {
    while let Ok(msg) = rx.recv() {
        match msg {
            PoolMessage::Shutdown => break,
            PoolMessage::Job { req, reply } => {
                let outcome = execute_post_job(req, viewport_gen.current(), filter_hook);
                let _ = reply.send(outcome);
            }
        }
    }
}

fn execute_post_job(
    req: TilePostProcessRequest,
    active_gen: u64,
    filter_hook: Option<&TileFilterHook>,
) -> TilePostProcessOutcome {
    if should_drop_stale_job(req.viewport_gen, active_gen, req.priority) {
        return TilePostProcessOutcome::DroppedStale;
    }
    if validate_rgba_stride(req.width, req.height, req.rgba.len()).is_none() {
        return TilePostProcessOutcome::InvalidStride;
    }

    let page_dark = if req.key.pg_dark {
        PageDarkMode::On
    } else {
        PageDarkMode::Off
    };

    let filtered = if (req.key.clean_level > 0 || req.key.pg_dark) && filter_hook.is_some() {
        match filter_hook {
            Some(hook) => hook(
                req.width,
                req.height,
                &req.rgba,
                req.key.clean_level,
                page_dark,
            )
            .filter(|buf| validate_rgba_stride(req.width, req.height, buf.len()).is_some())
            .unwrap_or(req.rgba),
            None => req.rgba,
        }
    } else {
        req.rgba
    };

    let Some((oriented, out_w, out_h)) =
        rotate_rgba_buffer(&filtered, req.width, req.height, req.rotation_steps_cw)
    else {
        return TilePostProcessOutcome::InvalidStride;
    };

    let mipmap = req
        .mipmap_target_width_px
        .and_then(|target| downscale_to_mipmap(&oriented, out_w, out_h, target));

    TilePostProcessOutcome::Ready {
        key: req.key,
        width: out_w,
        height: out_h,
        rgba: oriented,
        mipmap,
    }
}

/// Computes an exact 1-based page count display string from zero-based `page_index` and
/// `PageMetrics` slice length (guarding against off-by-one mismatches such as `OBS-057`).
pub fn format_one_based_page_label(page_index: u32, pages: &[PageMetrics]) -> (u32, usize) {
    let total = pages.len();
    let display_idx = if total == 0 {
        0
    } else {
        page_index
            .saturating_add(1)
            .min(u32::try_from(total).unwrap_or(u32::MAX))
    };
    (display_idx, total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kite_core_types::{RenderPreset, TileKey};
    use kite_tile_cache::MIPMAP_TARGET_WIDTH_PX;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn base_key(clean_level: u8, pg_dark: PageDarkMode) -> FilteredTileKey {
        FilteredTileKey::from_tile_key(
            TileKey {
                doc_id: 1,
                page_index: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: 100,
                preset: RenderPreset::TypedAcademic,
            },
            clean_level,
            pg_dark,
        )
    }

    #[test]
    fn validates_rgba_stride_and_rejects_tearing_mismatch() {
        assert_eq!(
            validate_rgba_stride(512, 512, 512 * 512 * 4),
            Some(1_048_576)
        );
        assert_eq!(validate_rgba_stride(512, 512, 512 * 512 * 4 - 4), None);
        assert_eq!(validate_rgba_stride(0, 512, 0), None);
        assert_eq!(validate_rgba_stride(u32::MAX, u32::MAX, 16), None);
        assert!(aspect_matches_expected(512, 512, 512, 512));
        assert!(aspect_matches_expected(511, 512, 512, 512));
        assert!(!aspect_matches_expected(256, 512, 512, 512));
    }

    #[test]
    fn downscales_to_350px_mipmap_preserving_aspect_ratio() {
        let w = 700_u32;
        let h = 1000_u32;
        let rgba = vec![128_u8; (w * h * 4) as usize];
        let mip = downscale_to_mipmap(&rgba, w, h, MIPMAP_TARGET_WIDTH_PX).expect("mipmap");
        assert_eq!(mip.width(), 350);
        assert_eq!(mip.height(), 500);
        assert_eq!(mip.byte_len(), 350 * 500 * 4);
        assert_eq!(mip.rgba()[0], 128);
    }

    #[test]
    fn pool_drops_stale_jobs_and_runs_worker_baked_filter_hook() {
        let vgen = ViewportGeneration::new();
        let hook_calls = Arc::new(AtomicUsize::new(0));
        let hook_calls_clone = Arc::clone(&hook_calls);
        let hook: TileFilterHook = Arc::new(move |_w, _h, src, clean, dark| {
            hook_calls_clone.fetch_add(1, Ordering::Relaxed);
            let mut out = src.to_vec();
            if dark.is_enabled() {
                for px in out.as_chunks_mut::<4>().0 {
                    px[0] = 255 - px[0];
                    px[1] = 255 - px[1];
                    px[2] = 255 - px[2];
                }
            }
            if clean > 0 {
                for px in out.as_chunks_mut::<4>().0 {
                    px[0] = px[0].saturating_add(1);
                }
            }
            Some(out)
        });

        let pool =
            TilePostProcessPool::new(DEFAULT_POST_PROCESS_THREADS, vgen.clone(), Some(&hook));
        assert_eq!(pool.worker_count(), 2);

        let g1 = vgen.current();
        let g2 = vgen.bump();

        let dropped = pool.process_blocking(TilePostProcessRequest {
            key: base_key(1, PageDarkMode::On),
            priority: TilePriority::Visible,
            viewport_gen: g1,
            width: 4,
            height: 4,
            rgba: vec![10_u8; 4 * 4 * 4],
            rotation_steps_cw: 0,
            mipmap_target_width_px: None,
        });
        assert_eq!(dropped, TilePostProcessOutcome::DroppedStale);
        assert_eq!(hook_calls.load(Ordering::Relaxed), 0);

        let ready = pool.process_blocking(TilePostProcessRequest {
            key: base_key(1, PageDarkMode::On),
            priority: TilePriority::Visible,
            viewport_gen: g2,
            width: 4,
            height: 2,
            rgba: vec![10_u8; 4 * 2 * 4],
            rotation_steps_cw: 1,
            mipmap_target_width_px: Some(2),
        });
        match ready {
            TilePostProcessOutcome::Ready {
                width,
                height,
                rgba,
                mipmap,
                ..
            } => {
                assert_eq!((width, height), (2, 4));
                // 255 - 10 + 1 = 246
                assert_eq!(rgba[0], 246);
                let mip = mipmap.expect("mipmap present");
                assert_eq!((mip.width(), mip.height()), (2, 4));
            }
            other => panic!("expected Ready outcome, got {other:?}"),
        }
        assert_eq!(hook_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn pool_rejects_corrupted_stride_and_keeps_mipmap_across_gen_bump() {
        let vgen = ViewportGeneration::new();
        let pool = TilePostProcessPool::new(2, vgen.clone(), None);
        let g1 = vgen.current();
        let _g2 = vgen.bump();

        let bad = pool.process_blocking(TilePostProcessRequest {
            key: base_key(0, PageDarkMode::Off),
            priority: TilePriority::Mipmap,
            viewport_gen: g1,
            width: 4,
            height: 4,
            rgba: vec![0_u8; 12],
            rotation_steps_cw: 0,
            mipmap_target_width_px: None,
        });
        assert_eq!(bad, TilePostProcessOutcome::InvalidStride);

        let mip_ok = pool.process_blocking(TilePostProcessRequest {
            key: base_key(0, PageDarkMode::Off),
            priority: TilePriority::Mipmap,
            viewport_gen: g1,
            width: 4,
            height: 4,
            rgba: vec![200_u8; 4 * 4 * 4],
            rotation_steps_cw: 0,
            mipmap_target_width_px: Some(2),
        });
        assert!(matches!(mip_ok, TilePostProcessOutcome::Ready { .. }));
    }

    #[test]
    fn format_one_based_page_label_matches_page_count() {
        let pages: Vec<PageMetrics> = (0..76)
            .map(|i| PageMetrics {
                page_index: i,
                width_pt: 595.0,
                height_pt: 842.0,
                rotation_deg: 0,
            })
            .collect();
        assert_eq!(format_one_based_page_label(0, &pages), (1, 76));
        assert_eq!(format_one_based_page_label(75, &pages), (76, 76));
        assert_eq!(format_one_based_page_label(99, &pages), (76, 76));
        assert_eq!(format_one_based_page_label(0, &[]), (0, 0));
    }
}
