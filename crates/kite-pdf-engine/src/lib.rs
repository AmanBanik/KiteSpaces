//! Core `PDFium` rendering engine, bounded tile rasterizer, text search, and outline extractor.
//!
//! `kite-pdf-engine` is the sole FFI boundary in `KitePDF`'s document pipeline. It confines all
//! `PDFium` state to a dedicated worker thread while exposing a safe, `Send + Sync` [`PdfEngine`]
//! API backed by [`kite_tile_cache::SlidingWindowTileCache`].

#![deny(unsafe_op_in_unsafe_fn)]

mod outline;
mod pdfium_loader;
pub mod pool;
mod text;
mod worker;

pub use kite_core_types::{
    CacheConfig, DocId, DocumentMetadata, EngineError, OutlineNode, PageIndex, PageMetrics,
    PageRectPt, PdfLinkTarget, PdfPageLink, RenderPreset, RenderRequest, TextCharBox,
    TextSearchHit, TileBitmap, TileKey, TilePriority, MAX_ZOOM_PCT, MIN_ZOOM_PCT, TILE_BYTES_RGBA8,
    TILE_SIZE_PX,
};
pub use kite_tile_cache::{CacheStats, ViewportGeneration};
pub use pool::{
    aspect_matches_expected, downscale_to_mipmap, format_one_based_page_label, rotate_rgba_buffer,
    should_drop_stale_job, validate_rgba_stride, TileFilterHook, TilePostProcessOutcome,
    TilePostProcessPool, TilePostProcessRequest, DEFAULT_POST_PROCESS_THREADS,
    MAX_POST_PROCESS_THREADS,
};
pub use worker::{PdfEngine, PdfEngineConfig};

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::worker::{
        compute_page_pixel_size, compute_tile_rect, tile_grid_counts, validate_zoom,
    };

    #[test]
    fn validates_zoom_bounds() {
        assert!(validate_zoom(MIN_ZOOM_PCT).is_ok());
        assert!(validate_zoom(MAX_ZOOM_PCT).is_ok());
        assert!(matches!(
            validate_zoom(MIN_ZOOM_PCT - 1),
            Err(EngineError::UnsupportedZoom { .. })
        ));
        assert!(matches!(
            validate_zoom(MAX_ZOOM_PCT + 1),
            Err(EngineError::UnsupportedZoom { .. })
        ));
    }

    #[test]
    fn computes_clipped_edge_tiles_at_600_percent_zoom() {
        let a4 = PageMetrics {
            page_index: 0,
            width_pt: 595.0,
            height_pt: 842.0,
            rotation_deg: 0,
        };
        let (pw, ph) = compute_page_pixel_size(a4, 600).expect("600% zoom fits");
        assert_eq!(pw, 3570);
        assert_eq!(ph, 5052);

        let (cols, rows) = tile_grid_counts(pw, ph).expect("grid fits u16");
        assert_eq!(cols, 7);
        assert_eq!(rows, 10);

        let interior = compute_tile_rect(pw, ph, 0, 0).expect("origin tile valid");
        assert_eq!((interior.width, interior.height), (512, 512));

        let corner = compute_tile_rect(pw, ph, cols - 1, rows - 1).expect("corner tile valid");
        assert_eq!(corner.origin_x, 6 * 512);
        assert_eq!(corner.origin_y, 9 * 512);
        assert_eq!(corner.width, 3570 - 6 * 512);
        assert_eq!(corner.height, 5052 - 9 * 512);
        assert!(corner.width <= TILE_SIZE_PX);
        assert!(corner.height <= TILE_SIZE_PX);

        assert!(compute_tile_rect(pw, ph, cols, 0).is_err());
        assert!(compute_tile_rect(pw, ph, 0, rows).is_err());
    }

    proptest! {
        #[test]
        fn prop_tile_grid_covers_exact_page_without_exceeding_tile_size(
            width_pt in 20.0f32..2000.0,
            height_pt in 20.0f32..2000.0,
            zoom_pct in MIN_ZOOM_PCT..=MAX_ZOOM_PCT,
        ) {
            let metrics = PageMetrics {
                page_index: 0,
                width_pt,
                height_pt,
                rotation_deg: 0,
            };
            let (pw, ph) = compute_page_pixel_size(metrics, zoom_pct).expect("valid dimensions");
            let (cols, rows) = tile_grid_counts(pw, ph).expect("valid grid");

            let mut total_width = 0u32;
            for tx in 0..cols {
                let r = compute_tile_rect(pw, ph, tx, 0).expect("row 0 tile valid");
                prop_assert!(r.width >= 1 && r.width <= TILE_SIZE_PX);
                total_width += r.width;
            }
            prop_assert_eq!(total_width, pw);

            let mut total_height = 0u32;
            for ty in 0..rows {
                let r = compute_tile_rect(pw, ph, 0, ty).expect("col 0 tile valid");
                prop_assert!(r.height >= 1 && r.height <= TILE_SIZE_PX);
                total_height += r.height;
            }
            prop_assert_eq!(total_height, ph);
        }
    }
}
