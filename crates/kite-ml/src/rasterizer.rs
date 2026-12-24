//! Pure-Rust anti-aliased `32x32` capsule rasterizer for Snappy 2D-CNN inference.
//!
//! Shared mathematical contract with `ml-lab/rasterizer.py`:
//! - Uniform aspect-preserving normalization into a `24x24` inner box centered in `32x32` (`4 px` pad).
//! - Signed-distance capsule coverage with pixel centers at `(ix + 0.5, iy + 0.5)`.
//! - Default `2.0 px` stroke width (`radius = 1.0 px`), combined via `max` in `[0.0, 1.0]`.
//! - Safe handling of empty inputs, non-finite coordinates, single dots, and degenerate 1D lines.

/// Output raster width and height in pixels.
pub const RASTER_SIZE: usize = 32;

/// Total number of `f32` elements in a rasterized bitmap (`32 * 32`).
pub const RASTER_PIXELS: usize = RASTER_SIZE * RASTER_SIZE;

/// Inner normalization box size in pixels (leaves a `4.0 px` margin on all four sides).
pub const INNER_BOX_SIZE: f32 = 24.0;

/// Center coordinate of the `32x32` canvas.
const CANVAS_CENTER: f32 = 16.0;

/// Maximum valid pixel index coordinate as `f32`.
const MAX_COORD_F32: f32 = 31.0;

/// Maximum valid pixel index as `u8`.
const MAX_COORD_U8: u8 = 31;

/// Default anti-aliased stroke width in pixels.
pub const DEFAULT_STROKE_WIDTH_PX: f32 = 2.0;

/// Epsilon below which a cluster bounding box is treated as a single dot.
const DEGENERATE_EXTENT_EPS: f32 = 1.0e-6;

/// Epsilon below which a segment is treated as a zero-length point capsule.
const DEGENERATE_SEG_LEN_SQ_EPS: f32 = 1.0e-12;

/// Rasterizes a multi-stroke cluster into a freshly allocated `[f32; 1024]` buffer
/// using [`DEFAULT_STROKE_WIDTH_PX`] (`2.0 px`).
#[must_use]
pub fn rasterize_strokes(strokes: &[Vec<(f32, f32)>]) -> [f32; RASTER_PIXELS] {
    let mut out = [0.0_f32; RASTER_PIXELS];
    rasterize_strokes_into(strokes, DEFAULT_STROKE_WIDTH_PX, &mut out);
    out
}

/// Rasterizes a multi-stroke cluster into a caller-provided `[f32; 1024]` buffer
/// with zero heap allocation.
pub fn rasterize_strokes_into(
    strokes: &[Vec<(f32, f32)>],
    stroke_width_px: f32,
    out: &mut [f32; RASTER_PIXELS],
) {
    out.fill(0.0_f32);

    let width = if stroke_width_px.is_finite() && stroke_width_px > 0.0_f32 {
        stroke_width_px
    } else {
        DEFAULT_STROKE_WIDTH_PX
    };
    let radius = width * 0.5_f32;

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut has_point = false;

    for stroke in strokes {
        for &(x, y) in stroke {
            if x.is_finite() && y.is_finite() {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                has_point = true;
            }
        }
    }

    if !has_point {
        return;
    }

    let bbox_w = max_x - min_x;
    let bbox_h = max_y - min_y;
    let extent = bbox_w.max(bbox_h);

    if !extent.is_finite() || extent <= DEGENERATE_EXTENT_EPS {
        draw_capsule(
            CANVAS_CENTER,
            CANVAS_CENTER,
            CANVAS_CENTER,
            CANVAS_CENTER,
            radius,
            out,
        );
        return;
    }

    let cx = f32::midpoint(min_x, max_x);
    let cy = f32::midpoint(min_y, max_y);
    let scale = INNER_BOX_SIZE / extent;

    for stroke in strokes {
        let mut prev: Option<(f32, f32)> = None;
        let mut drew_any = false;
        for &(x, y) in stroke {
            if !x.is_finite() || !y.is_finite() {
                prev = None;
                continue;
            }
            let px = (x - cx) * scale + CANVAS_CENTER;
            let py = (y - cy) * scale + CANVAS_CENTER;
            if let Some((ax, ay)) = prev {
                draw_capsule(ax, ay, px, py, radius, out);
                drew_any = true;
            }
            prev = Some((px, py));
        }
        if !drew_any {
            if let Some((px, py)) = prev {
                draw_capsule(px, py, px, py, radius, out);
            }
        }
    }
}

/// Rasterizes a single anti-aliased capsule segment `(ax, ay) -> (bx, by)` using `max` blending.
#[inline]
fn draw_capsule(ax: f32, ay: f32, bx: f32, by: f32, radius: f32, out: &mut [f32; RASTER_PIXELS]) {
    let pad = radius + 1.0_f32;

    let x0_f = (ax.min(bx) - pad).floor().clamp(0.0_f32, MAX_COORD_F32);
    let x1_f = (ax.max(bx) + pad).ceil().clamp(0.0_f32, MAX_COORD_F32);
    let y0_f = (ay.min(by) - pad).floor().clamp(0.0_f32, MAX_COORD_F32);
    let y1_f = (ay.max(by) + pad).ceil().clamp(0.0_f32, MAX_COORD_F32);

    let (x0, x1, y0, y1) = (
        coord_floor_u8(x0_f),
        coord_floor_u8(x1_f),
        coord_floor_u8(y0_f),
        coord_floor_u8(y1_f),
    );

    let abx = bx - ax;
    let aby = by - ay;
    let len_sq = abx * abx + aby * aby;
    let aa_edge = radius + 0.5_f32;

    for iy in y0..=y1 {
        let qy = f32::from(iy) + 0.5_f32;
        let row_offset = usize::from(iy) * RASTER_SIZE;
        for ix in x0..=x1 {
            let qx = f32::from(ix) + 0.5_f32;
            let t = if len_sq <= DEGENERATE_SEG_LEN_SQ_EPS {
                0.0_f32
            } else {
                (((qx - ax) * abx + (qy - ay) * aby) / len_sq).clamp(0.0_f32, 1.0_f32)
            };
            let cx = ax + t * abx;
            let cy = ay + t * aby;
            let dx = qx - cx;
            let dy = qy - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let alpha = (aa_edge - dist).clamp(0.0_f32, 1.0_f32);
            let idx = row_offset + usize::from(ix);
            if let Some(cell) = out.get_mut(idx) {
                if alpha > *cell {
                    *cell = alpha;
                }
            }
        }
    }
}

/// Converts a clamped integer-valued coordinate in `[0.0, 31.0]` to `u8` with zero casts.
#[inline]
fn coord_floor_u8(val: f32) -> u8 {
    for c in 0..=MAX_COORD_U8 {
        if val <= f32::from(c) {
            return c;
        }
    }
    MAX_COORD_U8
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn empty_and_non_finite_produce_blank_canvas() {
        let empty = rasterize_strokes(&[]);
        assert!(empty.iter().all(|&v| v == 0.0));

        let bad = vec![vec![(f32::NAN, 1.0), (f32::INFINITY, 2.0)]];
        let out = rasterize_strokes(&bad);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn single_dot_and_degenerate_1d_lines_are_finite_and_centered() {
        let dot = vec![vec![(42.0, -17.0)]];
        let dot_img = rasterize_strokes(&dot);
        assert!(dot_img
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        let dot_sum: f32 = dot_img.iter().sum();
        assert!(dot_sum > 1.0, "expected visible dot, got sum={dot_sum}");
        assert!(dot_img[16 * RASTER_SIZE + 16] > 0.5);

        let hline = vec![vec![(0.0, 5.0), (100.0, 5.0)]];
        let h_img = rasterize_strokes(&hline);
        assert!(h_img
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        // Horizontal line should span inner box x in [4, 28) at y ~= 16.
        assert!(h_img[16 * RASTER_SIZE + 6] > 0.5);
        assert!(h_img[16 * RASTER_SIZE + 25] > 0.5);
        assert_eq!(h_img[16 * RASTER_SIZE + 1], 0.0);
        assert_eq!(h_img[16 * RASTER_SIZE + 30], 0.0);

        let vline = vec![vec![(7.0, -50.0), (7.0, 50.0)]];
        let v_img = rasterize_strokes(&vline);
        assert!(v_img
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(v_img[6 * RASTER_SIZE + 16] > 0.5);
        assert!(v_img[25 * RASTER_SIZE + 16] > 0.5);
        assert_eq!(v_img[RASTER_SIZE + 16], 0.0);
        assert_eq!(v_img[30 * RASTER_SIZE + 16], 0.0);
    }

    #[test]
    fn golden_clusters_match_python_within_one_255th() {
        let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../ml-lab/tests/golden_clusters.json");
        if !fixture_path.is_file() {
            return;
        }
        let raw = std::fs::read_to_string(&fixture_path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", fixture_path.display()));
        let cases: Vec<GoldenCase> = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("failed parsing golden_clusters.json: {e}"));
        assert_eq!(cases.len(), 100, "expected 100 golden parity clusters");

        let max_allowed = 1.0_f32 / 255.0_f32;
        let mut worst = 0.0_f32;
        for case in &cases {
            let mut got = [0.0_f32; RASTER_PIXELS];
            rasterize_strokes_into(&case.strokes, case.stroke_width_px, &mut got);
            assert_eq!(case.expected.len(), RASTER_PIXELS);
            for (idx, (&g, &e)) in got.iter().zip(case.expected.iter()).enumerate() {
                let diff = (g - e).abs();
                worst = worst.max(diff);
                assert!(
                    diff <= max_allowed,
                    "cluster {} pixel {idx}: got={g} expected={e} diff={diff} > {max_allowed}",
                    case.name
                );
            }
        }
        assert!(worst <= max_allowed);
    }

    #[derive(serde::Deserialize)]
    struct GoldenCase {
        name: String,
        stroke_width_px: f32,
        strokes: Vec<Vec<(f32, f32)>>,
        expected: Vec<f32>,
    }
}
