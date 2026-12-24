"""Bit-exact Python mirror of `crates/kite-ml/src/rasterizer.rs` + vector augmentations.

Contract:
- `32x32` float32 canvas in `[0.0, 1.0]` (ink = `1.0`, background = `0.0`).
- Aspect-preserving uniform scale into a `24x24` inner box (`4.0 px` pad).
- Anti-aliased capsule SDF segments with pixel centers at `(ix + 0.5, iy + 0.5)`.
- Default `2.0 px` stroke width (`radius = 1.0 px`), combined via elementwise `max`.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

RASTER_SIZE = 32
RASTER_PIXELS = RASTER_SIZE * RASTER_SIZE
INNER_BOX_SIZE = np.float32(24.0)
CANVAS_CENTER = np.float32(RASTER_SIZE * 0.5)
DEFAULT_STROKE_WIDTH_PX = 2.0
DEGENERATE_EXTENT_EPS = np.float32(1.0e-6)
DEGENERATE_SEG_LEN_SQ_EPS = np.float32(1.0e-12)

Stroke = Sequence[tuple[float, float]]
StrokeCluster = Sequence[Stroke]


def _draw_capsule(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    radius: float,
    out: np.ndarray,
) -> None:
    """Draws one anti-aliased capsule segment into `out` (shape `(32, 32)`, float32)."""
    ax_f = np.float32(ax)
    ay_f = np.float32(ay)
    bx_f = np.float32(bx)
    by_f = np.float32(by)
    rad_f = np.float32(radius)
    pad = np.float32(rad_f + np.float32(1.0))
    max_coord = np.float32(RASTER_SIZE - 1)

    x0 = int(np.clip(np.floor(min(ax_f, bx_f) - pad), np.float32(0.0), max_coord))
    x1 = int(np.clip(np.ceil(max(ax_f, bx_f) + pad), np.float32(0.0), max_coord))
    y0 = int(np.clip(np.floor(min(ay_f, by_f) - pad), np.float32(0.0), max_coord))
    y1 = int(np.clip(np.ceil(max(ay_f, by_f) + pad), np.float32(0.0), max_coord))

    abx = np.float32(bx_f - ax_f)
    aby = np.float32(by_f - ay_f)
    len_sq = np.float32(abx * abx + aby * aby)
    aa_edge = np.float32(rad_f + np.float32(0.5))

    xs = np.arange(x0, x1 + 1, dtype=np.float32) + np.float32(0.5)
    ys = np.arange(y0, y1 + 1, dtype=np.float32) + np.float32(0.5)
    qx, qy = np.meshgrid(xs, ys)

    if len_sq <= DEGENERATE_SEG_LEN_SQ_EPS:
        t = np.zeros_like(qx, dtype=np.float32)
    else:
        t = np.clip(
            ((qx - ax_f) * abx + (qy - ay_f) * aby) / len_sq,
            np.float32(0.0),
            np.float32(1.0),
        )

    cx = ax_f + t * abx
    cy = ay_f + t * aby
    dx = qx - cx
    dy = qy - cy
    dist = np.sqrt(dx * dx + dy * dy, dtype=np.float32)
    alpha = np.clip(aa_edge - dist, np.float32(0.0), np.float32(1.0))

    sub = out[y0 : y1 + 1, x0 : x1 + 1]
    np.maximum(sub, alpha, out=sub)


def rasterize_strokes(
    strokes: StrokeCluster,
    stroke_width_px: float = DEFAULT_STROKE_WIDTH_PX,
) -> np.ndarray:
    """Rasterizes a multi-stroke cluster into a `(32, 32)` float32 bitmap."""
    out = np.zeros((RASTER_SIZE, RASTER_SIZE), dtype=np.float32)

    if math.isfinite(stroke_width_px) and stroke_width_px > 0.0:
        width = np.float32(stroke_width_px)
    else:
        width = np.float32(DEFAULT_STROKE_WIDTH_PX)
    radius = np.float32(width * np.float32(0.5))

    min_x = np.float32(np.inf)
    min_y = np.float32(np.inf)
    max_x = np.float32(-np.inf)
    max_y = np.float32(-np.inf)
    has_point = False

    for stroke in strokes:
        for x, y in stroke:
            xf = np.float32(x)
            yf = np.float32(y)
            if np.isfinite(xf) and np.isfinite(yf):
                if xf < min_x:
                    min_x = xf
                if yf < min_y:
                    min_y = yf
                if xf > max_x:
                    max_x = xf
                if yf > max_y:
                    max_y = yf
                has_point = True

    if not has_point:
        return out

    bbox_w = np.float32(max_x - min_x)
    bbox_h = np.float32(max_y - min_y)
    extent = max(bbox_w, bbox_h)

    if not np.isfinite(extent) or extent <= DEGENERATE_EXTENT_EPS:
        c = float(CANVAS_CENTER)
        _draw_capsule(c, c, c, c, float(radius), out)
        return out

    cx = np.float32((min_x + max_x) * np.float32(0.5))
    cy = np.float32((min_y + max_y) * np.float32(0.5))
    scale = np.float32(INNER_BOX_SIZE / extent)

    for stroke in strokes:
        prev: tuple[np.float32, np.float32] | None = None
        drew_any = False
        for x, y in stroke:
            xf = np.float32(x)
            yf = np.float32(y)
            if not (np.isfinite(xf) and np.isfinite(yf)):
                prev = None
                continue
            px = np.float32((xf - cx) * scale + CANVAS_CENTER)
            py = np.float32((yf - cy) * scale + CANVAS_CENTER)
            if prev is not None:
                _draw_capsule(float(prev[0]), float(prev[1]), float(px), float(py), float(radius), out)
                drew_any = True
            prev = (px, py)
        if not drew_any and prev is not None:
            _draw_capsule(float(prev[0]), float(prev[1]), float(prev[0]), float(prev[1]), float(radius), out)

    return out


def augment_strokes(
    strokes: StrokeCluster,
    rng: np.random.Generator,
    max_rot_deg: float = 12.0,
    aspect_min: float = 0.82,
    aspect_max: float = 1.18,
    width_min: float = 1.6,
    width_max: float = 2.4,
    point_jitter_frac: float = 0.012,
    stroke_shift_frac: float = 0.035,
) -> tuple[list[list[tuple[float, float]]], float]:
    """Applies safe vector-space augmentations before rasterizing.

    Never applies horizontal/vertical flips or 90-degree rotations so directional
    pairs (`cup`/`cap`, `<`/`>`, `Delta`/`nabla`) remain intact.
    """
    pts = [(float(x), float(y)) for s in strokes for x, y in s if math.isfinite(x) and math.isfinite(y)]
    if not pts:
        return [], DEFAULT_STROKE_WIDTH_PX

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    extent = max(max(xs) - min(xs), max(ys) - min(ys), 1.0e-3)

    angle = math.radians(float(rng.uniform(-max_rot_deg, max_rot_deg)))
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    sx = float(rng.uniform(aspect_min, aspect_max))
    sy = 1.0
    width_px = float(rng.uniform(width_min, width_max))
    multi_stroke = len(strokes) > 1
    pt_sigma = point_jitter_frac * extent
    shift_lim = stroke_shift_frac * extent if multi_stroke else 0.0

    augmented: list[list[tuple[float, float]]] = []
    for stroke in strokes:
        tx = float(rng.uniform(-shift_lim, shift_lim)) if shift_lim > 0.0 else 0.0
        ty = float(rng.uniform(-shift_lim, shift_lim)) if shift_lim > 0.0 else 0.0
        out_stroke: list[tuple[float, float]] = []
        for x, y in stroke:
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            dx = (float(x) - cx) * sx
            dy = (float(y) - cy) * sy
            rx = dx * cos_a - dy * sin_a + tx
            ry = dx * sin_a + dy * cos_a + ty
            if pt_sigma > 0.0:
                rx += float(rng.normal(0.0, pt_sigma))
                ry += float(rng.normal(0.0, pt_sigma))
            out_stroke.append((rx, ry))
        if out_stroke:
            augmented.append(out_stroke)

    return augmented, width_px
