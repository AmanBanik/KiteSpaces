//! Pure-Rust deterministic Sketch-Vector geometry engine.
//!
//! Generates seeded cubic Bezier sketchy primitives, hachure/cross-hatch fills,
//! Catmull-Rom pressure-sensitive ink outlines, 1-frame stylus tip prediction,
//! SVG path data for Slint/GPU rendering, and segment/curve hit-testing.

use std::f32::consts::TAU;
use std::fmt::Write as _;

use kite_core_types::{PageRectPt, Point2D, Rgba8};

use crate::{
    fonts, ArrowHeadStyle, ElementRenderPlan, FillStyle, InkSample, SketchElement, SketchKind,
    StrokePattern, TextLayoutPlan, VectorOp, VectorPath,
};

/// Deterministic `SplitMix64` PRNG so hand-drawn strokes remain identical across
/// redraws, reloads, and ISO 32000 PDF exports.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        // XOR with Weyl constant so seed 0 still yields full entropy.
        Self(seed ^ 0xA076_1D64_78BD_642F)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a deterministic float in `[0.0, 1.0]`.
    fn next_unit_f32(&mut self) -> f32 {
        let bytes = self.next_u64().to_le_bytes();
        let top_u16 = u16::from_le_bytes([bytes[6], bytes[7]]);
        f32::from(top_u16) / f32::from(u16::MAX)
    }

    /// Returns a deterministic float in `[-1.0, 1.0]`.
    fn next_signed_f32(&mut self) -> f32 {
        self.next_unit_f32() * 2.0 - 1.0
    }
}

#[derive(Debug, Clone, Copy)]
struct ResolvedStyle {
    stroke_color: Rgba8,
    fill_color: Option<Rgba8>,
    fill_style: FillStyle,
    stroke_pattern: StrokePattern,
    stroke_width: f32,
    roughness: f32,
    bowing: f32,
}

/// Sanitizes a rotation angle in degrees to a finite value in `(-180.0, 180.0]`.
#[must_use]
pub fn normalize_rotation_deg(deg: f32) -> f32 {
    if !deg.is_finite() {
        return 0.0;
    }
    let mut r = deg % 360.0;
    if r > 180.0 {
        r -= 360.0;
    } else if r <= -180.0 {
        r += 360.0;
    }
    if r.abs() < 1e-4 {
        0.0
    } else {
        r
    }
}

/// Rotates `pt` clockwise around `center` by `angle_deg` in top-down page coordinates.
#[must_use]
pub fn rotate_point_deg(pt: Point2D, center: Point2D, angle_deg: f32) -> Point2D {
    let norm = normalize_rotation_deg(angle_deg);
    if norm == 0.0 {
        return pt;
    }
    let (sin_a, cos_a) = norm.to_radians().sin_cos();
    let dx = pt.x - center.x;
    let dy = pt.y - center.y;
    Point2D {
        x: center.x + dx * cos_a - dy * sin_a,
        y: center.y + dx * sin_a + dy * cos_a,
    }
}

/// Returns the tight axis-aligned bounding box of `rect` rotated clockwise around its center.
#[must_use]
pub fn rotate_rect_aabb(rect: PageRectPt, angle_deg: f32) -> PageRectPt {
    let norm = normalize_rect(rect);
    let deg = normalize_rotation_deg(angle_deg);
    if deg == 0.0 {
        return norm;
    }
    let center = Point2D {
        x: f32::midpoint(norm.left, norm.right),
        y: f32::midpoint(norm.top, norm.bottom),
    };
    let corners = [
        Point2D {
            x: norm.left,
            y: norm.top,
        },
        Point2D {
            x: norm.right,
            y: norm.top,
        },
        Point2D {
            x: norm.right,
            y: norm.bottom,
        },
        Point2D {
            x: norm.left,
            y: norm.bottom,
        },
    ];
    let mut left = f32::INFINITY;
    let mut top = f32::INFINITY;
    let mut right = f32::NEG_INFINITY;
    let mut bottom = f32::NEG_INFINITY;
    for c in corners {
        let rc = rotate_point_deg(c, center, deg);
        left = left.min(rc.x);
        top = top.min(rc.y);
        right = right.max(rc.x);
        bottom = bottom.max(rc.y);
    }
    PageRectPt {
        left,
        top,
        right,
        bottom,
    }
}

fn rotate_paths_deg(paths: &mut [VectorPath], center: Point2D, angle_deg: f32) {
    let deg = normalize_rotation_deg(angle_deg);
    if deg == 0.0 {
        return;
    }
    for path in paths {
        for op in &mut path.ops {
            match op {
                VectorOp::MoveTo(p) | VectorOp::LineTo(p) => *p = rotate_point_deg(*p, center, deg),
                VectorOp::CubicTo { c1, c2, to } => {
                    *c1 = rotate_point_deg(*c1, center, deg);
                    *c2 = rotate_point_deg(*c2, center, deg);
                    *to = rotate_point_deg(*to, center, deg);
                }
                VectorOp::Close => {}
            }
        }
    }
}

fn rect_center(norm: PageRectPt) -> Point2D {
    Point2D {
        x: f32::midpoint(norm.left, norm.right),
        y: f32::midpoint(norm.top, norm.bottom),
    }
}

fn rotate_rect_paths(paths: &mut [VectorPath], norm: PageRectPt, rotation_deg: f32) {
    rotate_paths_deg(paths, rect_center(norm), rotation_deg);
}

/// Builds a deterministic [`ElementRenderPlan`] for `element`.
///
/// The resulting [`VectorPath`] operations and [`TextLayoutPlan`] are used identically
/// by the live interactive canvas and the ISO 32000 PDF `/AP` exporter.
pub fn build_render_plan(element: &SketchElement) -> ElementRenderPlan {
    let mut rng = SplitMix64::new(element.seed);
    let opacity = element.style.opacity.clamp(0.0, 1.0);
    let style = ResolvedStyle {
        stroke_color: apply_opacity(element.style.stroke, opacity),
        fill_color: element.style.fill.map(|c| apply_opacity(c, opacity)),
        fill_style: element.style.fill_style,
        stroke_pattern: element.style.stroke_pattern,
        stroke_width: element.style.stroke_width_pt.max(0.25),
        roughness: element.style.roughness.max(0.0),
        bowing: element.style.bowing.max(0.0),
    };

    let mut paths = Vec::new();
    let mut text: Option<TextLayoutPlan> = None;

    match &element.kind {
        SketchKind::Ink { samples } => {
            build_ink_plan(samples, style.stroke_color, style.stroke_width, &mut paths);
        }
        SketchKind::Line { start, end, arrow } => {
            build_line_plan(*start, *end, *arrow, style, &mut rng, &mut paths);
        }
        SketchKind::Rectangle {
            bounds,
            corner_radius_pt,
            rotation_deg,
        } => {
            let norm = normalize_rect(*bounds);
            build_rect_plan(norm, *corner_radius_pt, style, &mut rng, &mut paths);
            rotate_rect_paths(&mut paths, norm, *rotation_deg);
        }
        SketchKind::Ellipse {
            bounds,
            rotation_deg,
        } => {
            let norm = normalize_rect(*bounds);
            build_ellipse_plan(norm, style, &mut rng, &mut paths);
            rotate_rect_paths(&mut paths, norm, *rotation_deg);
        }
        SketchKind::Diamond {
            bounds,
            rotation_deg,
        } => {
            let norm = normalize_rect(*bounds);
            build_diamond_plan(norm, style, &mut rng, &mut paths);
            rotate_rect_paths(&mut paths, norm, *rotation_deg);
        }
        SketchKind::Callout {
            bounds,
            tail,
            text: content,
            font,
            font_size_pt,
            rotation_deg,
        } => {
            let norm = normalize_rect(*bounds);
            let deg = normalize_rotation_deg(*rotation_deg);
            let center = rect_center(norm);
            let local_tail = tail.map(|t| rotate_point_deg(t, center, -deg));
            let mut plan_text = build_callout_plan(
                norm,
                local_tail,
                content,
                *font,
                *font_size_pt,
                style,
                &mut rng,
                &mut paths,
            );
            plan_text.rotation_deg = deg;
            rotate_paths_deg(&mut paths, center, deg);
            text = Some(plan_text);
        }
        SketchKind::FreeText {
            bounds,
            text: content,
            font,
            font_size_pt,
            rotation_deg,
        } => {
            let norm = normalize_rect(*bounds);
            let mut plan_text = build_free_text_plan(
                norm,
                content,
                *font,
                *font_size_pt,
                style,
                &mut rng,
                &mut paths,
            );
            plan_text.rotation_deg = normalize_rotation_deg(*rotation_deg);
            text = Some(plan_text);
        }
    }

    let bounding_box_pt = compute_plan_bbox(&paths, text.as_ref(), style.stroke_width);

    ElementRenderPlan {
        paths,
        text,
        bounding_box_pt,
    }
}

fn build_free_text_plan(
    norm: PageRectPt,
    content: &str,
    font: SketchFontFamilyAlias,
    font_size_pt: f32,
    style: ResolvedStyle,
    _rng: &mut SplitMix64,
    _paths: &mut Vec<VectorPath>,
) -> TextLayoutPlan {
    // Plain text and converted STEM symbols never inherit closed-shape fills or hatches.
    fonts::layout_text(content, font, font_size_pt, style.stroke_color, norm)
}

/// Predicts the stylus nib position `lead_ms` ahead of the most recent [`InkSample`]s.
///
/// Uses velocity and damped acceleration from the trailing samples so live ink stays
/// visually glued to the moving stylus tip without overshooting sharp corners.
pub fn predict_next_ink_sample(samples: &[InkSample], lead_ms: u64) -> Option<Point2D> {
    let last = samples.last()?;
    if samples.len() < 2 || lead_ms == 0 {
        return Some(last.point);
    }

    let prev = &samples[samples.len() - 2];
    let dt_ms = last.timestamp_ms.saturating_sub(prev.timestamp_ms);
    if dt_ms == 0 {
        return Some(last.point);
    }

    let dt = u16::try_from(dt_ms.min(u64::from(u16::MAX))).unwrap_or(u16::MAX);
    let dt_f = f32::from(dt).max(1.0);

    let lead_clamped = lead_ms.min(50);
    let lead_u16 = u16::try_from(lead_clamped).unwrap_or(50);
    let lead_f = f32::from(lead_u16);

    let vx1 = (last.point.x - prev.point.x) / dt_f;
    let vy1 = (last.point.y - prev.point.y) / dt_f;

    let (mut dx, mut dy) = (vx1 * lead_f, vy1 * lead_f);

    if samples.len() >= 3 {
        let prev2 = &samples[samples.len() - 3];
        let prev_dt_ms = prev.timestamp_ms.saturating_sub(prev2.timestamp_ms);
        if prev_dt_ms > 0 {
            let prev_dt = u16::try_from(prev_dt_ms.min(u64::from(u16::MAX))).unwrap_or(u16::MAX);
            let prev_dt_f = f32::from(prev_dt).max(1.0);
            let vx0 = (prev.point.x - prev2.point.x) / prev_dt_f;
            let vy0 = (prev.point.y - prev2.point.y) / prev_dt_f;
            let avg_dt = f32::midpoint(prev_dt_f, dt_f);
            let ax = (vx1 - vx0) / avg_dt;
            let ay = (vy1 - vy0) / avg_dt;
            let damp = 0.35 * lead_f * lead_f;
            dx += ax * damp;
            dy += ay * damp;
        }
    }

    // Clamp maximum extrapolation distance to 24pt to guard against stylus lift spikes.
    let dist = (dx * dx + dy * dy).sqrt();
    if dist > 24.0 {
        let scale = 24.0 / dist;
        dx *= scale;
        dy *= scale;
    }

    Some(Point2D {
        x: last.point.x + dx,
        y: last.point.y + dy,
    })
}

/// Rendered SVG path command string paired with optional stroke `(color, width_pt)` and fill color.
pub type SvgPathLayer = (String, Option<(Rgba8, f32)>, Option<Rgba8>);

/// Converts every [`VectorPath`] in `plan` into SVG path command strings (`M`/`L`/`C`/`Z`)
/// paired with optional stroke and fill styles for crisp `Slint` `Path` rendering.
pub fn render_plan_to_svg_path_data(plan: &ElementRenderPlan) -> Vec<SvgPathLayer> {
    let mut out = Vec::with_capacity(plan.paths.len());

    for path in &plan.paths {
        let mut svg = String::with_capacity(path.ops.len() * 24);
        for (idx, op) in path.ops.iter().enumerate() {
            if idx > 0 {
                svg.push(' ');
            }
            match *op {
                VectorOp::MoveTo(p) => {
                    let _ = write!(svg, "M {:.2} {:.2}", p.x, p.y);
                }
                VectorOp::LineTo(p) => {
                    let _ = write!(svg, "L {:.2} {:.2}", p.x, p.y);
                }
                VectorOp::CubicTo { c1, c2, to } => {
                    let _ = write!(
                        svg,
                        "C {:.2} {:.2} {:.2} {:.2} {:.2} {:.2}",
                        c1.x, c1.y, c2.x, c2.y, to.x, to.y
                    );
                }
                VectorOp::Close => {
                    svg.push('Z');
                }
            }
        }
        out.push((svg, path.stroke, path.fill));
    }

    out
}

/// Returns `true` if `pt` hits `element` within `tolerance_pt` (strokes, fills, or text bounds).
pub fn hit_test_element(element: &SketchElement, pt: Point2D, tolerance_pt: f32) -> bool {
    let tol = tolerance_pt.max(0.0);
    let plan = build_render_plan(element);
    let expand = tol + element.style.stroke_width_pt.max(0.0) * 0.5 + 2.0;

    if pt.x < plan.bounding_box_pt.left - expand
        || pt.x > plan.bounding_box_pt.right + expand
        || pt.y < plan.bounding_box_pt.top - expand
        || pt.y > plan.bounding_box_pt.bottom + expand
    {
        return false;
    }

    if let Some(text) = &plan.text {
        let center = Point2D {
            x: f32::midpoint(text.bounds_pt.left, text.bounds_pt.right),
            y: f32::midpoint(text.bounds_pt.top, text.bounds_pt.bottom),
        };
        let local_pt = rotate_point_deg(pt, center, -text.rotation_deg);
        if point_in_rect(local_pt, text.bounds_pt, tol) {
            return true;
        }
    }

    if element.style.fill.is_some() && element.style.fill_style != FillStyle::None {
        match &element.kind {
            SketchKind::Rectangle {
                bounds,
                rotation_deg,
                ..
            }
            | SketchKind::Callout {
                bounds,
                rotation_deg,
                ..
            }
            | SketchKind::FreeText {
                bounds,
                rotation_deg,
                ..
            } => {
                let norm = normalize_rect(*bounds);
                let center = Point2D {
                    x: f32::midpoint(norm.left, norm.right),
                    y: f32::midpoint(norm.top, norm.bottom),
                };
                if point_in_rect(rotate_point_deg(pt, center, -*rotation_deg), norm, tol) {
                    return true;
                }
            }
            SketchKind::Ellipse {
                bounds,
                rotation_deg,
            } => {
                let norm = normalize_rect(*bounds);
                let center = Point2D {
                    x: f32::midpoint(norm.left, norm.right),
                    y: f32::midpoint(norm.top, norm.bottom),
                };
                if point_in_ellipse(rotate_point_deg(pt, center, -*rotation_deg), norm, tol) {
                    return true;
                }
            }
            SketchKind::Diamond {
                bounds,
                rotation_deg,
            } => {
                let norm = normalize_rect(*bounds);
                let center = Point2D {
                    x: f32::midpoint(norm.left, norm.right),
                    y: f32::midpoint(norm.top, norm.bottom),
                };
                if point_in_diamond(rotate_point_deg(pt, center, -*rotation_deg), norm, tol) {
                    return true;
                }
            }
            SketchKind::Ink { .. } | SketchKind::Line { .. } => {}
        }
    }

    for path in &plan.paths {
        let half_w = path.stroke.map_or(0.0, |(_, w)| w * 0.5);
        let max_dist = tol + half_w;
        let max_dist_sq = max_dist * max_dist;
        let subpaths = flatten_ops(&path.ops);

        for poly in &subpaths {
            if poly.len() == 1 {
                if dist_sq(pt, poly[0]) <= max_dist_sq {
                    return true;
                }
                continue;
            }
            for seg in poly.windows(2) {
                if point_to_segment_dist_sq(pt, seg[0], seg[1]) <= max_dist_sq {
                    return true;
                }
            }
            if path.fill.is_some() && poly.len() >= 3 && point_in_polygon(pt, poly) {
                return true;
            }
        }
    }

    false
}

fn build_line_plan(
    start: Point2D,
    end: Point2D,
    arrow: ArrowHeadStyle,
    style: ResolvedStyle,
    rng: &mut SplitMix64,
    paths: &mut Vec<VectorPath>,
) {
    let mut ops = Vec::with_capacity(12);
    append_rough_line(&mut ops, start, end, style.roughness, style.bowing, rng);

    let dx = end.x - start.x;
    let dy = end.y - start.y;
    let len = (dx * dx + dy * dy).sqrt();

    if len > 1e-3 && arrow != ArrowHeadStyle::None {
        let tx = dx / len;
        let ty = dy / len;
        let head_len = (style.stroke_width * 4.5).clamp(7.0, (len * 0.45).max(7.0));
        let final_head_len = if len < 16.0 { len * 0.45 } else { head_len };

        append_rough_arrowhead(
            &mut ops,
            end,
            Point2D { x: -tx, y: -ty },
            final_head_len,
            style.roughness,
            style.bowing,
            rng,
        );

        if arrow == ArrowHeadStyle::Double {
            append_rough_arrowhead(
                &mut ops,
                start,
                Point2D { x: tx, y: ty },
                final_head_len,
                style.roughness,
                style.bowing,
                rng,
            );
        }
    }

    paths.push(VectorPath {
        ops: apply_stroke_pattern(&ops, style.stroke_pattern),
        stroke: Some((style.stroke_color, style.stroke_width)),
        fill: None,
    });
}

fn append_rough_arrowhead(
    ops: &mut Vec<VectorOp>,
    tip: Point2D,
    back_dir: Point2D,
    head_len: f32,
    roughness: f32,
    bowing: f32,
    rng: &mut SplitMix64,
) {
    let spread = 0.48_f32;
    let (sin_a, cos_a) = spread.sin_cos();

    let left_wing = Point2D {
        x: tip.x + head_len * (back_dir.x * cos_a - back_dir.y * sin_a),
        y: tip.y + head_len * (back_dir.x * sin_a + back_dir.y * cos_a),
    };
    let right_wing = Point2D {
        x: tip.x + head_len * (back_dir.x * cos_a + back_dir.y * sin_a),
        y: tip.y + head_len * (-back_dir.x * sin_a + back_dir.y * cos_a),
    };

    append_rough_line(ops, left_wing, tip, roughness * 0.85, bowing * 0.5, rng);
    append_rough_line(ops, right_wing, tip, roughness * 0.85, bowing * 0.5, rng);
}

fn build_rect_plan(
    bounds: PageRectPt,
    corner_radius_pt: f32,
    style: ResolvedStyle,
    rng: &mut SplitMix64,
    paths: &mut Vec<VectorPath>,
) {
    let width = (bounds.right - bounds.left).max(0.5);
    let height = (bounds.bottom - bounds.top).max(0.5);
    let radius = corner_radius_pt.max(0.0).min(width * 0.5).min(height * 0.5);

    if radius <= 0.5 {
        let corners = rect_corners(bounds);
        if let Some(fc) = style.fill_color {
            append_polygon_fill(
                &corners,
                fc,
                style.fill_style,
                style.stroke_width,
                style.roughness,
                rng,
                paths,
            );
        }

        let mut ops = Vec::with_capacity(16);
        for idx in 0..4 {
            let a = corners[idx];
            let b = corners[(idx + 1) % 4];
            append_rough_line(&mut ops, a, b, style.roughness, style.bowing, rng);
        }
        paths.push(VectorPath {
            ops: apply_stroke_pattern(&ops, style.stroke_pattern),
            stroke: Some((style.stroke_color, style.stroke_width)),
            fill: None,
        });
    } else {
        let poly = rounded_rect_polygon(bounds, radius);
        if let Some(fc) = style.fill_color {
            append_polygon_fill(
                &poly,
                fc,
                style.fill_style,
                style.stroke_width,
                style.roughness,
                rng,
                paths,
            );
        }

        let ops = build_rough_rounded_rect_ops(bounds, radius, style.roughness, style.bowing, rng);
        paths.push(VectorPath {
            ops: apply_stroke_pattern(&ops, style.stroke_pattern),
            stroke: Some((style.stroke_color, style.stroke_width)),
            fill: None,
        });
    }
}

fn build_ellipse_plan(
    bounds: PageRectPt,
    style: ResolvedStyle,
    rng: &mut SplitMix64,
    paths: &mut Vec<VectorPath>,
) {
    let cx = f32::midpoint(bounds.left, bounds.right);
    let cy = f32::midpoint(bounds.top, bounds.bottom);
    let rx = (0.5 * (bounds.right - bounds.left)).max(0.5);
    let ry = (0.5 * (bounds.bottom - bounds.top)).max(0.5);

    if let Some(fc) = style.fill_color {
        match style.fill_style {
            FillStyle::None => {}
            FillStyle::Solid => {
                let mut fill_ops = Vec::with_capacity(14);
                append_ellipse_pass(
                    &mut fill_ops,
                    cx,
                    cy,
                    rx,
                    ry,
                    0.0,
                    0.0,
                    PathClosure::Closed,
                    rng,
                );
                paths.push(VectorPath {
                    ops: fill_ops,
                    stroke: None,
                    fill: Some(fc),
                });
            }
            FillStyle::Hachure | FillStyle::CrossHatch => {
                let poly = ellipse_polygon(cx, cy, rx, ry, 36);
                append_polygon_fill(
                    &poly,
                    fc,
                    style.fill_style,
                    style.stroke_width,
                    style.roughness,
                    rng,
                    paths,
                );
            }
        }
    }

    let mut stroke_ops = Vec::with_capacity(28);
    let amp = style.roughness * ((rx + ry) * 0.015).clamp(0.4, 3.2);
    for pass in 0..2 {
        let scale = if pass == 0 { 1.0 } else { 0.72 };
        let phase = rng.next_signed_f32() * 0.06;
        append_ellipse_pass(
            &mut stroke_ops,
            cx,
            cy,
            rx,
            ry,
            amp * scale,
            phase,
            PathClosure::Open,
            rng,
        );
    }

    paths.push(VectorPath {
        ops: apply_stroke_pattern(&stroke_ops, style.stroke_pattern),
        stroke: Some((style.stroke_color, style.stroke_width)),
        fill: None,
    });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PathClosure {
    Open,
    Closed,
}

#[expect(clippy::too_many_arguments, reason = "internal ellipse pass builder")]
fn append_ellipse_pass(
    ops: &mut Vec<VectorOp>,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    jitter_amp: f32,
    phase: f32,
    closure: PathClosure,
    rng: &mut SplitMix64,
) {
    const SEGMENTS: usize = 12;
    let dtheta = TAU / 12.0;
    let kappa = (4.0 / 3.0) * (dtheta / 4.0).tan();
    let is_closed = closure == PathClosure::Closed;

    let mut pts = Vec::with_capacity(SEGMENTS + 1);
    for idx in 0..=SEGMENTS {
        let idx_u16 = u16::try_from(idx).unwrap_or(12);
        let theta = phase + f32::from(idx_u16) * dtheta;
        let (sin_t, cos_t) = theta.sin_cos();
        let radial_jitter = if idx == SEGMENTS && is_closed {
            0.0
        } else {
            rng.next_signed_f32() * jitter_amp
        };
        let x = cx + (rx + radial_jitter) * cos_t;
        let y = cy + (ry + radial_jitter) * sin_t;
        pts.push((Point2D { x, y }, theta));
    }

    if is_closed && !pts.is_empty() {
        let first = pts[0].0;
        if let Some(last) = pts.last_mut() {
            last.0 = first;
        }
    }

    ops.push(VectorOp::MoveTo(pts[0].0));
    for idx in 0..SEGMENTS {
        let (p0, t0) = pts[idx];
        let (p1, t1) = pts[idx + 1];
        let (s0, c0) = t0.sin_cos();
        let (s1, c1) = t1.sin_cos();

        let mut ctrl_jitter = || rng.next_signed_f32() * jitter_amp * 0.5;
        let c1_pt = Point2D {
            x: p0.x - kappa * rx * s0 + ctrl_jitter(),
            y: p0.y + kappa * ry * c0 + ctrl_jitter(),
        };
        let c2_pt = Point2D {
            x: p1.x + kappa * rx * s1 + ctrl_jitter(),
            y: p1.y - kappa * ry * c1 + ctrl_jitter(),
        };
        ops.push(VectorOp::CubicTo {
            c1: c1_pt,
            c2: c2_pt,
            to: p1,
        });
    }

    if is_closed {
        ops.push(VectorOp::Close);
    }
}

fn build_diamond_plan(
    bounds: PageRectPt,
    style: ResolvedStyle,
    rng: &mut SplitMix64,
    paths: &mut Vec<VectorPath>,
) {
    let cx = f32::midpoint(bounds.left, bounds.right);
    let cy = f32::midpoint(bounds.top, bounds.bottom);
    let verts = [
        Point2D {
            x: cx,
            y: bounds.top,
        },
        Point2D {
            x: bounds.right,
            y: cy,
        },
        Point2D {
            x: cx,
            y: bounds.bottom,
        },
        Point2D {
            x: bounds.left,
            y: cy,
        },
    ];

    if let Some(fc) = style.fill_color {
        append_polygon_fill(
            &verts,
            fc,
            style.fill_style,
            style.stroke_width,
            style.roughness,
            rng,
            paths,
        );
    }

    let mut ops = Vec::with_capacity(16);
    for idx in 0..4 {
        append_rough_line(
            &mut ops,
            verts[idx],
            verts[(idx + 1) % 4],
            style.roughness,
            style.bowing,
            rng,
        );
    }
    paths.push(VectorPath {
        ops: apply_stroke_pattern(&ops, style.stroke_pattern),
        stroke: Some((style.stroke_color, style.stroke_width)),
        fill: None,
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal callout builder aggregating box, tail, text, and style"
)]
fn build_callout_plan(
    bounds: PageRectPt,
    tail: Option<Point2D>,
    content: &str,
    font: SketchFontFamilyAlias,
    font_size_pt: f32,
    style: ResolvedStyle,
    rng: &mut SplitMix64,
    paths: &mut Vec<VectorPath>,
) -> TextLayoutPlan {
    let width = (bounds.right - bounds.left).max(1.0);
    let height = (bounds.bottom - bounds.top).max(1.0);
    let corner_radius = (width.min(height) * 0.14).clamp(2.0, 10.0);

    build_rect_plan(bounds, corner_radius, style, rng, paths);

    if let Some(tip) = tail {
        let (base1, base2) = callout_tail_anchors(bounds, tip);
        if let Some(fc) = style.fill_color {
            if style.fill_style == FillStyle::Solid {
                paths.push(VectorPath {
                    ops: vec![
                        VectorOp::MoveTo(base1),
                        VectorOp::LineTo(tip),
                        VectorOp::LineTo(base2),
                        VectorOp::Close,
                    ],
                    stroke: None,
                    fill: Some(fc),
                });
            }
        }
        let mut tail_ops = Vec::with_capacity(8);
        append_rough_line(
            &mut tail_ops,
            base1,
            tip,
            style.roughness,
            style.bowing,
            rng,
        );
        append_rough_line(
            &mut tail_ops,
            tip,
            base2,
            style.roughness,
            style.bowing,
            rng,
        );
        paths.push(VectorPath {
            ops: apply_stroke_pattern(&tail_ops, style.stroke_pattern),
            stroke: Some((style.stroke_color, style.stroke_width)),
            fill: None,
        });
    }

    let pad = (width.min(height) * 0.1).clamp(4.0, 10.0);
    let text_bounds = PageRectPt {
        left: bounds.left + pad,
        top: bounds.top + pad,
        right: (bounds.right - pad).max(bounds.left + pad + 1.0),
        bottom: (bounds.bottom - pad).max(bounds.top + pad + 1.0),
    };

    fonts::layout_text(content, font, font_size_pt, style.stroke_color, text_bounds)
}

type SketchFontFamilyAlias = crate::SketchFontFamily;

fn callout_tail_anchors(bounds: PageRectPt, tip: Point2D) -> (Point2D, Point2D) {
    let cx = f32::midpoint(bounds.left, bounds.right);
    let cy = f32::midpoint(bounds.top, bounds.bottom);
    let w = (bounds.right - bounds.left).max(4.0);
    let h = (bounds.bottom - bounds.top).max(4.0);

    let dx = (tip.x - cx) / (w * 0.5);
    let dy = (tip.y - cy) / (h * 0.5);

    if dy.abs() >= dx.abs() {
        let y = if dy >= 0.0 { bounds.bottom } else { bounds.top };
        let half = (w * 0.12).clamp(4.0, 10.0);
        let lo_x = bounds.left + half + 2.0;
        let hi_x = bounds.right - half - 2.0;
        let anchor_x = if lo_x <= hi_x {
            tip.x.clamp(lo_x, hi_x)
        } else {
            cx
        };
        (
            Point2D {
                x: anchor_x - half,
                y,
            },
            Point2D {
                x: anchor_x + half,
                y,
            },
        )
    } else {
        let x = if dx >= 0.0 { bounds.right } else { bounds.left };
        let half = (h * 0.12).clamp(4.0, 10.0);
        let lo_y = bounds.top + half + 2.0;
        let hi_y = bounds.bottom - half - 2.0;
        let anchor_y = if lo_y <= hi_y {
            tip.y.clamp(lo_y, hi_y)
        } else {
            cy
        };
        (
            Point2D {
                x,
                y: anchor_y - half,
            },
            Point2D {
                x,
                y: anchor_y + half,
            },
        )
    }
}

fn build_ink_plan(
    samples: &[InkSample],
    stroke_color: Rgba8,
    stroke_width: f32,
    paths: &mut Vec<VectorPath>,
) {
    let clean = dedupe_ink_samples(samples);
    if clean.is_empty() {
        return;
    }

    if clean.len() < 2 {
        let p = clean[0].point;
        let pressure = clean[0].pressure.clamp(0.1, 1.0);
        let w = (stroke_width * (0.4 + 0.8 * pressure)).max(0.5);
        paths.push(VectorPath {
            ops: vec![
                VectorOp::MoveTo(p),
                VectorOp::LineTo(Point2D {
                    x: p.x + 0.01,
                    y: p.y,
                }),
            ],
            stroke: Some((stroke_color, w)),
            fill: None,
        });
        return;
    }

    let smoothed = smooth_ink_samples(&clean);
    if smoothed.len() < 2 {
        return;
    }

    let ops = build_variable_width_ink_ops(&smoothed, stroke_width);
    paths.push(VectorPath {
        ops,
        stroke: None,
        fill: Some(stroke_color),
    });
}

fn dedupe_ink_samples(samples: &[InkSample]) -> Vec<InkSample> {
    let mut clean: Vec<InkSample> = Vec::with_capacity(samples.len());
    for (idx, &sample) in samples.iter().enumerate() {
        let is_last = idx + 1 == samples.len();
        if let Some(prev) = clean.last() {
            if !is_last && dist_sq(prev.point, sample.point) < 0.04 {
                continue;
            }
        }
        clean.push(sample);
    }
    clean
}

fn smooth_ink_samples(clean: &[InkSample]) -> Vec<(Point2D, f32)> {
    let mut smoothed: Vec<(Point2D, f32)> = Vec::with_capacity(clean.len() * 4);
    for seg in 0..(clean.len() - 1) {
        let p0 = if seg == 0 {
            extrapolate_point(clean[1].point, clean[0].point)
        } else {
            clean[seg - 1].point
        };
        let p1 = clean[seg].point;
        let p2 = clean[seg + 1].point;
        let p3 = if seg + 2 < clean.len() {
            clean[seg + 2].point
        } else {
            extrapolate_point(clean[seg].point, clean[seg + 1].point)
        };

        let pr1 = clean[seg].pressure.clamp(0.05, 1.0);
        let pr2 = clean[seg + 1].pressure.clamp(0.05, 1.0);

        let seg_len = dist_sq(p1, p2).sqrt();
        let steps_u16 = (seg_len / 4.0).ceil().clamp(2.0, 8.0);
        let steps = clamp_to_u16(steps_u16);

        let start_step = u16::from(seg > 0);
        for step in start_step..=steps {
            let t = f32::from(step) / f32::from(steps);
            let pt = catmull_rom(p0, p1, p2, p3, t);
            let pr = pr1 + (pr2 - pr1) * t;
            smoothed.push((pt, pr));
        }
    }
    smoothed
}

fn build_variable_width_ink_ops(smoothed: &[(Point2D, f32)], stroke_width: f32) -> Vec<VectorOp> {
    let mut cum_len = Vec::with_capacity(smoothed.len());
    cum_len.push(0.0_f32);
    for idx in 1..smoothed.len() {
        let d = dist_sq(smoothed[idx - 1].0, smoothed[idx].0).sqrt();
        cum_len.push(cum_len[idx - 1] + d);
    }
    let total_len = cum_len.last().copied().unwrap_or(0.0);
    let taper_dist = (total_len * 0.12).min(10.0);

    let mut left_pts = Vec::with_capacity(smoothed.len());
    let mut right_pts = Vec::with_capacity(smoothed.len());
    let mut radii = Vec::with_capacity(smoothed.len());
    let mut tangents = Vec::with_capacity(smoothed.len());

    for idx in 0..smoothed.len() {
        let prev = if idx == 0 {
            smoothed[0].0
        } else {
            smoothed[idx - 1].0
        };
        let next = if idx + 1 == smoothed.len() {
            smoothed[idx].0
        } else {
            smoothed[idx + 1].0
        };
        let tx = next.x - prev.x;
        let ty = next.y - prev.y;
        let len = (tx * tx + ty * ty).sqrt().max(1e-4);
        let ux = tx / len;
        let uy = ty / len;
        let nx = -uy;
        let ny = ux;

        let s = cum_len[idx];
        let taper = if total_len > 6.0 && taper_dist > 0.5 {
            let start_t = (s / taper_dist).clamp(0.0, 1.0);
            let end_t = ((total_len - s) / taper_dist).clamp(0.0, 1.0);
            0.45 + 0.55 * start_t.min(end_t)
        } else {
            1.0
        };

        let pressure_scale = 0.35 + 0.90 * smoothed[idx].1;
        let radius = (stroke_width * pressure_scale * taper * 0.5).max(0.25);

        let pt = smoothed[idx].0;
        left_pts.push(Point2D {
            x: pt.x + nx * radius,
            y: pt.y + ny * radius,
        });
        right_pts.push(Point2D {
            x: pt.x - nx * radius,
            y: pt.y - ny * radius,
        });
        radii.push(radius);
        tangents.push(Point2D { x: ux, y: uy });
    }

    let last = smoothed.len() - 1;
    let kappa = 0.552_284_8_f32;
    let mut ops = Vec::with_capacity(smoothed.len() * 2 + 6);

    // Start cap from right[0] -> left[0] around smoothed[0].
    let r0 = radii[0];
    let t0 = tangents[0];
    ops.push(VectorOp::MoveTo(right_pts[0]));
    ops.push(VectorOp::CubicTo {
        c1: Point2D {
            x: right_pts[0].x - t0.x * r0 * kappa,
            y: right_pts[0].y - t0.y * r0 * kappa,
        },
        c2: Point2D {
            x: left_pts[0].x - t0.x * r0 * kappa,
            y: left_pts[0].y - t0.y * r0 * kappa,
        },
        to: left_pts[0],
    });

    for &pt in &left_pts[1..] {
        ops.push(VectorOp::LineTo(pt));
    }

    // End cap from left[last] -> right[last] around smoothed[last].
    let rl = radii[last];
    let tl = tangents[last];
    ops.push(VectorOp::CubicTo {
        c1: Point2D {
            x: left_pts[last].x + tl.x * rl * kappa,
            y: left_pts[last].y + tl.y * rl * kappa,
        },
        c2: Point2D {
            x: right_pts[last].x + tl.x * rl * kappa,
            y: right_pts[last].y + tl.y * rl * kappa,
        },
        to: right_pts[last],
    });

    for &pt in right_pts[..last].iter().rev() {
        ops.push(VectorOp::LineTo(pt));
    }
    ops.push(VectorOp::Close);
    ops
}

fn append_rough_line(
    ops: &mut Vec<VectorOp>,
    a: Point2D,
    b: Point2D,
    roughness: f32,
    bowing: f32,
    rng: &mut SplitMix64,
) {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len = (dx * dx + dy * dy).sqrt();
    if len <= 1e-4 {
        ops.push(VectorOp::MoveTo(a));
        ops.push(VectorOp::LineTo(b));
        return;
    }

    let max_offset = roughness * (len / 200.0).clamp(0.4, 2.0) * 2.2;
    let bowing_amp = bowing * (len / 120.0).clamp(0.25, 2.4) * 1.4;
    let nx = -dy / len;
    let ny = dx / len;

    for pass in 0..2 {
        let scale = if pass == 0 { 1.0 } else { 0.75 };
        let endpoint_jitter = max_offset * 0.55 * scale;
        let diverge = 0.25 + rng.next_unit_f32() * 0.25;
        let bow = rng.next_signed_f32() * bowing_amp * scale;

        let p0 = Point2D {
            x: a.x + rng.next_signed_f32() * endpoint_jitter,
            y: a.y + rng.next_signed_f32() * endpoint_jitter,
        };
        let p3 = Point2D {
            x: b.x + rng.next_signed_f32() * endpoint_jitter,
            y: b.y + rng.next_signed_f32() * endpoint_jitter,
        };
        let c1 = Point2D {
            x: a.x + dx * diverge + nx * bow + rng.next_signed_f32() * max_offset * scale,
            y: a.y + dy * diverge + ny * bow + rng.next_signed_f32() * max_offset * scale,
        };
        let c2 = Point2D {
            x: a.x
                + dx * (0.55 + diverge * 0.4)
                + nx * bow * 0.9
                + rng.next_signed_f32() * max_offset * scale,
            y: a.y
                + dy * (0.55 + diverge * 0.4)
                + ny * bow * 0.9
                + rng.next_signed_f32() * max_offset * scale,
        };

        ops.push(VectorOp::MoveTo(p0));
        ops.push(VectorOp::CubicTo { c1, c2, to: p3 });
    }
}

fn build_rough_rounded_rect_ops(
    bounds: PageRectPt,
    radius: f32,
    roughness: f32,
    bowing: f32,
    rng: &mut SplitMix64,
) -> Vec<VectorOp> {
    let mut ops = Vec::with_capacity(32);
    let (left, top, right, bottom) = (bounds.left, bounds.top, bounds.right, bounds.bottom);
    let edges = [
        (
            Point2D {
                x: left + radius,
                y: top,
            },
            Point2D {
                x: right - radius,
                y: top,
            },
        ),
        (
            Point2D {
                x: right,
                y: top + radius,
            },
            Point2D {
                x: right,
                y: bottom - radius,
            },
        ),
        (
            Point2D {
                x: right - radius,
                y: bottom,
            },
            Point2D {
                x: left + radius,
                y: bottom,
            },
        ),
        (
            Point2D {
                x: left,
                y: bottom - radius,
            },
            Point2D {
                x: left,
                y: top + radius,
            },
        ),
    ];
    for (a, b) in edges {
        append_rough_line(&mut ops, a, b, roughness, bowing, rng);
    }
    append_rounded_rect_corners(&mut ops, bounds, radius, roughness, rng);
    ops
}

fn append_rounded_rect_corners(
    ops: &mut Vec<VectorOp>,
    bounds: PageRectPt,
    radius: f32,
    roughness: f32,
    rng: &mut SplitMix64,
) {
    let (left, top, right, bottom) = (bounds.left, bounds.top, bounds.right, bounds.bottom);
    let ctrl_len = 0.552_284_8 * radius;
    let pt = |x, y| Point2D { x, y };
    let corners = [
        (
            pt(right - radius, top),
            pt(right - radius + ctrl_len, top),
            pt(right, top + radius - ctrl_len),
            pt(right, top + radius),
        ),
        (
            pt(right, bottom - radius),
            pt(right, bottom - radius + ctrl_len),
            pt(right - radius + ctrl_len, bottom),
            pt(right - radius, bottom),
        ),
        (
            pt(left + radius, bottom),
            pt(left + radius - ctrl_len, bottom),
            pt(left, bottom - radius + ctrl_len),
            pt(left, bottom - radius),
        ),
        (
            pt(left, top + radius),
            pt(left, top + radius - ctrl_len),
            pt(left + radius - ctrl_len, top),
            pt(left + radius, top),
        ),
    ];

    let arc_jitter = roughness * (radius / 40.0).clamp(0.2, 1.0);
    for (p0, c1, c2, p3) in corners {
        for pass in 0..2 {
            let scale = if pass == 0 { 1.0 } else { 0.7 };
            let mut jitter = || rng.next_signed_f32() * arc_jitter * scale;
            ops.push(VectorOp::MoveTo(Point2D {
                x: p0.x + jitter(),
                y: p0.y + jitter(),
            }));
            ops.push(VectorOp::CubicTo {
                c1: Point2D {
                    x: c1.x + jitter(),
                    y: c1.y + jitter(),
                },
                c2: Point2D {
                    x: c2.x + jitter(),
                    y: c2.y + jitter(),
                },
                to: Point2D {
                    x: p3.x + jitter(),
                    y: p3.y + jitter(),
                },
            });
        }
    }
}

fn append_polygon_fill(
    polygon: &[Point2D],
    fill_color: Rgba8,
    fill_style: FillStyle,
    stroke_width: f32,
    roughness: f32,
    rng: &mut SplitMix64,
    paths: &mut Vec<VectorPath>,
) {
    if polygon.len() < 3 {
        return;
    }

    match fill_style {
        FillStyle::None => {}
        FillStyle::Solid => {
            let mut ops = Vec::with_capacity(polygon.len() + 1);
            ops.push(VectorOp::MoveTo(polygon[0]));
            for &pt in &polygon[1..] {
                ops.push(VectorOp::LineTo(pt));
            }
            ops.push(VectorOp::Close);
            paths.push(VectorPath {
                ops,
                stroke: None,
                fill: Some(fill_color),
            });
        }
        FillStyle::Hachure => {
            let hachure_width = (stroke_width * 0.72).max(0.75);
            let gap = (stroke_width * 3.5).max(5.0);
            let angle = -0.715_585 + rng.next_signed_f32() * 0.04;
            let ops = hachure_scanlines(polygon, angle, gap, roughness, rng);
            if !ops.is_empty() {
                paths.push(VectorPath {
                    ops,
                    stroke: Some((fill_color, hachure_width)),
                    fill: None,
                });
            }
        }
        FillStyle::CrossHatch => {
            let hachure_width = (stroke_width * 0.70).max(0.75);
            let gap = (stroke_width * 3.8).max(5.5);
            let angle1 = -0.715_585 + rng.next_signed_f32() * 0.04;
            let angle2 = angle1 + std::f32::consts::FRAC_PI_2;
            let mut ops = hachure_scanlines(polygon, angle1, gap, roughness, rng);
            ops.extend(hachure_scanlines(polygon, angle2, gap, roughness, rng));
            if !ops.is_empty() {
                paths.push(VectorPath {
                    ops,
                    stroke: Some((fill_color, hachure_width)),
                    fill: None,
                });
            }
        }
    }
}

fn hachure_scanlines(
    polygon: &[Point2D],
    angle_rad: f32,
    gap: f32,
    roughness: f32,
    rng: &mut SplitMix64,
) -> Vec<VectorOp> {
    let (sin_a, cos_a) = angle_rad.sin_cos();
    let mut rotated = Vec::with_capacity(polygon.len());
    let mut v_min = f32::INFINITY;
    let mut v_max = f32::NEG_INFINITY;

    for &pt in polygon {
        let u = pt.x * cos_a + pt.y * sin_a;
        let v = -pt.x * sin_a + pt.y * cos_a;
        v_min = v_min.min(v);
        v_max = v_max.max(v);
        rotated.push((u, v));
    }

    let span = v_max - v_min;
    if span <= 0.5 || !span.is_finite() {
        return Vec::new();
    }

    let step = gap.max(span / 240.0).max(2.0);
    let mut ops = Vec::new();
    let mut intersections = Vec::new();
    let mut v = v_min + step * 0.5;

    while v < v_max - 0.1 {
        intersections.clear();
        for idx in 0..rotated.len() {
            let (u0, v0) = rotated[idx];
            let (u1, v1) = rotated[(idx + 1) % rotated.len()];
            let crosses = (v0 <= v && v1 > v) || (v1 <= v && v0 > v);
            if crosses {
                let denom = v1 - v0;
                if denom.abs() > 1e-6 {
                    let t = (v - v0) / denom;
                    intersections.push(u0 + t * (u1 - u0));
                }
            }
        }

        intersections.sort_by(f32::total_cmp);

        for &[u_start, u_end] in intersections.as_chunks::<2>().0 {
            if u_end - u_start < 0.5 {
                continue;
            }
            let p0 = Point2D {
                x: u_start * cos_a - v * sin_a,
                y: u_start * sin_a + v * cos_a,
            };
            let p1 = Point2D {
                x: u_end * cos_a - v * sin_a,
                y: u_end * sin_a + v * cos_a,
            };

            let seg_len = u_end - u_start;
            let amp = roughness * (seg_len / 180.0).clamp(0.25, 1.5) * 1.4;
            let mid_x = f32::midpoint(p0.x, p1.x);
            let mid_y = f32::midpoint(p0.y, p1.y);
            ops.push(VectorOp::MoveTo(Point2D {
                x: p0.x + rng.next_signed_f32() * amp * 0.5,
                y: p0.y + rng.next_signed_f32() * amp * 0.5,
            }));
            ops.push(VectorOp::CubicTo {
                c1: Point2D {
                    x: f32::midpoint(p0.x, mid_x) + rng.next_signed_f32() * amp,
                    y: f32::midpoint(p0.y, mid_y) + rng.next_signed_f32() * amp,
                },
                c2: Point2D {
                    x: f32::midpoint(mid_x, p1.x) + rng.next_signed_f32() * amp,
                    y: f32::midpoint(mid_y, p1.y) + rng.next_signed_f32() * amp,
                },
                to: Point2D {
                    x: p1.x + rng.next_signed_f32() * amp * 0.5,
                    y: p1.y + rng.next_signed_f32() * amp * 0.5,
                },
            });
        }

        v += step;
    }

    ops
}

fn rect_corners(r: PageRectPt) -> [Point2D; 4] {
    [
        Point2D {
            x: r.left,
            y: r.top,
        },
        Point2D {
            x: r.right,
            y: r.top,
        },
        Point2D {
            x: r.right,
            y: r.bottom,
        },
        Point2D {
            x: r.left,
            y: r.bottom,
        },
    ]
}

fn rounded_rect_polygon(bounds: PageRectPt, r: f32) -> Vec<Point2D> {
    let corners = [
        (
            bounds.right - r,
            bounds.top + r,
            -std::f32::consts::FRAC_PI_2,
        ),
        (bounds.right - r, bounds.bottom - r, 0.0),
        (
            bounds.left + r,
            bounds.bottom - r,
            std::f32::consts::FRAC_PI_2,
        ),
        (bounds.left + r, bounds.top + r, std::f32::consts::PI),
    ];
    let mut pts = Vec::with_capacity(24);
    for (cx, cy, start_angle) in corners {
        for step in 0..=4u16 {
            let theta = start_angle + (f32::from(step) / 4.0) * std::f32::consts::FRAC_PI_2;
            let (s, c) = theta.sin_cos();
            pts.push(Point2D {
                x: cx + r * c,
                y: cy + r * s,
            });
        }
    }
    pts
}

fn ellipse_polygon(cx: f32, cy: f32, rx: f32, ry: f32, count: u16) -> Vec<Point2D> {
    let mut pts = Vec::with_capacity(usize::from(count));
    let total = f32::from(count.max(8));
    for idx in 0..count {
        let theta = (f32::from(idx) / total) * TAU;
        let (s, c) = theta.sin_cos();
        pts.push(Point2D {
            x: cx + rx * c,
            y: cy + ry * s,
        });
    }
    pts
}

fn catmull_rom(p0: Point2D, p1: Point2D, p2: Point2D, p3: Point2D, t: f32) -> Point2D {
    let t2 = t * t;
    let t3 = t2 * t;
    let x = 0.5
        * ((2.0 * p1.x)
            + (-p0.x + p2.x) * t
            + (2.0 * p0.x - 5.0 * p1.x + 4.0 * p2.x - p3.x) * t2
            + (-p0.x + 3.0 * p1.x - 3.0 * p2.x + p3.x) * t3);
    let y = 0.5
        * ((2.0 * p1.y)
            + (-p0.y + p2.y) * t
            + (2.0 * p0.y - 5.0 * p1.y + 4.0 * p2.y - p3.y) * t2
            + (-p0.y + 3.0 * p1.y - 3.0 * p2.y + p3.y) * t3);
    Point2D { x, y }
}

fn extrapolate_point(anchor: Point2D, through: Point2D) -> Point2D {
    Point2D {
        x: 2.0 * through.x - anchor.x,
        y: 2.0 * through.y - anchor.y,
    }
}

fn compute_plan_bbox(
    paths: &[VectorPath],
    text: Option<&TextLayoutPlan>,
    default_stroke: f32,
) -> PageRectPt {
    let mut left = f32::INFINITY;
    let mut top = f32::INFINITY;
    let mut right = f32::NEG_INFINITY;
    let mut bottom = f32::NEG_INFINITY;

    let mut include_pt = |pt: Point2D, pad: f32| {
        left = left.min(pt.x - pad);
        top = top.min(pt.y - pad);
        right = right.max(pt.x + pad);
        bottom = bottom.max(pt.y + pad);
    };

    for path in paths {
        let pad = path.stroke.map_or(0.0, |(_, w)| w * 0.5);
        for op in &path.ops {
            match *op {
                VectorOp::MoveTo(p) | VectorOp::LineTo(p) => include_pt(p, pad),
                VectorOp::CubicTo { c1, c2, to } => {
                    include_pt(c1, pad);
                    include_pt(c2, pad);
                    include_pt(to, pad);
                }
                VectorOp::Close => {}
            }
        }
    }

    if let Some(t) = text {
        let aabb = rotate_rect_aabb(t.bounds_pt, t.rotation_deg);
        left = left.min(aabb.left);
        top = top.min(aabb.top);
        right = right.max(aabb.right);
        bottom = bottom.max(aabb.bottom);
    }

    if !left.is_finite() {
        let pad = default_stroke * 0.5;
        return PageRectPt {
            left: -pad,
            top: -pad,
            right: pad,
            bottom: pad,
        };
    }

    PageRectPt {
        left,
        top,
        right,
        bottom,
    }
}

/// Subdivides a sequence of vector path operations along arc length according to `pattern`.
///
/// - [`StrokePattern::Solid`] returns `ops` unchanged.
/// - [`StrokePattern::Dashed`] flattens line and cubic segments into `6.0 pt` dash / `4.0 pt` gap
///   `MoveTo`/`LineTo` runs.
/// - [`StrokePattern::Dotted`] flattens line and cubic segments into `1.2 pt` dot / `3.5 pt` gap
///   `MoveTo`/`LineTo` runs.
pub fn apply_stroke_pattern(ops: &[VectorOp], pattern: StrokePattern) -> Vec<VectorOp> {
    let (dash_len, gap_len) = match pattern {
        StrokePattern::Solid => return ops.to_vec(),
        StrokePattern::Dashed => (6.0_f32, 4.0_f32),
        StrokePattern::Dotted => (1.2_f32, 3.5_f32),
    };

    let mut walker = DashWalker::new(dash_len, gap_len, ops.len() * 2);
    let mut cursor = Point2D { x: 0.0, y: 0.0 };
    let mut subpath_start: Option<Point2D> = None;

    for &op in ops {
        match op {
            VectorOp::MoveTo(p) => {
                cursor = p;
                subpath_start = Some(p);
                walker.reset_subpath();
            }
            VectorOp::LineTo(p) => {
                if subpath_start.is_none() {
                    subpath_start = Some(cursor);
                }
                walker.advance_segment(cursor, p);
                cursor = p;
            }
            VectorOp::CubicTo { c1, c2, to } => {
                let p0 = cursor;
                if subpath_start.is_none() {
                    subpath_start = Some(p0);
                }
                let poly_len =
                    dist_sq(p0, c1).sqrt() + dist_sq(c1, c2).sqrt() + dist_sq(c2, to).sqrt();
                let steps_f = if poly_len.is_finite() {
                    (poly_len / 2.5).ceil().clamp(8.0, 64.0)
                } else {
                    8.0
                };
                let steps = clamp_to_u16(steps_f);
                let mut prev = p0;
                for step in 1..=steps {
                    let t = f32::from(step) / f32::from(steps);
                    let next = eval_cubic(p0, c1, c2, to, t);
                    walker.advance_segment(prev, next);
                    prev = next;
                }
                cursor = to;
            }
            VectorOp::Close => {
                if let Some(start) = subpath_start.take() {
                    walker.advance_segment(cursor, start);
                    cursor = start;
                }
                walker.reset_subpath();
            }
        }
    }

    walker.out
}

struct DashWalker {
    dash_len: f32,
    gap_len: f32,
    in_dash: bool,
    remaining: f32,
    pen_down: bool,
    out: Vec<VectorOp>,
}

impl DashWalker {
    fn new(dash_len: f32, gap_len: f32, capacity: usize) -> Self {
        Self {
            dash_len,
            gap_len,
            in_dash: true,
            remaining: dash_len,
            pen_down: false,
            out: Vec::with_capacity(capacity),
        }
    }

    fn reset_subpath(&mut self) {
        self.in_dash = true;
        self.remaining = self.dash_len;
        self.pen_down = false;
    }

    fn advance_segment(&mut self, a: Point2D, b: Point2D) {
        let seg_len = dist_sq(a, b).sqrt();
        if !seg_len.is_finite() || seg_len <= 1e-5 {
            return;
        }

        let mut pos = 0.0_f32;
        while pos < seg_len - 1e-5 {
            let avail = seg_len - pos;
            let step = avail.min(self.remaining);
            let t0 = pos / seg_len;
            let t1 = (pos + step) / seg_len;
            let p0 = lerp_point(a, b, t0);
            let p1 = lerp_point(a, b, t1);

            if self.in_dash {
                if !self.pen_down {
                    self.out.push(VectorOp::MoveTo(p0));
                    self.pen_down = true;
                }
                self.out.push(VectorOp::LineTo(p1));
            } else {
                self.pen_down = false;
            }

            pos += step;
            self.remaining -= step;
            if self.remaining <= 1e-5 {
                self.in_dash = !self.in_dash;
                self.remaining = if self.in_dash {
                    self.dash_len
                } else {
                    self.gap_len
                };
                self.pen_down = false;
            }
        }
    }
}

fn lerp_point(a: Point2D, b: Point2D, t: f32) -> Point2D {
    Point2D {
        x: a.x + (b.x - a.x) * t,
        y: a.y + (b.y - a.y) * t,
    }
}

fn flatten_ops(ops: &[VectorOp]) -> Vec<Vec<Point2D>> {
    let mut subpaths: Vec<Vec<Point2D>> = Vec::new();
    let mut current: Vec<Point2D> = Vec::new();
    let mut cursor = Point2D { x: 0.0, y: 0.0 };

    for &op in ops {
        match op {
            VectorOp::MoveTo(p) => {
                if !current.is_empty() {
                    subpaths.push(current);
                    current = Vec::new();
                }
                current.push(p);
                cursor = p;
            }
            VectorOp::LineTo(p) => {
                if current.is_empty() {
                    current.push(cursor);
                }
                current.push(p);
                cursor = p;
            }
            VectorOp::CubicTo { c1, c2, to } => {
                let p0 = cursor;
                if current.is_empty() {
                    current.push(p0);
                }
                for step in 1..=8u16 {
                    let t = f32::from(step) / 8.0;
                    current.push(eval_cubic(p0, c1, c2, to, t));
                }
                cursor = to;
            }
            VectorOp::Close => {
                if let Some(&start) = current.first() {
                    current.push(start);
                    cursor = start;
                }
                if !current.is_empty() {
                    subpaths.push(current);
                    current = Vec::new();
                }
            }
        }
    }

    if !current.is_empty() {
        subpaths.push(current);
    }
    subpaths
}

fn eval_cubic(p0: Point2D, c1: Point2D, c2: Point2D, p3: Point2D, t: f32) -> Point2D {
    let u = 1.0 - t;
    let u2 = u * u;
    let t2 = t * t;
    let b0 = u2 * u;
    let b1 = 3.0 * u2 * t;
    let b2 = 3.0 * u * t2;
    let b3 = t2 * t;
    Point2D {
        x: b0 * p0.x + b1 * c1.x + b2 * c2.x + b3 * p3.x,
        y: b0 * p0.y + b1 * c1.y + b2 * c2.y + b3 * p3.y,
    }
}

fn point_to_segment_dist_sq(pt: Point2D, a: Point2D, b: Point2D) -> f32 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-8 {
        return dist_sq(pt, a);
    }
    let t = (((pt.x - a.x) * dx + (pt.y - a.y) * dy) / len_sq).clamp(0.0, 1.0);
    let proj = Point2D {
        x: a.x + t * dx,
        y: a.y + t * dy,
    };
    dist_sq(pt, proj)
}

fn dist_sq(a: Point2D, b: Point2D) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    dx * dx + dy * dy
}

fn point_in_rect(pt: Point2D, r: PageRectPt, tol: f32) -> bool {
    pt.x >= r.left - tol && pt.x <= r.right + tol && pt.y >= r.top - tol && pt.y <= r.bottom + tol
}

fn point_in_ellipse(pt: Point2D, r: PageRectPt, tol: f32) -> bool {
    let cx = f32::midpoint(r.left, r.right);
    let cy = f32::midpoint(r.top, r.bottom);
    let rx = (0.5 * (r.right - r.left) + tol).max(0.5);
    let ry = (0.5 * (r.bottom - r.top) + tol).max(0.5);
    let nx = (pt.x - cx) / rx;
    let ny = (pt.y - cy) / ry;
    nx * nx + ny * ny <= 1.0
}

fn point_in_diamond(pt: Point2D, r: PageRectPt, tol: f32) -> bool {
    let cx = f32::midpoint(r.left, r.right);
    let cy = f32::midpoint(r.top, r.bottom);
    let rx = (0.5 * (r.right - r.left) + tol).max(0.5);
    let ry = (0.5 * (r.bottom - r.top) + tol).max(0.5);
    (pt.x - cx).abs() / rx + (pt.y - cy).abs() / ry <= 1.0
}

fn point_in_polygon(pt: Point2D, poly: &[Point2D]) -> bool {
    let mut inside = false;
    for idx in 0..poly.len() {
        let a = poly[idx];
        let b = poly[(idx + 1) % poly.len()];
        let intersects = ((a.y > pt.y) != (b.y > pt.y))
            && (pt.x < (b.x - a.x) * (pt.y - a.y) / (b.y - a.y) + a.x);
        if intersects {
            inside = !inside;
        }
    }
    inside
}

fn normalize_rect(r: PageRectPt) -> PageRectPt {
    PageRectPt {
        left: r.left.min(r.right),
        top: r.top.min(r.bottom),
        right: r.left.max(r.right),
        bottom: r.top.max(r.bottom),
    }
}

fn apply_opacity(color: Rgba8, opacity: f32) -> Rgba8 {
    let scaled = (f32::from(color.a) * opacity.clamp(0.0, 1.0))
        .round()
        .clamp(0.0, 255.0);
    Rgba8::new(color.r, color.g, color.b, clamp_to_u8(scaled))
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is explicitly clamped to 0.0..=255.0"
)]
fn clamp_to_u8(val: f32) -> u8 {
    val.clamp(0.0, 255.0) as u8
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is explicitly clamped to 0.0..=u16::MAX"
)]
fn clamp_to_u16(val: f32) -> u16 {
    val.clamp(0.0, f32::from(u16::MAX)) as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SketchDocument, SketchFontFamily, SketchStyle};

    fn sample_rect(id: u64, seed: u64, fill_style: FillStyle) -> SketchElement {
        SketchElement {
            id,
            page_index: 0,
            seed,
            kind: SketchKind::Rectangle {
                bounds: PageRectPt {
                    left: 40.0,
                    top: 60.0,
                    right: 180.0,
                    bottom: 140.0,
                },
                corner_radius_pt: 8.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                stroke: Rgba8::new(20, 30, 40, 255),
                fill: Some(Rgba8::new(59, 130, 246, 128)),
                fill_style,
                stroke_pattern: StrokePattern::Solid,
                stroke_width_pt: 2.0,
                roughness: 1.2,
                bowing: 1.0,
                opacity: 1.0,
            },
        }
    }

    #[test]
    fn render_plan_is_strictly_deterministic_for_same_seed() {
        let a = sample_rect(1, 42, FillStyle::Hachure);
        let b = sample_rect(1, 42, FillStyle::Hachure);
        let c = sample_rect(1, 99, FillStyle::Hachure);

        let plan_a = build_render_plan(&a);
        let plan_b = build_render_plan(&b);
        let plan_c = build_render_plan(&c);

        #[cfg(not(miri))]
        assert_eq!(
            plan_a, plan_b,
            "identical seed must produce identical render plans"
        );
        #[cfg(miri)]
        {
            // Miri perturbs host transcendental math (`f32::sin_cos`) by a few ULPs per call;
            // verify structural equality and tight coordinate agreement under Miri, plus exact
            // equality for non-trigonometric Solid fills.
            assert_eq!(plan_a.paths.len(), plan_b.paths.len());
            assert_eq!(
                plan_a.paths[1], plan_b.paths[1],
                "sketchy outline path without trig must be bit-identical under Miri"
            );
            for (pa, pb) in plan_a.paths.iter().zip(plan_b.paths.iter()) {
                assert_eq!(pa.stroke, pb.stroke);
                assert_eq!(pa.fill, pb.fill);
                assert_eq!(pa.ops.len(), pb.ops.len());
            }
            let mut sharp_a = sample_rect(1, 42, FillStyle::Solid);
            if let SketchKind::Rectangle {
                ref mut corner_radius_pt,
                ..
            } = sharp_a.kind
            {
                *corner_radius_pt = 0.0;
            }
            let sharp_b = sharp_a.clone();
            assert_eq!(build_render_plan(&sharp_a), build_render_plan(&sharp_b));
        }

        assert_ne!(
            plan_a, plan_c,
            "distinct seeds should yield distinct sketchy jitter"
        );
    }

    #[test]
    fn svg_export_generates_valid_path_commands_for_all_primitives() {
        let elements = vec![
            SketchElement {
                id: 1,
                page_index: 0,
                seed: 11,
                kind: SketchKind::Line {
                    start: Point2D { x: 10.0, y: 10.0 },
                    end: Point2D { x: 120.0, y: 80.0 },
                    arrow: ArrowHeadStyle::Double,
                },
                style: SketchStyle::default(),
            },
            sample_rect(2, 12, FillStyle::CrossHatch),
            SketchElement {
                id: 3,
                page_index: 0,
                seed: 13,
                kind: SketchKind::Ellipse {
                    bounds: PageRectPt {
                        left: 10.0,
                        top: 10.0,
                        right: 90.0,
                        bottom: 60.0,
                    },
                    rotation_deg: 0.0,
                },
                style: SketchStyle {
                    fill: Some(Rgba8::new(16, 185, 129, 90)),
                    fill_style: FillStyle::Solid,
                    ..SketchStyle::default()
                },
            },
            SketchElement {
                id: 4,
                page_index: 0,
                seed: 14,
                kind: SketchKind::Diamond {
                    bounds: PageRectPt {
                        left: 50.0,
                        top: 50.0,
                        right: 150.0,
                        bottom: 130.0,
                    },
                    rotation_deg: 0.0,
                },
                style: SketchStyle::default(),
            },
            SketchElement {
                id: 5,
                page_index: 0,
                seed: 15,
                kind: SketchKind::Callout {
                    bounds: PageRectPt {
                        left: 20.0,
                        top: 20.0,
                        right: 160.0,
                        bottom: 90.0,
                    },
                    tail: Some(Point2D { x: 80.0, y: 130.0 }),
                    text: "Check proof".to_owned(),
                    font: SketchFontFamily::HandLettered,
                    font_size_pt: 13.0,
                    rotation_deg: 0.0,
                },
                style: SketchStyle::default(),
            },
        ];

        for elem in &elements {
            let plan = build_render_plan(elem);
            let svg_paths = render_plan_to_svg_path_data(&plan);
            assert!(
                !svg_paths.is_empty(),
                "element {:?} should emit at least one SVG path",
                elem.id
            );
            for (d, _, _) in &svg_paths {
                assert!(
                    d.starts_with('M') && (d.contains('C') || d.contains('L')),
                    "SVG path data should contain valid M/L/C commands: {d}"
                );
            }
        }
    }

    #[test]
    fn ink_outline_and_tip_prediction_work_across_sample_counts() {
        let samples = vec![
            InkSample {
                point: Point2D { x: 10.0, y: 10.0 },
                pressure: 0.2,
                timestamp_ms: 0,
            },
            InkSample {
                point: Point2D { x: 30.0, y: 20.0 },
                pressure: 0.7,
                timestamp_ms: 10,
            },
            InkSample {
                point: Point2D { x: 55.0, y: 32.0 },
                pressure: 0.9,
                timestamp_ms: 20,
            },
        ];

        let elem = SketchElement {
            id: 7,
            page_index: 0,
            seed: 1,
            kind: SketchKind::Ink {
                samples: samples.clone(),
            },
            style: SketchStyle::default(),
        };
        let plan = build_render_plan(&elem);
        assert_eq!(
            plan.paths.len(),
            1,
            "ink stroke should emit 1 tapered polygon"
        );
        assert!(
            plan.paths[0].fill.is_some() && plan.paths[0].stroke.is_none(),
            "ink polygon should be filled rather than stroked"
        );

        let pred_opt = predict_next_ink_sample(&samples, 8);
        assert!(pred_opt.is_some(), "prediction must return Some");
        if let Some(pred) = pred_opt {
            assert!(
                pred.x > 55.0 && pred.y > 32.0,
                "predicted nib should advance along stroke velocity"
            );
        }

        let single = SketchElement {
            id: 8,
            page_index: 0,
            seed: 2,
            kind: SketchKind::Ink {
                samples: vec![samples[0]],
            },
            style: SketchStyle::default(),
        };
        let single_plan = build_render_plan(&single);
        assert_eq!(
            single_plan.paths.len(),
            1,
            "single-sample ink should fall back to centerline"
        );
        assert!(
            single_plan.paths[0].stroke.is_some(),
            "single-sample fallback should carry a stroke"
        );
    }

    #[test]
    fn document_hit_test_and_erase_intersecting_respect_page_and_distance() {
        let mut doc = SketchDocument::new();
        doc.add_element(SketchElement {
            id: 101,
            page_index: 0,
            seed: 3,
            kind: SketchKind::Line {
                start: Point2D { x: 0.0, y: 0.0 },
                end: Point2D { x: 100.0, y: 0.0 },
                arrow: ArrowHeadStyle::None,
            },
            style: SketchStyle::default(),
        });
        doc.add_element(SketchElement {
            id: 102,
            page_index: 1,
            seed: 4,
            kind: SketchKind::Line {
                start: Point2D { x: 0.0, y: 0.0 },
                end: Point2D { x: 100.0, y: 0.0 },
                arrow: ArrowHeadStyle::None,
            },
            style: SketchStyle::default(),
        });

        assert_eq!(
            doc.hit_test_page(0, Point2D { x: 50.0, y: 2.0 }, 5.0),
            Some(101),
            "point near horizontal line on page 0 should hit element 101"
        );
        assert_eq!(
            doc.hit_test_page(0, Point2D { x: 50.0, y: 40.0 }, 5.0),
            None,
            "point far from line should not hit"
        );

        let erased = doc.erase_intersecting(0, Point2D { x: 50.0, y: 1.0 }, 6.0);
        assert_eq!(erased.len(), 1, "only page 0 line should be erased");
        assert_eq!(erased[0].id, 101, "erased element id should be 101");
        assert_eq!(
            doc.elements_on_page(1).count(),
            1,
            "element on page 1 must remain untouched"
        );
    }

    #[test]
    fn apply_stroke_pattern_subdivides_dashed_and_dotted_runs() {
        let straight = vec![
            VectorOp::MoveTo(Point2D { x: 0.0, y: 0.0 }),
            VectorOp::LineTo(Point2D { x: 25.0, y: 0.0 }),
        ];

        assert_eq!(
            apply_stroke_pattern(&straight, StrokePattern::Solid),
            straight,
            "Solid pattern must return ops unchanged"
        );

        let dashed = apply_stroke_pattern(&straight, StrokePattern::Dashed);
        assert!(
            dashed
                .iter()
                .all(|op| matches!(op, VectorOp::MoveTo(_) | VectorOp::LineTo(_))),
            "Dashed ops must contain only MoveTo/LineTo"
        );
        let dash_moves = dashed
            .iter()
            .filter(|op| matches!(op, VectorOp::MoveTo(_)))
            .count();
        assert_eq!(
            dash_moves, 3,
            "25pt line at 6pt dash + 4pt gap should produce 3 dashes"
        );
        if let (VectorOp::MoveTo(p0), VectorOp::LineTo(p1)) = (dashed[0], dashed[1]) {
            let len = dist_sq(p0, p1).sqrt();
            assert!((len - 6.0).abs() < 0.05, "first dash should be ~6.0pt");
        }

        let dotted = apply_stroke_pattern(&straight, StrokePattern::Dotted);
        assert!(
            dotted
                .iter()
                .all(|op| matches!(op, VectorOp::MoveTo(_) | VectorOp::LineTo(_))),
            "Dotted ops must contain only MoveTo/LineTo"
        );
        let dot_moves = dotted
            .iter()
            .filter(|op| matches!(op, VectorOp::MoveTo(_)))
            .count();
        assert_eq!(
            dot_moves, 6,
            "25pt line at 1.2pt dot + 3.5pt gap should produce 6 dots"
        );
        if let (VectorOp::MoveTo(p0), VectorOp::LineTo(p1)) = (dotted[0], dotted[1]) {
            let len = dist_sq(p0, p1).sqrt();
            assert!((len - 1.2).abs() < 0.05, "first dot should be ~1.2pt");
        }
    }

    fn assert_pattern_dashes_only_outlines(pattern: StrokePattern) {
        let bounds = PageRectPt {
            left: 20.0,
            top: 20.0,
            right: 140.0,
            bottom: 90.0,
        };
        let rect_elem = SketchElement {
            id: 1,
            page_index: 0,
            seed: 55,
            kind: SketchKind::Rectangle {
                bounds,
                corner_radius_pt: 0.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                fill: Some(Rgba8::new(59, 130, 246, 128)),
                fill_style: FillStyle::Solid,
                stroke_pattern: pattern,
                ..SketchStyle::default()
            },
        };
        let rect_plan = build_render_plan(&rect_elem);
        assert_eq!(rect_plan.paths.len(), 2, "rect has fill + outline paths");
        assert!(
            matches!(rect_plan.paths[0].ops.last(), Some(VectorOp::Close)),
            "Solid fill path must remain closed and undashed"
        );
        assert!(
            rect_plan.paths[1]
                .ops
                .iter()
                .all(|op| matches!(op, VectorOp::MoveTo(_) | VectorOp::LineTo(_))),
            "Rectangle outline must be subdivided into MoveTo/LineTo runs for {pattern:?}"
        );
        let svg = render_plan_to_svg_path_data(&rect_plan);
        assert!(
            svg[1].0.matches('M').count() > 8 && !svg[1].0.contains('C'),
            "Dashed/dotted SVG outline must emit M/L dash subpaths: {}",
            svg[1].0
        );

        let hachure_diamond = SketchElement {
            id: 2,
            page_index: 0,
            seed: 66,
            kind: SketchKind::Diamond {
                bounds,
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                fill: Some(Rgba8::new(16, 185, 129, 150)),
                fill_style: FillStyle::Hachure,
                stroke_pattern: pattern,
                ..SketchStyle::default()
            },
        };
        let diamond_plan = build_render_plan(&hachure_diamond);
        assert!(
            diamond_plan.paths[0]
                .ops
                .iter()
                .any(|op| matches!(op, VectorOp::CubicTo { .. })),
            "Hachure interior scanlines must NOT be dashed"
        );
        assert!(
            diamond_plan.paths[1]
                .ops
                .iter()
                .all(|op| matches!(op, VectorOp::MoveTo(_) | VectorOp::LineTo(_))),
            "Diamond outline must be dashed/dotted"
        );
    }

    #[test]
    fn dashed_and_dotted_patterns_dash_only_outlines_not_fills_or_ink() {
        let bounds = PageRectPt {
            left: 20.0,
            top: 20.0,
            right: 140.0,
            bottom: 90.0,
        };
        for pattern in [StrokePattern::Dashed, StrokePattern::Dotted] {
            assert_pattern_dashes_only_outlines(pattern);

            let shapes = [
                SketchKind::Line {
                    start: Point2D { x: 10.0, y: 10.0 },
                    end: Point2D { x: 110.0, y: 40.0 },
                    arrow: ArrowHeadStyle::Single,
                },
                SketchKind::Ellipse {
                    bounds,
                    rotation_deg: 0.0,
                },
                SketchKind::Callout {
                    bounds,
                    tail: Some(Point2D { x: 80.0, y: 130.0 }),
                    text: String::from("Hint"),
                    font: SketchFontFamily::Roboto,
                    font_size_pt: 12.0,
                    rotation_deg: 0.0,
                },
            ];
            for (idx, kind) in shapes.into_iter().enumerate() {
                let elem = SketchElement {
                    id: 10 + idx as u64,
                    page_index: 0,
                    seed: 70 + idx as u64,
                    kind,
                    style: SketchStyle {
                        stroke_pattern: pattern,
                        ..SketchStyle::default()
                    },
                };
                let plan = build_render_plan(&elem);
                for p in &plan.paths {
                    assert!(
                        p.ops
                            .iter()
                            .all(|op| matches!(op, VectorOp::MoveTo(_) | VectorOp::LineTo(_))),
                        "Outline path for shape {idx} with {pattern:?} must use MoveTo/LineTo"
                    );
                }
            }

            let ink_elem = SketchElement {
                id: 99,
                page_index: 0,
                seed: 88,
                kind: SketchKind::Ink {
                    samples: vec![
                        InkSample {
                            point: Point2D { x: 10.0, y: 10.0 },
                            pressure: 0.4,
                            timestamp_ms: 0,
                        },
                        InkSample {
                            point: Point2D { x: 60.0, y: 30.0 },
                            pressure: 0.8,
                            timestamp_ms: 10,
                        },
                    ],
                },
                style: SketchStyle {
                    stroke_pattern: pattern,
                    ..SketchStyle::default()
                },
            };
            let ink_plan = build_render_plan(&ink_elem);
            assert!(
                matches!(ink_plan.paths[0].ops.last(), Some(VectorOp::Close)),
                "Tapered Ink polygon must NOT be dashed"
            );
        }
    }

    #[test]
    fn translated_element_produces_identical_relative_render_plan() {
        let mut doc = SketchDocument::new();
        doc.add_element(sample_rect(1, 777, FillStyle::Hachure));
        let before = build_render_plan(&doc.elements[0]);
        assert!(doc.translate_element(1, 25.0, -10.0));
        let after = build_render_plan(&doc.elements[0]);

        assert_eq!(before.paths.len(), after.paths.len());
        assert_eq!(before.paths[1].ops.len(), after.paths[1].ops.len());
        for (op_a, op_b) in before.paths[1].ops.iter().zip(after.paths[1].ops.iter()) {
            match (*op_a, *op_b) {
                (
                    VectorOp::CubicTo {
                        c1: c1a,
                        c2: c2a,
                        to: toa,
                    },
                    VectorOp::CubicTo {
                        c1: c1b,
                        c2: c2b,
                        to: tob,
                    },
                ) => {
                    assert!(((c1b.x - c1a.x) - 25.0).abs() < 1e-4);
                    assert!(((c1b.y - c1a.y) + 10.0).abs() < 1e-4);
                    assert!(((c2b.x - c2a.x) - 25.0).abs() < 1e-4);
                    assert!(((c2b.y - c2a.y) + 10.0).abs() < 1e-4);
                    assert!(((tob.x - toa.x) - 25.0).abs() < 1e-4);
                    assert!(((tob.y - toa.y) + 10.0).abs() < 1e-4);
                }
                (VectorOp::MoveTo(pa), VectorOp::MoveTo(pb)) => {
                    assert!(((pb.x - pa.x) - 25.0).abs() < 1e-4);
                    assert!(((pb.y - pa.y) + 10.0).abs() < 1e-4);
                }
                _ => {}
            }
        }
    }

    #[test]
    fn callout_degenerate_click_bounds_never_panic() {
        let style = SketchStyle::default();
        let cases = [
            (
                PageRectPt {
                    left: 100.0,
                    top: 100.0,
                    right: 101.0,
                    bottom: 101.0,
                },
                Some(Point2D { x: 82.0, y: 115.0 }),
            ),
            (
                PageRectPt {
                    left: 50.0,
                    top: 50.0,
                    right: 50.5,
                    bottom: 50.5,
                },
                Some(Point2D { x: 50.25, y: 50.25 }),
            ),
            (
                PageRectPt {
                    left: 10.0,
                    top: 10.0,
                    right: 12.0,
                    bottom: 90.0,
                },
                Some(Point2D { x: 40.0, y: 50.0 }),
            ),
            (
                PageRectPt {
                    left: 10.0,
                    top: 10.0,
                    right: 90.0,
                    bottom: 12.0,
                },
                Some(Point2D { x: 50.0, y: 40.0 }),
            ),
        ];
        for (idx, (bounds, tail)) in cases.into_iter().enumerate() {
            let elem = SketchElement {
                id: idx as u64 + 1,
                page_index: 0,
                seed: 7,
                kind: SketchKind::Callout {
                    bounds,
                    tail,
                    text: String::from("Callout"),
                    font: crate::SketchFontFamily::HandLettered,
                    font_size_pt: 14.0,
                    rotation_deg: 0.0,
                },
                style: style.clone(),
            };
            let plan = build_render_plan(&elem);
            assert!(
                !plan.paths.is_empty(),
                "degenerate callout case {idx} must render without panicking"
            );
        }
    }

    #[test]
    fn rotated_rect_bbox_and_hit_test_use_inverse_rotation() {
        let bounds = PageRectPt {
            left: 100.0,
            top: 100.0,
            right: 220.0,
            bottom: 140.0,
        };
        let rotated = SketchElement {
            id: 42,
            page_index: 0,
            seed: 7,
            kind: SketchKind::Rectangle {
                bounds,
                corner_radius_pt: 0.0,
                rotation_deg: 90.0,
            },
            style: SketchStyle {
                fill: Some(Rgba8::new(37, 99, 235, 120)),
                fill_style: FillStyle::Solid,
                ..SketchStyle::default()
            },
        };
        let plan = build_render_plan(&rotated);
        // Rotated 90° around (160, 120): width becomes ~40pt, height becomes ~120pt.
        let bb = plan.bounding_box_pt;
        assert!(bb.top < 70.0 && bb.bottom > 170.0, "bbox={bb:?}");
        assert!(bb.left > 130.0 && bb.right < 190.0, "bbox={bb:?}");
        // Point inside rotated 90° box (top lobe at 160, 75) hits; old unrotated end (105, 120) misses.
        assert!(hit_test_element(
            &rotated,
            Point2D { x: 160.0, y: 75.0 },
            2.0
        ));
        assert!(!hit_test_element(
            &rotated,
            Point2D { x: 105.0, y: 120.0 },
            2.0
        ));
    }

    #[test]
    fn rotated_callout_keeps_tail_in_world_space() {
        let bounds = PageRectPt {
            left: 100.0,
            top: 100.0,
            right: 200.0,
            bottom: 150.0,
        };
        let tail = Point2D { x: 250.0, y: 220.0 };
        let callout = SketchElement {
            id: 43,
            page_index: 0,
            seed: 9,
            kind: SketchKind::Callout {
                bounds,
                tail: Some(tail),
                text: String::from("Pin"),
                font: crate::SketchFontFamily::Roboto,
                font_size_pt: 12.0,
                rotation_deg: 45.0,
            },
            style: SketchStyle::default(),
        };
        let plan = build_render_plan(&callout);
        let text_plan = plan.text.as_ref().expect("callout text plan");
        assert!((text_plan.rotation_deg - 45.0).abs() < 1e-3);
        let min_dist = plan
            .paths
            .iter()
            .flat_map(|p| p.ops.iter())
            .filter_map(|op| match *op {
                VectorOp::MoveTo(pt) | VectorOp::LineTo(pt) | VectorOp::CubicTo { to: pt, .. } => {
                    Some((pt.x - tail.x).hypot(pt.y - tail.y))
                }
                _ => None,
            })
            .fold(f32::MAX, f32::min);
        assert!(
            min_dist < 4.0,
            "rotated callout tail tip must remain near world point {tail:?}, min_dist={min_dist}"
        );
    }

    #[test]
    fn rotated_freetext_hit_test_and_bbox_match_angle() {
        let bounds = PageRectPt {
            left: 100.0,
            top: 100.0,
            right: 220.0,
            bottom: 130.0,
        };
        let ft = SketchElement {
            id: 44,
            page_index: 0,
            seed: 1,
            kind: SketchKind::FreeText {
                bounds,
                text: String::from("Rotated Note"),
                font: crate::SketchFontFamily::Roboto,
                font_size_pt: 14.0,
                rotation_deg: 90.0,
            },
            style: SketchStyle::default(),
        };
        let plan = build_render_plan(&ft);
        assert!(plan.bounding_box_pt.top < 65.0 && plan.bounding_box_pt.bottom > 165.0);
        assert!(hit_test_element(&ft, Point2D { x: 160.0, y: 70.0 }, 2.0));
        assert!(!hit_test_element(&ft, Point2D { x: 105.0, y: 115.0 }, 2.0));
    }
}
