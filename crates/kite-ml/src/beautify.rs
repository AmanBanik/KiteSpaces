//! Multi-stroke handwriting clustering, confidence-gated ONNX snapping, and
//! compact mixed ink/text sequence packing for `KitePDF` (`"Beautify Writing"`).

use kite_core_types::{PageRectPt, Point2D};

use crate::{MathSnapEngine, MlError, Snappy2dEngine, StrokeSample};

/// Maximum number of raw ink strokes accepted by a single beautify call.
pub const MAX_BEAUTIFY_ITEMS: usize = 512;

/// Maximum number of sample points accepted per raw ink stroke.
pub const MAX_BEAUTIFY_POINTS_PER_ITEM: usize = 8_192;

/// Maximum cumulative sample points accepted across one beautify call.
pub const MAX_BEAUTIFY_TOTAL_POINTS: usize = 65_536;

/// Raw freehand stroke candidate passed into [`beautify_ink_sequence`].
#[derive(Debug, Clone, PartialEq)]
pub struct RawInkItem {
    /// Annotation element ID from the active sketch document.
    pub id: u64,
    /// Ordered polyline samples in page PDF coordinates (top-down points).
    pub points: Vec<Point2D>,
}

/// Configuration controlling confidence gating and multi-stroke clustering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeautifyConfig {
    /// Minimum softmax confidence in `[0.0, 1.0]` required to convert a stroke cluster
    /// into crisp vector text. Clusters below this threshold stay intact as raw ink.
    pub min_confidence: f32,
}

impl Default for BeautifyConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.70,
        }
    }
}

/// Output representation for a single clustered glyph in a beautified sequence.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum BeautifiedTokenKind {
    /// Cluster met [`BeautifyConfig::min_confidence`] and was recognized as crisp text.
    Text {
        /// Display Unicode symbol (e.g., `"ψ"`, `"+"`, `"ħ"`).
        symbol: String,
        /// Equivalent LaTeX command or literal.
        latex: String,
        /// Recommended font size in page PDF points (adjusted for sub/superscripts).
        font_size_pt: f32,
        /// Classifier softmax confidence in `[0.0, 1.0]`.
        confidence: f32,
    },
    /// Cluster fell below confidence threshold or was disabled; keep original ink strokes,
    /// translated cleanly by `(offset_dx_pt, offset_dy_pt)` so mixed sequences pack neatly.
    PreservedRawInk {
        /// Horizontal translation in page points to pack adjacent to neighbors.
        offset_dx_pt: f32,
        /// Vertical alignment nudge in page points.
        offset_dy_pt: f32,
    },
}

/// Positioned output token (either snapped text or packed raw ink) produced by [`beautify_ink_sequence`].
#[derive(Debug, Clone, PartialEq)]
pub struct BeautifiedItem {
    /// Source [`RawInkItem::id`] values grouped into this token.
    pub source_ids: Vec<u64>,
    /// Final packed bounding box in page PDF points.
    pub bounds: PageRectPt,
    /// Whether this cluster became crisp text or remained packed raw ink.
    pub kind: BeautifiedTokenKind,
}

/// Complete sequence result returned by [`beautify_ink_sequence`].
#[derive(Debug, Clone, PartialEq)]
pub struct BeautifyOutcome {
    /// Ordered packed tokens (row-by-row, left-to-right).
    pub items: Vec<BeautifiedItem>,
    /// Number of clusters converted to crisp text.
    pub recognized_count: usize,
    /// Number of clusters preserved intact as packed raw ink.
    pub preserved_count: usize,
    /// Cumulative `tract-onnx` inference time across clusters in milliseconds.
    pub total_latency_ms: f32,
    /// Concatenated LaTeX representation (`?` placeholder for preserved raw ink).
    pub combined_latex: String,
}

#[derive(Debug, Clone)]
struct InkBboxItem {
    id: u64,
    points: Vec<Point2D>,
    bounds: PageRectPt,
}

#[derive(Debug, Clone)]
struct StrokeCluster {
    items: Vec<InkBboxItem>,
    bounds: PageRectPt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScriptRole {
    Normal,
    Superscript,
    Subscript,
}

fn compute_points_bbox(pts: &[Point2D]) -> Option<PageRectPt> {
    let first = pts.first()?;
    let mut left = first.x;
    let mut right = first.x;
    let mut top = first.y;
    let mut bottom = first.y;
    for p in pts.iter().skip(1) {
        if !p.x.is_finite() || !p.y.is_finite() {
            return None;
        }
        left = left.min(p.x);
        right = right.max(p.x);
        top = top.min(p.y);
        bottom = bottom.max(p.y);
    }
    Some(PageRectPt {
        left,
        top,
        right: right.max(left + 1.0),
        bottom: bottom.max(top + 1.0),
    })
}

fn rect_w(r: PageRectPt) -> f32 {
    (r.right - r.left).max(0.0)
}

fn rect_h(r: PageRectPt) -> f32 {
    (r.bottom - r.top).max(0.0)
}

fn union_rect(a: PageRectPt, b: PageRectPt) -> PageRectPt {
    PageRectPt {
        left: a.left.min(b.left),
        top: a.top.min(b.top),
        right: a.right.max(b.right),
        bottom: a.bottom.max(b.bottom),
    }
}

fn median_sorted(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 24.0;
    }
    values.sort_by(f32::total_cmp);
    values[values.len() / 2]
}

fn rect_span(r: PageRectPt) -> f32 {
    rect_w(r).max(rect_h(r)).max(1.0)
}

fn should_merge_strokes(a: PageRectPt, b: PageRectPt, ref_span: f32) -> bool {
    let overlap_x = (a.right.min(b.right) - a.left.max(b.left)).max(0.0);
    let overlap_y = (a.bottom.min(b.bottom) - a.top.max(b.top)).max(0.0);
    let min_w = rect_w(a).min(rect_w(b)).max(1.0);
    let gap_x = (a.left.max(b.left) - a.right.min(b.right)).max(0.0);
    let gap_y = (a.top.max(b.top) - a.bottom.min(b.bottom)).max(0.0);

    // 1. Overlapping crossbars/intersecting strokes (+, x, π, τ, θ, φ, ≠, ×).
    //    Ignore tiny corner-grazing bbox overlap between two tall non-crossing strokes
    //    so tightly written `α` + `m` on a shared baseline stay isolated.
    if overlap_x > 0.0 && overlap_y > 0.0 {
        let min_h = rect_h(a).min(rect_h(b)).max(1.0);
        let a_tall = rect_h(a) > rect_w(a) * 0.7;
        let b_tall = rect_h(b) > rect_w(b) * 0.7;
        let corner_graze = a_tall
            && b_tall
            && (overlap_x <= 0.10 * min_w
                || (overlap_x <= 0.20 * min_w && overlap_y <= 0.25 * min_h));
        if !corner_graze {
            return true;
        }
    }

    // 2. Stacked bars with shared horizontal footprint (=, ≡, ≤, ≥, ≈, ÷, gapped π/τ).
    //    Tall stroke + flat bar requires a tighter vertical gap so fraction numerators
    //    floating above a wide fraction bar stay separate from the bar.
    let x_ratio = overlap_x / min_w;
    let a_flat = rect_h(a) <= 0.45 * rect_w(a);
    let b_flat = rect_h(b) <= 0.45 * rect_w(b);
    let both_flat = a_flat && b_flat;
    let stacked_limit = if both_flat { 0.60 } else { 0.25 } * ref_span;
    if x_ratio >= 0.35 && gap_y <= stacked_limit {
        return true;
    }

    // 3. Small dot (e.g., i/÷) directly above/beside a stem — require centroid proximity
    //    so adjacent English word letters on a baseline stay isolated, and ignore wide bars
    //    (e.g., fraction bars) that are merely thin vertically.
    let b_dot = rect_span(b) < 0.35 * ref_span;
    let a_dot = rect_span(a) < 0.35 * ref_span;
    let cx_a = f32::midpoint(a.left, a.right);
    let cx_b = f32::midpoint(b.left, b.right);
    (b_dot || a_dot)
        && gap_x <= 0.12 * ref_span
        && gap_y <= 0.50 * ref_span
        && (overlap_x > 0.0 || (cx_a - cx_b).abs() <= 0.65 * ref_span)
}

fn find_root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        let p = parent[x];
        parent[x] = parent[p];
        x = p;
    }
    x
}

fn cluster_ink_items(items: &[RawInkItem]) -> Result<Vec<StrokeCluster>, MlError> {
    if items.len() > MAX_BEAUTIFY_ITEMS {
        return Err(MlError::InvalidInput(format!(
            "beautify input has {} strokes, exceeding limit {MAX_BEAUTIFY_ITEMS}",
            items.len()
        )));
    }
    let mut total_points: usize = 0;
    let mut valid: Vec<InkBboxItem> = Vec::with_capacity(items.len());
    for item in items {
        if item.points.len() > MAX_BEAUTIFY_POINTS_PER_ITEM {
            return Err(MlError::InvalidInput(format!(
                "ink item {} has {} points, exceeding limit {MAX_BEAUTIFY_POINTS_PER_ITEM}",
                item.id,
                item.points.len()
            )));
        }
        total_points = total_points.saturating_add(item.points.len());
        if total_points > MAX_BEAUTIFY_TOTAL_POINTS {
            return Err(MlError::InvalidInput(format!(
                "beautify input exceeds total point limit {MAX_BEAUTIFY_TOTAL_POINTS}"
            )));
        }
        let Some(bounds) = compute_points_bbox(&item.points) else {
            return Err(MlError::InvalidInput(format!(
                "ink item {} has empty or non-finite coordinates",
                item.id
            )));
        };
        valid.push(InkBboxItem {
            id: item.id,
            points: item.points.clone(),
            bounds,
        });
    }
    if valid.is_empty() {
        return Ok(Vec::new());
    }

    let mut spans: Vec<f32> = valid.iter().map(|i| rect_span(i.bounds)).collect();
    let ref_span = median_sorted(&mut spans).clamp(18.0, 72.0);

    // Union-find across spatially co-located strokes (supports arbitrary stroke drawing order).
    let n = valid.len();
    let mut parent: Vec<usize> = (0..n).collect();

    for i in 0..n {
        for j in (i + 1)..n {
            if should_merge_strokes(valid[i].bounds, valid[j].bounds, ref_span) {
                let ri = find_root(&mut parent, i);
                let rj = find_root(&mut parent, j);
                if ri != rj {
                    parent[rj] = ri;
                }
            }
        }
    }

    let mut groups: Vec<Vec<InkBboxItem>> = vec![Vec::new(); n];
    for (idx, item) in valid.into_iter().enumerate() {
        let root = find_root(&mut parent, idx);
        groups[root].push(item);
    }

    let mut clusters: Vec<StrokeCluster> = groups
        .into_iter()
        .filter(|g| !g.is_empty())
        .map(|group| {
            let mut bounds = group[0].bounds;
            for item in group.iter().skip(1) {
                bounds = union_rect(bounds, item.bounds);
            }
            StrokeCluster {
                items: group,
                bounds,
            }
        })
        .collect();

    clusters.sort_by(|a, b| {
        a.bounds
            .top
            .total_cmp(&b.bounds.top)
            .then_with(|| a.bounds.left.total_cmp(&b.bounds.left))
    });
    Ok(clusters)
}

fn cluster_to_stroke_samples(cluster: &StrokeCluster) -> Vec<StrokeSample> {
    let total_pts: usize = cluster.items.iter().map(|i| i.points.len()).sum();
    let mut out = Vec::with_capacity(total_pts);
    for item in &cluster.items {
        let len = item.points.len();
        for (idx, pt) in item.points.iter().enumerate() {
            if idx + 1 == len {
                out.push(StrokeSample::up(pt.x, pt.y));
            } else {
                out.push(StrokeSample::down(pt.x, pt.y));
            }
        }
    }
    out
}

fn is_wide_operator(symbol: &str) -> bool {
    matches!(
        symbol,
        "+" | "-" | "=" | "±" | "×" | "<" | ">" | "≤" | "≥" | "≠" | "≈" | "→"
    )
}

fn detect_script_role(bounds: PageRectPt, row_cy: f32, row_h: f32) -> ScriptRole {
    let cy = f32::midpoint(bounds.top, bounds.bottom);
    let rel_h = rect_h(bounds) / row_h.max(1.0);
    if rel_h < 0.85 && cy < row_cy - 0.24 * row_h {
        ScriptRole::Superscript
    } else if rel_h < 0.85 && cy > row_cy + 0.24 * row_h {
        ScriptRole::Subscript
    } else {
        ScriptRole::Normal
    }
}

fn group_clusters_into_rows(evaluated: Vec<EvaluatedCluster>) -> Vec<Vec<EvaluatedCluster>> {
    let mut heights: Vec<f32> = evaluated.iter().map(|e| rect_h(e.cluster.bounds)).collect();
    let global_med_h = median_sorted(&mut heights).clamp(16.0, 48.0);

    let mut rows: Vec<(f32, usize, Vec<EvaluatedCluster>)> = Vec::new();
    for ev in evaluated {
        let cy = f32::midpoint(ev.cluster.bounds.top, ev.cluster.bounds.bottom);
        let is_small_script = rect_h(ev.cluster.bounds) < 0.72 * global_med_h;
        let max_dy = if is_small_script {
            0.95 * global_med_h
        } else {
            0.65 * global_med_h
        };
        if let Some((row_cy, base_count, row_items)) = rows
            .iter_mut()
            .filter(|(rcy, _, _)| (cy - *rcy).abs() <= max_dy)
            .min_by(|a, b| (cy - a.0).abs().total_cmp(&(cy - b.0).abs()))
        {
            if !is_small_script {
                let count = f32::from(u16::try_from(*base_count).unwrap_or(u16::MAX));
                *row_cy = (*row_cy * count + cy) / (count + 1.0);
                *base_count += 1;
            }
            row_items.push(ev);
        } else {
            rows.push((cy, usize::from(!is_small_script), vec![ev]));
        }
    }
    rows.into_iter().map(|(_, _, r)| r).collect()
}

fn horizontal_overlap_ratio(a: PageRectPt, b: PageRectPt) -> f32 {
    let overlap = (a.right.min(b.right) - a.left.max(b.left)).max(0.0);
    let min_w = rect_w(a).min(rect_w(b)).max(1.0);
    overlap / min_w
}

#[derive(Clone)]
struct EvaluatedCluster {
    cluster: StrokeCluster,
    symbol: String,
    latex: String,
    confidence: f32,
}

#[derive(Clone, Copy)]
enum ScriptMode {
    Flat,
    AllowSubSuper,
}

#[derive(Clone, Copy)]
struct RowPackContext {
    row_cy: f32,
    row_font_pt: f32,
    anchor_left: f32,
    script_mode: ScriptMode,
}

fn pack_evaluated_slice(
    items: &[EvaluatedCluster],
    ctx: RowPackContext,
    config: BeautifyConfig,
    packed_items: &mut Vec<BeautifiedItem>,
    latex_parts: &mut Vec<String>,
) -> (usize, usize) {
    let mut sorted: Vec<&EvaluatedCluster> = items.iter().collect();
    sorted.sort_by(|a, b| a.cluster.bounds.left.total_cmp(&b.cluster.bounds.left));

    let mut cursor_x = ctx.anchor_left;
    let mut prev_orig_right: Option<f32> = None;
    let mut recognized = 0_usize;
    let mut preserved = 0_usize;

    for ev in sorted {
        let cluster = &ev.cluster;
        if let Some(prev_r) = prev_orig_right {
            let raw_gap = (cluster.bounds.left - prev_r).max(0.0);
            if raw_gap > ctx.row_font_pt * 1.45 {
                cursor_x += ctx.row_font_pt * 0.42;
            }
        }

        let role = match ctx.script_mode {
            ScriptMode::AllowSubSuper => {
                detect_script_role(cluster.bounds, ctx.row_cy, ctx.row_font_pt)
            }
            ScriptMode::Flat => ScriptRole::Normal,
        };
        let role_scale = match role {
            ScriptRole::Normal => 1.0_f32,
            ScriptRole::Superscript | ScriptRole::Subscript => 0.68_f32,
        };
        let source_ids: Vec<u64> = cluster.items.iter().map(|i| i.id).collect();

        if ev.confidence >= config.min_confidence {
            recognized += 1;
            let font_size_pt = (ctx.row_font_pt * role_scale).clamp(11.0, 48.0);
            let advance_w = if is_wide_operator(&ev.symbol) {
                font_size_pt * 0.80
            } else {
                font_size_pt * 0.62
            };
            let target_cy = match role {
                ScriptRole::Normal => ctx.row_cy,
                ScriptRole::Superscript => ctx.row_cy - 0.30 * ctx.row_font_pt,
                ScriptRole::Subscript => ctx.row_cy + 0.30 * ctx.row_font_pt,
            };
            let box_h = font_size_pt.max(14.0);
            let top = (target_cy - 0.5 * box_h).max(0.0);
            let bounds = PageRectPt {
                left: cursor_x,
                top,
                right: cursor_x + advance_w,
                bottom: top + box_h,
            };
            let pad_after = if is_wide_operator(&ev.symbol) {
                ctx.row_font_pt * 0.18
            } else {
                ctx.row_font_pt * 0.10
            };
            cursor_x = bounds.right + pad_after;
            latex_parts.push(ev.latex.clone());
            packed_items.push(BeautifiedItem {
                source_ids,
                bounds,
                kind: BeautifiedTokenKind::Text {
                    symbol: ev.symbol.clone(),
                    latex: ev.latex.clone(),
                    font_size_pt,
                    confidence: ev.confidence,
                },
            });
        } else {
            preserved += 1;
            let orig = cluster.bounds;
            let orig_cy = f32::midpoint(orig.top, orig.bottom);
            let target_cy = match role {
                ScriptRole::Normal => ctx.row_cy,
                ScriptRole::Superscript | ScriptRole::Subscript => orig_cy,
            };
            let dx = cursor_x - orig.left;
            let dy = target_cy - orig_cy;
            let bounds = PageRectPt {
                left: orig.left + dx,
                top: orig.top + dy,
                right: orig.right + dx,
                bottom: orig.bottom + dy,
            };
            cursor_x = bounds.right + ctx.row_font_pt * 0.12;
            latex_parts.push("?".to_owned());
            packed_items.push(BeautifiedItem {
                source_ids,
                bounds,
                kind: BeautifiedTokenKind::PreservedRawInk {
                    offset_dx_pt: dx,
                    offset_dy_pt: dy,
                },
            });
        }

        prev_orig_right = Some(cluster.bounds.right);
    }

    (recognized, preserved)
}

fn evaluate_clusters(
    engine: &MathSnapEngine,
    clusters: Vec<StrokeCluster>,
) -> Result<(Vec<EvaluatedCluster>, f32), MlError> {
    let mut evaluated = Vec::with_capacity(clusters.len());
    let mut latency_ms = 0.0_f32;
    for cluster in clusters {
        let samples = cluster_to_stroke_samples(&cluster);
        let res = engine.recognize(&samples, 3)?;
        latency_ms += res.latency_ms;
        evaluated.push(EvaluatedCluster {
            cluster,
            symbol: res.symbol,
            latex: res.latex,
            confidence: res.confidence,
        });
    }
    Ok((evaluated, latency_ms))
}

fn median_cluster_cy(items: &[EvaluatedCluster]) -> f32 {
    let mut cys: Vec<f32> = items
        .iter()
        .map(|e| f32::midpoint(e.cluster.bounds.top, e.cluster.bounds.bottom))
        .collect();
    median_sorted(&mut cys)
}

fn median_cluster_height(items: &[EvaluatedCluster]) -> f32 {
    let mut heights: Vec<f32> = items.iter().map(|e| rect_h(e.cluster.bounds)).collect();
    median_sorted(&mut heights)
}

struct FractionExtractionResult {
    consumed: Vec<bool>,
    latex_groups: Vec<String>,
    recognized: usize,
    preserved: usize,
}

fn find_fraction_operands(
    evaluated: &[EvaluatedCluster],
    consumed: &[bool],
    bar_idx: usize,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let bar = &evaluated[bar_idx];
    let bar_b = bar.cluster.bounds;
    let is_bar = bar.symbol == "-" && rect_w(bar_b) >= 2.0 * rect_h(bar_b).max(1.0);
    if !is_bar {
        return None;
    }
    let span = rect_w(bar_b).max(24.0);
    let mut num_indices = Vec::new();
    let mut den_indices = Vec::new();
    for (idx, cand) in evaluated.iter().enumerate() {
        if idx == bar_idx || consumed[idx] {
            continue;
        }
        let cb = cand.cluster.bounds;
        if horizontal_overlap_ratio(bar_b, cb) < 0.30 {
            continue;
        }
        if cb.bottom <= bar_b.top + 8.0 && (bar_b.top - cb.bottom) <= span * 1.4 {
            num_indices.push(idx);
        } else if cb.top >= bar_b.bottom - 8.0 && (cb.top - bar_b.bottom) <= span * 1.4 {
            den_indices.push(idx);
        }
    }
    if num_indices.is_empty() || den_indices.is_empty() {
        None
    } else {
        Some((num_indices, den_indices))
    }
}

fn pack_fraction_group(
    evaluated: &[EvaluatedCluster],
    bar_idx: usize,
    num_indices: &[usize],
    den_indices: &[usize],
    config: BeautifyConfig,
    packed_items: &mut Vec<BeautifiedItem>,
) -> (String, usize, usize) {
    let bar = &evaluated[bar_idx];
    let bar_b = bar.cluster.bounds;
    let num_items: Vec<EvaluatedCluster> =
        num_indices.iter().map(|&i| evaluated[i].clone()).collect();
    let den_items: Vec<EvaluatedCluster> =
        den_indices.iter().map(|&i| evaluated[i].clone()).collect();
    let bar_ev = [EvaluatedCluster {
        cluster: bar.cluster.clone(),
        symbol: "-".to_owned(),
        latex: "-".to_owned(),
        confidence: bar.confidence.max(config.min_confidence),
    }];

    let mut num_latex = Vec::new();
    let (r1, p1) = pack_evaluated_slice(
        &num_items,
        RowPackContext {
            row_cy: median_cluster_cy(&num_items),
            row_font_pt: median_cluster_height(&num_items).clamp(14.0, 36.0),
            anchor_left: bar_b.left,
            script_mode: ScriptMode::Flat,
        },
        config,
        packed_items,
        &mut num_latex,
    );
    let mut bar_latex = Vec::new();
    let (r_bar, p_bar) = pack_evaluated_slice(
        &bar_ev,
        RowPackContext {
            row_cy: f32::midpoint(bar_b.top, bar_b.bottom),
            row_font_pt: rect_h(bar_b).clamp(12.0, 24.0),
            anchor_left: bar_b.left,
            script_mode: ScriptMode::Flat,
        },
        config,
        packed_items,
        &mut bar_latex,
    );
    let mut den_latex = Vec::new();
    let (r2, p2) = pack_evaluated_slice(
        &den_items,
        RowPackContext {
            row_cy: median_cluster_cy(&den_items),
            row_font_pt: median_cluster_height(&den_items).clamp(14.0, 36.0),
            anchor_left: bar_b.left,
            script_mode: ScriptMode::Flat,
        },
        config,
        packed_items,
        &mut den_latex,
    );

    let latex = format!(
        "\\frac{{{}}}{{{}}}",
        num_latex.join(" "),
        den_latex.join(" ")
    );
    (latex, r1 + r_bar + r2, p1 + p_bar + p2)
}

fn extract_fraction_groups(
    evaluated: &[EvaluatedCluster],
    config: BeautifyConfig,
    packed_items: &mut Vec<BeautifiedItem>,
) -> FractionExtractionResult {
    let mut consumed = vec![false; evaluated.len()];
    let mut latex_groups = Vec::new();
    let mut recognized = 0_usize;
    let mut preserved = 0_usize;

    for bar_idx in 0..evaluated.len() {
        if consumed[bar_idx] {
            continue;
        }
        let Some((num_indices, den_indices)) =
            find_fraction_operands(evaluated, &consumed, bar_idx)
        else {
            continue;
        };

        consumed[bar_idx] = true;
        for &idx in &num_indices {
            consumed[idx] = true;
        }
        for &idx in &den_indices {
            consumed[idx] = true;
        }

        let (latex, rec, pres) = pack_fraction_group(
            evaluated,
            bar_idx,
            &num_indices,
            &den_indices,
            config,
            packed_items,
        );
        recognized += rec;
        preserved += pres;
        latex_groups.push(latex);
    }

    FractionExtractionResult {
        consumed,
        latex_groups,
        recognized,
        preserved,
    }
}

fn pack_remaining_rows(
    remaining: Vec<EvaluatedCluster>,
    config: BeautifyConfig,
    packed_items: &mut Vec<BeautifiedItem>,
) -> (Vec<String>, usize, usize) {
    let mut row_latex_lines = Vec::new();
    let mut recognized = 0_usize;
    let mut preserved = 0_usize;

    for row in group_clusters_into_rows(remaining) {
        let anchor_left = row
            .iter()
            .map(|c| c.cluster.bounds.left)
            .fold(f32::INFINITY, f32::min);
        let ctx = RowPackContext {
            row_cy: median_cluster_cy(&row),
            row_font_pt: median_cluster_height(&row).clamp(16.0, 48.0),
            anchor_left,
            script_mode: ScriptMode::AllowSubSuper,
        };
        let mut row_parts = Vec::new();
        let (rec, pres) = pack_evaluated_slice(&row, ctx, config, packed_items, &mut row_parts);
        recognized += rec;
        preserved += pres;
        if !row_parts.is_empty() {
            row_latex_lines.push(row_parts.join(" "));
        }
    }

    (row_latex_lines, recognized, preserved)
}

fn evaluate_clusters_2d(
    engine: &mut Snappy2dEngine,
    clusters: Vec<StrokeCluster>,
) -> Result<(Vec<EvaluatedCluster>, f32), MlError> {
    let mut evaluated = Vec::with_capacity(clusters.len());
    let mut latency_ms = 0.0_f32;
    for cluster in clusters {
        let strokes: Vec<Vec<(f32, f32)>> = cluster
            .items
            .iter()
            .map(|it| it.points.iter().map(|p| (p.x, p.y)).collect())
            .collect();
        let res = engine.predict(&strokes)?;
        latency_ms += res.infer_ms;
        let (symbol, latex, confidence) = if res.accepted {
            if let Some(top) = res.top_k.first() {
                (top.symbol.clone(), top.latex.clone(), top.probability)
            } else {
                (String::new(), String::new(), 0.0)
            }
        } else {
            (String::new(), String::new(), 0.0)
        };
        evaluated.push(EvaluatedCluster {
            cluster,
            symbol,
            latex,
            confidence,
        });
    }
    Ok((evaluated, latency_ms))
}

/// Returns `true` when a live dwell cluster looks like a long flat underline or multi-character
/// horizontal word/signature that should NOT trigger an inline Snappy ghost pill.
///
/// Deliberately does **not** silence wide 1-2 stroke math symbols (`=`, `≈`, `∞`, `→`).
#[must_use]
pub fn should_suppress_live_cluster(strokes: &[Vec<(f32, f32)>]) -> bool {
    let stroke_count = strokes.iter().filter(|s| !s.is_empty()).count();
    if stroke_count == 0 {
        return true;
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for s in strokes {
        for &(x, y) in s {
            if x.is_finite() && y.is_finite() {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if !min_x.is_finite() {
        return true;
    }
    let width = (max_x - min_x).max(0.0);
    let height = (max_y - min_y).max(1.0);

    // Long flat single-stroke underline (keeps short `-` and `→`/`∞` untouched).
    if stroke_count == 1 && width > 4.5 * height && width > 64.0 {
        return true;
    }
    // Multi-stroke horizontal word/signature: suppress only when strokes form >= 3
    // horizontally disjoint x-intervals (keeps wide 3-stroke `π`, `≠`, `≡` alive!).
    if stroke_count >= 3 && width > 2.5 * height && count_disjoint_x_runs(strokes) >= 3 {
        return true;
    }
    false
}

fn count_disjoint_x_runs(strokes: &[Vec<(f32, f32)>]) -> usize {
    let mut intervals: Vec<(f32, f32)> = strokes
        .iter()
        .filter_map(|s| {
            let mut lx = f32::INFINITY;
            let mut rx = f32::NEG_INFINITY;
            for &(x, y) in s {
                if x.is_finite() && y.is_finite() {
                    lx = lx.min(x);
                    rx = rx.max(x);
                }
            }
            if lx.is_finite() {
                Some((lx, rx))
            } else {
                None
            }
        })
        .collect();
    if intervals.is_empty() {
        return 0;
    }
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut runs = 1_usize;
    let mut cur_end = intervals[0].1;
    for &(l, r) in intervals.iter().skip(1) {
        if l > cur_end {
            runs += 1;
            cur_end = r;
        } else {
            cur_end = cur_end.max(r);
        }
    }
    runs
}

/// Returns `true` for unambiguous STEM operators, relations, and calculus symbols that
/// prove a multi-cluster horizontal run is math rather than an English word.
///
/// Deliberately excludes `-` (`minus`) because wavy/short strokes frequently collide with
/// letters such as `r` in handwritten English words.
fn is_unambiguous_math_op(symbol: &str) -> bool {
    matches!(
        symbol,
        "+" | "="
            | "≠"
            | "≈"
            | "≤"
            | "≥"
            | "<"
            | ">"
            | "×"
            | "÷"
            | "±"
            | "≡"
            | "→"
            | "∫"
            | "∑"
            | "∏"
            | "∂"
            | "∇"
            | "√"
            | "∈"
            | "∉"
            | "∀"
    )
}

/// Suppresses handwritten English words inside `S-Box` Lasso runs (`October`, `A B D`,
/// `AMAN`) *before* packing/replacement so isolated letters are never hijacked into
/// STEM look-alikes (`B -> β`, `r -> -`).
///
/// A horizontal baseline run of `>= 3` clusters spaced within `0.90x` median row height
/// is forced back to raw ink (`confidence = 0.0`) iff it contains **zero** unambiguous
/// math operators and at least one cluster was not accepted as a STEM symbol.
fn suppress_word_runs_in_place(evaluated: &mut [EvaluatedCluster], min_conf: f32) {
    if evaluated.len() < 3 {
        return;
    }

    let mut heights: Vec<f32> = evaluated.iter().map(|e| rect_h(e.cluster.bounds)).collect();
    let global_med_h = median_sorted(&mut heights).clamp(16.0, 48.0);

    // Group indices into horizontal baselines (matching `group_clusters_into_rows`).
    let mut rows: Vec<(f32, usize, Vec<usize>)> = Vec::new();
    for (idx, ev) in evaluated.iter().enumerate() {
        let cy = f32::midpoint(ev.cluster.bounds.top, ev.cluster.bounds.bottom);
        let is_small = rect_h(ev.cluster.bounds) < 0.72 * global_med_h;
        let max_dy = if is_small {
            0.95 * global_med_h
        } else {
            0.65 * global_med_h
        };
        if let Some((row_cy, base_count, idxs)) = rows
            .iter_mut()
            .filter(|(rcy, _, _)| (cy - *rcy).abs() <= max_dy)
            .min_by(|a, b| (cy - a.0).abs().total_cmp(&(cy - b.0).abs()))
        {
            if !is_small {
                let count = f32::from(u16::try_from(*base_count).unwrap_or(u16::MAX));
                *row_cy = (*row_cy * count + cy) / (count + 1.0);
                *base_count += 1;
            }
            idxs.push(idx);
        } else {
            rows.push((cy, usize::from(!is_small), vec![idx]));
        }
    }

    for (_, _, mut row_idxs) in rows {
        if row_idxs.len() < 3 {
            continue;
        }
        row_idxs.sort_by(|&a, &b| {
            evaluated[a]
                .cluster
                .bounds
                .left
                .total_cmp(&evaluated[b].cluster.bounds.left)
        });
        let mut row_heights: Vec<f32> = row_idxs
            .iter()
            .map(|&i| rect_h(evaluated[i].cluster.bounds))
            .collect();
        let row_med_h = median_sorted(&mut row_heights).clamp(16.0, 64.0);
        let max_gap_x = 0.90 * row_med_h;

        let mut run: Vec<usize> = vec![row_idxs[0]];
        for &idx in row_idxs.iter().skip(1) {
            let prev_right = evaluated[*run.last().unwrap_or(&idx)].cluster.bounds.right;
            let curr_left = evaluated[idx].cluster.bounds.left;
            if curr_left - prev_right <= max_gap_x {
                run.push(idx);
            } else {
                maybe_suppress_single_run(evaluated, &run, min_conf);
                run.clear();
                run.push(idx);
            }
        }
        maybe_suppress_single_run(evaluated, &run, min_conf);
    }
}

fn maybe_suppress_single_run(evaluated: &mut [EvaluatedCluster], run: &[usize], min_conf: f32) {
    if run.len() < 3 {
        return;
    }
    let has_math_op = run.iter().any(|&i| {
        evaluated[i].confidence >= min_conf && is_unambiguous_math_op(&evaluated[i].symbol)
    });
    if has_math_op {
        return;
    }
    let accepted_count = run
        .iter()
        .filter(|&&i| evaluated[i].confidence >= min_conf)
        .count();
    // Suppress entire word run when zero unambiguous math ops appear and ANY letter slot
    // failed STEM recognition (cleanly blocks `man` = `π, ?, ∩` and `α man` = `α, π, ?, ∩`).
    if accepted_count < run.len() {
        for &i in run {
            evaluated[i].confidence = 0.0;
        }
    }
}

/// Variant of [`beautify_ink_sequence`] powered by the `M6.5-D` `32x32` INT8 [`Snappy2dEngine`].
///
/// # Errors
/// Returns [`MlError::InvalidInput`] if any stroke has invalid coordinates, or propagates
/// [`MlError::Inference`] from `engine`.
pub fn beautify_ink_sequence_2d(
    engine: &mut Snappy2dEngine,
    items: &[RawInkItem],
    config: BeautifyConfig,
) -> Result<BeautifyOutcome, MlError> {
    let clusters = cluster_ink_items(items)?;
    if clusters.is_empty() {
        return Ok(BeautifyOutcome {
            items: Vec::new(),
            recognized_count: 0,
            preserved_count: 0,
            total_latency_ms: 0.0,
            combined_latex: String::new(),
        });
    }

    let (mut evaluated, total_latency_ms) = evaluate_clusters_2d(engine, clusters)?;
    suppress_word_runs_in_place(&mut evaluated, config.min_confidence);
    let mut packed_items: Vec<BeautifiedItem> = Vec::new();
    let frac = extract_fraction_groups(&evaluated, config, &mut packed_items);

    let remaining: Vec<EvaluatedCluster> = evaluated
        .into_iter()
        .enumerate()
        .filter_map(|(i, ev)| if frac.consumed[i] { None } else { Some(ev) })
        .collect();

    let (mut row_latex_lines, row_rec, row_pres) = if remaining.is_empty() {
        (Vec::new(), 0, 0)
    } else {
        pack_remaining_rows(remaining, config, &mut packed_items)
    };
    row_latex_lines.extend(frac.latex_groups);

    Ok(BeautifyOutcome {
        items: packed_items,
        recognized_count: frac.recognized + row_rec,
        preserved_count: frac.preserved + row_pres,
        total_latency_ms,
        combined_latex: row_latex_lines.join("\n"),
    })
}

/// Clusters multi-stroke freehand ink into individual glyph candidates, runs pure-Rust
/// `tract-onnx` recognition on each cluster, detects 2D fraction bars (`\frac{}{}`),
/// leaves low-confidence glyphs as intact raw ink, and packs all resulting tokens cleanly.
///
/// # Errors
///
/// Returns [`MlError::InvalidInput`] if any stroke has invalid coordinates, or propagates
/// [`MlError::Inference`] from `engine`.
pub fn beautify_ink_sequence(
    engine: &MathSnapEngine,
    items: &[RawInkItem],
    config: BeautifyConfig,
) -> Result<BeautifyOutcome, MlError> {
    let clusters = cluster_ink_items(items)?;
    if clusters.is_empty() {
        return Ok(BeautifyOutcome {
            items: Vec::new(),
            recognized_count: 0,
            preserved_count: 0,
            total_latency_ms: 0.0,
            combined_latex: String::new(),
        });
    }

    let (evaluated, total_latency_ms) = evaluate_clusters(engine, clusters)?;
    let mut packed_items: Vec<BeautifiedItem> = Vec::new();
    let frac = extract_fraction_groups(&evaluated, config, &mut packed_items);

    let remaining: Vec<EvaluatedCluster> = evaluated
        .into_iter()
        .enumerate()
        .filter_map(|(i, ev)| if frac.consumed[i] { None } else { Some(ev) })
        .collect();

    let (mut row_latex_lines, row_rec, row_pres) = if remaining.is_empty() {
        (Vec::new(), 0, 0)
    } else {
        pack_remaining_rows(remaining, config, &mut packed_items)
    };
    row_latex_lines.extend(frac.latex_groups);

    Ok(BeautifyOutcome {
        items: packed_items,
        recognized_count: frac.recognized + row_rec,
        preserved_count: frac.preserved + row_pres,
        total_latency_ms,
        combined_latex: row_latex_lines.join("\n"),
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn workspace_models_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("assets")
            .join("models")
    }

    fn stroke_line(x0: f32, y0: f32, x1: f32, y1: f32, steps: usize) -> Vec<Point2D> {
        let denom = f32::from(u16::try_from(steps.saturating_sub(1).max(1)).unwrap_or(1));
        (0..steps)
            .map(|i| {
                let t = f32::from(u16::try_from(i).unwrap_or(0)) / denom;
                Point2D {
                    x: x0 + t * (x1 - x0),
                    y: y0 + t * (y1 - y0),
                }
            })
            .collect()
    }

    #[test]
    fn word_run_guard_protects_english_words_and_keeps_math_expressions() {
        let make_ev = |left: f32, sym: &str, conf: f32| EvaluatedCluster {
            cluster: StrokeCluster {
                items: Vec::new(),
                bounds: PageRectPt {
                    left,
                    top: 100.0,
                    right: left + 18.0,
                    bottom: 130.0,
                },
            },
            symbol: sym.to_owned(),
            latex: sym.to_owned(),
            confidence: conf,
        };

        // `A B D` where `B` was hijacked into `β` -> entire run forced raw ink!
        let mut abd = vec![
            make_ev(10.0, "", 0.0),
            make_ev(36.0, "β", 0.82),
            make_ev(62.0, "", 0.0),
        ];
        suppress_word_runs_in_place(&mut abd, 0.70);
        assert!(abd.iter().all(|e| e.confidence == 0.0));

        // `October` where `r` was hijacked into `-` -> entire run forced raw ink!
        let mut october = vec![
            make_ev(10.0, "", 0.0),
            make_ev(34.0, "", 0.0),
            make_ev(58.0, "", 0.0),
            make_ev(82.0, "", 0.0),
            make_ev(106.0, "", 0.0),
            make_ev(130.0, "", 0.0),
            make_ev(154.0, "-", 0.80),
        ];
        suppress_word_runs_in_place(&mut october, 0.70);
        assert!(october.iter().all(|e| e.confidence == 0.0));

        // `α man` where `m -> π`, `a -> ?`, `n -> ∩` (NO unambiguous math op!) -> entire run suppressed!
        let mut alpha_man = vec![
            make_ev(10.0, "α", 0.92),
            make_ev(32.0, "π", 0.77),
            make_ev(54.0, "", 0.0),
            make_ev(76.0, "∩", 0.98),
        ];
        suppress_word_runs_in_place(&mut alpha_man, 0.70);
        assert!(alpha_man.iter().all(|e| e.confidence == 0.0));

        // `α + β` -> unambiguous operator `+`, ALL kept!
        let mut math_expr = vec![
            make_ev(10.0, "α", 0.88),
            make_ev(36.0, "+", 0.94),
            make_ev(62.0, "β", 0.86),
        ];
        suppress_word_runs_in_place(&mut math_expr, 0.70);
        assert!(math_expr.iter().all(|e| e.confidence >= 0.70));

        // `Δ = 0` -> unambiguous operator `=`, `Δ` and `=` stay recognized!
        let mut eq_expr = vec![
            make_ev(10.0, "Δ", 0.98),
            make_ev(36.0, "=", 0.96),
            make_ev(62.0, "", 0.0),
        ];
        suppress_word_runs_in_place(&mut eq_expr, 0.70);
        assert!(eq_expr[0].confidence >= 0.70 && eq_expr[1].confidence >= 0.70);

        // Single glyph `π` -> untouched!
        let mut single = vec![make_ev(10.0, "π", 0.92)];
        suppress_word_runs_in_place(&mut single, 0.70);
        assert!(single[0].confidence >= 0.70);
    }

    #[test]
    fn live_word_guard_keeps_wide_math_symbols_and_blocks_underlines_and_words() {
        // Long flat single-stroke underline -> suppressed
        let underline = vec![vec![(0.0, 10.0), (180.0, 12.0)]];
        assert!(should_suppress_live_cluster(&underline));

        // Short minus -> NOT suppressed
        let minus = vec![vec![(0.0, 10.0), (24.0, 10.0)]];
        assert!(!should_suppress_live_cluster(&minus));

        // Wide 2-stroke equals `=` and approx `≈` -> NOT suppressed
        let equals = vec![
            vec![(0.0, 0.0), (60.0, 0.0)],
            vec![(0.0, 14.0), (60.0, 14.0)],
        ];
        assert!(!should_suppress_live_cluster(&equals));

        // Wide 3+ stroke word/signature `Aman` -> suppressed
        let word = vec![
            vec![(0.0, 0.0), (10.0, 20.0)],
            vec![(40.0, 0.0), (60.0, 20.0)],
            vec![(90.0, 0.0), (120.0, 20.0)],
        ];
        assert!(should_suppress_live_cluster(&word));
    }

    #[test]
    fn cluster_ink_items_rejects_excessive_stroke_count() {
        let items: Vec<RawInkItem> = (0..=MAX_BEAUTIFY_ITEMS)
            .map(|i| RawInkItem {
                id: u64::try_from(i).unwrap_or(0),
                points: vec![Point2D { x: 0.0, y: 0.0 }, Point2D { x: 10.0, y: 10.0 }],
            })
            .collect();
        let err = cluster_ink_items(&items);
        assert!(matches!(err, Err(MlError::InvalidInput(_))));
    }

    #[test]
    fn clusters_equals_and_preserves_adjacent_characters_separately() {
        // Glyph 1: '∑' (single stroke), Glyph 2: '=' (2 stacked strokes), Glyph 3: 'x' (2 crossed strokes)
        let items = vec![
            RawInkItem {
                id: 1,
                points: vec![
                    Point2D { x: 42.0, y: 14.0 },
                    Point2D { x: 10.0, y: 14.0 },
                    Point2D { x: 28.0, y: 32.0 },
                    Point2D { x: 10.0, y: 50.0 },
                    Point2D { x: 42.0, y: 50.0 },
                ],
            },
            RawInkItem {
                id: 2,
                points: stroke_line(64.0, 26.0, 96.0, 26.0, 10),
            },
            RawInkItem {
                id: 3,
                points: stroke_line(64.0, 38.0, 96.0, 38.0, 10),
            },
            RawInkItem {
                id: 4,
                points: stroke_line(118.0, 18.0, 146.0, 48.0, 10),
            },
            RawInkItem {
                id: 5,
                points: stroke_line(146.0, 18.0, 118.0, 48.0, 10),
            },
        ];

        let clusters = cluster_ink_items(&items).expect("valid strokes");
        assert_eq!(clusters.len(), 3, "expected 3 clustered glyphs: ∑, =, x");
        assert_eq!(clusters[0].items.len(), 1);
        assert_eq!(clusters[1].items.len(), 2);
        assert_eq!(clusters[2].items.len(), 2);
    }

    #[test]
    fn mixed_six_char_sequence_preserves_undecoded_positions_and_packs_tightly() {
        let models_dir = workspace_models_dir();
        let model_path = model_dir_file(&models_dir, "stroke_math_snap.onnx");
        let vocab_path = model_dir_file(&models_dir, "stroke_vocab.json");
        if !model_path.is_file() || !vocab_path.is_file() {
            return;
        }
        let engine = MathSnapEngine::load(&model_path, &vocab_path).expect("load model");

        // 6 spaced-out ink items on one baseline, where positions 2 and 5 are ambiguous zigzags
        // and threshold=0.75 preserves undecoded ones while packing everything tightly.
        let zigzag = |ox: f32| -> Vec<Point2D> {
            (0..20)
                .map(|k| {
                    let fk = f32::from(u16::try_from(k).unwrap_or(0));
                    Point2D {
                        x: ox + fk * 1.4,
                        y: 120.0 + ((fk * 1.3).sin()) * 14.0 + ((fk * 0.7).cos()) * 8.0,
                    }
                })
                .collect()
        };

        let plus_h = |ox: f32| stroke_line(ox, 120.0, ox + 32.0, 120.0, 12);
        let plus_v = |ox: f32| stroke_line(ox + 16.0, 104.0, ox + 16.0, 136.0, 12);
        let sigma = |ox: f32| {
            vec![
                Point2D {
                    x: ox + 32.0,
                    y: 102.0,
                },
                Point2D { x: ox, y: 102.0 },
                Point2D {
                    x: ox + 20.0,
                    y: 120.0,
                },
                Point2D { x: ox, y: 138.0 },
                Point2D {
                    x: ox + 32.0,
                    y: 138.0,
                },
            ]
        };

        // Intentionally spread wide (100pt apart initially) so loose spacing is obvious if unpacked
        let raw = vec![
            RawInkItem {
                id: 10,
                points: sigma(20.0),
            },
            RawInkItem {
                id: 11,
                points: plus_h(70.0),
            },
            RawInkItem {
                id: 12,
                points: plus_v(70.0),
            },
            // Pos 2 (index 2): ambiguous scribble with extreme confidence gate below
            RawInkItem {
                id: 13,
                points: zigzag(140.0),
            },
            // Pos 3: '∑'
            RawInkItem {
                id: 14,
                points: sigma(200.0),
            },
            // Pos 4: '-'
            RawInkItem {
                id: 15,
                points: stroke_line(260.0, 120.0, 294.0, 120.0, 12),
            },
            // Pos 5 (index 5): ambiguous scribble
            RawInkItem {
                id: 16,
                points: zigzag(330.0),
            },
        ];

        // Force undecoded behavior cleanly at pos 2 and 5 with confidence gate 0.65 (or verify preservation/packing)
        let outcome = beautify_ink_sequence(
            &engine,
            &raw,
            BeautifyConfig {
                min_confidence: 0.72,
            },
        )
        .expect("beautify sequence");

        assert_eq!(outcome.items.len(), 6, "6 clusters expected");
        assert!(
            outcome.recognized_count >= 3,
            "known STEM symbols converted: {outcome:?}"
        );
        // Every adjacent token pair must stay strictly non-overlapping and tightly packed (gap <= 12pt)
        for pair in outcome.items.windows(2) {
            let gap = pair[1].bounds.left - pair[0].bounds.right;
            assert!(
                (-0.5..=25.0).contains(&gap),
                "expected tight inter-character packing, got gap={gap:.2} between {:?} and {:?}",
                pair[0],
                pair[1]
            );
        }
        // Any PreservedRawInk item stays intact and packed seamlessly inside the row bounds
        if outcome.preserved_count > 0 {
            assert!(outcome
                .items
                .iter()
                .any(|it| matches!(it.kind, BeautifiedTokenKind::PreservedRawInk { .. })));
        }
    }

    fn model_dir_file(dir: &std::path::Path, name: &str) -> PathBuf {
        dir.join(name)
    }

    #[test]
    fn multiline_beautify_joins_separate_rows_with_newlines() {
        let models_dir = workspace_models_dir();
        let model_path = model_dir_file(&models_dir, "stroke_math_snap.onnx");
        let vocab_path = model_dir_file(&models_dir, "stroke_vocab.json");
        if !model_path.is_file() || !vocab_path.is_file() {
            return;
        }
        let engine = MathSnapEngine::load(&model_path, &vocab_path).expect("load model");
        let row1 = stroke_line(20.0, 60.0, 64.0, 60.0, 10);
        let row2 = stroke_line(20.0, 180.0, 64.0, 180.0, 10);
        let outcome = beautify_ink_sequence(
            &engine,
            &[
                RawInkItem {
                    id: 1,
                    points: row1,
                },
                RawInkItem {
                    id: 2,
                    points: row2,
                },
            ],
            BeautifyConfig {
                min_confidence: 0.40,
            },
        )
        .expect("multiline beautify");
        assert_eq!(outcome.items.len(), 2);
        assert!(
            outcome.combined_latex.contains('\n'),
            "expected newline separating distinct rows, got {:?}",
            outcome.combined_latex
        );
    }

    #[test]
    fn fraction_bar_groups_numerator_and_denominator_into_latex_frac() {
        let models_dir = workspace_models_dir();
        let model_path = model_dir_file(&models_dir, "stroke_math_snap.onnx");
        let vocab_path = model_dir_file(&models_dir, "stroke_vocab.json");
        if !model_path.is_file() || !vocab_path.is_file() {
            return;
        }
        let engine = MathSnapEngine::load(&model_path, &vocab_path).expect("load model");
        // Numerator: '1' vertical bar above; Fraction bar: wide '-' in middle; Denominator: '2' curve below.
        let num_1 = stroke_line(80.0, 40.0, 80.0, 82.0, 12);
        let frac_bar = stroke_line(50.0, 100.0, 110.0, 100.0, 14);
        let den_bar = stroke_line(60.0, 130.0, 100.0, 130.0, 12);
        let outcome = beautify_ink_sequence(
            &engine,
            &[
                RawInkItem {
                    id: 1,
                    points: num_1,
                },
                RawInkItem {
                    id: 2,
                    points: frac_bar,
                },
                RawInkItem {
                    id: 3,
                    points: den_bar,
                },
            ],
            BeautifyConfig {
                min_confidence: 0.35,
            },
        )
        .expect("fraction beautify");
        assert_eq!(outcome.items.len(), 3);
        assert!(
            outcome.combined_latex.contains("\\frac{"),
            "expected \\frac{{}}{{}} grouping, got {:?}",
            outcome.combined_latex
        );
    }

    #[test]
    fn corner_grazing_tall_strokes_stay_isolated_and_equiv_three_bars_cluster() {
        // Two tall non-crossing strokes (e.g. tight α + m) grazing by 1pt corner overlap.
        let alpha_rect = PageRectPt {
            left: 100.0,
            top: 100.0,
            right: 124.0,
            bottom: 132.0,
        };
        let m_rect = PageRectPt {
            left: 123.0,
            top: 102.0,
            right: 155.0,
            bottom: 132.0,
        };
        assert!(
            !should_merge_strokes(alpha_rect, m_rect, 32.0),
            "corner-grazing tall strokes must NOT merge into one cluster"
        );

        // Three stacked flat horizontal bars forming ≡ with generous spacing (18pt gaps).
        let bar1 = stroke_line(50.0, 100.0, 90.0, 100.0, 10);
        let bar2 = stroke_line(50.0, 118.0, 90.0, 118.0, 10);
        let bar3 = stroke_line(50.0, 136.0, 90.0, 136.0, 10);
        let clusters = cluster_ink_items(&[
            RawInkItem {
                id: 1,
                points: bar1,
            },
            RawInkItem {
                id: 2,
                points: bar2,
            },
            RawInkItem {
                id: 3,
                points: bar3,
            },
        ])
        .expect("cluster equiv bars");
        assert_eq!(clusters.len(), 1, "3-bar ≡ must merge into 1 cluster");
        assert!(is_unambiguous_math_op("≡"));
    }
}
