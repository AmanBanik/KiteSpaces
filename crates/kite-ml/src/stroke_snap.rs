//! Pure-Rust `tract-onnx` online-stroke recognizer for STEM & math scribble snapping.

use std::fs;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use kite_core_types::Point2D;
use serde::Deserialize;
use tracing::debug;
use tract_onnx::prelude::tract_ndarray::Array3;
use tract_onnx::prelude::{
    tvec, Datum, Framework, InferenceFact, InferenceModelExt, IntoRunnable, IntoTensor,
    RunnableModel, Tensor, TypedFact, TypedOp,
};

use crate::MlError;

/// Fixed sequence length expected by `stroke_math_snap.onnx`.
pub const SEQUENCE_LEN: usize = 64;

/// Fixed feature channel count (`[dx, dy, pen_down, pen_up]`).
pub const NUM_CHANNELS: usize = 4;

/// Maximum permitted model payload size (`10 MB`) for low-RAM online stroke recognition.
pub const MAX_STROKE_MODEL_BYTES: usize = 10 * 1024 * 1024;

type RunnableStrokePlan = Arc<RunnableModel<TypedFact, Box<dyn TypedOp>>>;

/// Single 2D online-ink sample in page/canvas coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrokeSample {
    /// Horizontal position in canvas/page coordinates.
    pub x: f32,
    /// Vertical position in canvas/page coordinates.
    pub y: f32,
    /// `true` while stylus nib/pointer is touching the page, `false` on lift.
    pub pen_down: bool,
}

impl StrokeSample {
    /// Constructs a pen-down [`StrokeSample`] at `(x, y)`.
    pub fn down(x: f32, y: f32) -> Self {
        Self {
            x,
            y,
            pen_down: true,
        }
    }

    /// Constructs a pen-up (release) [`StrokeSample`] at `(x, y)`.
    pub fn up(x: f32, y: f32) -> Self {
        Self {
            x,
            y,
            pen_down: false,
        }
    }

    /// Constructs a pen-down [`StrokeSample`] from a [`Point2D`].
    pub fn from_point(pt: Point2D) -> Self {
        Self {
            x: pt.x,
            y: pt.y,
            pen_down: true,
        }
    }
}

/// Metadata for a single class index in `stroke_vocab.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct StrokeVocabEntry {
    /// Unicode display symbol (e.g., `"∑"`, `"∫"`, `"+"`).
    pub symbol: String,
    /// Optional LaTeX representation (e.g., `r"\sum"`).
    pub latex: String,
    /// Semantic category (e.g., `"calculus"`, `"operator"`).
    pub category: String,
}

#[derive(Debug, Deserialize)]
struct VocabFile {
    sequence_len: usize,
    channels: Vec<String>,
    symbols: Vec<StrokeVocabEntry>,
}

/// Ranked candidate produced by [`MathSnapEngine::recognize`].
#[derive(Debug, Clone, PartialEq)]
pub struct SnapCandidate {
    /// Matched Unicode symbol.
    pub symbol: String,
    /// Matched LaTeX command or literal.
    pub latex: String,
    /// Symbol category.
    pub category: String,
    /// Softmax probability in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Output of snapping handwritten strokes into a clean STEM symbol or glyph.
#[derive(Debug, Clone, PartialEq)]
pub struct MathSnapResult {
    /// Top-1 matched Unicode symbol.
    pub symbol: String,
    /// Top-1 LaTeX command or literal.
    pub latex: String,
    /// Top-1 softmax probability in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Inference duration in milliseconds.
    pub latency_ms: f32,
    /// Top-k ranked candidates (best first).
    pub top_k: Vec<SnapCandidate>,
}

fn resample_polyline(pts: &[(f64, f64)], n_samples: usize) -> Vec<(f64, f64)> {
    let target_len = n_samples.max(1);
    if pts.is_empty() {
        return Vec::new();
    }
    if pts.len() == 1 || target_len == 1 {
        return vec![pts[0]; target_len];
    }

    let mut cum = Vec::with_capacity(pts.len());
    cum.push(0.0_f64);
    let mut total = 0.0_f64;
    for pair in pts.windows(2) {
        let seg = (pair[1].0 - pair[0].0).hypot(pair[1].1 - pair[0].1);
        total += seg;
        cum.push(total);
    }

    if total < 1e-6 {
        return vec![pts[0]; target_len];
    }

    let mut out = Vec::with_capacity(target_len);
    let denom = f64::from(u32::try_from(target_len - 1).unwrap_or(u32::MAX));
    let mut seg_idx = 0_usize;

    for i in 0..target_len {
        let target = total * (f64::from(u32::try_from(i).unwrap_or(u32::MAX)) / denom);
        while seg_idx + 2 < cum.len() && cum[seg_idx + 1] < target {
            seg_idx += 1;
        }
        let d0 = cum[seg_idx];
        let d1 = cum[seg_idx + 1];
        let span = d1 - d0;
        let t = if span <= 1e-12 {
            0.0
        } else {
            ((target - d0) / span).clamp(0.0, 1.0)
        };
        let p0 = pts[seg_idx];
        let p1 = pts[seg_idx + 1];
        out.push((p0.0 + t * (p1.0 - p0.0), p0.1 + t * (p1.1 - p0.1)));
    }
    out
}

fn group_pen_strokes(points: &[StrokeSample]) -> Vec<Vec<(f64, f64)>> {
    let mut strokes: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut cur: Vec<(f64, f64)> = Vec::new();
    for sample in points {
        let pt = (f64::from(sample.x), f64::from(sample.y));
        if sample.pen_down {
            cur.push(pt);
        } else if !cur.is_empty() {
            cur.push(pt);
            strokes.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        strokes.push(cur);
    }
    if strokes.is_empty() {
        strokes.push(
            points
                .iter()
                .map(|s| (f64::from(s.x), f64::from(s.y)))
                .collect(),
        );
    }
    strokes
}

fn compute_bbox_scale(strokes: &[Vec<(f64, f64)>]) -> f64 {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for stroke in strokes {
        for &(px, py) in stroke {
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_y = min_y.min(py);
            max_y = max_y.max(py);
        }
    }
    (max_x - min_x).max(max_y - min_y).max(1e-6)
}

fn allocate_stroke_samples(strokes: &[Vec<(f64, f64)>]) -> Vec<usize> {
    let lengths: Vec<f64> = strokes
        .iter()
        .map(|s| {
            if s.len() < 2 {
                1e-3
            } else {
                let sum: f64 = s
                    .windows(2)
                    .map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1))
                    .sum();
                sum.max(1e-3)
            }
        })
        .collect();
    let total_len: f64 = lengths.iter().sum();

    let seq_len_f = f64::from(u32::try_from(SEQUENCE_LEN).unwrap_or(64));
    let mut counts: Vec<usize> = lengths
        .iter()
        .map(|len| {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "ratio is positive and bounded near SEQUENCE_LEN (64)"
            )]
            let rounded = (seq_len_f * (len / total_len)).round() as usize;
            rounded.max(2)
        })
        .collect();

    while counts.iter().sum::<usize>() > SEQUENCE_LEN {
        if let Some((idx, _)) = counts.iter().enumerate().max_by_key(|&(_, &c)| c) {
            if counts[idx] > 2 {
                counts[idx] -= 1;
                continue;
            }
        }
        for c in &mut counts {
            *c = (*c).saturating_sub(1).max(1);
        }
    }
    while counts.iter().sum::<usize>() < SEQUENCE_LEN {
        if let Some((idx, _)) = lengths
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
        {
            counts[idx] += 1;
        }
    }
    counts
}

/// Converts raw online-ink [`StrokeSample`] points into the canonical `(4, 64)` CHW tensor
/// (`[dx, dy, pen_down, pen_up]`), strictly matching `ml-lab/stroke_features.py`.
///
/// The representation is invariant to 2D translation and uniform scale.
///
/// # Errors
///
/// Returns [`MlError::InvalidInput`] if `points` contains non-finite coordinates.
pub fn normalize_online_stroke(
    points: &[StrokeSample],
) -> Result<[f32; NUM_CHANNELS * SEQUENCE_LEN], MlError> {
    let mut out = [0.0_f32; NUM_CHANNELS * SEQUENCE_LEN];
    if points.is_empty() {
        return Ok(out);
    }

    for sample in points {
        if !sample.x.is_finite() || !sample.y.is_finite() {
            return Err(MlError::InvalidInput(
                "stroke coordinates must be finite".to_owned(),
            ));
        }
    }

    let strokes = group_pen_strokes(points);
    let scale = compute_bbox_scale(&strokes);
    let counts = allocate_stroke_samples(&strokes);

    let mut resampled_xy = Vec::with_capacity(SEQUENCE_LEN);
    let mut pen_down_col = Vec::with_capacity(SEQUENCE_LEN);
    let mut pen_up_col = Vec::with_capacity(SEQUENCE_LEN);

    let num_strokes = strokes.len();
    for (stroke_idx, (stroke, count)) in strokes.iter().zip(counts.iter()).enumerate() {
        let rs = resample_polyline(stroke, *count);
        let rs_len = rs.len();
        for (j, pt) in rs.into_iter().enumerate() {
            resampled_xy.push(pt);
            let is_last_in_stroke = j + 1 == rs_len;
            let is_final = stroke_idx + 1 == num_strokes && is_last_in_stroke;
            pen_down_col.push(if is_last_in_stroke && !is_final {
                0.0_f32
            } else {
                1.0_f32
            });
            pen_up_col.push(if is_last_in_stroke { 1.0_f32 } else { 0.0_f32 });
        }
    }

    let limit = resampled_xy.len().min(SEQUENCE_LEN);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "normalized deltas and pen flags fit cleanly in f32"
    )]
    for i in 0..limit {
        if i > 0 {
            let dx = ((resampled_xy[i].0 - resampled_xy[i - 1].0) / scale) as f32;
            let dy = ((resampled_xy[i].1 - resampled_xy[i - 1].1) / scale) as f32;
            out[i] = dx;
            out[SEQUENCE_LEN + i] = dy;
        }
        out[2 * SEQUENCE_LEN + i] = pen_down_col[i];
        out[3 * SEQUENCE_LEN + i] = pen_up_col[i];
    }

    Ok(out)
}

/// Pure-Rust quantized ONNX online-stroke math & symbol recognizer backed by `tract-onnx`.
#[derive(Debug)]
pub struct MathSnapEngine {
    plan: RunnableStrokePlan,
    vocab: Vec<StrokeVocabEntry>,
}

impl MathSnapEngine {
    /// Loads `stroke_math_snap.onnx` and `stroke_vocab.json` from disk.
    ///
    /// # Errors
    ///
    /// Returns [`MlError::ModelNotFound`] if either path is missing or exceeds
    /// [`MAX_STROKE_MODEL_BYTES`], or [`MlError::Inference`] if model/vocab parsing fails.
    pub fn load(model_path: &Path, vocab_path: &Path) -> Result<Self, MlError> {
        if !model_path.is_file() {
            return Err(MlError::ModelNotFound(format!(
                "stroke ONNX model not found at {}",
                model_path.display()
            )));
        }
        if !vocab_path.is_file() {
            return Err(MlError::ModelNotFound(format!(
                "stroke vocabulary JSON not found at {}",
                vocab_path.display()
            )));
        }

        let onnx_bytes = fs::read(model_path)
            .map_err(|err| MlError::Inference(format!("failed reading stroke model: {err}")))?;
        let vocab_json = fs::read_to_string(vocab_path)
            .map_err(|err| MlError::Inference(format!("failed reading stroke vocab: {err}")))?;

        Self::from_bytes(&onnx_bytes, &vocab_json)
    }

    /// Compiles an in-memory quantized ONNX stroke model and JSON vocabulary via `tract-onnx`.
    ///
    /// # Errors
    ///
    /// Returns [`MlError::ModelNotFound`] if payload exceeds [`MAX_STROKE_MODEL_BYTES`],
    /// or [`MlError::Inference`] if ONNX optimization or vocabulary validation fails.
    pub fn from_bytes(onnx_bytes: &[u8], vocab_json: &str) -> Result<Self, MlError> {
        if onnx_bytes.is_empty() || onnx_bytes.len() > MAX_STROKE_MODEL_BYTES {
            return Err(MlError::ModelNotFound(format!(
                "stroke ONNX payload size {} outside (0, {MAX_STROKE_MODEL_BYTES}]",
                onnx_bytes.len()
            )));
        }

        let vocab_file: VocabFile = serde_json::from_str(vocab_json)
            .map_err(|err| MlError::Inference(format!("invalid stroke_vocab.json: {err}")))?;
        if vocab_file.sequence_len != SEQUENCE_LEN || vocab_file.channels.len() != NUM_CHANNELS {
            return Err(MlError::Inference(format!(
                "vocab tensor mismatch: expected ({NUM_CHANNELS}, {SEQUENCE_LEN}), got ({}, {})",
                vocab_file.channels.len(),
                vocab_file.sequence_len
            )));
        }
        if vocab_file.symbols.is_empty() {
            return Err(MlError::Inference(
                "stroke vocabulary contains zero symbols".to_owned(),
            ));
        }

        let mut cursor = Cursor::new(onnx_bytes);
        let model = tract_onnx::onnx()
            .model_for_read(&mut cursor)
            .map_err(|err| MlError::Inference(format!("tract failed to parse ONNX: {err}")))?
            .with_input_fact(
                0,
                InferenceFact::dt_shape(f32::datum_type(), tvec!(1, NUM_CHANNELS, SEQUENCE_LEN)),
            )
            .map_err(|err| MlError::Inference(format!("failed setting ONNX input shape: {err}")))?
            .into_optimized()
            .map_err(|err| MlError::Inference(format!("tract optimization failed: {err}")))?
            .into_runnable()
            .map_err(|err| {
                MlError::Inference(format!("tract runnable compilation failed: {err}"))
            })?;

        Ok(Self {
            plan: model,
            vocab: vocab_file.symbols,
        })
    }

    /// Returns the number of recognizable classes in the loaded vocabulary.
    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    /// Recognizes a handwritten stroke sequence and returns the top-1 prediction plus
    /// up to `top_k` softmax-ranked alternatives.
    ///
    /// # Errors
    ///
    /// Returns [`MlError::InvalidInput`] for empty or non-finite strokes, or
    /// [`MlError::Inference`] if `tract-onnx` execution fails.
    pub fn recognize(
        &self,
        points: &[StrokeSample],
        top_k: usize,
    ) -> Result<MathSnapResult, MlError> {
        if points.is_empty() {
            return Err(MlError::InvalidInput(
                "cannot recognize empty stroke sequence".to_owned(),
            ));
        }

        let features = normalize_online_stroke(points)?;
        let tensor_arr = Array3::from_shape_vec((1, NUM_CHANNELS, SEQUENCE_LEN), features.to_vec())
            .map_err(|err| MlError::Inference(format!("failed creating input ndarray: {err}")))?;
        let input_tensor: Tensor = tensor_arr.into_tensor();

        let started = Instant::now();
        let outputs = self
            .plan
            .run(tvec!(input_tensor.into()))
            .map_err(|err| MlError::Inference(format!("tract execution failed: {err}")))?;
        let latency_ms = started.elapsed().as_secs_f32() * 1000.0;

        let logits_view = outputs
            .first()
            .ok_or_else(|| MlError::Inference("model returned zero outputs".to_owned()))?
            .to_plain_array_view::<f32>()
            .map_err(|err| MlError::Inference(format!("unexpected output dtype: {err}")))?;
        let logits: Vec<f32> = logits_view.iter().copied().collect();
        if logits.len() != self.vocab.len() {
            return Err(MlError::Inference(format!(
                "logit count {} does not match vocab length {}",
                logits.len(),
                self.vocab.len()
            )));
        }

        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - max_logit).exp()).collect();
        let exp_sum: f32 = exps.iter().sum::<f32>().max(1e-12);

        let mut ranked: Vec<(usize, f32)> = exps
            .into_iter()
            .enumerate()
            .map(|(i, e)| (i, e / exp_sum))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let k = top_k.max(1).min(ranked.len());
        let candidates: Vec<SnapCandidate> = ranked[..k]
            .iter()
            .map(|&(idx, conf)| {
                let entry = &self.vocab[idx];
                SnapCandidate {
                    symbol: entry.symbol.clone(),
                    latex: entry.latex.clone(),
                    category: entry.category.clone(),
                    confidence: conf,
                }
            })
            .collect();

        let best = candidates
            .first()
            .ok_or_else(|| MlError::Inference("no ranked candidate available".to_owned()))?;
        debug!(
            symbol = %best.symbol,
            confidence = best.confidence,
            latency_ms,
            "recognized handwritten math stroke"
        );

        Ok(MathSnapResult {
            symbol: best.symbol.clone(),
            latex: best.latex.clone(),
            confidence: best.confidence,
            latency_ms,
            top_k: candidates,
        })
    }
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

    #[test]
    fn stroke_normalization_is_translation_and_scale_invariant() {
        let a: Vec<StrokeSample> = (0_u8..16)
            .map(|i| {
                let fi = f32::from(i);
                let ym = f32::from(i % 3);
                StrokeSample::down(10.0 + fi * 2.0, 20.0 + ym)
            })
            .collect();
        let b: Vec<StrokeSample> = (0_u8..16)
            .map(|i| {
                let fi = f32::from(i);
                let ym = f32::from(i % 3);
                StrokeSample::down(1000.0 + (fi * 2.0) * 5.0, -400.0 + ym * 5.0)
            })
            .collect();

        let fa = match normalize_online_stroke(&a) {
            Ok(v) => v,
            Err(err) => panic!("normalize a failed: {err}"),
        };
        let fb = match normalize_online_stroke(&b) {
            Ok(v) => v,
            Err(err) => panic!("normalize b failed: {err}"),
        };

        for (lhs, rhs) in fa.iter().zip(fb.iter()) {
            assert!(
                (lhs - rhs).abs() <= 1e-5,
                "translation/scale mismatch: {lhs} vs {rhs}"
            );
        }
    }

    #[test]
    fn multistroke_pen_up_distinguishes_equals_from_minus() {
        let minus = [StrokeSample::down(0.1, 0.5), StrokeSample::up(0.9, 0.5)];
        let equals = [
            StrokeSample::down(0.1, 0.35),
            StrokeSample::up(0.9, 0.35),
            StrokeSample::down(0.1, 0.65),
            StrokeSample::up(0.9, 0.65),
        ];

        let f_minus = match normalize_online_stroke(&minus) {
            Ok(v) => v,
            Err(err) => panic!("minus norm failed: {err}"),
        };
        let f_equals = match normalize_online_stroke(&equals) {
            Ok(v) => v,
            Err(err) => panic!("equals norm failed: {err}"),
        };

        let pen_up_sum_minus: f32 = f_minus[3 * SEQUENCE_LEN..4 * SEQUENCE_LEN].iter().sum();
        let pen_up_sum_equals: f32 = f_equals[3 * SEQUENCE_LEN..4 * SEQUENCE_LEN].iter().sum();

        assert!((pen_up_sum_minus - 1.0).abs() <= 1e-5);
        assert!((pen_up_sum_equals - 2.0).abs() <= 1e-5);
        assert!(
            f_minus[0].abs() < 1e-5 && f_minus[1] > 0.0,
            "release endpoint must preserve positive horizontal delta for minus"
        );
    }

    #[test]
    fn tract_onnx_recognizes_quantized_stem_strokes_under_10ms() {
        let models_dir = workspace_models_dir();
        let model_path = models_dir.join("stroke_math_snap.onnx");
        let vocab_path = models_dir.join("stroke_vocab.json");
        if !model_path.is_file() || !vocab_path.is_file() {
            // Optional skip when gitignored local weights haven't been exported yet.
            return;
        }

        let engine = match MathSnapEngine::load(&model_path, &vocab_path) {
            Ok(e) => e,
            Err(err) => panic!("failed loading quantized stroke model via tract-onnx: {err}"),
        };
        assert!(engine.vocab_len() >= 90);

        // Synthetic '+' two-stroke crosshair: horizontal + vertical
        let mut plus_stroke = Vec::new();
        for i in 0_u8..16 {
            let t = f32::from(i) / 15.0;
            plus_stroke.push(if i < 15 {
                StrokeSample::down(15.0 + t * 70.0, 50.0)
            } else {
                StrokeSample::up(15.0 + t * 70.0, 50.0)
            });
        }
        for i in 0_u8..16 {
            let t = f32::from(i) / 15.0;
            plus_stroke.push(if i < 15 {
                StrokeSample::down(50.0, 15.0 + t * 70.0)
            } else {
                StrokeSample::up(50.0, 15.0 + t * 70.0)
            });
        }

        // Warm up once/twice to eliminate cold-cache/allocator jitter on shared runners.
        for _ in 0..2 {
            if let Err(err) = engine.recognize(&plus_stroke, 3) {
                panic!("plus warmup recognition failed: {err}");
            }
        }
        let mut latencies_ms = [0.0_f32; 5];
        let mut plus_res = None;
        for slot in &mut latencies_ms {
            let res = match engine.recognize(&plus_stroke, 3) {
                Ok(r) => r,
                Err(err) => panic!("plus recognition failed: {err}"),
            };
            *slot = res.latency_ms;
            plus_res = Some(res);
        }
        let Some(plus_res) = plus_res else {
            panic!("missing recognition result");
        };
        latencies_ms.sort_by(f32::total_cmp);
        let median_ms = latencies_ms[latencies_ms.len() / 2];
        assert_eq!(plus_res.symbol, "+");
        assert!(plus_res.confidence > 0.5, "low confidence: {plus_res:?}");
        let budget_ms = if std::env::var_os("CI").is_some() {
            30.0
        } else {
            10.0
        };
        assert!(
            median_ms < budget_ms,
            "expected median < {budget_ms} ms inference, got {median_ms:.3} ms (samples={latencies_ms:?})"
        );

        // Synthetic '∑' sigma zigzag
        let sigma_pts = [
            (82.0_f32, 14.0_f32),
            (20.0, 14.0),
            (56.0, 50.0),
            (20.0, 86.0),
            (82.0, 86.0),
        ];
        let sigma_stroke: Vec<StrokeSample> = sigma_pts
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| {
                if i + 1 < sigma_pts.len() {
                    StrokeSample::down(x, y)
                } else {
                    StrokeSample::up(x, y)
                }
            })
            .collect();
        let sigma_res = match engine.recognize(&sigma_stroke, 3) {
            Ok(r) => r,
            Err(err) => panic!("sigma recognition failed: {err}"),
        };
        assert_eq!(sigma_res.symbol, "∑");
    }
}
