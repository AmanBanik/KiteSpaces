//! Pure-Rust `tract-onnx` `32x32` INT8 2D-CNN inference engine for Snappy v2 (`M6.5-D`).
//!
//! - Input: multi-stroke vector cluster `&[Vec<(f32, f32)>]`, rasterized via [`rasterize_strokes_into`].
//! - Output: temperature-scaled probabilities, top-3 candidates, margin, and `ACCEPT`/`REJECT` gate.
//! - Zero-allocation hot path using a reusable `[f32; 1024]` scratch buffer.
//! - CPU-only via `tract-onnx` (`0%` dGPU).

use std::io::Cursor;
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;
use tract_onnx::prelude::tract_ndarray::Array4;
use tract_onnx::prelude::{
    tvec, Datum, Framework, InferenceFact, InferenceModelExt, IntoRunnable, IntoTensor,
    RunnableModel, Tensor, TypedFact, TypedOp,
};

use crate::rasterizer::{
    rasterize_strokes_into, DEFAULT_STROKE_WIDTH_PX, RASTER_PIXELS, RASTER_SIZE,
};
use crate::MlError;

/// Strict maximum embedded payload size (`250 KiB`) for the `M6.5-D` 2D-CNN ONNX model.
pub const MAX_SNAPPY_2D_MODEL_BYTES: usize = 250 * 1024;

/// Default minimum top-1 calibrated probability required to accept a candidate.
pub const DEFAULT_MIN_PROB: f32 = 0.85;

/// Default minimum `(top1 - top2)` calibrated margin required to accept a candidate.
pub const DEFAULT_MIN_MARGIN: f32 = 0.25;

type Runnable2dPlan = Arc<RunnableModel<TypedFact, Box<dyn TypedOp>>>;

/// Class descriptor parsed from `ml-lab/classes.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Snappy2dClass {
    /// Output logit index (`0..=44`).
    pub index: usize,
    /// Stable ASCII class identifier (e.g., `"alpha"`, `"__reject__"`).
    pub id: String,
    /// Display Unicode glyph (empty for `__reject__`).
    pub symbol: String,
    /// LaTeX representation (empty for `__reject__`).
    pub latex: String,
    /// Semantic category (`greek`, `operator`, `calculus_logic`, `reject`).
    pub category: String,
}

#[derive(Debug, Deserialize)]
struct ClassesFile {
    num_classes: usize,
    reject_index: usize,
    classes: Vec<Snappy2dClass>,
}

/// Calibration and rejection-gate parameters emitted alongside the exported ONNX graph.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Snappy2dCalibration {
    /// Positive scalar temperature divisor applied to raw logits before softmax.
    pub temperature: f32,
    /// Output index reserved for `__reject__`.
    pub reject_index: usize,
    /// Minimum top-1 probability required to accept.
    pub min_prob: f32,
    /// Minimum `(top1 - top2)` probability margin required to accept.
    pub min_margin: f32,
}

impl Default for Snappy2dCalibration {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            reject_index: 44,
            min_prob: DEFAULT_MIN_PROB,
            min_margin: DEFAULT_MIN_MARGIN,
        }
    }
}

/// Single ranked prediction entry returned by [`Snappy2dEngine::predict`].
#[derive(Debug, Clone, PartialEq)]
pub struct Snappy2dCandidate {
    /// Output class index.
    pub index: usize,
    /// ASCII class identifier.
    pub id: String,
    /// Display Unicode glyph (empty for `__reject__`).
    pub symbol: String,
    /// LaTeX command or literal.
    pub latex: String,
    /// Temperature-scaled softmax probability in `[0.0, 1.0]`.
    pub probability: f32,
}

/// Complete recognition result produced by [`Snappy2dEngine::predict`].
#[derive(Debug, Clone, PartialEq)]
pub struct Snappy2dResult {
    /// Top-3 ranked candidates (descending probability).
    pub top_k: Vec<Snappy2dCandidate>,
    /// Difference between top-1 and top-2 probabilities.
    pub margin: f32,
    /// `true` iff `top1.index != reject_index && top1.probability >= min_prob && margin >= min_margin`.
    pub accepted: bool,
    /// Human-readable reason when `accepted == false` (`None` when accepted).
    pub reject_reason: Option<&'static str>,
    /// Exact `32x32` float32 rasterized bitmap fed into the CNN.
    pub bitmap: [f32; RASTER_PIXELS],
    /// Rasterization duration in microseconds.
    pub raster_us: f32,
    /// `tract-onnx` inference duration in milliseconds.
    pub infer_ms: f32,
}

/// Pure-Rust CPU-only `tract-onnx` engine for the `32x32` INT8 Snappy 2D-CNN.
pub struct Snappy2dEngine {
    plan: Runnable2dPlan,
    classes: Vec<Snappy2dClass>,
    calibration: Snappy2dCalibration,
    scratch: [f32; RASTER_PIXELS],
}

impl std::fmt::Debug for Snappy2dEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Snappy2dEngine")
            .field("num_classes", &self.classes.len())
            .field("calibration", &self.calibration)
            .finish_non_exhaustive()
    }
}

impl Snappy2dEngine {
    /// Loads the `32x32` INT8 ONNX model from raw bytes and compiles an optimized `tract-onnx` plan.
    ///
    /// # Errors
    /// Returns [`MlError`] if the payload exceeds [`MAX_SNAPPY_2D_MODEL_BYTES`], class metadata
    /// is invalid, or `tract-onnx` fails to optimize the graph.
    pub fn from_bytes(
        model_bytes: &[u8],
        classes_json: &str,
        calibration: Snappy2dCalibration,
    ) -> Result<Self, MlError> {
        if model_bytes.is_empty() {
            return Err(MlError::InvalidInput(
                "empty Snappy 2D model bytes".to_owned(),
            ));
        }
        if model_bytes.len() > MAX_SNAPPY_2D_MODEL_BYTES {
            return Err(MlError::ModelNotFound(format!(
                "Snappy 2D model is {} bytes, exceeding limit {MAX_SNAPPY_2D_MODEL_BYTES}",
                model_bytes.len()
            )));
        }
        if !calibration.temperature.is_finite() || calibration.temperature <= 0.0 {
            return Err(MlError::InvalidInput(format!(
                "invalid calibration temperature: {}",
                calibration.temperature
            )));
        }

        let parsed: ClassesFile = serde_json::from_str(classes_json)
            .map_err(|e| MlError::InvalidInput(format!("invalid classes.json: {e}")))?;
        if parsed.classes.len() != parsed.num_classes || parsed.num_classes < 2 {
            return Err(MlError::InvalidInput(format!(
                "classes.json count mismatch: num_classes={} len={}",
                parsed.num_classes,
                parsed.classes.len()
            )));
        }
        if parsed.reject_index >= parsed.num_classes {
            return Err(MlError::InvalidInput(format!(
                "reject_index {} out of range for {} classes",
                parsed.reject_index, parsed.num_classes
            )));
        }

        let mut cursor = Cursor::new(model_bytes);
        let plan = tract_onnx::onnx()
            .model_for_read(&mut cursor)
            .map_err(|e| MlError::Inference(format!("tract failed reading ONNX: {e}")))?
            .with_input_fact(
                0,
                InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 1, RASTER_SIZE, RASTER_SIZE)),
            )
            .map_err(|e| MlError::Inference(format!("tract failed setting input fact: {e}")))?
            .into_optimized()
            .map_err(|e| MlError::Inference(format!("tract optimization failed: {e}")))?
            .into_runnable()
            .map_err(|e| MlError::Inference(format!("tract runnable build failed: {e}")))?;

        let cal = Snappy2dCalibration {
            reject_index: parsed.reject_index,
            ..calibration
        };

        Ok(Self {
            plan,
            classes: parsed.classes,
            calibration: cal,
            scratch: [0.0_f32; RASTER_PIXELS],
        })
    }

    /// Returns the loaded class table.
    #[must_use]
    pub fn classes(&self) -> &[Snappy2dClass] {
        &self.classes
    }

    /// Returns the active calibration & acceptance-gate parameters.
    #[must_use]
    pub fn calibration(&self) -> Snappy2dCalibration {
        self.calibration
    }

    /// Runs raw logits inference on a pre-rasterized `[f32; 1024]` bitmap (for parity tests).
    ///
    /// # Errors
    /// Returns [`MlError::Inference`] if `tract-onnx` execution fails or output shape is unexpected.
    pub fn infer_logits(&self, bitmap: &[f32; RASTER_PIXELS]) -> Result<Vec<f32>, MlError> {
        let tensor: Tensor =
            Array4::from_shape_vec((1, 1, RASTER_SIZE, RASTER_SIZE), bitmap.to_vec())
                .map_err(|e| MlError::InvalidInput(format!("failed shaping 1x1x32x32 input: {e}")))?
                .into_tensor();

        let outputs = self
            .plan
            .run(tvec!(tensor.into()))
            .map_err(|e| MlError::Inference(format!("tract run failed: {e}")))?;
        let first = outputs
            .first()
            .ok_or_else(|| MlError::Inference("tract returned zero outputs".to_owned()))?;
        let view = first
            .to_plain_array_view::<f32>()
            .map_err(|e| MlError::Inference(format!("output tensor not f32: {e}")))?;
        let slice = view
            .as_slice()
            .ok_or_else(|| MlError::Inference("output logits tensor not contiguous".to_owned()))?;
        if slice.len() != self.classes.len() {
            return Err(MlError::Inference(format!(
                "logit count mismatch: got {} expected {}",
                slice.len(),
                self.classes.len()
            )));
        }
        Ok(slice.to_vec())
    }

    /// Rasterizes `strokes` into the internal scratch buffer and executes calibrated prediction.
    ///
    /// # Errors
    /// Returns [`MlError`] if inference fails.
    pub fn predict(&mut self, strokes: &[Vec<(f32, f32)>]) -> Result<Snappy2dResult, MlError> {
        let raster_start = Instant::now();
        rasterize_strokes_into(strokes, DEFAULT_STROKE_WIDTH_PX, &mut self.scratch);
        let raster_us = raster_start.elapsed().as_secs_f32() * 1_000_000.0;

        let bitmap = self.scratch;
        let infer_start = Instant::now();
        let logits = self.infer_logits(&bitmap)?;
        let infer_ms = infer_start.elapsed().as_secs_f32() * 1_000.0;

        let probs = softmax_temperature(&logits, self.calibration.temperature);
        let mut ranked: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let top1_idx = ranked
            .first()
            .map_or(self.calibration.reject_index, |x| x.0);
        let top1_prob = ranked.first().map_or(0.0, |x| x.1);
        let top2_prob = ranked.get(1).map_or(0.0, |x| x.1);
        let margin = (top1_prob - top2_prob).max(0.0);

        let (accepted, reject_reason) = if top1_idx == self.calibration.reject_index {
            (false, Some("predicted __reject__"))
        } else if top1_prob < self.calibration.min_prob {
            (false, Some("below probability threshold"))
        } else if margin < self.calibration.min_margin {
            (false, Some("below top1-top2 margin"))
        } else {
            (true, None)
        };

        let top_k = ranked
            .into_iter()
            .take(3)
            .filter_map(|(idx, probability)| {
                let cls = self.classes.get(idx)?;
                Some(Snappy2dCandidate {
                    index: cls.index,
                    id: cls.id.clone(),
                    symbol: cls.symbol.clone(),
                    latex: cls.latex.clone(),
                    probability,
                })
            })
            .collect();

        Ok(Snappy2dResult {
            top_k,
            margin,
            accepted,
            reject_reason,
            bitmap,
            raster_us,
            infer_ms,
        })
    }
}

/// Computes numerically stable softmax over `logits / temperature`.
#[must_use]
pub fn softmax_temperature(logits: &[f32], temperature: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let inv_t = 1.0_f32 / temperature.max(1.0e-4_f32);
    let max_val = logits
        .iter()
        .map(|&v| {
            if v.is_finite() {
                v * inv_t
            } else {
                f32::NEG_INFINITY
            }
        })
        .fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (v * inv_t - max_val).exp()
            } else {
                0.0_f32
            }
        })
        .collect();
    let sum: f32 = exps.iter().sum();
    if !sum.is_finite() || sum <= 0.0_f32 {
        return vec![0.0_f32; logits.len()];
    }
    exps.into_iter().map(|e| e / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_temperature_normalizes_and_flattens_with_higher_t() {
        let logits = [2.0_f32, 1.0, 0.0];
        let p_low = softmax_temperature(&logits, 0.5);
        let p_mid = softmax_temperature(&logits, 1.0);
        let p_high = softmax_temperature(&logits, 2.0);
        for p in [&p_low, &p_mid, &p_high] {
            let sum: f32 = p.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5);
        }
        assert!(p_low[0] > p_mid[0] && p_mid[0] > p_high[0]);
    }
}
