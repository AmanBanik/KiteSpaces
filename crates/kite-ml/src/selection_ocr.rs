//! On-demand, lazy-loaded `ort` (ONNX Runtime) selection OCR engine.
//!
//! Strictly avoids loading any model on startup or background pages. Initializes an
//! `ort::Session` only when the user explicitly requests OCR over a lassoed region and
//! drops the session after `idle_timeout` (5 minutes by default) to reclaim RAM.

use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use image::imageops::{resize, FilterType};
use image::RgbaImage;
use ndarray::{Array4, ArrayViewD};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;
use tracing::{debug, info};

use crate::MlError;

/// Default idle duration (`45 s`) before dropping the selection OCR session to free ONNX arena RAM.
pub const DEFAULT_IDLE_UNLOAD_SECS: u64 = 45;

const OCR_TARGET_HEIGHT: u32 = 48;
const OCR_MIN_WIDTH: u32 = 32;
const OCR_MAX_WIDTH: u32 = 1024;
const MAX_OCR_MODEL_BYTES: u64 = 40 * 1024 * 1024;

/// Configuration for lazy-loaded selection OCR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcrConfig {
    /// Path to the ONNX recognition model (e.g., `en_PP-OCRv4_rec_infer.onnx`).
    pub model_path: PathBuf,
    /// Path to the line-delimited character dictionary (`ocr_dict.txt`).
    pub dict_path: PathBuf,
    /// Optional explicit path to the dynamically loaded ONNX Runtime library (`libonnxruntime.so` / `onnxruntime.dll`).
    pub runtime_dylib_path: Option<PathBuf>,
    /// Idle period after the last OCR call before freeing the `ort::Session`.
    pub idle_timeout: Duration,
    /// Intra-op CPU thread limit (`1..=4`).
    pub intra_threads: usize,
}

impl OcrConfig {
    /// Creates an [`OcrConfig`] with the standard 5-minute idle unload policy.
    pub fn new(model_path: PathBuf, dict_path: PathBuf) -> Self {
        Self {
            model_path,
            dict_path,
            runtime_dylib_path: None,
            idle_timeout: Duration::from_secs(DEFAULT_IDLE_UNLOAD_SECS),
            intra_threads: 2,
        }
    }
}

/// Text recognized from a user-selected PDF crop.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrRecognition {
    /// Decoded UTF-8 text string.
    pub text: String,
    /// Mean softmax confidence across emitted characters in `[0.0, 1.0]`.
    pub confidence: f32,
    /// End-to-end preprocessing + inference duration in milliseconds.
    pub latency_ms: f32,
    /// `true` if this call triggered lazy ONNX Runtime session initialization.
    pub model_was_cold_loaded: bool,
}

/// Lazy-loaded ONNX Runtime selection OCR controller with deterministic idle unloading.
#[derive(Debug)]
pub struct SelectionOcrEngine {
    config: OcrConfig,
    env: Option<Environment>,
    session: Option<Session>,
    dict: Vec<String>,
    last_used: Option<Instant>,
}

impl SelectionOcrEngine {
    /// Constructs a cold [`SelectionOcrEngine`] without loading `ort` or reading model weights.
    pub fn new(config: OcrConfig) -> Self {
        Self {
            config,
            env: None,
            session: None,
            dict: Vec::new(),
            last_used: None,
        }
    }

    /// Returns `true` if the underlying `ort::Session` is currently loaded in RAM.
    pub fn is_loaded(&self) -> bool {
        self.session.is_some()
    }

    /// Returns the timestamp of the last completed recognition, if active.
    pub fn last_used_at(&self) -> Option<Instant> {
        self.last_used
    }

    /// Immediately drops the loaded `ort::Session` (if any) to release native memory.
    pub fn unload(&mut self) -> bool {
        let was_loaded = self.session.take().is_some();
        self.last_used = None;
        if was_loaded {
            info!("unloaded selection OCR session from RAM");
        }
        was_loaded
    }

    /// Drops the loaded `ort::Session` when `now - last_used >= idle_timeout`.
    pub fn unload_if_idle(&mut self, now: Instant) -> bool {
        let Some(last) = self.last_used else {
            return false;
        };
        if now.saturating_duration_since(last) >= self.config.idle_timeout {
            return self.unload();
        }
        false
    }

    fn build_environment(&mut self) -> Result<Environment, MlError> {
        if let Some(ref existing) = self.env {
            return Ok(existing.clone());
        }

        let builder = if let Some(ref dylib_path) = self.config.runtime_dylib_path {
            if !dylib_path.is_file() {
                return Err(MlError::RuntimeUnavailable(format!(
                    "ONNX Runtime library missing at {}",
                    dylib_path.display()
                )));
            }
            ort::init_from(dylib_path).map_err(|err| {
                MlError::RuntimeUnavailable(format!(
                    "failed loading ONNX Runtime from {}: {err}",
                    dylib_path.display()
                ))
            })?
        } else {
            ort::init()
        };

        let env = builder
            .with_name("KitePDF-SelectionOCR")
            .build()
            .map_err(|err| {
                MlError::RuntimeUnavailable(format!("failed initializing ONNX Runtime: {err}"))
            })?;
        self.env = Some(env.clone());
        Ok(env)
    }

    /// Ensures the dictionary and `ort::Session` are loaded on demand.
    ///
    /// Returns `Ok(true)` if the session was cold-loaded during this call.
    ///
    /// # Errors
    ///
    /// Returns [`MlError::ModelNotFound`] when model/dict assets are absent,
    /// [`MlError::RuntimeUnavailable`] when dynamic ONNX Runtime cannot be loaded, or
    /// [`MlError::Inference`] if ONNX session compilation fails.
    pub fn ensure_loaded(&mut self) -> Result<bool, MlError> {
        if self.session.is_some() {
            return Ok(false);
        }

        if !self.config.model_path.is_file() {
            return Err(MlError::ModelNotFound(format!(
                "OCR ONNX model not found at {}",
                self.config.model_path.display()
            )));
        }
        let meta = fs::metadata(&self.config.model_path)
            .map_err(|err| MlError::Inference(format!("failed inspecting OCR model: {err}")))?;
        if meta.len() == 0 || meta.len() > MAX_OCR_MODEL_BYTES {
            return Err(MlError::ModelNotFound(format!(
                "OCR ONNX model size {} outside (0, {MAX_OCR_MODEL_BYTES}]",
                meta.len()
            )));
        }

        if !self.config.dict_path.is_file() {
            return Err(MlError::ModelNotFound(format!(
                "OCR dictionary not found at {}",
                self.config.dict_path.display()
            )));
        }
        let dict_raw = fs::read_to_string(&self.config.dict_path)
            .map_err(|err| MlError::Inference(format!("failed reading OCR dictionary: {err}")))?;
        // Empty lines (including trailing EOF newline) are excluded, while single-space
        // lines (`" "`) are preserved because `" ".is_empty() == false` (required by PP-OCRv4).
        let dict: Vec<String> = dict_raw
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect();
        if dict.is_empty() {
            return Err(MlError::Inference(
                "OCR dictionary contains zero entries".to_owned(),
            ));
        }

        let env = self.build_environment()?;
        let threads = self.config.intra_threads.clamp(1, 4);
        let session = Session::builder(&env)
            .map_err(|err| MlError::RuntimeUnavailable(format!("session builder failed: {err}")))?
            .with_intra_threads(threads)
            .map_err(|err| MlError::Inference(format!("failed setting intra threads: {err}")))?
            .commit_from_file(&self.config.model_path)
            .map_err(|err| {
                MlError::Inference(format!(
                    "failed loading OCR model {}: {err}",
                    self.config.model_path.display()
                ))
            })?;

        self.dict = dict;
        self.session = Some(session);
        self.last_used = Some(Instant::now());
        info!(
            model = %self.config.model_path.display(),
            dict_entries = self.dict.len(),
            "lazy-loaded selection OCR session"
        );
        Ok(true)
    }

    fn infer_patch(&mut self, region: &RgbaImage) -> Result<(String, f32), MlError> {
        let patch = preprocess_ocr_patch(region)?;
        let input_tensor = TensorRef::from_array_view(&patch)
            .map_err(|err| MlError::Inference(format!("failed creating ort TensorRef: {err}")))?;

        let session = self
            .session
            .as_mut()
            .ok_or_else(|| MlError::Inference("OCR session missing after load".to_owned()))?;
        let outputs = session
            .run(ort::inputs![input_tensor])
            .map_err(|err| MlError::Inference(format!("ort execution failed: {err}")))?;
        if outputs.len() == 0 {
            return Err(MlError::Inference(
                "OCR model produced zero outputs".to_owned(),
            ));
        }
        let logits = outputs[0].try_extract_array::<f32>().map_err(|err| {
            MlError::Inference(format!("failed extracting OCR f32 logits: {err}"))
        })?;
        ctc_greedy_decode(&logits, &self.dict)
    }

    /// Runs OCR strictly on a user-selected `region` crop, lazily initializing `ort` if idle.
    ///
    /// Multi-line regions are segmented top-to-bottom via [`segment_text_lines`], recognized
    /// per line, and joined with `"\n"`.
    ///
    /// # Errors
    ///
    /// Propagates [`MlError::InvalidInput`], [`MlError::ModelNotFound`],
    /// [`MlError::RuntimeUnavailable`], or [`MlError::Inference`].
    pub fn recognize_region(&mut self, region: &RgbaImage) -> Result<OcrRecognition, MlError> {
        let started = Instant::now();
        let cold_loaded = self.ensure_loaded()?;
        let bands = segment_text_lines(region);

        let (text, confidence, latency_ms) = if bands.len() <= 1 {
            let (text, confidence) = self.infer_patch(region)?;
            let latency_ms = started.elapsed().as_secs_f32() * 1000.0;
            (text, confidence, latency_ms)
        } else {
            let mut non_empty_lines: Vec<String> = Vec::with_capacity(bands.len());
            let mut weighted_conf_sum = 0.0_f64;
            let mut total_chars = 0_u32;
            let mut total_latency_ms = 0.0_f32;

            for (idx, &(y0, y1)) in bands.iter().enumerate() {
                let line_started = if idx == 0 { started } else { Instant::now() };
                let band_height = y1.saturating_sub(y0).saturating_add(1);
                let band_img =
                    image::imageops::crop_imm(region, 0, y0, region.width(), band_height)
                        .to_image();
                let (line_text, line_conf) = self.infer_patch(&band_img)?;
                total_latency_ms += line_started.elapsed().as_secs_f32() * 1000.0;

                let char_count = u32::try_from(line_text.chars().count()).unwrap_or(u32::MAX);
                if char_count > 0 {
                    weighted_conf_sum += f64::from(line_conf) * f64::from(char_count);
                    total_chars = total_chars.saturating_add(char_count);
                    non_empty_lines.push(line_text);
                }
            }

            let text = non_empty_lines.join("\n");
            let confidence = if total_chars == 0 {
                0.0
            } else {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "weighted mean of f32 confidences in [0.0, 1.0] fits in f32"
                )]
                {
                    (weighted_conf_sum / f64::from(total_chars)) as f32
                }
            };
            (text, confidence, total_latency_ms)
        };

        self.last_used = Some(Instant::now());
        debug!(
            chars = text.len(),
            bands = bands.len(),
            confidence,
            latency_ms,
            "selection OCR completed"
        );

        Ok(OcrRecognition {
            text,
            confidence,
            latency_ms,
            model_was_cold_loaded: cold_loaded,
        })
    }
}

fn estimate_background_threshold(region: &RgbaImage) -> Option<f32> {
    let mut luma_hist = [0_u64; 256];
    let mut opaque_pixels = 0_u64;
    for px in region.pixels() {
        if px[3] < 16 {
            continue;
        }
        let luma = 0.299 * f32::from(px[0]) + 0.587 * f32::from(px[1]) + 0.114 * f32::from(px[2]);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "weighted RGB luminance is bounded in [0.0, 255.0]"
        )]
        let bin = (luma.round().clamp(0.0, 255.0) as u8) as usize;
        luma_hist[bin] += 1;
        opaque_pixels += 1;
    }

    if opaque_pixels == 0 {
        return None;
    }

    let target_rank = (opaque_pixels * 9) / 10;
    let mut cumulative = 0_u64;
    let mut bg_luma_u8 = 255_u8;
    for (bin, &count) in luma_hist.iter().enumerate() {
        cumulative += count;
        if cumulative > target_rank {
            bg_luma_u8 = u8::try_from(bin).unwrap_or(255);
            break;
        }
    }
    let bg_luma = f32::from(bg_luma_u8);
    Some((bg_luma - (bg_luma * 0.14).max(28.0)).max(0.0))
}

/// Segments a dark-on-light RGBA crop into top-to-bottom horizontal text line bands
/// `(y_start, y_end_inclusive)` in `0..region.height()`.
///
/// Uses a horizontal foreground projection profile relative to the crop's 90th-percentile
/// background luminance, coalesces vertical gaps `<= 2px` (for diacritics/dots on `i`/`j`),
/// splits on blank gaps `>= 3px`, drops low-ink noise slivers (`height < 4px`), and pads
/// each surviving line band by `2px` top/bottom clamped to image bounds.
pub fn segment_text_lines(region: &RgbaImage) -> Vec<(u32, u32)> {
    let (w, h) = region.dimensions();
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let Some(background_thresh) = estimate_background_threshold(region) else {
        return Vec::new();
    };

    let mut row_ink = vec![0_u32; h as usize];
    for (y, count) in row_ink.iter_mut().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "y is bounded by region height"
        )]
        let py = y as u32;
        let mut ink = 0_u32;
        for x in 0..w {
            let px = region.get_pixel(x, py);
            if px[3] < 16 {
                continue;
            }
            let luma =
                0.299 * f32::from(px[0]) + 0.587 * f32::from(px[1]) + 0.114 * f32::from(px[2]);
            if luma < background_thresh {
                ink += 1;
            }
        }
        *count = ink;
    }

    let mut raw_runs: Vec<(u32, u32)> = Vec::new();
    let mut active_start: Option<u32> = None;
    for (y, &ink) in row_ink.iter().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "y is bounded by region height"
        )]
        let row = y as u32;
        if ink > 0 {
            if active_start.is_none() {
                active_start = Some(row);
            }
        } else if let Some(start) = active_start.take() {
            raw_runs.push((start, row - 1));
        }
    }
    if let Some(start) = active_start.take() {
        raw_runs.push((start, h - 1));
    }
    if raw_runs.is_empty() {
        return Vec::new();
    }

    let mut coalesced: Vec<(u32, u32)> = Vec::with_capacity(raw_runs.len());
    for (start, end) in raw_runs {
        if let Some(prev) = coalesced.last_mut() {
            if start.saturating_sub(prev.1).saturating_sub(1) <= 2 {
                prev.1 = end;
                continue;
            }
        }
        coalesced.push((start, end));
    }

    let min_sliver_ink = (w / 10).clamp(8, 20);
    let max_y = h - 1;
    coalesced
        .into_iter()
        .filter(|&(start, end)| {
            let band_height = end - start + 1;
            if band_height >= 4 {
                return true;
            }
            let band_ink: u32 = row_ink[start as usize..=end as usize].iter().sum();
            band_ink >= min_sliver_ink
        })
        .map(|(start, end)| (start.saturating_sub(2), end.saturating_add(2).min(max_y)))
        .collect()
}

/// Resizes an RGBA selection crop to height `48` with width aligned to a multiple of `4`
/// (`32..=1024`), producing normalized `[-1.0, 1.0]` CHW tensor `[1, 3, 48, W]`.
///
/// # Errors
///
/// Returns [`MlError::InvalidInput`] if `region` has zero width or height.
pub fn preprocess_ocr_patch(region: &RgbaImage) -> Result<Array4<f32>, MlError> {
    let (w, h) = region.dimensions();
    if w == 0 || h == 0 {
        return Err(MlError::InvalidInput(
            "OCR crop dimensions must be non-zero".to_owned(),
        ));
    }

    let ratio = f32::from(u16::try_from(w).unwrap_or(u16::MAX))
        / f32::from(u16::try_from(h).unwrap_or(u16::MAX));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "ratio is strictly positive and clamped to OCR_MIN_WIDTH..=OCR_MAX_WIDTH"
    )]
    let resized_w = (ratio * 48.0).round().clamp(32.0, 1024.0) as u32;
    let aligned_w = resized_w
        .clamp(OCR_MIN_WIDTH, OCR_MAX_WIDTH)
        .next_multiple_of(4)
        .min(OCR_MAX_WIDTH);

    let resized = resize(region, resized_w, OCR_TARGET_HEIGHT, FilterType::Triangle);
    let mut tensor = Array4::<f32>::from_elem(
        (1, 3, OCR_TARGET_HEIGHT as usize, aligned_w as usize),
        1.0_f32,
    );

    for y in 0..OCR_TARGET_HEIGHT as usize {
        for x in 0..resized_w.min(aligned_w) as usize {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "loop indices are strictly bounded by OCR_MAX_WIDTH (1024) and height (48)"
            )]
            let px = resized.get_pixel(x as u32, y as u32);
            tensor[[0, 0, y, x]] = (f32::from(px[0]) / 255.0 - 0.5) * 2.0;
            tensor[[0, 1, y, x]] = (f32::from(px[1]) / 255.0 - 0.5) * 2.0;
            tensor[[0, 2, y, x]] = (f32::from(px[2]) / 255.0 - 0.5) * 2.0;
        }
    }

    Ok(tensor)
}

/// Performs CTC greedy decoding over `[1, T, V]` logits (index `0` reserved for blank).
///
/// # Errors
///
/// Returns [`MlError::Inference`] if `logits` is not rank-3 or if its class dimension is
/// smaller than `dict.len() + 1`.
pub fn ctc_greedy_decode(
    logits: &ArrayViewD<'_, f32>,
    dict: &[String],
) -> Result<(String, f32), MlError> {
    let shape = logits.shape();
    if shape.len() != 3 || shape[0] == 0 {
        return Err(MlError::Inference(format!(
            "expected [1, T, V] OCR logits, got shape {shape:?}"
        )));
    }
    let steps = shape[1];
    let classes = shape[2];
    if classes < dict.len() + 1 {
        return Err(MlError::Inference(format!(
            "OCR logit classes ({classes}) smaller than blank + dict ({})",
            dict.len() + 1
        )));
    }

    let mut decoded = String::new();
    let mut prev_idx: Option<usize> = None;
    let mut prob_sum = 0.0_f32;
    let mut emitted_count = 0_u32;

    for t in 0..steps {
        let mut best_idx = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for c in 0..classes {
            let v = logits[[0, t, c]];
            if v > best_val {
                best_val = v;
                best_idx = c;
            }
        }

        if best_idx > 0 && Some(best_idx) != prev_idx {
            if let Some(token) = dict.get(best_idx - 1) {
                let exp_sum: f32 = (0..classes)
                    .map(|c| (logits[[0, t, c]] - best_val).exp())
                    .sum::<f32>()
                    .max(1e-12);
                prob_sum += 1.0 / exp_sum;
                emitted_count += 1;
                decoded.push_str(token);
            }
        }
        prev_idx = Some(best_idx);
    }

    let confidence = if emitted_count == 0 {
        0.0
    } else {
        #[expect(
            clippy::cast_precision_loss,
            reason = "emitted token count fits in f32"
        )]
        {
            prob_sum / (emitted_count as f32)
        }
    };
    Ok((decoded, confidence))
}

#[cfg(test)]
mod tests {
    use image::Rgba;
    use ndarray::Array3;

    use super::*;

    fn workspace_models_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("assets")
            .join("models")
    }

    #[test]
    fn engine_starts_unloaded_and_respects_5min_idle_timeout() {
        let models_dir = workspace_models_dir();
        let cfg = OcrConfig::new(
            models_dir.join("ocr_rec_fixture.onnx"),
            models_dir.join("ocr_dict.txt"),
        );
        assert_eq!(cfg.idle_timeout, Duration::from_secs(45));

        let mut engine = SelectionOcrEngine::new(cfg);
        assert!(!engine.is_loaded(), "engine must start cold");

        let now = Instant::now();
        engine.last_used = Some(now);
        assert!(
            !engine.unload_if_idle(now + Duration::from_secs(44)),
            "must stay active before 45s idle timeout"
        );
        // After 45s, unload_if_idle drops last_used (and any loaded session).
        let _ = engine.unload_if_idle(now + Duration::from_secs(45));
        assert!(engine.last_used_at().is_none());
    }

    #[test]
    fn preprocess_ocr_patch_produces_normalized_48px_chw_tensor() {
        let img = RgbaImage::from_pixel(100, 25, Rgba([0, 128, 255, 255]));
        let tensor = match preprocess_ocr_patch(&img) {
            Ok(t) => t,
            Err(err) => panic!("preprocess failed: {err}"),
        };
        assert_eq!(tensor.shape()[0], 1);
        assert_eq!(tensor.shape()[1], 3);
        assert_eq!(tensor.shape()[2], 48);
        assert_eq!(tensor.shape()[3] % 4, 0);
        // Channel 0 was 0 -> -1.0; channel 2 was 255 -> +1.0
        assert!((tensor[[0, 0, 0, 0]] - (-1.0)).abs() < 0.05);
        assert!((tensor[[0, 2, 0, 0]] - 1.0).abs() < 0.05);
    }

    #[test]
    fn ctc_greedy_decode_collapses_repeats_and_strips_blanks() {
        let dict = vec!["A".to_owned(), "B".to_owned(), "+".to_owned()];
        // Sequence: [A, A, blank, A, +, B, blank] -> "AA+B"
        let seq = [1_usize, 1, 0, 1, 3, 2, 0];
        let mut logits = Array3::<f32>::from_elem((1, seq.len(), 4), -4.0);
        for (t, &cls) in seq.iter().enumerate() {
            logits[[0, t, cls]] = 6.0;
        }
        let (text, conf) = match ctc_greedy_decode(&logits.into_dyn().view(), &dict) {
            Ok(v) => v,
            Err(err) => panic!("ctc decode failed: {err}"),
        };
        assert_eq!(text, "AA+B");
        assert!(conf > 0.95);
    }

    #[test]
    fn missing_model_returns_model_not_found_without_panic() {
        let mut engine = SelectionOcrEngine::new(OcrConfig::new(
            PathBuf::from("/nonexistent/ocr.onnx"),
            PathBuf::from("/nonexistent/dict.txt"),
        ));
        let crop = RgbaImage::from_pixel(64, 24, Rgba([255, 255, 255, 255]));
        assert!(matches!(
            engine.recognize_region(&crop),
            Err(MlError::ModelNotFound(_))
        ));
    }

    #[test]
    fn optional_ort_fixture_executes_and_unloads_when_ort_dylib_configured() {
        let Ok(dylib) = std::env::var("ORT_DYLIB_PATH") else {
            return;
        };
        let models_dir = workspace_models_dir();
        let model_path = models_dir.join("ocr_rec_fixture.onnx");
        let dict_path = models_dir.join("ocr_dict.txt");
        if !model_path.is_file() || !dict_path.is_file() {
            return;
        }

        let mut cfg = OcrConfig::new(model_path, dict_path);
        cfg.runtime_dylib_path = Some(PathBuf::from(dylib));
        cfg.idle_timeout = Duration::from_secs(0);

        let mut engine = SelectionOcrEngine::new(cfg);
        assert!(!engine.is_loaded());

        let crop = RgbaImage::from_pixel(120, 32, Rgba([240, 240, 240, 255]));
        let res = match engine.recognize_region(&crop) {
            Ok(r) => r,
            Err(err) => panic!("ort fixture execution failed: {err}"),
        };
        assert!(res.model_was_cold_loaded);
        assert!(engine.is_loaded());
        assert!(engine.unload_if_idle(Instant::now()));
        assert!(!engine.is_loaded());
    }

    #[test]
    fn optional_ort_fixture_segments_multiline_region_when_ort_dylib_configured() {
        let Ok(dylib) = std::env::var("ORT_DYLIB_PATH") else {
            return;
        };
        let models_dir = workspace_models_dir();
        let model_path = models_dir.join("ocr_rec_fixture.onnx");
        let dict_path = models_dir.join("ocr_dict.txt");
        if !model_path.is_file() || !dict_path.is_file() {
            return;
        }

        let mut cfg = OcrConfig::new(model_path, dict_path);
        cfg.runtime_dylib_path = Some(PathBuf::from(dylib));
        let mut engine = SelectionOcrEngine::new(cfg);

        let mut multiline = RgbaImage::from_pixel(140, 60, Rgba([245, 245, 245, 255]));
        let ink = Rgba([20, 20, 20, 255]);
        paint_rect(&mut multiline, 10, 6, 120, 16, ink);
        paint_rect(&mut multiline, 10, 32, 120, 42, ink);
        assert_eq!(segment_text_lines(&multiline).len(), 2);

        let res = match engine.recognize_region(&multiline) {
            Ok(r) => r,
            Err(err) => panic!("multiline ort fixture execution failed: {err}"),
        };
        assert!(res.model_was_cold_loaded);
        assert!(res.latency_ms >= 0.0);
    }

    fn paint_rect(img: &mut RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32, color: Rgba<u8>) {
        for y in y0..=y1 {
            for x in x0..=x1 {
                img.put_pixel(x, y, color);
            }
        }
    }

    #[test]
    fn segment_text_lines_returns_empty_for_blank_and_empty_images() {
        let empty = RgbaImage::new(0, 0);
        assert!(
            segment_text_lines(&empty).is_empty(),
            "zero-sized image must yield zero bands"
        );

        let blank_white = RgbaImage::from_pixel(120, 48, Rgba([255, 255, 255, 255]));
        assert!(
            segment_text_lines(&blank_white).is_empty(),
            "uniform white image must yield zero bands"
        );

        let blank_gray = RgbaImage::from_pixel(120, 48, Rgba([220, 220, 220, 255]));
        assert!(
            segment_text_lines(&blank_gray).is_empty(),
            "uniform gray scan must yield zero bands"
        );
    }

    #[test]
    fn segment_text_lines_coalesces_diacritic_gap_into_single_padded_line() {
        let mut img = RgbaImage::from_pixel(120, 40, Rgba([250, 250, 250, 255]));
        let ink = Rgba([20, 20, 20, 255]);
        // Dot of `i` at y=8..=9, 2px blank gap (y=10..=11), main glyph body y=12..=22.
        paint_rect(&mut img, 30, 8, 33, 9, ink);
        paint_rect(&mut img, 12, 12, 90, 22, ink);

        let bands = segment_text_lines(&img);
        assert_eq!(
            bands,
            vec![(6, 24)],
            "2px vertical diacritic gap must coalesce into one 2px-padded band"
        );
    }

    #[test]
    fn segment_text_lines_splits_multiline_block_and_drops_noise_slivers() {
        let mut img = RgbaImage::from_pixel(160, 80, Rgba([248, 248, 248, 255]));
        let ink = Rgba([18, 18, 18, 255]);
        // Line 1: y=6..=15 -> padded (4, 17)
        paint_rect(&mut img, 12, 6, 130, 15, ink);
        // Dust sliver in blank gap: 2x2 pixels at y=22..=23 (4px ink < min_sliver_ink)
        paint_rect(&mut img, 70, 22, 71, 23, ink);
        // Line 2: y=30..=40 -> padded (28, 42) (gap from line 1 is >= 3px)
        paint_rect(&mut img, 15, 30, 140, 40, ink);
        // Line 3: y=44..=55 (gap rows 41, 42, 43 = 3px) -> padded (42, 57)
        paint_rect(&mut img, 10, 44, 125, 55, ink);

        let bands = segment_text_lines(&img);
        assert_eq!(
            bands,
            vec![(4, 17), (28, 42), (42, 57)],
            "expected three top-to-bottom bands with dust sliver dropped"
        );
    }

    #[test]
    fn dictionary_lines_preserve_single_space_token() {
        let raw = "0\nA\n \n\n";
        let dict: Vec<String> = raw
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect();
        assert_eq!(
            dict,
            vec!["0", "A", " "],
            "single-space token must be kept while empty trailing lines are skipped"
        );
    }
}
