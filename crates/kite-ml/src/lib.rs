#![forbid(unsafe_code)]
//! Classical computer vision filters and lean edge ML inference for `KitePDF`.
//!
//! - [`cv`]: pure-Rust scan deskewing, gamma contrast/whitening, and diagram-preserving dark mode.
//! - [`stroke_snap`]: pure-Rust `tract-onnx` online-stroke recognizer (`< 10 ms` CPU, `< 10 MB`).
//! - [`selection_ocr`]: strictly on-demand lazy-loaded `ort` selection OCR with 5-minute idle unload.

pub mod beautify;
pub mod cv;
pub mod rasterizer;
pub mod selection_ocr;
pub mod snappy_2d;
pub mod stroke_snap;

pub use beautify::{
    beautify_ink_sequence, beautify_ink_sequence_2d, should_suppress_live_cluster, BeautifiedItem,
    BeautifiedTokenKind, BeautifyConfig, BeautifyOutcome, RawInkItem, MAX_BEAUTIFY_ITEMS,
    MAX_BEAUTIFY_POINTS_PER_ITEM, MAX_BEAUTIFY_TOTAL_POINTS,
};

pub use cv::{
    apply_scan_filters, deskew_image, diagram_preserving_dark_mode, enhance_scanned_page,
    estimate_skew_angle_deg, ScanFilterConfig,
};
pub use rasterizer::{
    rasterize_strokes, rasterize_strokes_into, DEFAULT_STROKE_WIDTH_PX, INNER_BOX_SIZE,
    RASTER_PIXELS, RASTER_SIZE,
};
pub use selection_ocr::{
    ctc_greedy_decode, preprocess_ocr_patch, segment_text_lines, OcrConfig, OcrRecognition,
    SelectionOcrEngine, DEFAULT_IDLE_UNLOAD_SECS,
};
pub use snappy_2d::{
    softmax_temperature, Snappy2dCalibration, Snappy2dCandidate, Snappy2dClass, Snappy2dEngine,
    Snappy2dResult, DEFAULT_MIN_MARGIN, DEFAULT_MIN_PROB, MAX_SNAPPY_2D_MODEL_BYTES,
};
pub use stroke_snap::{
    normalize_online_stroke, MathSnapEngine, MathSnapResult, SnapCandidate, StrokeSample,
    StrokeVocabEntry, MAX_STROKE_MODEL_BYTES, NUM_CHANNELS, SEQUENCE_LEN,
};

/// Errors produced by `kite-ml` CV and ML pipelines.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MlError {
    /// Input dimensions, pixel buffer lengths, or filter parameters were invalid.
    #[error("invalid image or filter input: {0}")]
    InvalidInput(String),
    /// Requested ONNX model or dictionary asset does not exist or exceeds budget.
    #[error("model asset unavailable: {0}")]
    ModelNotFound(String),
    /// Dynamic ONNX Runtime shared library is missing or failed to initialize.
    #[error("onnx runtime unavailable: {0}")]
    RuntimeUnavailable(String),
    /// Model loading or runtime inference failed.
    #[error("inference error: {0}")]
    Inference(String),
}
