#![expect(
    clippy::print_stdout,
    reason = "benchmark binary reports tables and JSON telemetry to stdout"
)]

//! Automated release-mode benchmark suite for `KitePDF` (`M6 Stage 1`).
//!
//! Run directly via:
//! ```bash
//! cargo bench -p kite-ui --bench kite_bench
//! ```
//! Optional flags:
//! - `--pdf <path>`       Also benchmark an external PDF file (repeatable).
//! - `--regenerate`       Force regeneration of synthetic `target/bench-corpus/*.pdf`.
//! - `--json-only`        Emit machine-readable JSON only (suppressing tables).

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use image::{Rgba, RgbaImage};
use kite_core_types::{
    CacheConfig, DocId, PageIndex, PageMetrics, PageRectPt, Point2D, ReadingMode, RenderPreset,
    Rgba8, DEFAULT_CACHE_BUDGET_BYTES,
};
use kite_ml::{
    MathSnapEngine, OcrConfig, SelectionOcrEngine, StrokeSample, MAX_STROKE_MODEL_BYTES,
};
use kite_pdf_engine::{PdfEngine, PdfEngineConfig};
use kite_sketch::{
    pdf_export::save_annotations_to_pdf_bytes, ArrowHeadStyle, FillStyle, InkSample,
    SketchDocument, SketchElement, SketchFontFamily, SketchKind, SketchStyle, StrokePattern,
};
use kite_ui::compositor::{
    compose_visible_tiles_in_viewport_cached, compute_page_layouts, PageLayoutRect,
    TileComposeConfig, TileFilterOptions, TileImageCache, ViewportWindow,
};
use kite_ui::gpu;
use lopdf::content::{Content, Operation};
use lopdf::{dictionary, Document, Object, ObjectId, Stream};
use serde::Serialize;

#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

const SLIDE_PAGE_COUNT: u32 = 50;
const TEXTBOOK_PAGE_COUNT: u32 = 300;
const STUDY_TAB_COUNT: usize = 5;
const STUDY_TAB_PAGES: u32 = 18;
const VIEWPORT_W_PX: f32 = 1280.0;
const VIEWPORT_H_PX: f32 = 800.0;
const SCROLL_STEP_PX: f32 = 520.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CorpusMode {
    ReuseCached,
    Regenerate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ZoomBenchMode {
    Skip,
    Cycle100To250To100,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PresetSelection {
    Auto,
    Fixed(RenderPreset),
}

#[derive(Debug, Default)]
struct BenchCli {
    custom_pdfs: Vec<PathBuf>,
    regenerate: bool,
    json_only: bool,
}

#[derive(Debug, Serialize)]
struct BenchmarkSuiteReport {
    build_profile: &'static str,
    target_os: &'static str,
    target_arch: &'static str,
    engine_init_ms: f64,
    gpu_power_preference: String,
    gpu_adapter_count: usize,
    workloads: Vec<WorkloadReport>,
    ml_microbenchmarks: MlBenchReport,
    sketch_export: SketchExportReport,
    notes: Vec<String>,
}

#[derive(Debug, Serialize)]
struct WorkloadReport {
    name: String,
    preset: String,
    pages: u32,
    file_size_bytes: u64,
    first_page_pt: String,
    page0_text_chars: usize,
    open_ms: f64,
    query_ms: f64,
    outline_nodes: usize,
    search_hits: usize,
    links_page0: usize,
    scroll_steps: usize,
    scroll_total_ms: f64,
    scroll_step_p50_ms: f64,
    scroll_step_p95_ms: f64,
    scroll_step_max_ms: f64,
    zoom_cycle_ms: f64,
    tile_cache_peak_bytes: usize,
    tile_cache_cap_bytes: usize,
    tile_cache_hits: u64,
    tile_cache_misses: u64,
    tile_cache_evictions: u64,
    naive_100pct_rgba_bytes: u64,
    naive_250pct_rgba_bytes: u64,
    tile_vs_naive_100pct_reduction_pct: f64,
    tile_vs_naive_250pct_reduction_pct: f64,
    dhat_curr_bytes: usize,
    dhat_max_bytes: usize,
    vm_rss_kib: Option<u64>,
    vm_hwm_kib: Option<u64>,
}

#[derive(Debug, Serialize)]
struct MlBenchReport {
    stroke_model_bytes: usize,
    stroke_model_within_10mb_budget: bool,
    stroke_vocab_len: usize,
    stroke_iterations: usize,
    stroke_p50_ms: f64,
    stroke_p95_ms: f64,
    stroke_max_ms: f64,
    ocr_status: String,
    ocr_asset_kind: String,
    ocr_load_ms: Option<f64>,
    ocr_infer_ms: Option<f64>,
    ocr_rss_before_kib: Option<u64>,
    ocr_rss_loaded_kib: Option<u64>,
    ocr_rss_after_unload_kib: Option<u64>,
    ocr_unloaded_cleanly: bool,
}

#[derive(Debug, Serialize)]
struct SketchExportReport {
    base_pdf_pages: u32,
    annotation_count: usize,
    export_iterations: usize,
    export_p50_ms: f64,
    export_p95_ms: f64,
    output_pdf_bytes: usize,
}

fn parse_cli() -> Result<Option<BenchCli>, String> {
    let mut cli = BenchCli::default();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "KitePDF Benchmark Harness\n\n\
                     USAGE:\n  \
                     cargo bench -p kite-ui --bench kite_bench [-- [OPTIONS]]\n\n\
                     OPTIONS:\n  \
                     --pdf <PATH>     Benchmark an external PDF alongside/after built-in suites\n  \
                     --regenerate     Force regenerate target/bench-corpus/*.pdf\n  \
                     --json-only      Emit JSON summary only\n  \
                     -h, --help       Show this help text"
                );
                return Ok(None);
            }
            "--pdf" => {
                let raw = args
                    .next()
                    .ok_or_else(|| String::from("--pdf requires a file path argument"))?;
                cli.custom_pdfs.push(PathBuf::from(raw));
            }
            "--regenerate" => cli.regenerate = true,
            "--json-only" => cli.json_only = true,
            other => {
                if other.starts_with("--bench") {
                    continue;
                }
                return Err(format!("unrecognized benchmark flag: {other}"));
            }
        }
    }
    Ok(Some(cli))
}

fn read_proc_status_kib() -> (Option<u64>, Option<u64>) {
    #[cfg(target_os = "linux")]
    {
        let Ok(contents) = fs::read_to_string("/proc/self/status") else {
            return (None, None);
        };
        let mut rss = None;
        let mut hwm = None;
        for line in contents.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                rss = parse_kib_field(rest);
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                hwm = parse_kib_field(rest);
            }
        }
        (rss, hwm)
    }
    #[cfg(not(target_os = "linux"))]
    {
        (None, None)
    }
}

#[cfg(target_os = "linux")]
fn parse_kib_field(raw: &str) -> Option<u64> {
    raw.split_whitespace().next()?.parse::<u64>().ok()
}

fn duration_ms(dur: Duration) -> f64 {
    dur.as_secs_f64() * 1000.0
}

fn percentile_pct(samples: &mut [f64], pct_num: usize) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(f64::total_cmp);
    let max_idx = samples.len().saturating_sub(1);
    let clamped_pct = pct_num.min(100);
    let idx = (max_idx.saturating_mul(clamped_pct) + 50) / 100;
    samples[idx.min(max_idx)]
}

fn f64_to_u64_clamped(val: f64) -> u64 {
    if !val.is_finite() {
        return 1;
    }
    let clamped = val.round().clamp(1.0, 1_000_000.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "value is explicitly finite and clamped to 1.0..=1_000_000.0"
    )]
    let out = clamped as u64;
    out
}

fn u64_to_f64_display(val: u64) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "byte/KiB display totals converted to f64 for summary formatting"
    )]
    let out = val as f64;
    out
}

fn naive_full_rgba_bytes(pages: &[PageMetrics], zoom_pct: u16) -> u64 {
    let scale = f64::from(zoom_pct) / 100.0;
    let mut total: u64 = 0;
    for page in pages {
        let w_u64 = f64_to_u64_clamped(f64::from(page.width_pt.max(1.0)) * scale);
        let h_u64 = f64_to_u64_clamped(f64::from(page.height_pt.max(1.0)) * scale);
        total = total.saturating_add(w_u64.saturating_mul(h_u64).saturating_mul(4));
    }
    total
}

fn reduction_pct(observed_bytes: usize, naive_bytes: u64) -> f64 {
    if naive_bytes == 0 {
        return 0.0;
    }
    let obs = u64::try_from(observed_bytes).unwrap_or(u64::MAX);
    let ratio = u64_to_f64_display(obs) / u64_to_f64_display(naive_bytes);
    ((1.0 - ratio) * 100.0).clamp(-999.0, 100.0)
}

fn mib(bytes: u64) -> f64 {
    u64_to_f64_display(bytes) / (1024.0 * 1024.0)
}

fn discover_bench_pdfium_dir() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("KITEPDF_PDFIUM_DIR") {
        let p = PathBuf::from(explicit);
        if p.exists() {
            return Some(p);
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let vendor_pdfium = manifest.join("../..").join("vendor").join("pdfium");
    let entries = fs::read_dir(&vendor_pdfium).ok()?;
    #[cfg(target_os = "linux")]
    let target_lib = "libpdfium.so";
    #[cfg(target_os = "windows")]
    let target_lib = "pdfium.dll";
    #[cfg(target_os = "macos")]
    let target_lib = "libpdfium.dylib";

    for entry in entries.flatten() {
        let dir = entry.path();
        if dir.join(target_lib).is_file() {
            return Some(dir);
        }
        if dir.join("lib").join(target_lib).is_file() {
            return Some(dir.join("lib"));
        }
    }
    None
}

fn discover_bench_models_dir() -> Option<PathBuf> {
    let candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("assets")
        .join("models");
    if candidate.is_dir() {
        Some(candidate)
    } else {
        kite_ui::ml_bridge::discover_models_dir()
    }
}

fn discover_bench_ort_dylib() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let venv_lib = workspace_root.join(".venv-ml").join("lib");
    let py_dirs = fs::read_dir(venv_lib).ok()?;
    for entry in py_dirs.flatten() {
        let capi = entry
            .path()
            .join("site-packages")
            .join("onnxruntime")
            .join("capi");
        if let Ok(files) = fs::read_dir(&capi) {
            for file in files.flatten() {
                let name = file.file_name();
                let s = name.to_string_lossy();
                if s.starts_with("libonnxruntime.so") && file.path().is_file() {
                    return Some(file.path());
                }
            }
        }
    }
    None
}

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("target")
        .join("bench-corpus")
}

fn write_pdf_if_missing<F>(path: &Path, mode: CorpusMode, build: F) -> Result<(), String>
where
    F: FnOnce() -> Result<Document, String>,
{
    if mode == CorpusMode::ReuseCached && path.is_file() {
        if let Ok(meta) = fs::metadata(path) {
            if meta.len() > 256 {
                return Ok(());
            }
        }
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| format!("failed creating {}: {err}", parent.display()))?;
    }
    let mut doc = build()?;
    doc.save(path)
        .map_err(|err| format!("failed writing synthetic PDF {}: {err}", path.display()))?;
    Ok(())
}

fn slide_page_operations(idx: u32, page_count: u32) -> Vec<Operation> {
    let palette_idx = f32::from(u8::try_from(idx % 6).unwrap_or(0)) / 5.0;
    vec![
        Operation::new("rg", vec![0.97.into(), 0.98.into(), 1.0.into()]),
        Operation::new(
            "re",
            vec![0.0.into(), 0.0.into(), 960.0.into(), 540.0.into()],
        ),
        Operation::new("f", vec![]),
        Operation::new(
            "rg",
            vec![
                (0.08 + 0.35 * palette_idx).into(),
                (0.24 + 0.25 * (1.0 - palette_idx)).into(),
                0.58.into(),
            ],
        ),
        Operation::new(
            "re",
            vec![0.0.into(), 430.0.into(), 960.0.into(), 110.0.into()],
        ),
        Operation::new("f", vec![]),
        Operation::new("rg", vec![0.88.into(), 0.93.into(), 0.99.into()]),
        Operation::new(
            "re",
            vec![48.0.into(), 72.0.into(), 410.0.into(), 310.0.into()],
        ),
        Operation::new("f", vec![]),
        Operation::new("rg", vec![0.93.into(), 0.96.into(), 0.91.into()]),
        Operation::new(
            "re",
            vec![492.0.into(), 72.0.into(), 420.0.into(), 310.0.into()],
        ),
        Operation::new("f", vec![]),
        Operation::new("BT", vec![]),
        Operation::new("rg", vec![1.0.into(), 1.0.into(), 1.0.into()]),
        Operation::new("Tf", vec!["F1".into(), 26.into()]),
        Operation::new("Td", vec![48.into(), 472.into()]),
        Operation::new(
            "Tj",
            vec![Object::string_literal(
                format!("KitePDF Benchmark Deck - Slide {} of {page_count}", idx + 1).into_bytes(),
            )],
        ),
        Operation::new("ET", vec![]),
        Operation::new("BT", vec![]),
        Operation::new("rg", vec![0.10.into(), 0.14.into(), 0.22.into()]),
        Operation::new("Tf", vec!["F1".into(), 16.into()]),
        Operation::new("Td", vec![72.into(), 330.into()]),
        Operation::new(
            "Tj",
            vec![Object::string_literal(
                format!("Architecture Metric {}: 512x512 Bounded FIFO Pool", idx + 1).into_bytes(),
            )],
        ),
        Operation::new("Td", vec![0.into(), (-34).into()]),
        Operation::new(
            "Tj",
            vec![Object::string_literal(
                b"LowPower integrated GPU preference keeps discrete GPU asleep".to_vec(),
            )],
        ),
        Operation::new("Td", vec![444.into(), 34.into()]),
        Operation::new(
            "Tj",
            vec![Object::string_literal(
                b"Deterministic Sketch-Vector annotations + ISO 32000 /AP".to_vec(),
            )],
        ),
        Operation::new("ET", vec![]),
    ]
}

fn build_synthetic_slides_pdf(page_count: u32) -> Result<Document, String> {
    let mut doc = Document::with_version("1.7");
    let pages_root_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
    });
    let resources_id = doc.add_object(dictionary! {
        "Font" => dictionary! { "F1" => font_id },
    });

    let mut kids: Vec<Object> = Vec::with_capacity(usize::try_from(page_count).unwrap_or(64));
    for idx in 0..page_count {
        let ops = slide_page_operations(idx, page_count);
        let content_bytes = Content { operations: ops }
            .encode()
            .map_err(|err| format!("failed encoding slide content: {err}"))?;
        let content_id = doc.add_object(Stream::new(dictionary! {}, content_bytes));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_root_id,
            "MediaBox" => vec![0.into(), 0.into(), 960.into(), 540.into()],
            "Resources" => resources_id,
            "Contents" => content_id,
        });
        kids.push(page_id.into());
    }

    doc.objects.insert(
        pages_root_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => i64::from(page_count),
            "Kids" => kids,
        }),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_root_id,
    });
    doc.trailer.set("Root", catalog_id);
    Ok(doc)
}

fn textbook_page_operations(idx: u32, page_count: u32, label: &str) -> Vec<Operation> {
    let topics = [
        "Theorem: Time-dependent Schrodinger wave equation and unitary evolution.",
        "Lagrangian mechanics derives conserved Noether currents on smooth manifolds.",
        "Eigenvalue decomposition optimizes sparse preconditioners in finite elements.",
        "Hamiltonian phase-space volume remains invariant under Liouville flow.",
    ];

    let mut ops = vec![
        Operation::new("BT", vec![]),
        Operation::new("rg", vec![0.06.into(), 0.09.into(), 0.14.into()]),
        Operation::new("Tf", vec!["F1".into(), 14.into()]),
        Operation::new("Td", vec![54.into(), 786.into()]),
        Operation::new(
            "Tj",
            vec![Object::string_literal(
                format!(
                    "{label} - Section {} (Page {} of {page_count})",
                    (idx / 20) + 1,
                    idx + 1
                )
                .into_bytes(),
            )],
        ),
        Operation::new("Tf", vec!["F1".into(), 10.into()]),
        Operation::new("Td", vec![0.into(), (-28).into()]),
    ];

    for line_idx in 0..22u32 {
        let topic = topics[usize::try_from((idx + line_idx) % 4).unwrap_or(0)];
        ops.push(Operation::new(
            "Tj",
            vec![Object::string_literal(
                format!("[p{}.{}] {topic}", idx + 1, line_idx + 1).into_bytes(),
            )],
        ));
        ops.push(Operation::new("Td", vec![0.into(), (-28).into()]));
    }
    ops.push(Operation::new("ET", vec![]));
    ops
}

fn build_chapter_outlines(doc: &mut Document, page_ids: &[ObjectId]) -> ObjectId {
    let outlines_id = doc.new_object_id();
    let mut chapter_ids = Vec::new();
    for (chapter_idx, start_page) in (0..page_ids.len()).step_by(20).enumerate() {
        let item_id = doc.add_object(dictionary! {
            "Title" => Object::string_literal(format!("Chapter {}: Foundations", chapter_idx + 1)),
            "Parent" => outlines_id,
            "Dest" => vec![page_ids[start_page].into(), Object::Name(b"Fit".to_vec())],
        });
        chapter_ids.push(item_id);
    }

    for i in 0..chapter_ids.len() {
        let current = chapter_ids[i];
        if let Ok(Object::Dictionary(dict)) = doc.get_object_mut(current) {
            if i > 0 {
                dict.set("Prev", chapter_ids[i - 1]);
            }
            if i + 1 < chapter_ids.len() {
                dict.set("Next", chapter_ids[i + 1]);
            }
        }
    }

    let mut outlines_dict = dictionary! {
        "Type" => "Outlines",
        "Count" => i64::try_from(chapter_ids.len()).unwrap_or(0),
    };
    if let (Some(&first), Some(&last)) = (chapter_ids.first(), chapter_ids.last()) {
        outlines_dict.set("First", first);
        outlines_dict.set("Last", last);
    }
    doc.objects
        .insert(outlines_id, Object::Dictionary(outlines_dict));
    outlines_id
}

fn build_synthetic_textbook_pdf(page_count: u32, label: &str) -> Result<Document, String> {
    let mut doc = Document::with_version("1.7");
    let pages_root_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
    });
    let resources_id = doc.add_object(dictionary! {
        "Font" => dictionary! { "F1" => font_id },
    });

    let count_usize = usize::try_from(page_count).unwrap_or(64);
    let mut kids: Vec<Object> = Vec::with_capacity(count_usize);
    let mut page_ids: Vec<ObjectId> = Vec::with_capacity(count_usize);

    for idx in 0..page_count {
        let ops = textbook_page_operations(idx, page_count, label);
        let content_bytes = Content { operations: ops }
            .encode()
            .map_err(|err| format!("failed encoding textbook content: {err}"))?;
        let content_id = doc.add_object(Stream::new(dictionary! {}, content_bytes));

        let mut annots: Vec<Object> = Vec::new();
        if idx % 10 == 0 {
            let link_id = doc.add_object(dictionary! {
                "Type" => "Annot",
                "Subtype" => "Link",
                "Rect" => vec![54.into(), 48.into(), 280.into(), 66.into()],
                "A" => dictionary! {
                    "S" => "URI",
                    "URI" => Object::string_literal(format!("https://example.org/{label}/p{}", idx + 1)),
                },
            });
            annots.push(link_id.into());
        }

        let mut page_dict = dictionary! {
            "Type" => "Page",
            "Parent" => pages_root_id,
            "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
            "Resources" => resources_id,
            "Contents" => content_id,
        };
        if !annots.is_empty() {
            page_dict.set("Annots", annots);
        }
        let page_id = doc.add_object(page_dict);
        page_ids.push(page_id);
        kids.push(page_id.into());
    }

    let outlines_id = build_chapter_outlines(&mut doc, &page_ids);
    doc.objects.insert(
        pages_root_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => i64::from(page_count),
            "Kids" => kids,
        }),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_root_id,
        "Outlines" => outlines_id,
    });
    doc.trailer.set("Root", catalog_id);
    Ok(doc)
}

fn prepare_corpus(mode: CorpusMode) -> Result<(PathBuf, PathBuf, Vec<PathBuf>), String> {
    let dir = corpus_dir();
    let slides = dir.join("slides_50p.pdf");
    let textbook = dir.join("textbook_300p.pdf");
    write_pdf_if_missing(&slides, mode, || {
        build_synthetic_slides_pdf(SLIDE_PAGE_COUNT)
    })?;
    write_pdf_if_missing(&textbook, mode, || {
        build_synthetic_textbook_pdf(TEXTBOOK_PAGE_COUNT, "AcademicTextbook")
    })?;

    let mut study_tabs = Vec::with_capacity(STUDY_TAB_COUNT);
    for idx in 0..STUDY_TAB_COUNT {
        let path = dir.join(format!("study_tab_{:02}.pdf", idx + 1));
        let label = format!("StudyTab{}", idx + 1);
        write_pdf_if_missing(&path, mode, || {
            build_synthetic_textbook_pdf(STUDY_TAB_PAGES, &label)
        })?;
        study_tabs.push(path);
    }

    Ok((slides, textbook, study_tabs))
}

fn run_scroll_sweep(
    engine: &PdfEngine,
    doc_id: DocId,
    layouts: &[PageLayoutRect],
    total_h_px: f32,
    config: TileComposeConfig,
    image_cache: &mut TileImageCache,
) -> Result<(Vec<f64>, f64, usize), String> {
    let mut step_times_ms = Vec::new();
    let mut peak_bytes = engine
        .cache_stats()
        .map_err(|err| err.to_string())?
        .current_bytes;
    let max_scroll_y = (total_h_px - VIEWPORT_H_PX).max(0.0);
    let mut scroll_y = 0.0_f32;
    let t_sweep = Instant::now();

    loop {
        let t_step = Instant::now();
        let _tiles = compose_visible_tiles_in_viewport_cached(
            engine,
            doc_id,
            layouts,
            ViewportWindow {
                scroll_x_px: 0.0,
                scroll_y_px: scroll_y,
                width_px: VIEWPORT_W_PX,
                height_px: VIEWPORT_H_PX,
            },
            config,
            image_cache,
        )
        .map_err(|err| format!("compose_visible_tiles failed: {err}"))?;
        step_times_ms.push(duration_ms(t_step.elapsed()));

        let stats = engine.cache_stats().map_err(|err| err.to_string())?;
        peak_bytes = peak_bytes.max(stats.current_bytes);

        if scroll_y >= max_scroll_y {
            break;
        }
        scroll_y = (scroll_y + SCROLL_STEP_PX).min(max_scroll_y);
    }

    Ok((step_times_ms, duration_ms(t_sweep.elapsed()), peak_bytes))
}

fn run_zoom_cycle(
    engine: &PdfEngine,
    doc_id: DocId,
    pages: &[PageMetrics],
    layouts_100: &[PageLayoutRect],
    preset: RenderPreset,
    image_cache: &mut TileImageCache,
) -> Result<(f64, usize), String> {
    if pages.is_empty() {
        return Ok((0.0, 0));
    }
    let mut peak_bytes = 0usize;
    let t_zoom = Instant::now();
    let (layouts_250, _) =
        compute_page_layouts(pages, ReadingMode::Continuous, 250, 0, VIEWPORT_W_PX);
    let config_250 = TileComposeConfig {
        zoom_pct: 250,
        preset,
        rotation_steps_cw: 0,
        filters: TileFilterOptions::default(),
    };
    for layout in layouts_250.iter().take(6) {
        let _ = compose_visible_tiles_in_viewport_cached(
            engine,
            doc_id,
            &layouts_250,
            ViewportWindow {
                scroll_x_px: 0.0,
                scroll_y_px: layout.y_px,
                width_px: VIEWPORT_W_PX,
                height_px: VIEWPORT_H_PX,
            },
            config_250,
            image_cache,
        )
        .map_err(|err| format!("zoom 250% compose failed: {err}"))?;
        let stats = engine.cache_stats().map_err(|err| err.to_string())?;
        peak_bytes = peak_bytes.max(stats.current_bytes);
    }

    let config_100 = TileComposeConfig {
        zoom_pct: 100,
        preset,
        rotation_steps_cw: 0,
        filters: TileFilterOptions::default(),
    };
    let _ = compose_visible_tiles_in_viewport_cached(
        engine,
        doc_id,
        layouts_100,
        ViewportWindow {
            scroll_x_px: 0.0,
            scroll_y_px: 0.0,
            width_px: VIEWPORT_W_PX,
            height_px: VIEWPORT_H_PX,
        },
        config_100,
        image_cache,
    )
    .map_err(|err| format!("zoom return 100% failed: {err}"))?;
    Ok((duration_ms(t_zoom.elapsed()), peak_bytes))
}

fn resolve_preset(
    engine: &PdfEngine,
    doc_id: DocId,
    pages: &[PageMetrics],
    selection: PresetSelection,
) -> Result<(RenderPreset, String, usize), String> {
    let first_page_pt = pages.first().map_or_else(
        || String::from("0x0 pt"),
        |p| format!("{:.0}x{:.0} pt", p.width_pt, p.height_pt),
    );
    let page0_text_chars = if pages.is_empty() {
        0
    } else {
        engine
            .extract_page_text(doc_id, 0)
            .map_err(|err| format!("extract_page_text(0) failed: {err}"))?
            .len()
    };
    let preset = match selection {
        PresetSelection::Fixed(p) => p,
        PresetSelection::Auto => {
            let is_landscape_slide = pages
                .first()
                .is_some_and(|p| p.width_pt > p.height_pt * 1.15);
            if is_landscape_slide {
                RenderPreset::PresentationGraphics
            } else if page0_text_chars < 20 {
                RenderPreset::ScannedNotes
            } else {
                RenderPreset::TypedAcademic
            }
        }
    };
    Ok((preset, first_page_pt, page0_text_chars))
}

fn benchmark_single_document(
    engine: &PdfEngine,
    name: &str,
    path: &Path,
    preset_sel: PresetSelection,
    search_query: &str,
    zoom_mode: ZoomBenchMode,
) -> Result<WorkloadReport, String> {
    let file_size_bytes = fs::metadata(path).map_or(0, |m| m.len());
    let start_stats = engine.cache_stats().map_err(|err| err.to_string())?;
    let t_open = Instant::now();
    let (doc_id, _meta, pages) = engine
        .open_file(path, None)
        .map_err(|err| format!("open_file({name}) failed: {err}"))?;
    let open_ms = duration_ms(t_open.elapsed());

    let (preset, first_page_pt, page0_text_chars) =
        resolve_preset(engine, doc_id, &pages, preset_sel)?;

    let t_query = Instant::now();
    let outline_nodes = engine
        .outline_tree(doc_id)
        .map_err(|err| format!("outline_tree({name}) failed: {err}"))?
        .len();
    let links_page0 = engine
        .extract_page_links(doc_id, 0)
        .map_err(|err| format!("extract_page_links({name}) failed: {err}"))?
        .len();
    let search_hits = engine
        .search_text(doc_id, search_query, 100)
        .map_err(|err| format!("search_text({name}) failed: {err}"))?
        .len();
    let query_ms = duration_ms(t_query.elapsed());

    let (layouts_100, total_h_100) =
        compute_page_layouts(&pages, ReadingMode::Continuous, 100, 0, VIEWPORT_W_PX);
    let mut image_cache = TileImageCache::default();
    let config_100 = TileComposeConfig {
        zoom_pct: 100,
        preset,
        rotation_steps_cw: 0,
        filters: TileFilterOptions::default(),
    };

    let (mut step_times_ms, scroll_total_ms, sweep_peak) = run_scroll_sweep(
        engine,
        doc_id,
        &layouts_100,
        total_h_100,
        config_100,
        &mut image_cache,
    )?;

    let (zoom_cycle_ms, zoom_peak) = match zoom_mode {
        ZoomBenchMode::Skip => (0.0, 0),
        ZoomBenchMode::Cycle100To250To100 => run_zoom_cycle(
            engine,
            doc_id,
            &pages,
            &layouts_100,
            preset,
            &mut image_cache,
        )?,
    };

    let final_stats = engine.cache_stats().map_err(|err| err.to_string())?;
    let tile_cache_peak = sweep_peak.max(zoom_peak).max(final_stats.current_bytes);
    let naive_100 = naive_full_rgba_bytes(&pages, 100);
    let naive_250 = naive_full_rgba_bytes(&pages, 250);
    let heap = dhat::HeapStats::get();
    let (vm_rss_kib, vm_hwm_kib) = read_proc_status_kib();

    let scroll_step_p50_ms = percentile_pct(&mut step_times_ms, 50);
    let scroll_step_p95_ms = percentile_pct(&mut step_times_ms, 95);
    let scroll_step_max_ms = percentile_pct(&mut step_times_ms, 100);
    let page_count_u32 = u32::try_from(pages.len()).unwrap_or(u32::MAX);

    image_cache.clear();
    engine
        .close_document(doc_id)
        .map_err(|err| format!("close_document({name}) failed: {err}"))?;

    Ok(WorkloadReport {
        name: name.to_owned(),
        preset: format!("{preset:?}"),
        pages: page_count_u32,
        file_size_bytes,
        first_page_pt,
        page0_text_chars,
        open_ms,
        query_ms,
        outline_nodes,
        search_hits,
        links_page0,
        scroll_steps: step_times_ms.len(),
        scroll_total_ms,
        scroll_step_p50_ms,
        scroll_step_p95_ms,
        scroll_step_max_ms,
        zoom_cycle_ms,
        tile_cache_peak_bytes: tile_cache_peak,
        tile_cache_cap_bytes: final_stats.max_bytes,
        tile_cache_hits: final_stats.hits.saturating_sub(start_stats.hits),
        tile_cache_misses: final_stats.misses.saturating_sub(start_stats.misses),
        tile_cache_evictions: final_stats.evictions.saturating_sub(start_stats.evictions),
        naive_100pct_rgba_bytes: naive_100,
        naive_250pct_rgba_bytes: naive_250,
        tile_vs_naive_100pct_reduction_pct: reduction_pct(tile_cache_peak, naive_100),
        tile_vs_naive_250pct_reduction_pct: reduction_pct(tile_cache_peak, naive_250),
        dhat_curr_bytes: heap.curr_bytes,
        dhat_max_bytes: heap.max_bytes,
        vm_rss_kib,
        vm_hwm_kib,
    })
}

struct OpenStudyTab {
    doc_id: DocId,
    pages: Vec<PageMetrics>,
    layouts: Vec<PageLayoutRect>,
}

fn open_study_tabs(
    engine: &PdfEngine,
    paths: &[PathBuf],
) -> Result<(Vec<OpenStudyTab>, Vec<PageMetrics>, u32), String> {
    let mut tabs = Vec::with_capacity(paths.len());
    let mut all_pages = Vec::new();
    let mut total_pages: u32 = 0;
    for path in paths {
        let (doc_id, _meta, pages) = engine
            .open_file(path, None)
            .map_err(|err| format!("5-tab open_file failed: {err}"))?;
        total_pages = total_pages.saturating_add(u32::try_from(pages.len()).unwrap_or(0));
        all_pages.extend(pages.iter().copied());
        let (layouts, _) =
            compute_page_layouts(&pages, ReadingMode::Continuous, 100, 0, VIEWPORT_W_PX);
        tabs.push(OpenStudyTab {
            doc_id,
            pages,
            layouts,
        });
    }
    Ok((tabs, all_pages, total_pages))
}

fn run_study_tab_switches(
    engine: &PdfEngine,
    tabs: &[OpenStudyTab],
    config: TileComposeConfig,
    image_cache: &mut TileImageCache,
) -> Result<(Vec<f64>, f64, usize), String> {
    let mut step_times_ms = Vec::new();
    let mut tile_cache_peak = 0usize;
    let t_sweep = Instant::now();
    for round in 0..3usize {
        for tab_idx in 0..tabs.len() {
            let prev_idx = (tab_idx + tabs.len() - 1) % tabs.len();
            let prev_doc = tabs[prev_idx].doc_id;
            let curr = &tabs[tab_idx];
            let page_idx = (round * 4).min(curr.pages.len().saturating_sub(1));
            let y_px = curr.layouts[page_idx].y_px;

            let t_step = Instant::now();
            if round > 0 || tab_idx > 0 {
                let _ = engine.shed_inactive_doc(prev_doc, PageIndex::try_from(0).ok());
                image_cache.remove_doc(prev_doc);
            }
            let _ = compose_visible_tiles_in_viewport_cached(
                engine,
                curr.doc_id,
                &curr.layouts,
                ViewportWindow {
                    scroll_x_px: 0.0,
                    scroll_y_px: y_px,
                    width_px: VIEWPORT_W_PX,
                    height_px: VIEWPORT_H_PX,
                },
                config,
                image_cache,
            )
            .map_err(|err| format!("5-tab switch compose failed: {err}"))?;
            step_times_ms.push(duration_ms(t_step.elapsed()));

            let stats = engine.cache_stats().map_err(|err| err.to_string())?;
            tile_cache_peak = tile_cache_peak.max(stats.current_bytes);
        }
    }
    Ok((
        step_times_ms,
        duration_ms(t_sweep.elapsed()),
        tile_cache_peak,
    ))
}

fn run_study_split_pane(
    engine: &PdfEngine,
    tabs: &[OpenStudyTab],
    config: TileComposeConfig,
    image_cache: &mut TileImageCache,
) -> Result<f64, String> {
    let t_split = Instant::now();
    if tabs.len() >= 2 {
        let half_vp = ViewportWindow {
            scroll_x_px: 0.0,
            scroll_y_px: 0.0,
            width_px: VIEWPORT_W_PX * 0.5,
            height_px: VIEWPORT_H_PX,
        };
        let _ = compose_visible_tiles_in_viewport_cached(
            engine,
            tabs[0].doc_id,
            &tabs[0].layouts,
            half_vp,
            config,
            image_cache,
        )
        .map_err(|err| format!("split-pane left compose failed: {err}"))?;
        let _ = compose_visible_tiles_in_viewport_cached(
            engine,
            tabs[1].doc_id,
            &tabs[1].layouts,
            half_vp,
            config,
            image_cache,
        )
        .map_err(|err| format!("split-pane right compose failed: {err}"))?;
    }
    Ok(duration_ms(t_split.elapsed()))
}

fn benchmark_five_tab_session(
    engine: &PdfEngine,
    paths: &[PathBuf],
) -> Result<WorkloadReport, String> {
    let t_open = Instant::now();
    let (tabs, all_pages, total_pages) = open_study_tabs(engine, paths)?;
    let open_ms = duration_ms(t_open.elapsed());

    let mut image_cache = TileImageCache::default();
    let config = TileComposeConfig {
        zoom_pct: 100,
        preset: RenderPreset::TypedAcademic,
        rotation_steps_cw: 0,
        filters: TileFilterOptions::default(),
    };

    let (mut step_times_ms, switch_total_ms, switch_peak) =
        run_study_tab_switches(engine, &tabs, config, &mut image_cache)?;
    let split_ms = run_study_split_pane(engine, &tabs, config, &mut image_cache)?;
    let scroll_total_ms = switch_total_ms + split_ms;

    let final_stats = engine.cache_stats().map_err(|err| err.to_string())?;
    let tile_cache_peak = switch_peak.max(final_stats.current_bytes);
    let naive_100 = naive_full_rgba_bytes(&all_pages, 100);
    let naive_250 = naive_full_rgba_bytes(&all_pages, 250);
    let heap = dhat::HeapStats::get();
    let (vm_rss_kib, vm_hwm_kib) = read_proc_status_kib();

    let scroll_step_p50_ms = percentile_pct(&mut step_times_ms, 50);
    let scroll_step_p95_ms = percentile_pct(&mut step_times_ms, 95);
    let scroll_step_max_ms = percentile_pct(&mut step_times_ms, 100);

    image_cache.clear();
    for tab in tabs {
        engine
            .close_document(tab.doc_id)
            .map_err(|err| format!("5-tab close_document failed: {err}"))?;
    }

    Ok(WorkloadReport {
        name: format!("5-Tab Simultaneous Session ({STUDY_TAB_COUNT} open tabs + Split-Pane)"),
        preset: String::from("TypedAcademic"),
        pages: total_pages,
        file_size_bytes: paths
            .iter()
            .filter_map(|p| fs::metadata(p).ok().map(|m| m.len()))
            .sum(),
        first_page_pt: String::from("595x842 pt"),
        page0_text_chars: 0,
        open_ms,
        query_ms: split_ms,
        outline_nodes: 0,
        search_hits: 0,
        links_page0: 0,
        scroll_steps: step_times_ms.len(),
        scroll_total_ms,
        scroll_step_p50_ms,
        scroll_step_p95_ms,
        scroll_step_max_ms,
        zoom_cycle_ms: 0.0,
        tile_cache_peak_bytes: tile_cache_peak,
        tile_cache_cap_bytes: final_stats.max_bytes,
        tile_cache_hits: final_stats.hits,
        tile_cache_misses: final_stats.misses,
        tile_cache_evictions: final_stats.evictions,
        naive_100pct_rgba_bytes: naive_100,
        naive_250pct_rgba_bytes: naive_250,
        tile_vs_naive_100pct_reduction_pct: reduction_pct(tile_cache_peak, naive_100),
        tile_vs_naive_250pct_reduction_pct: reduction_pct(tile_cache_peak, naive_250),
        dhat_curr_bytes: heap.curr_bytes,
        dhat_max_bytes: heap.max_bytes,
        vm_rss_kib,
        vm_hwm_kib,
    })
}

struct OcrBenchTelemetry {
    status: String,
    asset_kind: String,
    load_ms: Option<f64>,
    infer_ms: Option<f64>,
    rss_before_kib: Option<u64>,
    rss_loaded_kib: Option<u64>,
    rss_after_unload_kib: Option<u64>,
    unloaded_cleanly: bool,
}

fn benchmark_ocr_session(dir: &Path) -> Result<OcrBenchTelemetry, String> {
    let ppocr_model = dir.join("en_PP-OCRv4_rec_infer.onnx");
    let ppocr_dict = dir.join("ppocr_en_dict.txt");
    let (ocr_model, ocr_dict, asset_kind) = if ppocr_model.is_file() && ppocr_dict.is_file() {
        (
            ppocr_model,
            ppocr_dict,
            String::from("en_PP-OCRv4_rec_infer"),
        )
    } else {
        (
            dir.join("ocr_rec_fixture.onnx"),
            dir.join("ocr_dict.txt"),
            String::from("ocr_rec_fixture"),
        )
    };

    let (rss_before_kib, _) = read_proc_status_kib();
    let Some(ort_dylib) = discover_bench_ort_dylib() else {
        return Ok(OcrBenchTelemetry {
            status: String::from("skipped (ORT_DYLIB_PATH not present)"),
            asset_kind,
            load_ms: None,
            infer_ms: None,
            rss_before_kib,
            rss_loaded_kib: None,
            rss_after_unload_kib: None,
            unloaded_cleanly: true,
        });
    };

    if !ocr_model.is_file() || !ocr_dict.is_file() {
        return Ok(OcrBenchTelemetry {
            status: String::from("skipped (OCR ONNX asset missing)"),
            asset_kind,
            load_ms: None,
            infer_ms: None,
            rss_before_kib,
            rss_loaded_kib: None,
            rss_after_unload_kib: None,
            unloaded_cleanly: true,
        });
    }

    let mut cfg = OcrConfig::new(ocr_model, ocr_dict);
    cfg.runtime_dylib_path = Some(ort_dylib);
    let mut ocr_engine = SelectionOcrEngine::new(cfg);

    let t_ocr_load = Instant::now();
    ocr_engine
        .ensure_loaded()
        .map_err(|err| format!("SelectionOcrEngine::ensure_loaded failed: {err}"))?;
    let load_ms = duration_ms(t_ocr_load.elapsed());
    let (rss_loaded_kib, _) = read_proc_status_kib();

    let mut patch = RgbaImage::from_pixel(240, 48, Rgba([255, 255, 255, 255]));
    for x in 20..220u32 {
        for y in 18..28u32 {
            if (x / 12) % 2 == 0 {
                patch.put_pixel(x, y, Rgba([18, 22, 28, 255]));
            }
        }
    }

    let t_ocr_infer = Instant::now();
    let _ = ocr_engine
        .recognize_region(&patch)
        .map_err(|err| format!("SelectionOcrEngine::recognize_region failed: {err}"))?;
    let infer_ms = duration_ms(t_ocr_infer.elapsed());

    let unloaded_cleanly = ocr_engine.unload() && !ocr_engine.is_loaded();
    let (rss_after_unload_kib, _) = read_proc_status_kib();

    Ok(OcrBenchTelemetry {
        status: String::from("ok"),
        asset_kind,
        load_ms: Some(load_ms),
        infer_ms: Some(infer_ms),
        rss_before_kib,
        rss_loaded_kib,
        rss_after_unload_kib,
        unloaded_cleanly,
    })
}

fn benchmark_ml(models_dir: Option<&Path>) -> Result<MlBenchReport, String> {
    let dir = models_dir
        .ok_or_else(|| String::from("assets/models directory not found for ML benchmark"))?;
    let stroke_model_path = dir.join("stroke_math_snap.onnx");
    let stroke_vocab_path = dir.join("stroke_vocab.json");
    let stroke_model_bytes = usize::try_from(
        fs::metadata(&stroke_model_path)
            .map_err(|err| format!("missing {}: {err}", stroke_model_path.display()))?
            .len(),
    )
    .unwrap_or(usize::MAX);

    let snap_engine = MathSnapEngine::load(&stroke_model_path, &stroke_vocab_path)
        .map_err(|err| format!("MathSnapEngine::load failed: {err}"))?;

    let mut samples = Vec::with_capacity(32);
    for i in 0..32u16 {
        let t = f32::from(i) / 31.0;
        let x = 100.0 + (1.0 - t) * 40.0 + if i > 20 { 40.0 * (t - 0.6) } else { 0.0 };
        let y = 120.0 + t * 80.0;
        samples.push(if i + 1 == 32 {
            StrokeSample::up(x, y)
        } else {
            StrokeSample::down(x, y)
        });
    }

    for _ in 0..5 {
        let _ = snap_engine
            .recognize(&samples, 3)
            .map_err(|err| format!("stroke warmup failed: {err}"))?;
    }

    let stroke_iterations = 50usize;
    let mut stroke_times_ms = Vec::with_capacity(stroke_iterations);
    for _ in 0..stroke_iterations {
        let t = Instant::now();
        let _ = snap_engine
            .recognize(&samples, 3)
            .map_err(|err| format!("stroke recognize failed: {err}"))?;
        stroke_times_ms.push(duration_ms(t.elapsed()));
    }

    let stroke_p50_ms = percentile_pct(&mut stroke_times_ms, 50);
    let stroke_p95_ms = percentile_pct(&mut stroke_times_ms, 95);
    let stroke_max_ms = percentile_pct(&mut stroke_times_ms, 100);
    let stroke_vocab_len = snap_engine.vocab_len();
    drop(snap_engine);

    let ocr = benchmark_ocr_session(dir)?;
    Ok(MlBenchReport {
        stroke_model_bytes,
        stroke_model_within_10mb_budget: stroke_model_bytes <= MAX_STROKE_MODEL_BYTES,
        stroke_vocab_len,
        stroke_iterations,
        stroke_p50_ms,
        stroke_p95_ms,
        stroke_max_ms,
        ocr_status: ocr.status,
        ocr_asset_kind: ocr.asset_kind,
        ocr_load_ms: ocr.load_ms,
        ocr_infer_ms: ocr.infer_ms,
        ocr_rss_before_kib: ocr.rss_before_kib,
        ocr_rss_loaded_kib: ocr.rss_loaded_kib,
        ocr_rss_after_unload_kib: ocr.rss_after_unload_kib,
        ocr_unloaded_cleanly: ocr.unloaded_cleanly,
    })
}

fn build_benchmark_sketch_document(page_count: u32) -> SketchDocument {
    let mut sketch = SketchDocument::new();
    let mut next_id = 1u64;
    for p in 0..page_count {
        sketch.add_element(SketchElement {
            id: next_id,
            page_index: p,
            seed: next_id * 17,
            kind: SketchKind::Rectangle {
                bounds: PageRectPt {
                    left: 60.0,
                    top: 120.0,
                    right: 260.0,
                    bottom: 210.0,
                },
                corner_radius_pt: 8.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                fill: Some(Rgba8::new(59, 130, 246, 80)),
                fill_style: FillStyle::Hachure,
                ..SketchStyle::default()
            },
        });
        next_id += 1;

        sketch.add_element(SketchElement {
            id: next_id,
            page_index: p,
            seed: next_id * 17,
            kind: SketchKind::Callout {
                bounds: PageRectPt {
                    left: 300.0,
                    top: 120.0,
                    right: 510.0,
                    bottom: 195.0,
                },
                tail: Some(Point2D { x: 265.0, y: 165.0 }),
                text: format!("Note {p}: Verify theorem"),
                font: SketchFontFamily::HandLettered,
                font_size_pt: 13.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                fill_style: FillStyle::CrossHatch,
                stroke_pattern: StrokePattern::Dashed,
                ..SketchStyle::default()
            },
        });
        next_id += 1;

        let ink = (0..14u16)
            .map(|s| {
                let sf = f32::from(s);
                InkSample {
                    point: Point2D {
                        x: 80.0 + sf * 12.0,
                        y: 260.0 + (sf * 0.5).sin() * 14.0,
                    },
                    pressure: 0.72,
                    timestamp_ms: u64::from(s) * 16,
                }
            })
            .collect();
        sketch.add_element(SketchElement {
            id: next_id,
            page_index: p,
            seed: next_id * 17,
            kind: SketchKind::Ink { samples: ink },
            style: SketchStyle::default(),
        });
        next_id += 1;

        sketch.add_element(SketchElement {
            id: next_id,
            page_index: p,
            seed: next_id * 17,
            kind: SketchKind::Line {
                start: Point2D { x: 80.0, y: 310.0 },
                end: Point2D { x: 340.0, y: 310.0 },
                arrow: ArrowHeadStyle::Single,
            },
            style: SketchStyle::default(),
        });
        next_id += 1;
    }
    sketch
}

fn benchmark_sketch_export() -> Result<SketchExportReport, String> {
    let base_pages = 10u32;
    let mut base_doc = build_synthetic_textbook_pdf(base_pages, "SketchExportBase")?;
    let mut base_bytes = Vec::new();
    base_doc
        .save_to(&mut base_bytes)
        .map_err(|err| format!("failed saving export base PDF: {err}"))?;

    let sketch = build_benchmark_sketch_document(base_pages);
    let annotation_count = sketch.elements.len();
    let export_iterations = 10usize;
    let mut times_ms = Vec::with_capacity(export_iterations);
    let mut last_len = 0usize;
    for _ in 0..export_iterations {
        let t = Instant::now();
        let out = save_annotations_to_pdf_bytes(&base_bytes, &sketch)
            .map_err(|err| format!("save_annotations_to_pdf_bytes failed: {err}"))?;
        last_len = out.len();
        times_ms.push(duration_ms(t.elapsed()));
    }

    Ok(SketchExportReport {
        base_pdf_pages: base_pages,
        annotation_count,
        export_iterations,
        export_p50_ms: percentile_pct(&mut times_ms, 50),
        export_p95_ms: percentile_pct(&mut times_ms, 95),
        output_pdf_bytes: last_len,
    })
}

fn print_human_summary(report: &BenchmarkSuiteReport) {
    println!("==============================================================================");
    println!(
        "KitePDF Automated Release Benchmark ({}, {}/{})",
        report.build_profile, report.target_os, report.target_arch
    );
    println!(
        "Engine init: {:.2} ms | GPU PowerPreference: {} ({} WGPU adapters probed)",
        report.engine_init_ms, report.gpu_power_preference, report.gpu_adapter_count
    );
    println!("------------------------------------------------------------------------------");

    for w in &report.workloads {
        println!(
            "[{}] ({} pages, {}, {:.1} KiB, page0_chars={}, preset={})",
            w.name,
            w.pages,
            w.first_page_pt,
            u64_to_f64_display(w.file_size_bytes) / 1024.0,
            w.page0_text_chars,
            w.preset
        );
        println!(
            "  Open: {:.2} ms | Search/Outline/Links: {:.2} ms (outlines={}, hits={}, page0_links={})",
            w.open_ms, w.query_ms, w.outline_nodes, w.search_hits, w.links_page0
        );
        println!(
            "  Scroll sweep ({} steps): total {:.2} ms | p50 {:.2} ms | p95 {:.2} ms | max {:.2} ms | zoom 100->250->100%: {:.2} ms",
            w.scroll_steps,
            w.scroll_total_ms,
            w.scroll_step_p50_ms,
            w.scroll_step_p95_ms,
            w.scroll_step_max_ms,
            w.zoom_cycle_ms
        );
        println!(
            "  Tile pool peak: {:.2} MiB / {:.2} MiB cap | hits={} misses={} evictions={}",
            mib(u64::try_from(w.tile_cache_peak_bytes).unwrap_or(0)),
            mib(u64::try_from(w.tile_cache_cap_bytes).unwrap_or(0)),
            w.tile_cache_hits,
            w.tile_cache_misses,
            w.tile_cache_evictions
        );
        println!(
            "  Naive uncompressed full-doc RGBA: {:.2} MiB @100% ({:.1}% tile reduction), {:.2} MiB @250% ({:.1}% tile reduction)",
            mib(w.naive_100pct_rgba_bytes),
            w.tile_vs_naive_100pct_reduction_pct,
            mib(w.naive_250pct_rgba_bytes),
            w.tile_vs_naive_250pct_reduction_pct
        );
        let mut mem_line = format!(
            "  Process heap/RSS: dhat_curr={:.2} MiB, dhat_max={:.2} MiB",
            mib(u64::try_from(w.dhat_curr_bytes).unwrap_or(0)),
            mib(u64::try_from(w.dhat_max_bytes).unwrap_or(0)),
        );
        if let (Some(rss), Some(hwm)) = (w.vm_rss_kib, w.vm_hwm_kib) {
            let _ = write!(
                mem_line,
                ", VmRSS={:.2} MiB, VmHWM={:.2} MiB",
                u64_to_f64_display(rss) / 1024.0,
                u64_to_f64_display(hwm) / 1024.0
            );
        }
        println!("{mem_line}");
    }

    let ml = &report.ml_microbenchmarks;
    println!("------------------------------------------------------------------------------");
    println!(
        "[Edge ML] tract-onnx stroke model: {} bytes (<= 10 MiB: {}), vocab={}, n={}",
        ml.stroke_model_bytes,
        ml.stroke_model_within_10mb_budget,
        ml.stroke_vocab_len,
        ml.stroke_iterations
    );
    println!(
        "  Stroke snap latency: p50 {:.3} ms | p95 {:.3} ms | max {:.3} ms (contract < 10 ms)",
        ml.stroke_p50_ms, ml.stroke_p95_ms, ml.stroke_max_ms
    );
    println!(
        "  On-demand ort OCR ({}, status={}): load={:?} ms, infer={:?} ms, unloaded_cleanly={}",
        ml.ocr_asset_kind, ml.ocr_status, ml.ocr_load_ms, ml.ocr_infer_ms, ml.ocr_unloaded_cleanly
    );

    let sk = &report.sketch_export;
    println!(
        "[ISO 32000 /AP Export] {} annotations on {} pages (n={}): p50 {:.2} ms | p95 {:.2} ms | output {} bytes",
        sk.annotation_count,
        sk.base_pdf_pages,
        sk.export_iterations,
        sk.export_p50_ms,
        sk.export_p95_ms,
        sk.output_pdf_bytes
    );
    println!("==============================================================================");
}

fn verify_contract_assertions(report: &BenchmarkSuiteReport) -> Result<(), String> {
    for w in &report.workloads {
        if w.tile_cache_peak_bytes > w.tile_cache_cap_bytes {
            return Err(format!(
                "workload '{}' exceeded tile cache cap: {} > {}",
                w.name, w.tile_cache_peak_bytes, w.tile_cache_cap_bytes
            ));
        }
    }
    if !report.ml_microbenchmarks.stroke_model_within_10mb_budget {
        return Err(format!(
            "stroke model exceeded 10 MiB contract: {} bytes",
            report.ml_microbenchmarks.stroke_model_bytes
        ));
    }
    if report.ml_microbenchmarks.stroke_p95_ms >= 10.0 {
        return Err(format!(
            "stroke snap p95 latency ({:.3} ms) exceeded < 10 ms contract",
            report.ml_microbenchmarks.stroke_p95_ms
        ));
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let Some(cli) = parse_cli()? else {
        return Ok(());
    };

    let _profiler = dhat::Profiler::builder().testing().build();

    let corpus_mode = if cli.regenerate {
        CorpusMode::Regenerate
    } else {
        CorpusMode::ReuseCached
    };
    let (slides_path, textbook_path, study_paths) = prepare_corpus(corpus_mode)?;
    let pdfium_dir = discover_bench_pdfium_dir();
    let models_dir = discover_bench_models_dir();

    let wgpu_settings = gpu::low_power_wgpu_settings();
    let adapters = gpu::probe_low_power_adapters();

    let t_engine = Instant::now();
    let engine = PdfEngine::new(PdfEngineConfig {
        cache_config: CacheConfig {
            max_bytes: DEFAULT_CACHE_BUDGET_BYTES,
            window_radius: 2,
        },
        pdfium_dir,
    })
    .map_err(|err| format!("PdfEngine::new failed: {err}"))?;
    let engine_init_ms = duration_ms(t_engine.elapsed());

    let mut workloads = Vec::new();
    workloads.push(benchmark_single_document(
        &engine,
        "50-Page Slide Deck",
        &slides_path,
        PresetSelection::Fixed(RenderPreset::PresentationGraphics),
        "Benchmark",
        ZoomBenchMode::Skip,
    )?);
    workloads.push(benchmark_single_document(
        &engine,
        "300-Page Academic Textbook",
        &textbook_path,
        PresetSelection::Fixed(RenderPreset::TypedAcademic),
        "Theorem",
        ZoomBenchMode::Cycle100To250To100,
    )?);
    workloads.push(benchmark_five_tab_session(&engine, &study_paths)?);

    for custom in &cli.custom_pdfs {
        let base_name = custom.file_name().map_or_else(
            || custom.display().to_string(),
            |s| s.to_string_lossy().into_owned(),
        );
        let label = format!("Real Artifact: {base_name}");
        workloads.push(benchmark_single_document(
            &engine,
            &label,
            custom,
            PresetSelection::Auto,
            "the",
            ZoomBenchMode::Cycle100To250To100,
        )?);
    }

    drop(engine);

    let ml_microbenchmarks = benchmark_ml(models_dir.as_deref())?;
    let sketch_export = benchmark_sketch_export()?;

    let mut notes = Vec::new();
    notes.push(String::from(
        "Built-in corpus generated deterministically inside target/bench-corpus/ (untracked).",
    ));
    if ml_microbenchmarks.ocr_asset_kind == "ocr_rec_fixture" {
        notes.push(String::from(
            "Full PP-OCRv4 weights not downloaded locally; OCR timing reflects lightweight fixture ONNX + ORT runtime session load/unload.",
        ));
    }

    let report = BenchmarkSuiteReport {
        build_profile: if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        target_os: env::consts::OS,
        target_arch: env::consts::ARCH,
        engine_init_ms,
        gpu_power_preference: format!("{:?}", wgpu_settings.power_preference),
        gpu_adapter_count: adapters.len(),
        workloads,
        ml_microbenchmarks,
        sketch_export,
        notes,
    };

    verify_contract_assertions(&report)?;

    if !cli.json_only {
        print_human_summary(&report);
    }
    let json = serde_json::to_string_pretty(&report)
        .map_err(|err| format!("JSON serialization failed: {err}"))?;
    println!("BENCH_JSON_BEGIN\n{json}\nBENCH_JSON_END");
    Ok(())
}

fn main() -> Result<(), String> {
    run()
}
