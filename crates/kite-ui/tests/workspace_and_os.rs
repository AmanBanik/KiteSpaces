//! M2 integration tests for `kite-ui`: multi-tab & split-pane workspace state,
//! page layout geometry, headless `PDFium` tile composition & Pin Snippet capture,
//! print spool validation, OS viewer integration, and `LowPower` WGPU settings.

#![expect(
    clippy::expect_used,
    reason = "Integration tests use expect with descriptive failure messages"
)]

use std::fs;
use std::path::{Path, PathBuf};

use clap::Parser;
use kite_core_types::{
    DocumentMetadata, PageMetrics, PageRectPt, PinSnippetSpec, ReadingMode, RenderPreset,
    SplitOrientation, ZoomMode,
};
use kite_pdf_engine::{PdfEngine, PdfEngineConfig};
use kite_ui::compositor::{
    capture_pin_snippet, compose_visible_tiles, compose_visible_tiles_with_rotation,
    compute_page_layouts, PAGE_GAP_PX,
};
use kite_ui::gpu::low_power_wgpu_settings;
use kite_ui::os_integration::{
    build_linux_desktop_entry, build_windows_progid_entries, CliArgs, CliPreset,
};
use kite_ui::print::{build_linux_lp_args, validate_print_request, PrintError, PrintRequest};
use kite_ui::workspace::{
    compute_cursor_zoom_scroll, load_session, save_session, NavJumpEntry, PaneId, PinSnippetItem,
    WorkspaceState,
};
use lopdf::content::{Content, Operation};
use lopdf::dictionary;
use lopdf::{Document, Object, Stream};
use slint::wgpu_30::wgpu::PowerPreference;

const MIB_48: usize = 48 * 1024 * 1024;

fn sample_meta(title: Option<&str>, page_count: u32) -> DocumentMetadata {
    DocumentMetadata {
        title: title.map(str::to_owned),
        page_count,
        ..DocumentMetadata::default()
    }
}

fn sample_pages(count: u32, width_pt: f32, height_pt: f32) -> Vec<PageMetrics> {
    (0..count)
        .map(|page_index| PageMetrics {
            page_index,
            width_pt,
            height_pt,
            rotation_deg: 0,
        })
        .collect()
}

fn build_synthetic_multipage_pdf(page_count: usize) -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let pages_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
    });
    let resources_id = doc.add_object(dictionary! {
        "Font" => dictionary! {
            "F1" => font_id,
        },
    });

    let mut page_ids = Vec::with_capacity(page_count);
    for idx in 0..page_count {
        let content = Content {
            operations: vec![
                // Colored block inside the Pin Snippet crop region (left=60..220, top=60..220)
                // On a 600x800 page, PDF bottom-up y = 580..740 corresponds to top-down y = 60..220.
                Operation::new("rg", vec![0.15.into(), 0.45.into(), 0.85.into()]),
                Operation::new(
                    "re",
                    vec![72.0.into(), 600.0.into(), 140.0.into(), 120.0.into()],
                ),
                Operation::new("f", vec![]),
                Operation::new("BT", vec![]),
                Operation::new("rg", vec![0.0.into(), 0.0.into(), 0.0.into()]),
                Operation::new("Tf", vec!["F1".into(), 16.0.into()]),
                Operation::new("Td", vec![80.0.into(), 740.0.into()]),
                Operation::new(
                    "Tj",
                    vec![Object::string_literal(format!(
                        "KitePDF Integration Page {idx}"
                    ))],
                ),
                Operation::new("ET", vec![]),
            ],
        };
        let encoded = content.encode().expect("encode synthetic PDF content");
        let content_id = doc.add_object(Stream::new(dictionary! {}, encoded));
        let leaf_page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
            "Contents" => content_id,
            "Resources" => resources_id,
        });
        page_ids.push(leaf_page_id);
    }

    let kids: Vec<Object> = page_ids.iter().copied().map(Object::from).collect();
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => i64::try_from(page_count).unwrap_or(i64::MAX),
            "Kids" => kids,
        }),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);

    let mut bytes = Vec::new();
    doc.save_to(&mut bytes)
        .expect("serialize synthetic multi-page PDF");
    bytes
}

fn verify_split_pane_independent_states(ws: &mut WorkspaceState, tab_alpha: u64, tab_beta: u64) {
    // Split-pane setup with independent per-pane state
    ws.toggle_split(Some(SplitOrientation::Horizontal));
    assert!(ws.split.enabled, "horizontal split should be enabled");
    assert!(
        ws.set_pane_tab(PaneId::Primary, tab_alpha),
        "primary uses alpha"
    );
    assert!(
        ws.set_pane_tab(PaneId::Secondary, tab_beta),
        "secondary uses beta"
    );

    if let Some(p) = ws.tab_for_pane_mut(PaneId::Primary) {
        p.current_page = 3;
    }
    if let Some(s) = ws.tab_for_pane_mut(PaneId::Secondary) {
        s.current_page = 1;
    }

    let z_primary = ws.set_pane_zoom(PaneId::Primary, ZoomMode::FitWidth, 1200.0, 800.0);
    assert_eq!(
        z_primary,
        Some(200),
        "FitWidth on 600pt page at 1200px yields 200%"
    );
    ws.set_reading_mode(PaneId::Primary, ReadingMode::SinglePage);

    ws.rotate_pane_cw(PaneId::Secondary);
    let z_secondary = ws.set_pane_zoom(PaneId::Secondary, ZoomMode::FitPage, 600.0, 800.0);
    // 800x600 rotated 90 deg -> 600x800, fitting into 600x800 => 100%
    assert_eq!(z_secondary, Some(100), "rotated FitPage yields 100%");
    ws.set_reading_mode(PaneId::Secondary, ReadingMode::TwoPageSpread);

    let primary_doc = ws
        .tab_for_pane(PaneId::Primary)
        .expect("primary doc present");
    let secondary_doc = ws
        .tab_for_pane(PaneId::Secondary)
        .expect("secondary doc present");
    assert_eq!(primary_doc.current_page, 3, "primary page preserved");
    assert_eq!(primary_doc.rotation_steps_cw, 0, "primary unrotated");
    assert_eq!(
        primary_doc.reading_mode,
        ReadingMode::SinglePage,
        "primary reading mode independent"
    );
    assert_eq!(secondary_doc.current_page, 1, "secondary page preserved");
    assert_eq!(
        secondary_doc.rotation_steps_cw, 1,
        "secondary rotated 90 deg"
    );
    assert_eq!(
        secondary_doc.reading_mode,
        ReadingMode::TwoPageSpread,
        "secondary reading mode independent"
    );
}

#[test]
fn workspace_tabs_split_pane_independent_states_and_session_roundtrip() {
    let mut ws = WorkspaceState::new();
    assert!(ws.dark_mode, "workspace defaults to dark mode");

    let tab_alpha = ws.open_tab(
        101,
        Some(PathBuf::from("/papers/alpha.pdf")),
        &sample_meta(Some("Alpha"), 6),
        sample_pages(6, 600.0, 800.0),
        Vec::new(),
    );
    let tab_beta = ws.open_tab(
        102,
        Some(PathBuf::from("/papers/beta.pdf")),
        &sample_meta(Some("Beta"), 4),
        sample_pages(4, 800.0, 600.0),
        Vec::new(),
    );
    let tab_gamma = ws.open_tab(
        103,
        Some(PathBuf::from("/papers/gamma.pdf")),
        &sample_meta(None, 2),
        sample_pages(2, 595.0, 842.0),
        Vec::new(),
    );

    assert_eq!(ws.tabs.len(), 3, "three tabs should be open");
    assert_eq!(
        ws.active_tab,
        Some(tab_gamma),
        "latest opened tab is active"
    );
    assert_eq!(
        ws.tabs[2].title, "gamma.pdf",
        "title falls back to filename"
    );

    assert!(ws.reorder_tab(2, 0), "reordering gamma to index 0 succeeds");
    assert_eq!(ws.tabs[0].tab_id, tab_gamma, "gamma is now first tab");
    assert!(
        !ws.reorder_tab(0, 10),
        "out-of-bounds reorder returns false"
    );

    assert!(ws.select_tab(tab_alpha), "selecting alpha succeeds");
    assert_eq!(ws.active_tab, Some(tab_alpha), "alpha is active");

    verify_split_pane_independent_states(&mut ws, tab_alpha, tab_beta);

    // Session JSON roundtrip before closing tabs
    ws.dark_mode = false;
    let snap = ws.to_snapshot();
    assert_eq!(
        snap.open_paths.len(),
        3,
        "snapshot contains all 3 file-backed tabs"
    );
    assert!(!snap.dark_mode, "dark_mode false captured");

    let session_file = std::env::temp_dir().join(format!(
        "kitepdf_m2_integ_session_{}.json",
        std::process::id()
    ));
    save_session(&session_file, &snap).expect("save session JSON");
    let loaded = load_session(&session_file).expect("load session JSON");
    let _ = fs::remove_file(&session_file);
    assert_eq!(loaded, snap, "session snapshot survives JSON roundtrip");

    // Closing tabs cleanly updates active/pane assignments
    assert_eq!(
        ws.close_tab(tab_alpha),
        Some(101),
        "closing alpha returns doc_id"
    );
    assert_eq!(
        ws.close_tab(tab_beta),
        Some(102),
        "closing beta returns doc_id"
    );
    assert_eq!(
        ws.close_tab(tab_gamma),
        Some(103),
        "closing gamma returns doc_id"
    );
    assert!(ws.tabs.is_empty(), "all tabs closed");
    assert!(!ws.split.enabled, "split disables when last tab closes");
}

#[test]
fn compute_page_layouts_covers_all_reading_modes_and_rotation() {
    let pages = sample_pages(3, 500.0, 700.0);

    let (cont_rects, cont_h) =
        compute_page_layouts(&pages, ReadingMode::Continuous, 100, 0, 1000.0);
    assert_eq!(cont_rects.len(), 3, "continuous layout produces 3 rects");
    assert!(
        (cont_rects[0].x_px - 250.0).abs() < 0.01,
        "page centered in 1000px viewport"
    );
    assert!(
        (cont_rects[1].y_px - (PAGE_GAP_PX + 700.0 + PAGE_GAP_PX)).abs() < 0.01,
        "second page offset by page height + gap"
    );
    assert!(
        (cont_h - (PAGE_GAP_PX + 3.0 * (700.0 + PAGE_GAP_PX))).abs() < 0.01,
        "continuous total height matches sum of pages and gaps"
    );

    let (single_rects, single_h) =
        compute_page_layouts(&pages, ReadingMode::SinglePage, 100, 0, 1000.0);
    assert_eq!(
        single_rects.len(),
        3,
        "single-page layout tracks all page rects"
    );
    assert!(
        (single_h - cont_h).abs() < 0.01,
        "single-page geometry matches stacked height"
    );

    let (spread_rects, spread_h) =
        compute_page_layouts(&pages, ReadingMode::TwoPageSpread, 100, 0, 1200.0);
    assert_eq!(spread_rects.len(), 3, "spread layout produces 3 rects");
    assert!(
        (spread_rects[0].y_px - spread_rects[1].y_px).abs() < 0.01,
        "first two pages sit side-by-side"
    );
    assert!(
        spread_rects[1].x_px > spread_rects[0].x_px + spread_rects[0].width_px,
        "right page sits to the right of left page"
    );
    assert!(
        spread_rects[2].y_px > spread_rects[0].y_px + spread_rects[0].height_px,
        "odd trailing page moves to second row"
    );
    assert!(
        spread_h < cont_h,
        "two-page spread is shorter than continuous"
    );

    // 90-degree clockwise rotation swaps page width & height
    let (rot_rects, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 1, 1000.0);
    assert!(
        (rot_rects[0].width_px - 700.0).abs() < 0.01
            && (rot_rects[0].height_px - 500.0).abs() < 0.01,
        "90-degree rotation swaps 500x700 to 700x500"
    );
}

#[test]
fn headless_tile_composition_and_pin_snippet_against_synthetic_pdf() {
    let pdf_bytes = build_synthetic_multipage_pdf(5);
    let engine = PdfEngine::new(PdfEngineConfig::default()).expect("initialize PdfEngine");
    let (doc_id, meta, pages) = engine
        .open_bytes(pdf_bytes, None)
        .expect("open synthetic multi-page PDF");
    assert_eq!(meta.page_count, 5, "synthetic PDF has 5 pages");

    let (layouts, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 0, 900.0);
    let composed = compose_visible_tiles(
        &engine,
        doc_id,
        &layouts,
        0.0,
        900.0,
        100,
        RenderPreset::TypedAcademic,
    )
    .expect("compose visible tiles");

    assert!(!composed.is_empty(), "visible viewport must compose tiles");
    for tile in &composed {
        let sz = tile.image.size();
        assert!(
            sz.width > 0 && sz.height > 0,
            "composed tile image is non-empty"
        );
    }

    // Verify rotated composition also succeeds cleanly
    let (rot_layouts, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 1, 900.0);
    let rot_composed = compose_visible_tiles_with_rotation(
        &engine,
        doc_id,
        &rot_layouts,
        0.0,
        700.0,
        100,
        RenderPreset::PresentationGraphics,
        1,
    )
    .expect("compose rotated visible tiles");
    assert!(!rot_composed.is_empty(), "rotated composition yields tiles");

    // Capture high-DPI Exam-Mode Pin Snippet over the colored block on page 0
    let pin_img = capture_pin_snippet(
        &engine,
        doc_id,
        0,
        PageRectPt {
            left: 60.0,
            top: 60.0,
            right: 220.0,
            bottom: 220.0,
        },
        RenderPreset::TypedAcademic,
    )
    .expect("capture Pin Snippet");

    let pin_size = pin_img.size();
    assert!(
        pin_size.width > 0 && pin_size.height > 0,
        "Pin Snippet dimensions must be non-zero"
    );
    let rgba = pin_img
        .to_rgba8()
        .expect("Pin Snippet must yield a valid RGBA8 buffer");
    assert_eq!(
        rgba.as_bytes().len(),
        (pin_size.width as usize) * (pin_size.height as usize) * 4,
        "RGBA8 byte buffer matches pixel dimensions"
    );
    assert!(
        rgba.as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .any(|px| px[0] != 255 || px[1] != 255 || px[2] != 255),
        "Pin Snippet contains rendered non-white pixels from synthetic PDF"
    );

    let stats = engine.cache_stats().expect("query tile cache stats");
    assert!(
        stats.resident_tiles > 0,
        "tiles must flow through SlidingWindowTileCache"
    );
    assert!(
        stats.current_bytes <= MIB_48 && stats.max_bytes <= MIB_48,
        "SlidingWindowTileCache stays strictly within 48 MiB budget: current={}, max={}",
        stats.current_bytes,
        stats.max_bytes
    );

    engine
        .close_document(doc_id)
        .expect("close synthetic document");
}

#[test]
fn pin_snippet_move_resize_and_opacity_clamping() {
    let mut ws = WorkspaceState::new();
    ws.add_pin(PinSnippetItem {
        spec: PinSnippetSpec {
            id: 42,
            doc_id: 1,
            page_index: 0,
            region_pt: PageRectPt {
                left: 10.0,
                top: 10.0,
                right: 110.0,
                bottom: 90.0,
            },
            opacity: 2.5,
        },
        x_px: 40.0,
        y_px: 40.0,
        width_px: 180.0,
        height_px: 120.0,
        title: String::from("Formula Box"),
    });

    assert!(
        (ws.pins[0].spec.opacity - 1.0).abs() < 1e-5,
        "initial opacity clamped to 1.0"
    );

    ws.move_pin(42, 999.0, -200.0, 600.0, 400.0);
    assert!(
        (ws.pins[0].x_px - 420.0).abs() < 1e-5,
        "x_px clamped to bounds_w - width_px"
    );
    assert!(ws.pins[0].y_px.abs() < 1e-5, "y_px clamped to >= 0");

    ws.resize_pin(42, -500.0, 900.0, 600.0, 400.0);
    assert!(
        (ws.pins[0].width_px - 48.0).abs() < 1e-5,
        "width clamped to minimum 48px"
    );
    assert!(
        (ws.pins[0].height_px - 400.0).abs() < 1e-5,
        "height clamped to remaining viewport bounds"
    );

    ws.set_pin_opacity(42, 0.01);
    assert!(
        (ws.pins[0].spec.opacity - 0.2).abs() < 1e-5,
        "opacity lower-clamped to 0.2"
    );
    ws.set_pin_opacity(42, f32::NAN);
    assert!(
        (ws.pins[0].spec.opacity - 0.2).abs() < 1e-5,
        "NaN opacity ignored"
    );
}

#[test]
fn print_request_validation_and_linux_lp_args() {
    let missing = PrintRequest {
        path: None,
        bytes: None,
        page_range: None,
        copies: 1,
        scale_to_fit: false,
        include_annotations: true,
    };
    assert!(
        matches!(
            validate_print_request(&missing),
            Err(PrintError::NoDocumentSource)
        ),
        "missing path and bytes fails with NoDocumentSource"
    );

    let zero_copies = PrintRequest {
        path: Some(PathBuf::from("/tmp/sample.pdf")),
        bytes: None,
        page_range: None,
        copies: 0,
        scale_to_fit: true,
        include_annotations: true,
    };
    assert!(
        matches!(
            validate_print_request(&zero_copies),
            Err(PrintError::InvalidCopies)
        ),
        "zero copies fails with InvalidCopies"
    );

    let inverted_range = PrintRequest {
        path: Some(PathBuf::from("/tmp/sample.pdf")),
        bytes: None,
        page_range: Some((8, 3)),
        copies: 2,
        scale_to_fit: true,
        include_annotations: true,
    };
    assert!(
        matches!(
            validate_print_request(&inverted_range),
            Err(PrintError::InvalidPageRange { start: 8, end: 3 })
        ),
        "inverted page range fails with InvalidPageRange"
    );

    let valid = PrintRequest {
        path: Some(PathBuf::from("/tmp/lecture.pdf")),
        bytes: None,
        page_range: Some((1, 4)),
        copies: 2,
        scale_to_fit: true,
        include_annotations: true,
    };
    let lp_args = build_linux_lp_args(&valid, Path::new("/tmp/lecture.pdf"))
        .expect("valid request builds lp args");
    assert_eq!(
        lp_args,
        vec![
            "-n",
            "2",
            "-P",
            "1-4",
            "-o",
            "fit-to-page",
            "--",
            "/tmp/lecture.pdf"
        ],
        "CUPS lp args match expected flags"
    );
}

#[test]
fn os_integration_desktop_progid_cli_and_low_power_gpu_preference() {
    let desktop = build_linux_desktop_entry(Path::new("/opt/Kite PDF/kitepdf"));
    assert!(
        desktop.contains("Name=KiteSpaces"),
        "desktop entry sets Name=KiteSpaces"
    );
    assert!(
        desktop.contains("Exec=\"/opt/Kite PDF/kitepdf\" %F"),
        "desktop entry quotes executable path with spaces"
    );
    assert!(
        desktop.contains("MimeType=application/pdf;"),
        "desktop entry registers application/pdf"
    );
    assert!(
        desktop.contains("Icon=kitespaces"),
        "desktop entry sets canonical Icon=kitespaces"
    );
    assert!(
        desktop.contains("StartupWMClass=kitespaces"),
        "desktop entry sets StartupWMClass=kitespaces"
    );

    let progid_entries =
        build_windows_progid_entries(Path::new(r"C:\Users\student\kitespaces.exe"));
    assert!(
        progid_entries
            .iter()
            .all(|(key, _, _)| key.starts_with(r"HKCU\Software\")),
        "all Windows registry entries are non-elevated HKCU"
    );
    assert!(
        progid_entries
            .iter()
            .any(|(key, _, _)| key == r"HKCU\Software\Classes\KiteSpaces.PDF"),
        "KiteSpaces.PDF ProgID root present"
    );
    assert!(
        progid_entries.iter().any(|(key, name, _)| {
            key == r"HKCU\Software\Classes\.pdf\OpenWithProgids" && name == "KiteSpaces.PDF"
        }),
        ".pdf OpenWithProgids association present"
    );
    assert!(
        progid_entries.iter().any(|(key, name, val)| {
            key == r"HKCU\Software\Classes\Applications\kitespaces.exe"
                && name == "FriendlyAppName"
                && val == "KiteSpaces"
        }),
        "FriendlyAppName entry present"
    );
    assert!(
        progid_entries.iter().any(|(key, name, val)| {
            key == r"HKCU\Software\RegisteredApplications"
                && name == "KiteSpaces"
                && val == r"Software\KiteSpaces\Capabilities"
        }),
        "RegisteredApplications entry present"
    );

    let cli = CliArgs::try_parse_from([
        "kitespaces",
        "--preset",
        "presentation",
        "--print-adapter-info",
        "--headless-check",
        "slides.pdf",
    ])
    .expect("parse CLI args");
    assert_eq!(cli.preset, CliPreset::Presentation, "preset parsed");
    assert!(cli.print_adapter_info, "print-adapter-info flag parsed");
    assert!(cli.headless_check, "headless-check flag parsed");
    assert_eq!(
        cli.files,
        vec![PathBuf::from("slides.pdf")],
        "PDF file arg parsed"
    );

    let wgpu_settings = low_power_wgpu_settings();
    assert_eq!(
        wgpu_settings.power_preference,
        PowerPreference::LowPower,
        "KitePDF WGPU configuration must enforce PowerPreference::LowPower"
    );
}

#[test]
fn workspace_nav_history_and_cursor_zoom_scroll() {
    let mut ws = WorkspaceState::new();
    let tab_id = ws.open_tab(
        77,
        None,
        &sample_meta(Some("NavTest"), 20),
        sample_pages(20, 595.0, 842.0),
        Vec::new(),
    );

    ws.record_nav_jump(
        tab_id,
        NavJumpEntry {
            page_index: 0,
            scroll_y_px: 16.0,
        },
    );
    ws.record_nav_jump(
        tab_id,
        NavJumpEntry {
            page_index: 5,
            scroll_y_px: 4300.0,
        },
    );
    assert!(ws.can_go_back(tab_id));
    assert!(!ws.can_go_forward(tab_id));

    let back = ws
        .jump_back(
            tab_id,
            NavJumpEntry {
                page_index: 12,
                scroll_y_px: 10200.0,
            },
        )
        .expect("back jump succeeds");
    assert_eq!(back.page_index, 5);
    assert!(ws.can_go_forward(tab_id));

    let fwd = ws
        .jump_forward(tab_id, back)
        .expect("forward jump succeeds");
    assert_eq!(fwd.page_index, 12);

    let (anchored_x, anchored_y) = compute_cursor_zoom_scroll(100.0, 250.0, 100, 150, 400.0, 300.0);
    // (100+400)*1.5 - 400 = 350; (250+300)*1.5 - 300 = 525
    assert!((anchored_x - 350.0).abs() < 1e-3);
    assert!((anchored_y - 525.0).abs() < 1e-3);

    assert_eq!(ws.close_tab(tab_id), Some(77));
    assert!(!ws.can_go_back(tab_id));
}
