//! Integration tests for `kite-pdf-engine` exercising real `PDFium` rendering,
//! bounded tile caching, text extraction, search, outline trees, and malformed PDFs.

#![expect(
    clippy::expect_used,
    reason = "Integration tests use expect with descriptive failure messages"
)]

use std::fs;
use std::path::PathBuf;

use kite_pdf_engine::{
    CacheConfig, EngineError, PdfEngine, PdfEngineConfig, PdfLinkTarget, RenderPreset,
    RenderRequest, TileKey, TilePriority, MAX_ZOOM_PCT, MIN_ZOOM_PCT, TILE_BYTES_RGBA8,
    TILE_SIZE_PX,
};
use lopdf::content::{Content, Operation};
use lopdf::dictionary;
use lopdf::{
    Bookmark, Document, EncryptionState, EncryptionVersion, Object, ObjectId, Permissions, Stream,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutlineMode {
    None,
    SampleTree,
}

fn attach_sample_outlines(doc: &mut Document, catalog_id: ObjectId, page_ids: &[ObjectId]) {
    if page_ids.len() < 4 {
        return;
    }
    let ch1 = doc.add_bookmark(
        Bookmark::new(String::from("Chapter 1"), [0.0, 0.0, 0.0], 0, page_ids[0]),
        None,
    );
    doc.add_bookmark(
        Bookmark::new(String::from("Section 1.1"), [0.0, 0.0, 0.0], 0, page_ids[1]),
        Some(ch1),
    );
    doc.add_bookmark(
        Bookmark::new(String::from("Section 1.2"), [0.0, 0.0, 0.0], 0, page_ids[2]),
        Some(ch1),
    );
    doc.add_bookmark(
        Bookmark::new(String::from("Chapter 2"), [0.0, 0.0, 0.0], 0, page_ids[3]),
        None,
    );
    if let Some(outline_id) = doc.build_outline() {
        if let Some(Object::Dictionary(ref mut cat)) = doc.objects.get_mut(&catalog_id) {
            cat.set("Outlines", outline_id);
        }
    }
}

fn build_test_pdf(page_count: usize, outline_mode: OutlineMode) -> Vec<u8> {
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
                // Draw a solid red rectangle crossing x = 512..540 and y = 200..400 in PDF points
                // (at 100% zoom on 600x800 page, top-down y is 400..600, crossing y=512 too!).
                Operation::new("rg", vec![1.0.into(), 0.0.into(), 0.0.into()]),
                Operation::new(
                    "re",
                    vec![500.0.into(), 200.0.into(), 40.0.into(), 200.0.into()],
                ),
                Operation::new("f", vec![]),
                // Text near the top of the page (y = 750 pt -> top-down y ~ 50 pt).
                Operation::new("BT", vec![]),
                Operation::new("rg", vec![0.0.into(), 0.0.into(), 0.0.into()]),
                Operation::new("Tf", vec!["F1".into(), 14.0.into()]),
                Operation::new("Td", vec![72.0.into(), 750.0.into()]),
                Operation::new(
                    "Tj",
                    vec![Object::string_literal(format!(
                        "KitePDF Page {idx} Vector Engine"
                    ))],
                ),
                Operation::new("ET", vec![]),
                // Second line lower down (y = 650 pt -> top-down y ~ 150 pt).
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec!["F1".into(), 12.0.into()]),
                Operation::new("Td", vec![72.0.into(), 650.0.into()]),
                Operation::new(
                    "Tj",
                    vec![Object::string_literal("CaseInsensitive search needle")],
                ),
                Operation::new("ET", vec![]),
            ],
        };
        let encoded = content.encode().expect("encode PDF content stream");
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
            "Count" => i64::try_from(page_count).expect("page count fits i64"),
            "Kids" => kids,
        }),
    );

    let info_id = doc.add_object(dictionary! {
        "Title" => Object::string_literal("KitePDF Integration Test"),
        "Author" => Object::string_literal("Systems Architect"),
    });

    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);
    doc.trailer.set("Info", info_id);

    if outline_mode == OutlineMode::SampleTree {
        attach_sample_outlines(&mut doc, catalog_id, &page_ids);
    }

    let mut out = Vec::new();
    doc.save_to(&mut out).expect("serialize test PDF");
    out
}

fn new_engine(max_bytes: usize, window_radius: u32) -> PdfEngine {
    PdfEngine::new(PdfEngineConfig {
        cache_config: CacheConfig {
            max_bytes,
            window_radius,
        },
        pdfium_dir: None,
    })
    .expect("PDFium engine initializes cleanly")
}

fn temp_test_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("kitepdf-test-{}-{name}", std::process::id()))
}

#[test]
fn opens_renders_tiles_and_verifies_600_pct_tile_alignment() {
    let engine = new_engine(16 * TILE_BYTES_RGBA8, 2);
    let pdf_bytes = build_test_pdf(4, OutlineMode::SampleTree);

    let (doc_id, meta, metrics) = engine.open_bytes(pdf_bytes, None).expect("valid PDF opens");
    assert_eq!(meta.title.as_deref(), Some("KitePDF Integration Test"));
    assert_eq!(meta.author.as_deref(), Some("Systems Architect"));
    assert_eq!(meta.page_count, 4);
    assert_eq!(metrics.len(), 4);
    assert!((metrics[0].width_pt - 600.0).abs() < 0.01);
    assert!((metrics[0].height_pt - 800.0).abs() < 0.01);
    assert_eq!(metrics[0].rotation_deg, 0);

    // Render all 4 tiles at 100% zoom (600x800 -> 2x2 tiles: 512x512, 88x512, 512x288, 88x288).
    let mut tile_00 = None;
    let mut tile_10 = None;
    let mut tile_01 = None;
    let mut tile_11 = None;

    for (tx, ty, expected_w, expected_h, preset) in [
        (0_u16, 0_u16, 512_u32, 512_u32, RenderPreset::TypedAcademic),
        (1, 0, 88, 512, RenderPreset::PresentationGraphics),
        (0, 1, 512, 288, RenderPreset::ScannedNotes),
        (1, 1, 88, 288, RenderPreset::TypedAcademic),
    ] {
        let req = RenderRequest {
            key: TileKey {
                doc_id,
                page_index: 0,
                tile_x: tx,
                tile_y: ty,
                zoom_pct: 100,
                preset,
            },
            priority: TilePriority::Visible,
            preset,
        };
        let bmp = engine.get_or_render_tile(req).expect("tile renders");
        assert_eq!(bmp.width(), expected_w);
        assert_eq!(bmp.height(), expected_h);
        assert_eq!(
            bmp.byte_len(),
            usize::try_from(expected_w * expected_h * 4).expect("fits usize")
        );

        match (tx, ty) {
            (0, 0) => tile_00 = Some(bmp),
            (1, 0) => tile_10 = Some(bmp),
            (0, 1) => tile_01 = Some(bmp),
            (1, 1) => tile_11 = Some(bmp),
            _ => unreachable!(),
        }
    }

    let t00 = tile_00.expect("t00");
    let t10 = tile_10.expect("t10");
    let t01 = tile_01.expect("t01");
    let t11 = tile_11.expect("t11");

    // Verify red rectangle at PDF x=500..540, top-down y=400..600 crosses tile boundaries seamlessly:
    // - At (505, 450) inside t00 -> red (R>200, G<40, B<40)
    let p_t00 = ((450 * 512 + 505) * 4) as usize;
    assert!(t00.rgba()[p_t00] > 200 && t00.rgba()[p_t00 + 1] < 40 && t00.rgba()[p_t00 + 2] < 40);

    // - At x=520 -> local x=8 inside t10, y=450 -> red
    let p_t10 = ((450 * 88 + 8) * 4) as usize;
    assert!(t10.rgba()[p_t10] > 200 && t10.rgba()[p_t10 + 1] < 40 && t10.rgba()[p_t10 + 2] < 40);

    // - At x=505, y=550 -> local y=38 inside t01 -> red
    let p_t01 = ((38 * 512 + 505) * 4) as usize;
    assert!(t01.rgba()[p_t01] > 200 && t01.rgba()[p_t01 + 1] < 40 && t01.rgba()[p_t01 + 2] < 40);

    // - At x=520, y=550 -> local (8, 38) inside t11 -> red
    let p_t11 = ((38 * 88 + 8) * 4) as usize;
    assert!(t11.rgba()[p_t11] > 200 && t11.rgba()[p_t11 + 1] < 40 && t11.rgba()[p_t11 + 2] < 40);

    // Cache hit verification: second fetch of tile (0, 0) hits cache.
    let before_stats = engine.cache_stats().expect("stats");
    let _hit = engine
        .get_or_render_tile(RenderRequest {
            key: TileKey {
                doc_id,
                page_index: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: 100,
                preset: RenderPreset::TypedAcademic,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        })
        .expect("cached tile returns");
    let after_stats = engine.cache_stats().expect("stats");
    assert_eq!(after_stats.hits, before_stats.hits + 1);

    // 600% zoom tile rendering: 600x800 pt -> 3600x4800 px; ONLY a single <=512x512 tile is allocated.
    let high_zoom_tile = engine
        .get_or_render_tile(RenderRequest {
            key: TileKey {
                doc_id,
                page_index: 0,
                tile_x: 5,
                tile_y: 4,
                zoom_pct: MAX_ZOOM_PCT,
                preset: RenderPreset::TypedAcademic,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        })
        .expect("600% tile renders");
    assert_eq!(high_zoom_tile.width(), TILE_SIZE_PX);
    assert_eq!(high_zoom_tile.height(), TILE_SIZE_PX);
    assert_eq!(high_zoom_tile.byte_len(), TILE_BYTES_RGBA8);

    // Close document clears its tiles.
    engine.close_document(doc_id).expect("close succeeds");
    assert_eq!(engine.cache_stats().expect("stats").resident_tiles, 0);
}

#[test]
fn extracts_top_down_text_searches_and_builds_outline_tree() {
    let engine = new_engine(8 * TILE_BYTES_RGBA8, 2);
    let pdf_bytes = build_test_pdf(4, OutlineMode::SampleTree);

    let file_path = temp_test_path("doc.pdf");
    fs::write(&file_path, &pdf_bytes).expect("write temp PDF");

    let (doc_id, _, _) = engine
        .open_file(&file_path, None)
        .expect("open_file succeeds");
    let _ = fs::remove_file(&file_path);

    let chars = engine
        .extract_page_text(doc_id, 0)
        .expect("text extraction succeeds");
    let extracted: String = chars.iter().map(|c| c.ch).collect();
    assert!(extracted.contains("KitePDF Page 0 Vector Engine"));
    assert!(extracted.contains("CaseInsensitive search needle"));

    // Verify top-down coordinates: first line ("KitePDF") is closer to top (smaller y) than second line ("CaseInsensitive").
    let first_line_y = chars
        .iter()
        .find(|c| c.ch == 'K')
        .expect("find K")
        .bounds_pt
        .top;
    let second_line_y = chars
        .iter()
        .find(|c| c.ch == 'C')
        .expect("find C")
        .bounds_pt
        .top;
    assert!(first_line_y < second_line_y);
    for ch in &chars {
        assert!(ch.bounds_pt.left <= ch.bounds_pt.right);
        assert!(ch.bounds_pt.top <= ch.bounds_pt.bottom);
    }

    // Search case-insensitively across all 4 pages, bounded by max_hits.
    let hits = engine
        .search_text(doc_id, "caseinsensitive", 2)
        .expect("search succeeds");
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].page_index, 0);
    assert_eq!(hits[1].page_index, 1);
    assert_ne!(hits[0].rects_pt.len(), 0);
    assert!(hits[0]
        .snippet
        .to_ascii_lowercase()
        .contains("caseinsensitive"));

    // Empty query returns empty vec cleanly.
    assert_eq!(
        engine
            .search_text(doc_id, "", 10)
            .expect("empty query ok")
            .len(),
        0
    );

    // Outline tree preserves hierarchy and page destinations.
    let outline = engine.outline_tree(doc_id).expect("outline succeeds");
    assert_eq!(outline.len(), 2);
    assert_eq!(outline[0].title, "Chapter 1");
    assert_eq!(outline[0].page_index, Some(0));
    assert_eq!(outline[0].children.len(), 2);
    assert_eq!(outline[0].children[0].title, "Section 1.1");
    assert_eq!(outline[0].children[0].page_index, Some(1));
    assert_eq!(outline[0].children[1].title, "Section 1.2");
    assert_eq!(outline[0].children[1].page_index, Some(2));
    assert_eq!(outline[1].title, "Chapter 2");
    assert_eq!(outline[1].page_index, Some(3));
}

#[test]
fn prefetches_sliding_window_and_sheds_inactive_tabs_within_budget() {
    let budget = 16 * TILE_BYTES_RGBA8;
    let engine = new_engine(budget, 1);

    let (doc1, _, _) = engine
        .open_bytes(build_test_pdf(8, OutlineMode::None), None)
        .expect("open doc1");
    let (doc2, _, _) = engine
        .open_bytes(build_test_pdf(3, OutlineMode::None), None)
        .expect("open doc2");

    // Prefetch doc1 around page 4 with radius 1 -> pages 3, 4, 5 (4 tiles per page = 12 tiles <= 16 budget).
    let rendered = engine
        .prefetch_window(doc1, 4, 4, 100, RenderPreset::TypedAcademic)
        .expect("prefetch doc1");
    assert_eq!(rendered, 12);
    let stats = engine.cache_stats().expect("stats");
    assert!(stats.current_bytes <= budget);
    assert_eq!(stats.resident_tiles, 12);

    // Move viewport to page 7 -> pages outside 6..=8 (i.e. 3, 4, 5 = 12 tiles) evicted.
    let evicted = engine
        .evict_outside_window(doc1, 7, 7)
        .expect("evict outside window");
    assert_eq!(evicted, 12);

    // Render 2 tiles on doc2, then shed keeping only page 0 thumbnail.
    for tx in [0_u16, 1] {
        let _ = engine
            .get_or_render_tile(RenderRequest {
                key: TileKey {
                    doc_id: doc2,
                    page_index: 0,
                    tile_x: tx,
                    tile_y: 0,
                    zoom_pct: 100,
                    preset: RenderPreset::TypedAcademic,
                },
                priority: TilePriority::Visible,
                preset: RenderPreset::TypedAcademic,
            })
            .expect("doc2 tile");
    }
    let shed = engine
        .shed_inactive_doc(doc2, Some(0))
        .expect("shed inactive doc keeping thumbnail");
    assert_eq!(shed, 1);
    assert_eq!(engine.cache_stats().expect("stats").resident_tiles, 1);

    let shed_all = engine
        .shed_inactive_doc(doc2, None)
        .expect("shed remaining thumbnail");
    assert_eq!(shed_all, 1);
    assert_eq!(engine.cache_stats().expect("stats").resident_tiles, 0);
}

fn build_zero_page_pdf() -> Vec<u8> {
    let mut zero_page_doc = Document::with_version("1.7");
    let pages_id = zero_page_doc.add_object(dictionary! {
        "Type" => "Pages",
        "Count" => 0,
        "Kids" => Vec::<Object>::new(),
    });
    let cat_id = zero_page_doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    zero_page_doc.trailer.set("Root", cat_id);
    let mut zero_bytes = Vec::new();
    zero_page_doc
        .save_to(&mut zero_bytes)
        .expect("save zero-page pdf");
    zero_bytes
}

fn build_extreme_mediabox_pdf() -> Vec<u8> {
    let mut huge_doc = Document::with_version("1.7");
    let huge_pages = huge_doc.new_object_id();
    let huge_page = huge_doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => huge_pages,
        "MediaBox" => vec![0.into(), 0.into(), 10_000_000.into(), 10_000_000.into()],
    });
    huge_doc.objects.insert(
        huge_pages,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![huge_page.into()],
        }),
    );
    let huge_cat = huge_doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => huge_pages,
    });
    huge_doc.trailer.set("Root", huge_cat);
    let mut huge_bytes = Vec::new();
    huge_doc.save_to(&mut huge_bytes).expect("save huge pdf");
    huge_bytes
}

#[test]
fn handles_malformed_encrypted_and_out_of_bounds_inputs_without_panicking() {
    let engine = new_engine(4 * TILE_BYTES_RGBA8, 2);

    assert!(matches!(
        engine.open_bytes(Vec::new(), None),
        Err(EngineError::MalformedDocument { .. })
    ));

    let empty_file = temp_test_path("empty.pdf");
    fs::write(&empty_file, b"").expect("write empty file");
    let empty_res = engine.open_file(&empty_file, None);
    let _ = fs::remove_file(&empty_file);
    assert!(matches!(
        empty_res,
        Err(EngineError::MalformedDocument { .. })
    ));

    assert!(matches!(
        engine.open_bytes(b"%PDF-1.7\ngarbage".to_vec(), None),
        Err(EngineError::MalformedDocument { .. })
    ));
    assert!(matches!(
        engine.open_bytes(build_zero_page_pdf(), None),
        Err(EngineError::MalformedDocument { .. })
    ));
    assert!(matches!(
        engine.open_bytes(build_extreme_mediabox_pdf(), None),
        Err(EngineError::MalformedDocument { .. })
    ));

    let mut enc_doc =
        Document::load_mem(&build_test_pdf(1, OutlineMode::None)).expect("reload pdf");
    enc_doc.trailer.set(
        "ID",
        vec![
            Object::string_literal("0123456789abcdef"),
            Object::string_literal("0123456789abcdef"),
        ],
    );
    let enc_state = EncryptionState::try_from(EncryptionVersion::V2 {
        document: &enc_doc,
        key_length: 128,
        owner_password: "owner_secret_password",
        user_password: "user123",
        permissions: Permissions::all(),
    })
    .expect("create encryption state");
    enc_doc.encrypt(&enc_state).expect("encrypt pdf");
    let mut enc_bytes = Vec::new();
    enc_doc.save_to(&mut enc_bytes).expect("save encrypted pdf");

    assert!(matches!(
        engine.open_bytes(enc_bytes.clone(), None),
        Err(EngineError::EncryptedDocument)
    ));
    assert!(matches!(
        engine.open_bytes(enc_bytes.clone(), Some("wrong")),
        Err(EngineError::EncryptedDocument)
    ));
    let (enc_id, _, _) = engine
        .open_bytes(enc_bytes, Some("user123"))
        .expect("correct password unlocks PDF");

    // Out-of-bounds page / zoom / unknown doc checks.
    assert!(matches!(
        engine.extract_page_text(enc_id, 99),
        Err(EngineError::InvalidPageIndex { .. })
    ));
    assert!(matches!(
        engine.get_or_render_tile(RenderRequest {
            key: TileKey {
                doc_id: enc_id,
                page_index: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: MIN_ZOOM_PCT - 1,
                preset: RenderPreset::TypedAcademic,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        }),
        Err(EngineError::UnsupportedZoom { .. })
    ));
    assert!(matches!(
        engine.close_document(999_999),
        Err(EngineError::UnknownDocument { .. })
    ));
}

#[test]
fn handles_rotated_pages_and_cyclic_outlines_safely() {
    let engine = new_engine(4 * TILE_BYTES_RGBA8, 2);

    let mut doc = Document::with_version("1.7");
    let pages_id = doc.new_object_id();
    let content_id = doc.add_object(Stream::new(dictionary! {}, Vec::new()));
    let rotated_page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
        "Rotate" => 90,
        "Contents" => content_id,
    });
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![rotated_page_id.into()],
        }),
    );

    // Build a cyclic outline where node1 -> Next -> node2 -> Next -> node1.
    let outlines_id = doc.new_object_id();
    let node1_id = doc.new_object_id();
    let node2_id = doc.new_object_id();
    doc.objects.insert(
        node1_id,
        Object::Dictionary(dictionary! {
            "Title" => Object::string_literal("Loop A"),
            "Parent" => outlines_id,
            "Next" => node2_id,
            "Dest" => vec![rotated_page_id.into(), Object::Name("Fit".into())],
        }),
    );
    doc.objects.insert(
        node2_id,
        Object::Dictionary(dictionary! {
            "Title" => Object::string_literal("Loop B"),
            "Parent" => outlines_id,
            "Next" => node1_id,
            "Dest" => vec![rotated_page_id.into(), Object::Name("Fit".into())],
        }),
    );
    doc.objects.insert(
        outlines_id,
        Object::Dictionary(dictionary! {
            "Type" => "Outlines",
            "First" => node1_id,
            "Last" => node2_id,
            "Count" => 2,
        }),
    );
    let cat_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
        "Outlines" => outlines_id,
    });
    doc.trailer.set("Root", cat_id);

    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).expect("save rotated/cyclic pdf");

    let (doc_id, _, metrics) = engine
        .open_bytes(bytes, None)
        .expect("rotated/cyclic PDF opens safely");
    assert_eq!(metrics[0].rotation_deg, 90);
    assert!((metrics[0].width_pt - 800.0).abs() < 0.01);
    assert!((metrics[0].height_pt - 600.0).abs() < 0.01);

    let outline = engine
        .outline_tree(doc_id)
        .expect("cyclic outline terminates cleanly");
    assert_eq!(outline.len(), 2);
    assert_eq!(outline[0].title, "Loop A");
    assert_eq!(outline[1].title, "Loop B");

    // Edge tile (1, 1) on rotated 800x600 page -> 288x88 px.
    let tile = engine
        .get_or_render_tile(RenderRequest {
            key: TileKey {
                doc_id,
                page_index: 0,
                tile_x: 1,
                tile_y: 1,
                zoom_pct: 100,
                preset: RenderPreset::TypedAcademic,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        })
        .expect("rotated edge tile renders");
    assert_eq!(tile.width(), 288);
    assert_eq!(tile.height(), 88);
}

#[test]
fn presets_coexist_and_render_tile_uncached_preserves_viewport_cache() {
    let engine = new_engine(16 * TILE_BYTES_RGBA8, 1);
    let (doc_id, _, _) = engine
        .open_bytes(build_test_pdf(2, OutlineMode::None), None)
        .expect("open PDF");

    let presets = [
        RenderPreset::TypedAcademic,
        RenderPreset::PresentationGraphics,
        RenderPreset::ScannedNotes,
    ];
    let keys: Vec<TileKey> = presets
        .iter()
        .map(|&preset| TileKey {
            doc_id,
            page_index: 0,
            tile_x: 0,
            tile_y: 0,
            zoom_pct: 100,
            preset,
        })
        .collect();

    for &key in &keys {
        let _ = engine
            .get_or_render_tile(RenderRequest {
                key,
                priority: TilePriority::Visible,
                preset: key.preset,
            })
            .expect("viewport preset tile");
    }

    let before_stats = engine.cache_stats().expect("stats before uncached render");
    assert_eq!(
        before_stats.resident_tiles, 3,
        "all 3 presets at identical coordinates must coexist"
    );
    for key in &keys {
        assert!(engine.try_get_cached_tile(key).expect("lookup").is_some());
    }

    // Render uncached at 250% zoom -> must NOT evict 100% tiles or insert into cache.
    let uncached_250 = engine
        .render_tile_uncached(RenderRequest {
            key: TileKey {
                doc_id,
                page_index: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: 250,
                preset: RenderPreset::PresentationGraphics,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::PresentationGraphics,
        })
        .expect("250% uncached render succeeds");
    assert_eq!(uncached_250.width(), TILE_SIZE_PX);
    assert_eq!(uncached_250.height(), TILE_SIZE_PX);

    let after_stats = engine.cache_stats().expect("stats after uncached render");
    assert_eq!(
        after_stats.resident_tiles, before_stats.resident_tiles,
        "render_tile_uncached must not change resident_tiles"
    );
    assert_eq!(
        after_stats.evictions, before_stats.evictions,
        "render_tile_uncached must not trigger evictions"
    );
    for key in &keys {
        assert!(
            engine.try_get_cached_tile(key).expect("lookup").is_some(),
            "100% {:?} tile must remain cached",
            key.preset
        );
    }

    engine.close_document(doc_id).expect("close doc");
}

#[test]
fn prefetch_window_async_notifies_damage_and_provides_stale_zoom_fallback() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    let engine = new_engine(16 * TILE_BYTES_RGBA8, 1);
    let (doc_id, _, _) = engine
        .open_bytes(build_test_pdf(3, OutlineMode::None), None)
        .expect("open PDF");

    let damage_count = Arc::new(AtomicUsize::new(0));
    let cb_counter = Arc::clone(&damage_count);
    // Callback verifies cache mutex is NOT held by calling cache_stats inside the callback.
    let engine_in_cb = engine.clone();
    engine.set_damage_callback(Some(Arc::new(move || {
        let _ = engine_in_cb.cache_stats();
        cb_counter.fetch_add(1, Ordering::SeqCst);
    })));

    // Render 100% page 0 tiles synchronously first via prefetch_window_async.
    engine
        .prefetch_window_async(doc_id, 0, 0, 100, RenderPreset::TypedAcademic)
        .expect("async prefetch queues cleanly");

    let target_key_100 = TileKey {
        doc_id,
        page_index: 0,
        tile_x: 0,
        tile_y: 0,
        zoom_pct: 100,
        preset: RenderPreset::TypedAcademic,
    };

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if engine
            .try_get_cached_tile(&target_key_100)
            .expect("cache lookup")
            .is_some()
            && damage_count.load(Ordering::SeqCst) > 0
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    assert!(
        damage_count.load(Ordering::SeqCst) > 0,
        "damage_callback must be invoked asynchronously on prefetch"
    );
    assert!(
        engine
            .try_get_cached_tile(&target_key_100)
            .expect("cache lookup")
            .is_some(),
        "async prefetch must populate 100% tile into cache"
    );

    // Before 150% tiles arrive (or before 150% replaces 100%), stale fallback for 150% returns 100% tiles.
    let fallbacks = engine
        .get_stale_fallback_tiles(doc_id, 0, 150, RenderPreset::TypedAcademic)
        .expect("stale fallback query");
    assert!(
        !fallbacks.is_empty(),
        "get_stale_fallback_tiles must return matching 100% preset tiles for target 150%"
    );
    assert!(fallbacks
        .iter()
        .all(|(k, _)| k.zoom_pct == 100 && k.preset == RenderPreset::TypedAcademic));

    // Other presets must not leak into TypedAcademic fallback query.
    let other_preset_fallbacks = engine
        .get_stale_fallback_tiles(doc_id, 0, 150, RenderPreset::PresentationGraphics)
        .expect("other preset fallback query");
    assert!(
        other_preset_fallbacks.is_empty(),
        "stale fallback must be filtered by preset"
    );

    engine.set_damage_callback(None);
    engine.close_document(doc_id).expect("close doc");
}

fn build_link_test_pdf() -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let page_tree_id = doc.new_object_id();
    let first_page_id = doc.new_object_id();
    let second_page_id = doc.new_object_id();

    let dest_link_id = doc.add_object(dictionary! {
        "Type" => "Annot",
        "Subtype" => "Link",
        "Rect" => vec![50.into(), 700.into(), 200.into(), 720.into()],
        "Dest" => vec![second_page_id.into(), Object::Name("Fit".into())],
    });
    let goto_link_id = doc.add_object(dictionary! {
        "Type" => "Annot",
        "Subtype" => "Link",
        "Rect" => vec![50.into(), 670.into(), 200.into(), 690.into()],
        "A" => dictionary! {
            "Type" => "Action",
            "S" => "GoTo",
            "D" => vec![second_page_id.into(), Object::Name("Fit".into())],
        },
    });
    let https_link_id = doc.add_object(dictionary! {
        "Type" => "Annot",
        "Subtype" => "Link",
        "Rect" => vec![50.into(), 640.into(), 250.into(), 660.into()],
        "A" => dictionary! {
            "Type" => "Action",
            "S" => "URI",
            "URI" => Object::string_literal("https://example.org/docs"),
        },
    });
    let unsafe_js_link_id = doc.add_object(dictionary! {
        "Type" => "Annot",
        "Subtype" => "Link",
        "Rect" => vec![50.into(), 580.into(), 250.into(), 600.into()],
        "A" => dictionary! {
            "Type" => "Action",
            "S" => "URI",
            "URI" => Object::string_literal("javascript:alert(1)"),
        },
    });

    doc.objects.insert(
        first_page_id,
        Object::Dictionary(dictionary! {
            "Type" => "Page",
            "Parent" => page_tree_id,
            "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
            "Annots" => vec![
                dest_link_id.into(),
                goto_link_id.into(),
                https_link_id.into(),
                unsafe_js_link_id.into(),
            ],
        }),
    );
    doc.objects.insert(
        second_page_id,
        Object::Dictionary(dictionary! {
            "Type" => "Page",
            "Parent" => page_tree_id,
            "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
        }),
    );
    doc.objects.insert(
        page_tree_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 2,
            "Kids" => vec![first_page_id.into(), second_page_id.into()],
        }),
    );
    let cat_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => page_tree_id,
    });
    doc.trailer.set("Root", cat_id);

    let mut pdf_bytes = Vec::new();
    doc.save_to(&mut pdf_bytes)
        .expect("serialize link test PDF");
    pdf_bytes
}

#[test]
fn extracts_page_links_and_rejects_unsafe_uri_schemes() {
    let engine = new_engine(4 * TILE_BYTES_RGBA8, 1);
    let pdf_bytes = build_link_test_pdf();

    let (doc_id, meta, _) = engine.open_bytes(pdf_bytes, None).expect("open link PDF");
    assert_eq!(meta.page_count, 2);

    let links = engine
        .extract_page_links(doc_id, 0)
        .expect("extract page 0 links");
    assert_eq!(
        links.len(),
        3,
        "unsafe javascript: URI must be filtered out while keeping valid links"
    );

    assert_eq!(links[0].target, PdfLinkTarget::Page(1));
    assert!((links[0].bounds_pt.left - 50.0).abs() < 0.01);
    assert!((links[0].bounds_pt.top - 80.0).abs() < 0.01);
    assert!((links[0].bounds_pt.right - 200.0).abs() < 0.01);
    assert!((links[0].bounds_pt.bottom - 100.0).abs() < 0.01);

    assert_eq!(links[1].target, PdfLinkTarget::Page(1));
    assert!((links[1].bounds_pt.left - 50.0).abs() < 0.01);
    assert!((links[1].bounds_pt.top - 110.0).abs() < 0.01);
    assert!((links[1].bounds_pt.right - 200.0).abs() < 0.01);
    assert!((links[1].bounds_pt.bottom - 130.0).abs() < 0.01);

    assert_eq!(
        links[2].target,
        PdfLinkTarget::Uri(String::from("https://example.org/docs"))
    );
    assert!((links[2].bounds_pt.left - 50.0).abs() < 0.01);
    assert!((links[2].bounds_pt.top - 140.0).abs() < 0.01);
    assert!((links[2].bounds_pt.right - 250.0).abs() < 0.01);
    assert!((links[2].bounds_pt.bottom - 160.0).abs() < 0.01);

    assert!(
        engine
            .extract_page_links(doc_id, 1)
            .expect("page 1 links")
            .is_empty(),
        "page 1 has no link annotations"
    );
    assert!(matches!(
        engine.extract_page_links(doc_id, 99),
        Err(EngineError::InvalidPageIndex { .. })
    ));

    engine.close_document(doc_id).expect("close link PDF");
}

#[test]
fn page_count_and_one_based_labels_match_lopdf_across_doc_sizes() {
    let engine = PdfEngine::new(PdfEngineConfig::default()).expect("init PdfEngine");
    for count in [1_usize, 12, 76] {
        let bytes = build_test_pdf(count, OutlineMode::None);
        let parsed = lopdf::Document::load_mem(&bytes).expect("lopdf parses synthetic pdf");
        let lopdf_count = parsed.get_pages().len();
        assert_eq!(lopdf_count, count);

        let (doc_id, meta, metrics) = engine.open_bytes(bytes, None).expect("engine opens pdf");
        assert_eq!(meta.page_count as usize, lopdf_count);
        assert_eq!(metrics.len(), lopdf_count);
        assert_eq!(
            kite_pdf_engine::format_one_based_page_label(0, &metrics),
            (1, count)
        );
        assert_eq!(
            kite_pdf_engine::format_one_based_page_label(
                u32::try_from(count - 1).expect("fits u32"),
                &metrics
            ),
            (u32::try_from(count).expect("fits u32"), count)
        );
        engine.close_document(doc_id).expect("close pdf");
    }
}

#[test]
fn viewport_gen_bumps_monotonically_for_stale_cancellation() {
    let engine = PdfEngine::new(PdfEngineConfig::default()).expect("init PdfEngine");
    let g1 = engine.current_viewport_gen();
    let g2 = engine.bump_viewport_gen();
    let g3 = engine.bump_viewport_gen();
    assert!(g1 < g2 && g2 < g3);
    assert!(kite_pdf_engine::should_drop_stale_job(
        g1,
        g3,
        TilePriority::Visible
    ));
    assert!(!kite_pdf_engine::should_drop_stale_job(
        g1,
        g3,
        TilePriority::Mipmap
    ));
}
