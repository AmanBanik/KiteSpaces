//! Integration tests for `kite-ui` Sketch-Vector overlay, 2-in-1 stylus/touch
//! separation, undo/redo history, and portable ISO 32000 PDF `/AP` + `/KiteMeta` saves.

#![expect(
    clippy::expect_used,
    reason = "Integration tests use expect with descriptive failure messages"
)]

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use kite_core_types::{
    PageMetrics, PageRectPt, Point2D, ReadingMode, RenderPreset, Rgba8, TextCharBox, TileKey,
    TilePriority,
};
use kite_crypto::{EncryptOptions, PdfPermissions, ProtectionMode};
use kite_pdf_engine::{PdfEngine, PdfEngineConfig, RenderRequest};
use kite_sketch::{
    build_render_plan,
    pdf_export::{import_annotations_from_pdf_bytes, save_annotations_to_pdf_bytes},
    FillStyle, InkSample, SketchDocument, SketchElement, SketchFontFamily, SketchKind, SketchStyle,
    StrokePattern,
};
use kite_ui::compositor::compute_page_layouts;
use kite_ui::sketch_bridge::{
    build_pane_sketch_overlays, build_selection_box_overlay, build_shape_element,
    collect_text_selection_in_drag, hit_test_editable_text, save_tab_annotations_to_path,
    LiveSketchPreview, UndoRedoStack,
};
use kite_ui::stylus::{
    select_radial_slice, PointerKind, PointerPhase, PointerSample, SketchTool, StylusAction,
    StylusRouter, RADIAL_SLICES,
};
use kite_ui::toolkit_bridge::{
    open_pdf_display_in_engine, open_possibly_encrypted_pdf, protect_and_save_pdf, OpenPdfOutcome,
};
use lopdf::content::{Content, Operation};
use lopdf::dictionary;
use lopdf::{Document, Object, Stream};
use zeroize::Zeroizing;

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("kitepdf_sketch_ui_{tag}_{nanos}"));
    fs::create_dir_all(&dir).expect("create temp test directory");
    dir
}

fn build_synthetic_pdf_bytes() -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let pages_root_id = doc.new_object_id();
    let content = Content {
        operations: vec![
            Operation::new("rg", vec![0.95.into(), 0.95.into(), 0.95.into()]),
            Operation::new(
                "re",
                vec![36.0.into(), 36.0.into(), 520.0.into(), 720.0.into()],
            ),
            Operation::new("f", vec![]),
        ],
    };
    let encoded = content.encode().expect("encode PDF stream");
    let content_id = doc.add_object(Stream::new(dictionary! {}, encoded));
    let leaf_page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_root_id,
        "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
        "Contents" => content_id,
    });
    doc.objects.insert(
        pages_root_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![Object::from(leaf_page_id)],
        }),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_root_id,
    });
    doc.trailer.set("Root", catalog_id);
    let mut out = Vec::new();
    doc.save_to(&mut out).expect("serialize synthetic PDF");
    out
}

fn sample_sketch_style() -> SketchStyle {
    SketchStyle {
        stroke: Rgba8::new(30, 41, 59, 255),
        fill: Some(Rgba8::new(147, 197, 253, 185)),
        fill_style: FillStyle::Hachure,
        stroke_pattern: StrokePattern::Dashed,
        stroke_width_pt: 2.5,
        ..SketchStyle::default()
    }
}

fn make_sample(
    kind: PointerKind,
    phase: PointerPhase,
    vp_x: f32,
    vp_y: f32,
    pt: Option<Point2D>,
    timestamp_ms: u64,
) -> PointerSample {
    PointerSample {
        kind,
        phase,
        viewport_x_px: vp_x,
        viewport_y_px: vp_y,
        page_index: pt.map(|_| 0),
        page_pt: pt,
        pressure: 0.75,
        timestamp_ms,
    }
}

#[test]
fn stylus_ink_prediction_and_palm_rejection() {
    let mut router = StylusRouter::new();
    let mut doc = SketchDocument::new();

    let _ = router.handle_pointer(
        make_sample(
            PointerKind::PenNib,
            PointerPhase::Down,
            120.0,
            140.0,
            Some(Point2D { x: 80.0, y: 100.0 }),
            10,
        ),
        &mut doc,
        10.0,
    );
    let move_action = router.handle_pointer(
        make_sample(
            PointerKind::PenNib,
            PointerPhase::Move,
            150.0,
            155.0,
            Some(Point2D { x: 110.0, y: 115.0 }),
            26,
        ),
        &mut doc,
        10.0,
    );
    assert!(
        matches!(
            move_action,
            StylusAction::InkStrokeUpdated {
                predicted_tip_pt: Some(_),
                ..
            }
        ),
        "live pen movement yields 1-frame prediction"
    );

    let palm = router.handle_pointer(
        make_sample(
            PointerKind::Touch,
            PointerPhase::Down,
            300.0,
            300.0,
            None,
            28,
        ),
        &mut doc,
        10.0,
    );
    assert_eq!(
        palm,
        StylusAction::SuppressedPalmTouch,
        "touch rejected while pen active"
    );

    let committed = router.handle_pointer(
        make_sample(
            PointerKind::PenNib,
            PointerPhase::Up,
            170.0,
            165.0,
            Some(Point2D { x: 130.0, y: 125.0 }),
            42,
        ),
        &mut doc,
        10.0,
    );
    assert!(
        matches!(committed, StylusAction::InkStrokeCommitted { .. }),
        "pen up commits ink stroke"
    );
}

#[test]
fn overlay_builds_committed_and_live_shape_preview_paths() {
    let style = sample_sketch_style();
    let mut doc = SketchDocument::new();
    doc.add_element(SketchElement {
        id: 1,
        page_index: 0,
        seed: 7,
        kind: SketchKind::Ink {
            samples: vec![
                InkSample {
                    point: Point2D { x: 80.0, y: 100.0 },
                    pressure: 0.7,
                    timestamp_ms: 10,
                },
                InkSample {
                    point: Point2D { x: 130.0, y: 125.0 },
                    pressure: 0.6,
                    timestamp_ms: 42,
                },
            ],
        },
        style: style.clone(),
    });

    let pages = [PageMetrics {
        page_index: 0,
        width_pt: 595.0,
        height_pt: 842.0,
        rotation_deg: 0,
    }];
    let (layouts, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 0, 900.0);
    let (overlay, live_paths) = build_pane_sketch_overlays(
        &doc,
        &layouts,
        0.0,
        720.0,
        0,
        Some(LiveSketchPreview {
            live_ink: None,
            live_shape: Some((
                SketchTool::Arrow,
                0,
                Point2D { x: 40.0, y: 40.0 },
                Point2D { x: 100.0, y: 90.0 },
                &style,
                11,
            )),
            selected_element_id: None,
        }),
    );
    assert!(
        !overlay.paths.is_empty(),
        "committed sketch paths generated"
    );
    assert!(!live_paths.is_empty(), "live arrow preview generated");
    assert_eq!(select_radial_slice(0.0, -40.0), Some(SketchTool::Ink));
    assert_eq!(select_radial_slice(-40.0, -40.0), Some(SketchTool::Eraser));
}

#[test]
fn undo_redo_and_portable_iso32000_pdf_save_roundtrip() {
    let mut doc = SketchDocument::new();
    let mut undo = UndoRedoStack::new();
    let style = sample_sketch_style();

    undo.push_snapshot(&doc);
    let box_el = build_shape_element(
        1,
        0,
        8,
        SketchTool::Box,
        Point2D { x: 180.0, y: 180.0 },
        Point2D { x: 320.0, y: 260.0 },
        &style,
    )
    .expect("box shape builds");
    doc.add_element(box_el);
    doc.add_element(SketchElement {
        id: 2,
        page_index: 0,
        seed: 9,
        kind: SketchKind::FreeText {
            bounds: PageRectPt {
                left: 190.0,
                top: 200.0,
                right: 310.0,
                bottom: 240.0,
            },
            text: String::from("Key Lemma"),
            font: SketchFontFamily::HandLettered,
            font_size_pt: 14.0,
            rotation_deg: 0.0,
        },
        style,
    });

    assert_eq!(doc.elements.len(), 2, "two elements present");
    assert!(undo.undo(&mut doc), "undo restores empty doc");
    assert_eq!(doc.elements.len(), 0, "document empty after undo");
    assert!(undo.redo(&mut doc), "redo restores two elements");
    assert_eq!(doc.elements.len(), 2, "two elements restored");

    let dir = temp_test_dir("roundtrip");
    let input_pdf = dir.join("source.pdf");
    let output_pdf = dir.join("annotated.pdf");
    let pdf_bytes = build_synthetic_pdf_bytes();
    fs::write(&input_pdf, &pdf_bytes).expect("write source PDF");

    save_tab_annotations_to_path(Some(&input_pdf), None, &output_pdf, &doc)
        .expect("save annotated PDF from file");
    let saved_bytes = fs::read(&output_pdf).expect("read saved PDF");
    let reimported =
        import_annotations_from_pdf_bytes(&saved_bytes).expect("import KiteMeta from saved PDF");

    assert_eq!(
        reimported.elements.len(),
        doc.elements.len(),
        "reimported annotation count matches saved document"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn select_drag_selection_overlay_and_delete_undo() {
    let style = sample_sketch_style();
    let mut doc = SketchDocument::new();
    let mut undo = UndoRedoStack::new();

    let box_el = build_shape_element(
        10,
        0,
        555,
        SketchTool::Box,
        Point2D { x: 100.0, y: 100.0 },
        Point2D { x: 220.0, y: 170.0 },
        &style,
    )
    .expect("box builds");
    doc.add_element(box_el);

    let mut router = StylusRouter::new();
    router.set_active_tool(SketchTool::Select);

    let pre_drag_doc = doc.clone();
    let sel = router.handle_pointer(
        make_sample(
            PointerKind::Mouse,
            PointerPhase::Down,
            102.0,
            110.0,
            Some(Point2D { x: 102.0, y: 110.0 }),
            10,
        ),
        &mut doc,
        8.0,
    );
    assert_eq!(
        sel,
        StylusAction::ElementSelected {
            element_id: Some(10),
            page_index: Some(0),
        }
    );
    let _ = router.handle_pointer(
        make_sample(
            PointerKind::Mouse,
            PointerPhase::Move,
            127.0,
            125.0,
            Some(Point2D { x: 127.0, y: 125.0 }),
            20,
        ),
        &mut doc,
        8.0,
    );
    let commit = router.handle_pointer(
        make_sample(
            PointerKind::Mouse,
            PointerPhase::Up,
            127.0,
            125.0,
            Some(Point2D { x: 127.0, y: 125.0 }),
            30,
        ),
        &mut doc,
        8.0,
    );
    assert_eq!(
        commit,
        StylusAction::ElementDragCommitted {
            element_id: 10,
            page_index: 0,
            moved: true,
        }
    );
    undo.push_snapshot(&pre_drag_doc);
    assert_eq!(doc.elements[0].seed, 555, "seed preserved after drag");

    let pages = [PageMetrics {
        page_index: 0,
        width_pt: 595.0,
        height_pt: 842.0,
        rotation_deg: 0,
    }];
    let (layouts, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 0, 900.0);
    let (_, live_paths) = build_pane_sketch_overlays(
        &doc,
        &layouts,
        0.0,
        720.0,
        0,
        Some(LiveSketchPreview {
            live_ink: None,
            live_shape: None,
            selected_element_id: router.selected_element_id,
        }),
    );
    assert_eq!(live_paths.len(), 1);
    assert_eq!(live_paths[0].stroke_color, Rgba8::new(10, 132, 255, 220));
    let direct_sel = build_selection_box_overlay(&doc.elements[0], &layouts[0], 0.0, 0)
        .expect("direct selection box overlay builds");
    assert_eq!(live_paths[0], direct_sel);

    undo.push_snapshot(&doc);
    assert!(router.delete_selected(&mut doc).is_some());
    assert_eq!(doc.elements.len(), 0);
    assert!(undo.undo(&mut doc));
    assert_eq!(doc.elements.len(), 1);
}

#[test]
fn text_wrap_parity_matches_layout_plan() {
    let style = sample_sketch_style();
    let mut doc = SketchDocument::new();
    doc.add_element(SketchElement {
        id: 11,
        page_index: 0,
        seed: 666,
        kind: SketchKind::FreeText {
            bounds: PageRectPt {
                left: 110.0,
                top: 210.0,
                right: 195.0,
                bottom: 290.0,
            },
            text: String::from("Diagramming polish with wrapped text parity"),
            font: SketchFontFamily::HandLettered,
            font_size_pt: 14.0,
            rotation_deg: 0.0,
        },
        style,
    });

    let pages = [PageMetrics {
        page_index: 0,
        width_pt: 595.0,
        height_pt: 842.0,
        rotation_deg: 0,
    }];
    let (layouts, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 0, 900.0);
    let (overlay, _) = build_pane_sketch_overlays(&doc, &layouts, 0.0, 720.0, 0, None);
    let expected_text = build_render_plan(&doc.elements[0])
        .text
        .expect("text layout plan")
        .wrapped_lines
        .join("\n");
    assert_eq!(overlay.texts.len(), 1);
    assert_eq!(overlay.texts[0].text, expected_text);
}

#[test]
fn radial_ten_slices_callout_edit_hit_test_and_text_drag_selection() {
    assert_eq!(RADIAL_SLICES.len(), 10);
    assert_eq!(select_radial_slice(0.0, 48.0), Some(SketchTool::Callout));
    // 198 deg -> (-45.6, -14.8)
    let sel_rad = 198.0_f32.to_radians();
    assert_eq!(
        select_radial_slice(48.0 * sel_rad.cos(), 48.0 * sel_rad.sin()),
        Some(SketchTool::Select)
    );

    let style = sample_sketch_style();
    let mut doc = SketchDocument::new();
    let callout = build_shape_element(
        99,
        0,
        42,
        SketchTool::Callout,
        Point2D { x: 120.0, y: 140.0 },
        Point2D { x: 260.0, y: 200.0 },
        &style,
    )
    .expect("callout builds");
    doc.add_element(callout);

    let hit = hit_test_editable_text(&doc, 0, Point2D { x: 180.0, y: 170.0 }, 4.0)
        .expect("callout hits editable text helper");
    assert_eq!(hit.0, 99);
    assert_eq!(hit.2, "Callout");

    let pages = [PageMetrics {
        page_index: 0,
        width_pt: 595.0,
        height_pt: 842.0,
        rotation_deg: 0,
    }];
    let (layouts, _) = compute_page_layouts(&pages, ReadingMode::Continuous, 100, 0, 900.0);
    let (overlay, _) = build_pane_sketch_overlays(&doc, &layouts, 0.0, 720.0, 0, None);
    assert!(
        !overlay.paths.is_empty(),
        "callout emits outline/tail paths"
    );
    assert_eq!(overlay.texts.len(), 1, "callout emits text label");
    assert_eq!(overlay.texts[0].text, "Callout");

    let chars = ["AB", "CD"]
        .into_iter()
        .enumerate()
        .flat_map(|(row, line)| {
            let top = 80.0 + f32::from(u16::try_from(row).unwrap_or(0)) * 22.0;
            line.chars().enumerate().map(move |(col, ch)| {
                let left = 40.0 + f32::from(u16::try_from(col).unwrap_or(0)) * 12.0;
                TextCharBox {
                    ch,
                    bounds_pt: PageRectPt {
                        left,
                        top,
                        right: left + 10.0,
                        bottom: top + 14.0,
                    },
                }
            })
        })
        .collect::<Vec<_>>();
    let (txt, rects) = collect_text_selection_in_drag(
        &chars,
        Point2D { x: 52.0, y: 86.0 },
        Point2D { x: 46.0, y: 108.0 },
    );
    assert_eq!(txt, "B\nC");
    assert_eq!(rects.len(), 2);
}

fn build_blank_synthetic_pdf_bytes() -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let pages_root_id = doc.new_object_id();
    let content_id = doc.add_object(Stream::new(dictionary! {}, Vec::new()));
    let leaf_page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_root_id,
        "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
        "Resources" => dictionary! {},
        "Contents" => content_id,
    });
    doc.objects.insert(
        pages_root_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Count" => 1,
            "Kids" => vec![Object::from(leaf_page_id)],
        }),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_root_id,
    });
    doc.trailer.set("Root", catalog_id);
    let mut out = Vec::new();
    doc.save_to(&mut out)
        .expect("serialize blank synthetic PDF");
    out
}

fn count_non_white_pixels(engine: &PdfEngine, doc_id: u64) -> usize {
    let tile = engine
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
        .expect("PDFium render page 0 tile 0");
    tile.rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] != 255 || px[1] != 255 || px[2] != 255)
        .count()
}

fn build_encrypted_zero_ghost_doc() -> SketchDocument {
    let mut doc = SketchDocument::new();
    doc.add_element(SketchElement {
        id: 701,
        page_index: 0,
        seed: 8801,
        kind: SketchKind::Ink {
            samples: vec![
                InkSample {
                    point: Point2D { x: 45.0, y: 55.0 },
                    pressure: 0.5,
                    timestamp_ms: 0,
                },
                InkSample {
                    point: Point2D { x: 145.0, y: 105.0 },
                    pressure: 0.9,
                    timestamp_ms: 16,
                },
                InkSample {
                    point: Point2D { x: 235.0, y: 70.0 },
                    pressure: 0.6,
                    timestamp_ms: 32,
                },
            ],
        },
        style: SketchStyle {
            stroke: Rgba8::new(15, 98, 254, 255),
            stroke_width_pt: 5.0,
            ..SketchStyle::default()
        },
    });
    doc.add_element(SketchElement {
        id: 702,
        page_index: 0,
        seed: 8802,
        kind: SketchKind::FreeText {
            bounds: PageRectPt {
                left: 45.0,
                top: 160.0,
                right: 300.0,
                bottom: 240.0,
            },
            text: String::from("Encrypted Zero-Ghost /AP Test"),
            font: SketchFontFamily::Roboto,
            font_size_pt: 16.0,
            rotation_deg: 0.0,
        },
        style: SketchStyle {
            stroke: Rgba8::new(185, 28, 28, 255),
            fill: None,
            fill_style: FillStyle::None,
            ..SketchStyle::default()
        },
    });
    doc
}

fn verify_decrypted_ap_stripping(
    engine: &PdfEngine,
    decrypted: &[u8],
    annotations: &SketchDocument,
) {
    // Confirm embedded /AP actually exists in the decrypted PDF before display stripping.
    let (raw_ap_id, _, _, _) =
        open_pdf_display_in_engine(engine, decrypted, &SketchDocument::new())
            .expect("open decrypted PDF without stripping /AP");
    assert!(
        count_non_white_pixels(engine, raw_ap_id) > 100,
        "decrypted PDF must contain visible /AP pixels when unstripped"
    );
    let _ = engine.close_document(raw_ap_id);

    // Confirm explicit open_pdf_display_in_engine with non-empty annotations strips /AP.
    let (stripped_id, _, _, _) = open_pdf_display_in_engine(engine, decrypted, annotations)
        .expect("open decrypted PDF with /AP stripping");
    assert_eq!(
        count_non_white_pixels(engine, stripped_id),
        0,
        "open_pdf_display_in_engine with annotations must yield pure white PDFium tile"
    );
    let _ = engine.close_document(stripped_id);
}

#[test]
#[cfg_attr(miri, ignore = "PDFium C FFI unsupported under Miri")]
fn encrypted_pdf_ap_save_reload_delete_zero_ghost_roundtrip() {
    let blank_pdf = build_blank_synthetic_pdf_bytes();
    let mut doc = build_encrypted_zero_ghost_doc();

    let dir = temp_test_dir("encrypted_ap_zero_ghost");
    let enc_path = dir.join("protected.pdf");
    let secret = Zeroizing::new(String::from("k9t3m2"));
    let encrypt_opts = EncryptOptions {
        user_passcode: secret.clone(),
        owner_passphrase: None,
        mode: ProtectionMode::QuickPermutation6,
        permissions: PdfPermissions::allow_all(),
        encrypt_metadata: true,
    };

    protect_and_save_pdf(None, Some(&blank_pdf), &doc, &enc_path, &encrypt_opts)
        .expect("protect_and_save_pdf must write AES-256 R6 PDF");

    let engine = PdfEngine::new(PdfEngineConfig::default()).expect("PdfEngine initializes");

    let decrypted_bytes = match open_possibly_encrypted_pdf(&engine, &enc_path, Some(&secret))
        .expect("unlock and open encrypted PDF")
    {
        OpenPdfOutcome::Opened {
            doc_id,
            annotations,
            source_bytes,
            was_encrypted,
            ..
        } => {
            assert!(
                was_encrypted,
                "open_possibly_encrypted_pdf must report was_encrypted == true"
            );
            assert_eq!(
                annotations, doc,
                "unlocked encrypted PDF must restore Ink + FreeText annotations 100%"
            );
            assert_eq!(
                count_non_white_pixels(&engine, doc_id),
                0,
                "open_pdf_display_in_engine must strip /AP cleanly so PDFium tile is pure white"
            );
            let _ = engine.close_document(doc_id);

            let decrypted = source_bytes.expect("decrypted plaintext bytes returned");
            verify_decrypted_ap_stripping(&engine, &decrypted, &annotations);
            decrypted
        }
        other => {
            panic!("correct passcode must unlock AES-256 R6 PDF, got {other:?}")
        }
    };

    // Clear annotations, strip them cleanly into plaintext bytes, and re-encrypt.
    doc.elements.clear();
    let plaintext_cleared_bytes = save_annotations_to_pdf_bytes(&decrypted_bytes, &doc)
        .expect("clear annotations from decrypted plaintext PDF bytes");
    protect_and_save_pdf(
        None,
        Some(&plaintext_cleared_bytes),
        &doc,
        &enc_path,
        &encrypt_opts,
    )
    .expect("re-encrypt cleared plaintext PDF");

    match open_possibly_encrypted_pdf(&engine, &enc_path, Some(&secret))
        .expect("re-unlock and open cleared encrypted PDF")
    {
        OpenPdfOutcome::Opened {
            doc_id,
            annotations,
            was_encrypted,
            ..
        } => {
            assert!(
                was_encrypted,
                "reopened encrypted PDF must report was_encrypted == true"
            );
            assert!(
                annotations.elements.is_empty(),
                "cleared encrypted PDF must have zero remaining annotations"
            );
            assert_eq!(
                count_non_white_pixels(&engine, doc_id),
                0,
                "cleared encrypted PDF must render 100% pure white with zero ghost /AP pixels"
            );
            let _ = engine.close_document(doc_id);
        }
        other => {
            panic!("correct passcode must unlock re-encrypted cleared PDF, got {other:?}")
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
