//! End-to-end ISO 32000 PDF `/AP` roundtrip and `PDFium` rasterization verification
//! for all `kite-sketch` annotation primitives, fill styles, and embedded fonts.

use kite_core_types::{PageRectPt, Point2D, RenderPreset, Rgba8, TileKey, TilePriority};
use kite_pdf_engine::{PdfEngine, PdfEngineConfig};
use kite_sketch::pdf_export::{
    import_annotations_from_pdf_bytes, save_annotations_to_pdf_bytes,
    strip_kite_annotations_from_pdf_bytes, KITE_META_KEY,
};
use kite_sketch::{
    ArrowHeadStyle, FillStyle, InkSample, SketchDocument, SketchElement, SketchFontFamily,
    SketchKind, SketchStyle, StrokePattern,
};
use lopdf::{dictionary, Document, Object};

fn make_multipage_synthetic_pdf(page_count: usize) -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let page_tree_id = doc.new_object_id();
    let mut kid_refs = Vec::with_capacity(page_count);

    for _ in 0..page_count {
        let content_id = doc.add_object(lopdf::Stream::new(dictionary! {}, Vec::new()));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => Object::Reference(page_tree_id),
            "MediaBox" => Object::Array(vec![
                Object::Integer(0),
                Object::Integer(0),
                Object::Real(595.0),
                Object::Real(842.0),
            ]),
            "Resources" => dictionary! {},
            "Contents" => Object::Reference(content_id),
        });
        kid_refs.push(Object::Reference(page_id));
    }

    let pages_dict = dictionary! {
        "Type" => "Pages",
        "Count" => Object::Integer(i64::try_from(kid_refs.len()).unwrap_or(0)),
        "Kids" => Object::Array(kid_refs),
    };
    doc.objects
        .insert(page_tree_id, Object::Dictionary(pages_dict));

    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => Object::Reference(page_tree_id),
    });
    doc.trailer.set("Root", Object::Reference(catalog_id));

    let mut out = Vec::new();
    let res = doc.save_to(&mut out);
    assert!(res.is_ok(), "synthetic multi-page PDF must serialize");
    out
}

fn add_page0_stroke_and_arrow_elements(doc: &mut SketchDocument) {
    // 1. Ink (blue)
    doc.add_element(SketchElement {
        id: 1,
        page_index: 0,
        seed: 1001,
        kind: SketchKind::Ink {
            samples: vec![
                InkSample {
                    point: Point2D { x: 40.0, y: 60.0 },
                    pressure: 0.4,
                    timestamp_ms: 0,
                },
                InkSample {
                    point: Point2D { x: 110.0, y: 85.0 },
                    pressure: 0.9,
                    timestamp_ms: 14,
                },
                InkSample {
                    point: Point2D { x: 190.0, y: 65.0 },
                    pressure: 0.6,
                    timestamp_ms: 28,
                },
            ],
        },
        style: SketchStyle {
            stroke: Rgba8::new(15, 98, 254, 255),
            stroke_width_pt: 5.0,
            ..SketchStyle::default()
        },
    });

    // 2. Line with Single arrow (red)
    doc.add_element(SketchElement {
        id: 2,
        page_index: 0,
        seed: 1002,
        kind: SketchKind::Line {
            start: Point2D { x: 45.0, y: 150.0 },
            end: Point2D { x: 260.0, y: 180.0 },
            arrow: ArrowHeadStyle::Single,
        },
        style: SketchStyle {
            stroke: Rgba8::new(220, 38, 38, 255),
            stroke_width_pt: 4.0,
            ..SketchStyle::default()
        },
    });

    // 3. Line with Double arrow (green)
    doc.add_element(SketchElement {
        id: 3,
        page_index: 0,
        seed: 1003,
        kind: SketchKind::Line {
            start: Point2D { x: 50.0, y: 240.0 },
            end: Point2D { x: 280.0, y: 290.0 },
            arrow: ArrowHeadStyle::Double,
        },
        style: SketchStyle {
            stroke: Rgba8::new(22, 163, 74, 255),
            stroke_width_pt: 4.0,
            ..SketchStyle::default()
        },
    });
}

fn add_page1_filled_shape_elements(doc: &mut SketchDocument) {
    // 4. Rectangle with FillStyle::None (navy)
    doc.add_element(SketchElement {
        id: 4,
        page_index: 1,
        seed: 2001,
        kind: SketchKind::Rectangle {
            bounds: PageRectPt {
                left: 40.0,
                top: 40.0,
                right: 190.0,
                bottom: 130.0,
            },
            corner_radius_pt: 0.0,
            rotation_deg: 0.0,
        },
        style: SketchStyle {
            stroke: Rgba8::new(30, 41, 59, 255),
            fill: None,
            fill_style: FillStyle::None,
            stroke_width_pt: 3.0,
            ..SketchStyle::default()
        },
    });

    // 5. Rounded Rectangle with FillStyle::Solid (amber/orange fill)
    doc.add_element(SketchElement {
        id: 5,
        page_index: 1,
        seed: 2002,
        kind: SketchKind::Rectangle {
            bounds: PageRectPt {
                left: 230.0,
                top: 40.0,
                right: 400.0,
                bottom: 140.0,
            },
            corner_radius_pt: 12.0,
            rotation_deg: 0.0,
        },
        style: SketchStyle {
            stroke: Rgba8::new(180, 83, 9, 255),
            fill: Some(Rgba8::new(245, 158, 11, 210)),
            fill_style: FillStyle::Solid,
            stroke_width_pt: 3.0,
            ..SketchStyle::default()
        },
    });

    // 6. Ellipse with FillStyle::Hachure (purple)
    doc.add_element(SketchElement {
        id: 6,
        page_index: 1,
        seed: 2003,
        kind: SketchKind::Ellipse {
            bounds: PageRectPt {
                left: 45.0,
                top: 180.0,
                right: 215.0,
                bottom: 290.0,
            },
            rotation_deg: 0.0,
        },
        style: SketchStyle {
            stroke: Rgba8::new(107, 33, 168, 255),
            fill: Some(Rgba8::new(147, 51, 234, 220)),
            fill_style: FillStyle::Hachure,
            stroke_width_pt: 2.5,
            ..SketchStyle::default()
        },
    });

    // 7. Diamond with FillStyle::CrossHatch (teal)
    doc.add_element(SketchElement {
        id: 7,
        page_index: 1,
        seed: 2004,
        kind: SketchKind::Diamond {
            bounds: PageRectPt {
                left: 250.0,
                top: 180.0,
                right: 410.0,
                bottom: 320.0,
            },
            rotation_deg: 0.0,
        },
        style: SketchStyle {
            stroke: Rgba8::new(15, 118, 110, 255),
            fill: Some(Rgba8::new(13, 148, 136, 220)),
            fill_style: FillStyle::CrossHatch,
            stroke_width_pt: 2.5,
            ..SketchStyle::default()
        },
    });
}

fn add_page2_text_elements(doc: &mut SketchDocument) {
    // 8. Callout with PatrickHand-Regular + Solid fill
    doc.add_element(SketchElement {
        id: 8,
        page_index: 2,
        seed: 3001,
        kind: SketchKind::Callout {
            bounds: PageRectPt {
                left: 50.0,
                top: 60.0,
                right: 290.0,
                bottom: 165.0,
            },
            tail: Some(Point2D { x: 160.0, y: 215.0 }),
            text: String::from("Hand-lettered Callout: a^2 + b^2 = c^2"),
            font: SketchFontFamily::HandLettered,
            font_size_pt: 15.0,
            rotation_deg: 0.0,
        },
        style: SketchStyle {
            stroke: Rgba8::new(30, 58, 138, 255),
            fill: Some(Rgba8::new(191, 219, 254, 200)),
            fill_style: FillStyle::Solid,
            stroke_width_pt: 2.5,
            ..SketchStyle::default()
        },
    });

    // 9. FreeText with Roboto-Regular
    doc.add_element(SketchElement {
        id: 9,
        page_index: 2,
        seed: 3002,
        kind: SketchKind::FreeText {
            bounds: PageRectPt {
                left: 50.0,
                top: 250.0,
                right: 360.0,
                bottom: 340.0,
            },
            text: String::from("Roboto FreeText annotation — verify /ToUnicode"),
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
}

fn build_comprehensive_sketch_doc() -> SketchDocument {
    let mut doc = SketchDocument::new();
    add_page0_stroke_and_arrow_elements(&mut doc);
    add_page1_filled_shape_elements(&mut doc);
    add_page2_text_elements(&mut doc);
    doc
}

fn render_tile_zero(
    engine: &PdfEngine,
    doc_id: u64,
    page_index: u32,
) -> kite_core_types::TileBitmap {
    let res = engine.get_or_render_tile(kite_pdf_engine::RenderRequest {
        key: TileKey {
            doc_id,
            page_index,
            tile_x: 0,
            tile_y: 0,
            zoom_pct: 100,
            preset: RenderPreset::TypedAcademic,
        },
        priority: TilePriority::Visible,
        preset: RenderPreset::TypedAcademic,
    });
    assert!(
        res.is_ok(),
        "PDFium must render page {page_index}: {:?}",
        res.as_ref().err()
    );
    match res {
        Ok(tile) => tile,
        Err(err) => unreachable!("asserted Ok above: {err}"),
    }
}

fn count_matching_pixels(rgba: &[u8], predicate: impl Fn(u8, u8, u8) -> bool) -> usize {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .filter(|px| predicate(px[0], px[1], px[2]))
        .count()
}

#[test]
#[cfg_attr(miri, ignore = "PDFium C FFI unsupported under Miri")]
fn multipage_pdf_ap_roundtrip_and_pdfium_color_channel_verification() {
    let base_pdf = make_multipage_synthetic_pdf(3);
    let original = build_comprehensive_sketch_doc();

    let saved_res = save_annotations_to_pdf_bytes(&base_pdf, &original);
    assert!(
        saved_res.is_ok(),
        "save_annotations_to_pdf_bytes failed: {:?}",
        saved_res.as_ref().err()
    );
    let Ok(saved_bytes) = saved_res else {
        return;
    };

    // 1. Exact lossless /KiteMeta roundtrip verification.
    let imported_res = import_annotations_from_pdf_bytes(&saved_bytes);
    assert!(
        imported_res.is_ok(),
        "import_annotations_from_pdf_bytes failed: {:?}",
        imported_res.as_ref().err()
    );
    assert_eq!(
        imported_res.ok(),
        Some(original),
        "restored SketchDocument must exactly match elements, seeds, styles, and text"
    );

    // 2. Rasterize all 3 annotated pages with PDFium and verify expected color channels.
    let engine_res = PdfEngine::new(PdfEngineConfig::default());
    assert!(
        engine_res.is_ok(),
        "PdfEngine must initialize in verification environment: {:?}",
        engine_res.as_ref().err()
    );
    let Ok(engine) = engine_res else {
        return;
    };

    let open_res = engine.open_bytes(saved_bytes.clone(), None);
    assert!(
        open_res.is_ok(),
        "PdfEngine must open saved annotated PDF: {:?}",
        open_res.as_ref().err()
    );
    let Ok((doc_id, _, _)) = open_res else {
        return;
    };

    // Page 0: blue ink + red single arrow + green double arrow.
    let tile0 = render_tile_zero(&engine, doc_id, 0);
    let blue_px = count_matching_pixels(tile0.rgba(), |r, g, b| {
        b > r.saturating_add(40) && b > g.saturating_add(20)
    });
    let red_px = count_matching_pixels(tile0.rgba(), |r, g, b| {
        r > g.saturating_add(40) && r > b.saturating_add(40)
    });
    let green_px = count_matching_pixels(tile0.rgba(), |r, g, b| {
        g > r.saturating_add(30) && g > b.saturating_add(20)
    });
    assert!(
        blue_px > 100,
        "expected visible blue ink pixels on page 0, got {blue_px}"
    );
    assert!(
        red_px > 50,
        "expected visible red arrow pixels on page 0, got {red_px}"
    );
    assert!(
        green_px > 50,
        "expected visible green double-arrow pixels on page 0, got {green_px}"
    );

    // Page 1: navy rect + amber/orange solid rect + purple hachure ellipse + teal crosshatch diamond.
    let tile1 = render_tile_zero(&engine, doc_id, 1);
    let amber_px = count_matching_pixels(tile1.rgba(), |r, g, b| r > 200 && g > 130 && b < 140);
    let purple_px = count_matching_pixels(tile1.rgba(), |r, g, b| {
        r > g.saturating_add(25) && b > g.saturating_add(40)
    });
    let teal_px = count_matching_pixels(tile1.rgba(), |r, g, b| {
        g > r.saturating_add(30) && b > r.saturating_add(25)
    });
    assert!(
        amber_px > 500,
        "expected visible amber solid-filled rect pixels on page 1, got {amber_px}"
    );
    assert!(
        purple_px > 100,
        "expected visible purple hachure ellipse pixels on page 1, got {purple_px}"
    );
    assert!(
        teal_px > 100,
        "expected visible teal crosshatch diamond pixels on page 1, got {teal_px}"
    );

    // Page 2: tinted callout (HandLettered) + crimson FreeText (Roboto).
    let tile2 = render_tile_zero(&engine, doc_id, 2);
    let callout_blue_px =
        count_matching_pixels(tile2.rgba(), |r, _g, b| b > r.saturating_add(20) && b > 180);
    let freetext_red_px = count_matching_pixels(tile2.rgba(), |r, g, b| {
        r > g.saturating_add(40) && r > b.saturating_add(40)
    });
    assert!(
        callout_blue_px > 500,
        "expected visible callout pixels on page 2, got {callout_blue_px}"
    );
    assert!(
        freetext_red_px > 40,
        "expected visible Roboto FreeText glyph pixels on page 2, got {freetext_red_px}"
    );

    let _ = engine.close_document(doc_id);

    // 3. Re-saving onto the already-annotated PDF replaces `/KiteMeta` annotations cleanly
    //    without duplicating them and preserves third-party annotations.
    verify_resave_replaces_without_duplication(&saved_bytes);
}

fn verify_resave_replaces_without_duplication(previously_saved_bytes: &[u8]) {
    let load_res = Document::load_mem(previously_saved_bytes);
    assert!(
        load_res.is_ok(),
        "previously saved PDF should load: {:?}",
        load_res.as_ref().err()
    );
    let Ok(mut pdf_doc) = load_res else {
        return;
    };
    let page0_id = pdf_doc.get_pages()[&1];
    let third_party_id = pdf_doc.add_object(dictionary! {
        "Type" => "Annot",
        "Subtype" => "Link",
        "Rect" => Object::Array(vec![12.into(), 12.into(), 80.into(), 32.into()]),
        "Contents" => Object::string_literal("External TOC Link"),
    });
    if let Ok(arr_ref) = pdf_doc
        .get_dictionary(page0_id)
        .and_then(|p| p.get(b"Annots"))
        .and_then(Object::as_reference)
    {
        if let Ok(arr) = pdf_doc
            .get_object_mut(arr_ref)
            .and_then(Object::as_array_mut)
        {
            arr.push(Object::Reference(third_party_id));
        }
    } else if let Ok(page_dict) = pdf_doc.get_dictionary_mut(page0_id) {
        let mut arr = page_dict
            .get(b"Annots")
            .and_then(Object::as_array)
            .cloned()
            .unwrap_or_default();
        arr.push(Object::Reference(third_party_id));
        page_dict.set("Annots", Object::Array(arr));
    }

    let mut with_link_bytes = Vec::new();
    assert!(
        pdf_doc.save_to(&mut with_link_bytes).is_ok(),
        "PDF with third-party link must serialize"
    );

    // Re-save with only 1 annotation on page 0.
    let mut replacement = SketchDocument::new();
    replacement.add_element(SketchElement {
        id: 999,
        page_index: 0,
        seed: 777,
        kind: SketchKind::Diamond {
            bounds: PageRectPt {
                left: 100.0,
                top: 100.0,
                right: 220.0,
                bottom: 200.0,
            },
            rotation_deg: 0.0,
        },
        style: SketchStyle::default(),
    });

    let resaved_res = save_annotations_to_pdf_bytes(&with_link_bytes, &replacement);
    assert!(
        resaved_res.is_ok(),
        "re-saving annotations must succeed: {:?}",
        resaved_res.as_ref().err()
    );
    let Ok(resaved_bytes) = resaved_res else {
        return;
    };

    let reimported = import_annotations_from_pdf_bytes(&resaved_bytes);
    assert_eq!(
        reimported.ok(),
        Some(replacement),
        "re-import after re-save must return only the updated annotations"
    );

    let reload_res = Document::load_mem(&resaved_bytes);
    assert!(
        reload_res.is_ok(),
        "resaved PDF must load: {:?}",
        reload_res.as_ref().err()
    );
    let Ok(reloaded) = reload_res else {
        return;
    };
    let pages = reloaded.get_pages();

    let p0_annots = reloaded.get_page_annotations(pages[&1]).unwrap_or_default();
    assert_eq!(
        p0_annots.len(),
        2,
        "page 0 must contain exactly 1 third-party /Link + 1 replacement /KiteMeta annot"
    );
    let kite_count_p0 = p0_annots.iter().filter(|d| d.has(KITE_META_KEY)).count();
    assert_eq!(kite_count_p0, 1, "no duplicate /KiteMeta annots on page 0");

    let p1_annots = reloaded.get_page_annotations(pages[&2]).unwrap_or_default();
    let p2_annots = reloaded.get_page_annotations(pages[&3]).unwrap_or_default();
    assert!(
        p1_annots.is_empty(),
        "old /KiteMeta annots on page 1 must be stripped"
    );
    assert!(
        p2_annots.is_empty(),
        "old /KiteMeta annots on page 2 must be stripped"
    );
}

fn pt_rect(left: f32, top: f32, right: f32, bottom: f32) -> PageRectPt {
    PageRectPt {
        left,
        top,
        right,
        bottom,
    }
}

fn pastel_hachure_box(
    id: u64,
    seed: u64,
    bounds: PageRectPt,
    stroke: Rgba8,
    fill: Rgba8,
) -> SketchElement {
    SketchElement {
        id,
        page_index: 0,
        seed,
        kind: SketchKind::Rectangle {
            bounds,
            corner_radius_pt: 8.0,
            rotation_deg: 0.0,
        },
        style: SketchStyle {
            stroke,
            fill: Some(fill),
            fill_style: FillStyle::Hachure,
            stroke_pattern: StrokePattern::Solid,
            stroke_width_pt: 2.5,
            ..SketchStyle::default()
        },
    }
}

fn build_multi_element_pastel_diagram() -> SketchDocument {
    let charcoal = Rgba8::new(30, 41, 59, 255); // #1e293b
    let mut diagram = SketchDocument::new();

    // 1–3. Pastel blue/amber/green Hachure boxes with #1e293b charcoal outlines.
    let boxes = [
        (
            101,
            4101,
            pt_rect(36.0, 40.0, 170.0, 120.0),
            Rgba8::new(147, 197, 253, 210),
        ),
        (
            102,
            4102,
            pt_rect(196.0, 40.0, 330.0, 120.0),
            Rgba8::new(252, 211, 77, 210),
        ),
        (
            103,
            4103,
            pt_rect(36.0, 145.0, 170.0, 225.0),
            Rgba8::new(134, 239, 172, 210),
        ),
    ];
    for (id, seed, bounds, fill) in boxes {
        diagram.add_element(pastel_hachure_box(id, seed, bounds, charcoal, fill));
    }

    // 4. Dashed ghost rectangle (no fill, Dashed pattern, #1e293b outline).
    diagram.add_element(SketchElement {
        id: 104,
        page_index: 0,
        seed: 4104,
        kind: SketchKind::Rectangle {
            bounds: pt_rect(196.0, 145.0, 330.0, 225.0),
            corner_radius_pt: 4.0,
            rotation_deg: 0.0,
        },
        style: SketchStyle {
            stroke: charcoal,
            fill: None,
            fill_style: FillStyle::None,
            stroke_pattern: StrokePattern::Dashed,
            stroke_width_pt: 2.25,
            ..SketchStyle::default()
        },
    });

    // 5. Charcoal arrow connecting boxes.
    diagram.add_element(SketchElement {
        id: 105,
        page_index: 0,
        seed: 4105,
        kind: SketchKind::Line {
            start: Point2D { x: 45.0, y: 248.0 },
            end: Point2D { x: 320.0, y: 248.0 },
            arrow: ArrowHeadStyle::Single,
        },
        style: SketchStyle {
            stroke: charcoal,
            fill: None,
            fill_style: FillStyle::None,
            stroke_pattern: StrokePattern::Solid,
            stroke_width_pt: 2.75,
            ..SketchStyle::default()
        },
    });

    // 6. Multi-line HandLettered label in charcoal #1e293b.
    diagram.add_element(SketchElement {
        id: 106,
        page_index: 0,
        seed: 4106,
        kind: SketchKind::FreeText {
            bounds: pt_rect(42.0, 266.0, 326.0, 340.0),
            text: String::from("Stage 1: Parse\nStage 2: Sketch & Export"),
            font: SketchFontFamily::HandLettered,
            font_size_pt: 15.0,
            rotation_deg: 0.0,
        },
        style: SketchStyle {
            stroke: charcoal,
            fill: None,
            fill_style: FillStyle::None,
            stroke_pattern: StrokePattern::Solid,
            ..SketchStyle::default()
        },
    });

    diagram
}

#[test]
#[cfg_attr(miri, ignore = "PDFium C FFI unsupported under Miri")]
fn multi_element_pastel_diagram_ap_roundtrip_and_pdfium_render() {
    let base_pdf = make_multipage_synthetic_pdf(1);
    let diagram = build_multi_element_pastel_diagram();

    let saved_res = save_annotations_to_pdf_bytes(&base_pdf, &diagram);
    assert!(
        saved_res.is_ok(),
        "save_annotations_to_pdf_bytes failed for pastel diagram: {:?}",
        saved_res.as_ref().err()
    );
    let Ok(saved_bytes) = saved_res else {
        return;
    };

    // 1. Verify import preserves stroke_pattern, independent stroke/fill colors, and seed.
    let imported_res = import_annotations_from_pdf_bytes(&saved_bytes);
    assert!(
        imported_res.is_ok(),
        "import_annotations_from_pdf_bytes failed for pastel diagram: {:?}",
        imported_res.as_ref().err()
    );
    let Ok(imported) = imported_res else {
        return;
    };
    assert_eq!(
        imported, diagram,
        "roundtripped pastel diagram must exactly match original"
    );
    for (orig, rest) in diagram.elements.iter().zip(imported.elements.iter()) {
        assert_eq!(
            rest.seed, orig.seed,
            "element {} seed must survive roundtrip",
            orig.id
        );
        assert_eq!(
            rest.style.stroke_pattern, orig.style.stroke_pattern,
            "element {} stroke_pattern must survive roundtrip",
            orig.id
        );
        assert_eq!(
            rest.style.stroke, orig.style.stroke,
            "element {} stroke color must survive roundtrip",
            orig.id
        );
        assert_eq!(
            rest.style.fill, orig.style.fill,
            "element {} fill color must survive roundtrip",
            orig.id
        );
    }

    // 2. Render with PDFium and verify non-white pastel fills & charcoal #1e293b outlines.
    let engine_res = PdfEngine::new(PdfEngineConfig::default());
    assert!(
        engine_res.is_ok(),
        "PdfEngine must initialize: {:?}",
        engine_res.as_ref().err()
    );
    let Ok(engine) = engine_res else {
        return;
    };
    let open_res = engine.open_bytes(saved_bytes, None);
    assert!(
        open_res.is_ok(),
        "PdfEngine must open pastel diagram PDF: {:?}",
        open_res.as_ref().err()
    );
    let Ok((doc_id, _, _)) = open_res else {
        return;
    };

    let tile = render_tile_zero(&engine, doc_id, 0);
    let charcoal_px = count_matching_pixels(tile.rgba(), |r, g, b| {
        r < 95 && g < 105 && b < 120 && b >= r
    });
    let pastel_blue_px = count_matching_pixels(tile.rgba(), |r, g, b| {
        b > r.saturating_add(40) && b > g.saturating_add(20) && r > 110
    });
    let pastel_amber_px = count_matching_pixels(tile.rgba(), |r, g, b| {
        r > 210 && g > 170 && r > b.saturating_add(60) && g > b.saturating_add(40)
    });
    let pastel_green_px = count_matching_pixels(tile.rgba(), |r, g, b| {
        g > r.saturating_add(35) && g > b.saturating_add(20) && r > 110
    });

    assert!(
        charcoal_px > 500,
        "expected visible #1e293b charcoal outline/arrow/text pixels, got {charcoal_px}"
    );
    assert!(
        pastel_blue_px > 100,
        "expected visible pastel blue Hachure fill pixels, got {pastel_blue_px}"
    );
    assert!(
        pastel_amber_px > 100,
        "expected visible pastel amber Hachure fill pixels, got {pastel_amber_px}"
    );
    assert!(
        pastel_green_px > 100,
        "expected visible pastel green Hachure fill pixels, got {pastel_green_px}"
    );

    let _ = engine.close_document(doc_id);
}

fn attach_third_party_annotations_to_3page_pdf(base_pdf: &[u8]) -> Vec<u8> {
    let mut pdf_doc = match Document::load_mem(base_pdf) {
        Ok(doc) => doc,
        Err(err) => panic!("synthetic 3-page PDF must load: {err}"),
    };
    let pages = pdf_doc.get_pages();

    let p0_link = pdf_doc.add_object(dictionary! {
        "Type" => "Annot",
        "Subtype" => "Link",
        "NM" => Object::string_literal("ThirdParty-Link-0"),
        "Rect" => Object::Array(vec![12.into(), 12.into(), 88.into(), 34.into()]),
        "Contents" => Object::string_literal("External TOC Link"),
    });
    let p0_highlight = pdf_doc.add_object(dictionary! {
        "Type" => "Annot",
        "Subtype" => "Highlight",
        "Rect" => Object::Array(vec![40.into(), 420.into(), 220.into(), 440.into()]),
        "C" => Object::Array(vec![1.0.into(), 1.0.into(), 0.0.into()]),
        "Contents" => Object::string_literal("Existing Highlight"),
    });
    if let Ok(page0) = pdf_doc.get_dictionary_mut(pages[&1]) {
        page0.set(
            "Annots",
            Object::Array(vec![
                Object::Reference(p0_link),
                Object::Reference(p0_highlight),
            ]),
        );
    }

    let p1_text = pdf_doc.add_object(dictionary! {
        "Type" => "Annot",
        "Subtype" => "Text",
        "NM" => Object::string_literal("ThirdParty-Text-1"),
        "Rect" => Object::Array(vec![24.into(), 500.into(), 48.into(), 524.into()]),
        "Contents" => Object::string_literal("Reviewer Comment"),
    });
    if let Ok(page1) = pdf_doc.get_dictionary_mut(pages[&2]) {
        page1.set("Annots", Object::Array(vec![Object::Reference(p1_text)]));
    }

    let p2_widget = pdf_doc.add_object(dictionary! {
        "Type" => "Annot",
        "Subtype" => "Widget",
        "Rect" => Object::Array(vec![36.into(), 600.into(), 196.into(), 624.into()]),
        "T" => Object::string_literal("FormFieldA"),
    });
    if let Ok(page2) = pdf_doc.get_dictionary_mut(pages[&3]) {
        page2.set("Annots", Object::Array(vec![Object::Reference(p2_widget)]));
    }

    let mut out = Vec::new();
    assert!(
        pdf_doc.save_to(&mut out).is_ok(),
        "PDF with third-party annotations must serialize"
    );
    out
}

fn assert_kite_nm_and_meta_present(pdf_bytes: &[u8]) {
    let annotated_doc = match Document::load_mem(pdf_bytes) {
        Ok(doc) => doc,
        Err(err) => panic!("annotated PDF must load: {err}"),
    };
    let ann_pages = annotated_doc.get_pages();
    for page_num in 1_u32..=3_u32 {
        let page_index = page_num - 1;
        let annots = annotated_doc
            .get_page_annotations(ann_pages[&page_num])
            .unwrap_or_default();
        for dict in annots {
            if dict.has(KITE_META_KEY) {
                let nm = dict.get(b"NM").and_then(Object::as_str).ok();
                let expected_prefix = format!("KitePDF-{page_index}-");
                assert!(
                    nm.is_some_and(|val| val.starts_with(expected_prefix.as_bytes())),
                    "Kite annotation on page {page_index} must carry /NM starting with {expected_prefix}, got {nm:?}"
                );
            }
        }
    }
}

fn assert_third_party_annots_intact(stripped_bytes: &[u8]) {
    let stripped_doc = match Document::load_mem(stripped_bytes) {
        Ok(doc) => doc,
        Err(err) => panic!("stripped PDF must load: {err}"),
    };
    let s_pages = stripped_doc.get_pages();

    let p0 = stripped_doc
        .get_page_annotations(s_pages[&1])
        .unwrap_or_default();
    assert_eq!(
        p0.len(),
        2,
        "page 0 must retain third-party /Link and /Highlight"
    );
    assert_eq!(
        p0[0].get(b"Subtype").and_then(Object::as_name).ok(),
        Some(b"Link".as_slice()),
        "page 0 first annotation must remain /Link"
    );
    assert_eq!(
        p0[0].get(b"NM").and_then(Object::as_str).ok(),
        Some(b"ThirdParty-Link-0".as_slice()),
        "page 0 /Link /NM must remain intact"
    );
    assert_eq!(
        p0[1].get(b"Subtype").and_then(Object::as_name).ok(),
        Some(b"Highlight".as_slice()),
        "page 0 second annotation must remain /Highlight"
    );

    let p1 = stripped_doc
        .get_page_annotations(s_pages[&2])
        .unwrap_or_default();
    assert_eq!(p1.len(), 1, "page 1 must retain third-party /Text");
    assert_eq!(
        p1[0].get(b"Subtype").and_then(Object::as_name).ok(),
        Some(b"Text".as_slice()),
        "page 1 annotation must remain /Text"
    );

    let p2 = stripped_doc
        .get_page_annotations(s_pages[&3])
        .unwrap_or_default();
    assert_eq!(p2.len(), 1, "page 2 must retain third-party /Widget");
    assert_eq!(
        p2[0].get(b"Subtype").and_then(Object::as_name).ok(),
        Some(b"Widget".as_slice()),
        "page 2 annotation must remain /Widget"
    );
}

#[test]
#[cfg_attr(miri, ignore = "PDFium C FFI unsupported under Miri")]
fn strip_kite_annotations_clears_ghost_ap_pixels_and_preserves_third_party_annots() {
    let base_pdf = make_multipage_synthetic_pdf(3);
    let base_with_third_party = attach_third_party_annotations_to_3page_pdf(&base_pdf);

    // First save comprehensive sketch elements across all 3 pages.
    let initial_sketch = build_comprehensive_sketch_doc();
    let first_saved_res = save_annotations_to_pdf_bytes(&base_with_third_party, &initial_sketch);
    assert!(
        first_saved_res.is_ok(),
        "initial save must succeed: {:?}",
        first_saved_res.as_ref().err()
    );
    let Ok(first_saved_bytes) = first_saved_res else {
        return;
    };

    // Mutate sketch: delete an element on page 1 and move an element from page 0 to page 2.
    let mut updated_sketch = initial_sketch;
    updated_sketch.elements.retain(|el| el.id != 5);
    if let Some(moved) = updated_sketch.elements.iter_mut().find(|el| el.id == 2) {
        moved.page_index = 2;
    }

    let second_saved_res = save_annotations_to_pdf_bytes(&first_saved_bytes, &updated_sketch);
    assert!(
        second_saved_res.is_ok(),
        "second save after delete/move must succeed: {:?}",
        second_saved_res.as_ref().err()
    );
    let Ok(annotated_bytes) = second_saved_res else {
        return;
    };

    assert_kite_nm_and_meta_present(&annotated_bytes);

    // Strip all Kite annotations before passing base bytes to PDFium under SketchOverlay.
    let stripped_res = strip_kite_annotations_from_pdf_bytes(&annotated_bytes);
    assert!(
        stripped_res.is_ok(),
        "strip_kite_annotations_from_pdf_bytes must succeed: {:?}",
        stripped_res.as_ref().err()
    );
    let Ok(stripped_bytes) = stripped_res else {
        return;
    };

    assert_eq!(
        import_annotations_from_pdf_bytes(&stripped_bytes).ok(),
        Some(SketchDocument::new()),
        "stripped PDF must contain zero /KiteMeta annotations"
    );
    assert_third_party_annots_intact(&stripped_bytes);

    // Verify PDFium renders the stripped PDF identically to the base PDF + third-party annots
    // (zero ghost /AP pixels from stripped Kite annotations).
    let engine_res = PdfEngine::new(PdfEngineConfig::default());
    assert!(
        engine_res.is_ok(),
        "PdfEngine must initialize: {:?}",
        engine_res.as_ref().err()
    );
    let Ok(engine) = engine_res else {
        return;
    };

    let Ok((base_id, _, _)) = engine.open_bytes(base_with_third_party, None) else {
        panic!("PdfEngine must open base PDF with third-party annotations");
    };
    let Ok((stripped_id, _, _)) = engine.open_bytes(stripped_bytes, None) else {
        panic!("PdfEngine must open stripped PDF");
    };

    for page_index in 0_u32..3_u32 {
        let base_tile = render_tile_zero(&engine, base_id, page_index);
        let stripped_tile = render_tile_zero(&engine, stripped_id, page_index);
        assert_eq!(
            stripped_tile.rgba(),
            base_tile.rgba(),
            "PDFium render on page {page_index} after stripping must match base PDF pixel-for-pixel (zero ghost /AP)"
        );
    }

    let _ = engine.close_document(base_id);
    let _ = engine.close_document(stripped_id);
}

fn build_zero_ghost_test_doc() -> SketchDocument {
    let mut doc = SketchDocument::new();
    doc.add_element(SketchElement {
        id: 501,
        page_index: 0,
        seed: 9101,
        kind: SketchKind::Ink {
            samples: vec![
                InkSample {
                    point: Point2D { x: 40.0, y: 50.0 },
                    pressure: 0.5,
                    timestamp_ms: 0,
                },
                InkSample {
                    point: Point2D { x: 130.0, y: 95.0 },
                    pressure: 0.85,
                    timestamp_ms: 16,
                },
                InkSample {
                    point: Point2D { x: 220.0, y: 65.0 },
                    pressure: 0.65,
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
        id: 502,
        page_index: 0,
        seed: 9102,
        kind: SketchKind::Rectangle {
            bounds: pt_rect(45.0, 120.0, 215.0, 200.0),
            corner_radius_pt: 6.0,
            rotation_deg: 0.0,
        },
        style: SketchStyle {
            stroke: Rgba8::new(30, 41, 59, 255),
            fill: Some(Rgba8::new(147, 197, 253, 210)),
            fill_style: FillStyle::Hachure,
            stroke_pattern: StrokePattern::Solid,
            stroke_width_pt: 3.0,
            ..SketchStyle::default()
        },
    });
    doc.add_element(SketchElement {
        id: 503,
        page_index: 0,
        seed: 9103,
        kind: SketchKind::FreeText {
            bounds: pt_rect(45.0, 220.0, 280.0, 290.0),
            text: String::from("Zero-Ghost /AP Regression"),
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

#[test]
#[cfg_attr(miri, ignore = "PDFium C FFI unsupported under Miri")]
fn ap_save_reload_delete_resave_leaves_zero_ghost_pixels() {
    let base_pdf = make_multipage_synthetic_pdf(1);

    let engine_res = PdfEngine::new(PdfEngineConfig::default());
    assert!(
        engine_res.is_ok(),
        "PdfEngine must initialize: {:?}",
        engine_res.as_ref().err()
    );
    let Ok(engine) = engine_res else {
        return;
    };

    // 1. Render blank baseline page at 100% / RenderPreset::TypedAcademic.
    let Ok((base_id, _, _)) = engine.open_bytes(base_pdf.clone(), None) else {
        panic!("PdfEngine must open blank synthetic PDF");
    };
    let baseline_tile = render_tile_zero(&engine, base_id, 0);
    let baseline_non_white = count_matching_pixels(baseline_tile.rgba(), |r, g, b| {
        r != 255 || g != 255 || b != 255
    });
    assert_eq!(
        baseline_non_white, 0,
        "blank synthetic page 0 must render 100% clean white (255, 255, 255)"
    );
    let _ = engine.close_document(base_id);

    // 2. Add rich sketch elements (Ink + FreeText + Rectangle) on page 0 and save /AP.
    let mut doc = build_zero_ghost_test_doc();
    let saved_res = save_annotations_to_pdf_bytes(&base_pdf, &doc);
    assert!(
        saved_res.is_ok(),
        "save_annotations_to_pdf_bytes must succeed: {:?}",
        saved_res.as_ref().err()
    );
    let Ok(saved_bytes) = saved_res else {
        return;
    };

    // 3. Reload saved PDF: verify elements present and PDFium renders visible /AP pixels.
    let imported_res = import_annotations_from_pdf_bytes(&saved_bytes);
    assert_eq!(
        imported_res.ok(),
        Some(doc.clone()),
        "reloaded PDF must restore all saved Ink, Rectangle, and FreeText elements"
    );

    let Ok((saved_id, _, _)) = engine.open_bytes(saved_bytes.clone(), None) else {
        panic!("PdfEngine must open annotated PDF");
    };
    let annotated_tile = render_tile_zero(&engine, saved_id, 0);
    let annotated_non_white = count_matching_pixels(annotated_tile.rgba(), |r, g, b| {
        r != 255 || g != 255 || b != 255
    });
    assert!(
        annotated_non_white > 200,
        "expected visible non-white /AP pixels on annotated page 0, got {annotated_non_white}"
    );
    let _ = engine.close_document(saved_id);

    // 4. Clear annotations and re-save over the previously saved PDF bytes.
    doc.elements.clear();
    let cleared_res = save_annotations_to_pdf_bytes(&saved_bytes, &doc);
    assert!(
        cleared_res.is_ok(),
        "re-saving cleared annotations must succeed: {:?}",
        cleared_res.as_ref().err()
    );
    let Ok(cleared_bytes) = cleared_res else {
        return;
    };

    let reimported_cleared = import_annotations_from_pdf_bytes(&cleared_bytes);
    assert_eq!(
        reimported_cleared.as_ref().map(|d| d.elements.len()).ok(),
        Some(0),
        "deleted-resaved PDF must contain 0 /KiteMeta elements"
    );

    // 5. Render deleted-resaved PDF via PDFium: zero ghost /AP pixels remain.
    let Ok((cleared_id, _, _)) = engine.open_bytes(cleared_bytes, None) else {
        panic!("PdfEngine must open deleted-resaved PDF");
    };
    let cleared_tile = render_tile_zero(&engine, cleared_id, 0);
    let ghost_non_white = count_matching_pixels(cleared_tile.rgba(), |r, g, b| {
        r != 255 || g != 255 || b != 255
    });
    assert_eq!(
        ghost_non_white, 0,
        "deleted-resaved PDF must render 100% clean white (255, 255, 255) with zero ghost /AP pixels"
    );
    assert_eq!(
        cleared_tile.rgba(),
        baseline_tile.rgba(),
        "deleted-resaved PDF page 0 must match blank baseline pixel-for-pixel"
    );
    let _ = engine.close_document(cleared_id);
}
