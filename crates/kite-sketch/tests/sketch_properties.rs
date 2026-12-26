//! Property-based invariants (`proptest`) and Miri-compatible deterministic stress
//! tests for `kite-sketch` geometry, ink smoothing/prediction, SVG path export, and
//! per-page `SketchDocument` hit-testing/erasing.

use std::collections::BTreeSet;

use kite_core_types::{PageRectPt, Point2D, Rgba8};
use kite_sketch::{
    build_render_plan, predict_next_ink_sample, render_plan_to_svg_path_data, ArrowHeadStyle,
    FillStyle, InkSample, SketchDocument, SketchElement, SketchFontFamily, SketchKind, SketchStyle,
    StrokePattern, VectorOp,
};
use proptest::prelude::{
    prop, prop_assert, prop_assert_eq, prop_assert_ne, proptest, ProptestConfig, Strategy,
};

fn arb_rgba() -> impl Strategy<Value = Rgba8> {
    (0u8..=255, 0u8..=255, 0u8..=255, 64u8..=255).prop_map(|(r, g, b, a)| Rgba8::new(r, g, b, a))
}

fn arb_rect() -> impl Strategy<Value = PageRectPt> {
    (
        10.0f32..400.0,
        10.0f32..500.0,
        24.0f32..220.0,
        24.0f32..220.0,
    )
        .prop_map(|(left, top, w, h)| PageRectPt {
            left,
            top,
            right: left + w,
            bottom: top + h,
        })
}

fn arb_fill_style() -> impl Strategy<Value = FillStyle> {
    prop::sample::select(vec![
        FillStyle::None,
        FillStyle::Solid,
        FillStyle::Hachure,
        FillStyle::CrossHatch,
    ])
}

fn arb_font_family() -> impl Strategy<Value = SketchFontFamily> {
    prop::sample::select(vec![
        SketchFontFamily::HandLettered,
        SketchFontFamily::Roboto,
    ])
}

fn arb_arrow_style() -> impl Strategy<Value = ArrowHeadStyle> {
    prop::sample::select(vec![
        ArrowHeadStyle::None,
        ArrowHeadStyle::Single,
        ArrowHeadStyle::Double,
    ])
}

fn arb_stroke_pattern() -> impl Strategy<Value = StrokePattern> {
    prop::sample::select(vec![
        StrokePattern::Solid,
        StrokePattern::Dashed,
        StrokePattern::Dotted,
    ])
}

fn arb_ink_samples() -> impl Strategy<Value = Vec<InkSample>> {
    prop::collection::vec(
        (10.0f32..500.0, 10.0f32..700.0, 0.05f32..=1.0, 1u64..=40),
        2..=24,
    )
    .prop_map(|items| {
        let mut ts = 0u64;
        items
            .into_iter()
            .map(|(x, y, pressure, dt)| {
                ts = ts.saturating_add(dt);
                InkSample {
                    point: Point2D { x, y },
                    pressure,
                    timestamp_ms: ts,
                }
            })
            .collect()
    })
}

fn arb_sketchy_kind() -> impl Strategy<Value = SketchKind> {
    prop::strategy::Union::new(vec![
        (
            10.0f32..400.0,
            10.0f32..500.0,
            30.0f32..200.0,
            -100.0f32..100.0,
            arb_arrow_style(),
        )
            .prop_map(|(x, y, dx, dy, arrow)| SketchKind::Line {
                start: Point2D { x, y },
                end: Point2D {
                    x: x + dx,
                    y: y + dy,
                },
                arrow,
            })
            .boxed(),
        (arb_rect(), 0.0f32..=14.0)
            .prop_map(|(bounds, corner_radius_pt)| SketchKind::Rectangle {
                bounds,
                corner_radius_pt,
                rotation_deg: 0.0,
            })
            .boxed(),
        arb_rect()
            .prop_map(|bounds| SketchKind::Ellipse {
                bounds,
                rotation_deg: 0.0,
            })
            .boxed(),
        arb_rect()
            .prop_map(|bounds| SketchKind::Diamond {
                bounds,
                rotation_deg: 0.0,
            })
            .boxed(),
        (
            arb_rect(),
            prop::option::of((10.0f32..550.0, 10.0f32..750.0).prop_map(|(x, y)| Point2D { x, y })),
            arb_font_family(),
        )
            .prop_map(|(bounds, tail, font)| SketchKind::Callout {
                bounds,
                tail,
                text: String::from("Sketch Callout 123"),
                font,
                font_size_pt: 13.0,
                rotation_deg: 0.0,
            })
            .boxed(),
    ])
}

fn arb_any_kind() -> impl Strategy<Value = SketchKind> {
    prop::strategy::Union::new(vec![
        arb_sketchy_kind().boxed(),
        arb_ink_samples()
            .prop_map(|samples| SketchKind::Ink { samples })
            .boxed(),
        (arb_rect(), arb_font_family())
            .prop_map(|(bounds, font)| SketchKind::FreeText {
                bounds,
                text: String::from("Note: dx/dt = 1"),
                font,
                font_size_pt: 14.0,
                rotation_deg: 0.0,
            })
            .boxed(),
    ])
}

fn all_ops_finite_and_bounded(ops: &[VectorOp], bounds: PageRectPt, margin: f32) -> bool {
    ops.iter().all(|op| match *op {
        VectorOp::MoveTo(p) | VectorOp::LineTo(p) => {
            p.x.is_finite()
                && p.y.is_finite()
                && p.x >= bounds.left - margin
                && p.x <= bounds.right + margin
                && p.y >= bounds.top - margin
                && p.y <= bounds.bottom + margin
        }
        VectorOp::CubicTo { c1, c2, to } => [c1, c2, to].iter().all(|p| {
            p.x.is_finite()
                && p.y.is_finite()
                && p.x >= bounds.left - margin
                && p.x <= bounds.right + margin
                && p.y >= bounds.top - margin
                && p.y <= bounds.bottom + margin
        }),
        VectorOp::Close => true,
        _ => false,
    })
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    #[cfg_attr(
        miri,
        ignore = "proptest uses OS env/fs calls unsupported under Miri isolation"
    )]
    fn prop_seed_determinism_for_all_primitives_and_distinct_seeds(
        seed1 in any_u64(),
        seed2 in any_u64(),
        kind_any in arb_any_kind(),
        kind_sketchy in arb_sketchy_kind(),
        stroke in arb_rgba(),
        fill in prop::option::of(arb_rgba()),
        fill_style in arb_fill_style(),
        stroke_width_pt in 0.5f32..=6.0,
        roughness in 0.6f32..=2.2,
        bowing in 0.4f32..=2.0,
        opacity in 0.25f32..=1.0,
    ) {
        let style = SketchStyle {
            stroke,
            fill,
            fill_style,
            stroke_pattern: StrokePattern::Solid,
            stroke_width_pt,
            roughness,
            bowing,
            opacity,
        };

        let el_a = SketchElement {
            id: 1,
            page_index: 0,
            seed: seed1,
            kind: kind_any.clone(),
            style: style.clone(),
        };
        let el_b = SketchElement {
            id: 1,
            page_index: 0,
            seed: seed1,
            kind: kind_any,
            style: style.clone(),
        };

        let plan_a1 = build_render_plan(&el_a);
        let plan_a2 = build_render_plan(&el_b);
        prop_assert_eq!(&plan_a1, &plan_a2, "same seed must yield identical ElementRenderPlan");
        prop_assert_eq!(
            render_plan_to_svg_path_data(&plan_a1),
            render_plan_to_svg_path_data(&plan_a2),
            "same seed must yield identical SVG path layers"
        );

        if seed1 != seed2 {
            let sketchy_a = SketchElement {
                id: 2,
                page_index: 0,
                seed: seed1,
                kind: kind_sketchy.clone(),
                style: style.clone(),
            };
            let sketchy_b = SketchElement {
                id: 2,
                page_index: 0,
                seed: seed2,
                kind: kind_sketchy,
                style,
            };
            let p1 = build_render_plan(&sketchy_a);
            let p2 = build_render_plan(&sketchy_b);
            prop_assert_ne!(&p1, &p2, "distinct seeds must yield distinct sketchy geometry");
            prop_assert_ne!(
                render_plan_to_svg_path_data(&p1),
                render_plan_to_svg_path_data(&p2),
                "distinct seeds must yield distinct SVG path strings"
            );
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "proptest uses OS env/fs calls unsupported under Miri isolation"
    )]
    fn prop_freehand_ink_smoothing_and_tip_prediction_are_finite_and_bounded(
        samples in arb_ink_samples(),
        lead_ms in 0u64..=120,
        stroke_width_pt in 0.5f32..=8.0,
    ) {
        let Some(last_sample) = samples.last().copied() else {
            return Ok(());
        };

        let predicted = predict_next_ink_sample(&samples, lead_ms);
        prop_assert!(predicted.is_some(), "non-empty samples must yield a tip prediction");
        if let Some(pred) = predicted {
            prop_assert!(pred.x.is_finite() && pred.y.is_finite(), "prediction must be finite");
            let dx = pred.x - last_sample.point.x;
            let dy = pred.y - last_sample.point.y;
            let dist = (dx * dx + dy * dy).sqrt();
            prop_assert!(
                dist <= 24.0 + 1e-3,
                "predicted tip lead distance {dist} exceeded 24pt clamp"
            );
        }

        let ink_el = SketchElement {
            id: 7,
            page_index: 0,
            seed: 42,
            kind: SketchKind::Ink { samples },
            style: SketchStyle {
                stroke_width_pt,
                ..SketchStyle::default()
            },
        };
        let plan = build_render_plan(&ink_el);
        prop_assert!(!plan.paths.is_empty(), "ink element must emit at least one vector path");
        prop_assert!(
            plan.bounding_box_pt.left.is_finite()
                && plan.bounding_box_pt.top.is_finite()
                && plan.bounding_box_pt.right.is_finite()
                && plan.bounding_box_pt.bottom.is_finite(),
            "ink bounding box must be finite"
        );

        let svg = render_plan_to_svg_path_data(&plan);
        prop_assert!(!svg.is_empty(), "ink SVG output must not be empty");
        for (cmd, _, _) in &svg {
            prop_assert!(cmd.starts_with("M "), "SVG command must start with MoveTo: {cmd}");
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "proptest uses OS env/fs calls unsupported under Miri isolation"
    )]
    fn prop_hachure_and_crosshatch_produce_bounded_path_commands(
        bounds in arb_rect(),
        shape_idx in 0u8..=2,
        seed in any_u64(),
        stroke_width_pt in 1.0f32..=4.0,
        roughness in 0.5f32..=1.8,
        fill in arb_rgba(),
    ) {
        let kind = match shape_idx {
            0 => SketchKind::Rectangle {
                bounds,
                corner_radius_pt: 6.0,
                rotation_deg: 0.0,
            },
            1 => SketchKind::Ellipse {
                bounds,
                rotation_deg: 0.0,
            },
            _ => SketchKind::Diamond {
                bounds,
                rotation_deg: 0.0,
            },
        };

        let make_el = |fill_style| SketchElement {
            id: 10,
            page_index: 0,
            seed,
            kind: kind.clone(),
            style: SketchStyle {
                fill: Some(fill),
                fill_style,
                stroke_width_pt,
                roughness,
                ..SketchStyle::default()
            },
        };

        let hachure_plan = build_render_plan(&make_el(FillStyle::Hachure));
        let cross_plan = build_render_plan(&make_el(FillStyle::CrossHatch));

        for (label, plan) in [("hachure", &hachure_plan), ("crosshatch", &cross_plan)] {
            prop_assert!(
                plan.paths.len() >= 2,
                "{label} plan must contain fill path + outline path"
            );
            let fill_path = &plan.paths[0];
            prop_assert!(fill_path.stroke.is_some(), "{label} fill must emit stroked scanlines");
            prop_assert!(fill_path.fill.is_none(), "{label} fill must not be solid-filled");
            prop_assert!(
                !fill_path.ops.is_empty() && fill_path.ops.len() <= 2500,
                "{label} scanline op count {} out of expected bounds",
                fill_path.ops.len()
            );
            prop_assert!(
                all_ops_finite_and_bounded(&fill_path.ops, bounds, 32.0),
                "{label} scanlines must stay finite and bounded near shape"
            );

            let svg = render_plan_to_svg_path_data(plan);
            prop_assert!(
                svg[0].0.contains("M ") && svg[0].0.contains(" C "),
                "{label} SVG commands must include M and C ops"
            );
        }

        prop_assert!(
            cross_plan.paths[0].ops.len() >= hachure_plan.paths[0].ops.len(),
            "cross-hatch must emit at least as many scanline ops as single hachure"
        );
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "proptest uses OS env/fs calls unsupported under Miri isolation"
    )]
    fn prop_document_hit_test_and_erase_intersecting_are_isolated_per_page(
        target_page in 0u32..=3,
        other_page_offset in 1u32..=3,
        rect in arb_rect(),
        extra_pages in prop::collection::vec(0u32..=3, 1..=8),
    ) {
        let other_page = (target_page + other_page_offset) % 4;
        let center = Point2D {
            x: f32::midpoint(rect.left, rect.right),
            y: f32::midpoint(rect.top, rect.bottom),
        };

        let mut doc = SketchDocument::new();

        // Decoy element at exact same coordinates on `other_page`.
        doc.add_element(SketchElement {
            id: 100,
            page_index: other_page,
            seed: 1,
            kind: SketchKind::Rectangle {
                bounds: rect,
                corner_radius_pt: 0.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                fill: Some(Rgba8::new(59, 130, 246, 180)),
                fill_style: FillStyle::Solid,
                ..SketchStyle::default()
            },
        });

        // Two overlapping elements on `target_page` (id 201 back, id 202 front).
        doc.add_element(SketchElement {
            id: 201,
            page_index: target_page,
            seed: 2,
            kind: SketchKind::Rectangle {
                bounds: rect,
                corner_radius_pt: 0.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                fill: Some(Rgba8::new(16, 185, 129, 180)),
                fill_style: FillStyle::Solid,
                ..SketchStyle::default()
            },
        });
        doc.add_element(SketchElement {
            id: 202,
            page_index: target_page,
            seed: 3,
            kind: SketchKind::Ellipse { bounds: rect, rotation_deg: 0.0 },
            style: SketchStyle {
                fill: Some(Rgba8::new(239, 68, 68, 180)),
                fill_style: FillStyle::Solid,
                ..SketchStyle::default()
            },
        });

        // Additional non-overlapping elements on various pages far away.
        for (idx, page) in extra_pages.into_iter().enumerate() {
            let offset = 600.0 + f32::from(u16::try_from(idx).unwrap_or(0)) * 50.0;
            doc.add_element(SketchElement {
                id: 300 + u64::try_from(idx).unwrap_or(0),
                page_index: page,
                seed: 10 + u64::try_from(idx).unwrap_or(0),
                kind: SketchKind::Rectangle {
                    bounds: PageRectPt {
                        left: offset,
                        top: offset,
                        right: offset + 30.0,
                        bottom: offset + 30.0,
                    },
                    corner_radius_pt: 0.0,
                    rotation_deg: 0.0,
                },
                style: SketchStyle::default(),
            });
        }

        let initial_len = doc.elements.len();
        let other_page_ids_before: Vec<u64> = doc
            .elements_on_page(other_page)
            .map(|e| e.id)
            .collect();

        // Hit-testing on `target_page` must pick front-most element 202, never 100.
        prop_assert_eq!(
            doc.hit_test_page(target_page, center, 2.0),
            Some(202),
            "hit_test_page must return front-most element on target_page"
        );

        // Erasing at `center` on `target_page` must remove 201 and 202, leaving `other_page` intact.
        let erased = doc.erase_intersecting(target_page, center, 2.0);
        let erased_ids: BTreeSet<u64> = erased.iter().map(|e| e.id).collect();
        prop_assert!(erased_ids.contains(&201) && erased_ids.contains(&202));
        prop_assert!(!erased_ids.contains(&100), "must never erase element from another page");
        prop_assert!(
            erased.iter().all(|e| e.page_index == target_page),
            "every erased element must belong to target_page"
        );
        prop_assert_eq!(
            erased.len() + doc.elements.len(),
            initial_len,
            "partition invariant: erased + remaining == initial"
        );

        let other_page_ids_after: Vec<u64> = doc
            .elements_on_page(other_page)
            .map(|e| e.id)
            .collect();
        prop_assert_eq!(
            other_page_ids_after,
            other_page_ids_before,
            "other_page elements must remain completely unmodified"
        );
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "proptest uses OS env/fs calls unsupported under Miri isolation"
    )]
    fn prop_stroke_pattern_determinism_and_translate_preserves_seed_and_bbox(
        seed in any_u64(),
        kind_any in arb_any_kind(),
        kind_sketchy in arb_sketchy_kind(),
        stroke in arb_rgba(),
        fill in prop::option::of(arb_rgba()),
        fill_style in arb_fill_style(),
        stroke_pattern in arb_stroke_pattern(),
        shift_x in -120.0f32..=120.0,
        shift_y in -120.0f32..=120.0,
    ) {
        // 1. Every StrokePattern variant is strictly deterministic for identical seeds/inputs.
        for pattern in [
            StrokePattern::Solid,
            StrokePattern::Dashed,
            StrokePattern::Dotted,
        ] {
            let style = SketchStyle {
                stroke,
                fill,
                fill_style,
                stroke_pattern: pattern,
                stroke_width_pt: 2.0,
                ..SketchStyle::default()
            };
            let el_a = SketchElement {
                id: 1,
                page_index: 0,
                seed,
                kind: kind_any.clone(),
                style: style.clone(),
            };
            let el_b = SketchElement {
                id: 1,
                page_index: 0,
                seed,
                kind: kind_any.clone(),
                style,
            };
            let plan_a = build_render_plan(&el_a);
            let plan_b = build_render_plan(&el_b);
            prop_assert_eq!(
                &plan_a,
                &plan_b,
                "StrokePattern::{:?} must be deterministic",
                pattern
            );
            prop_assert_eq!(
                render_plan_to_svg_path_data(&plan_a),
                render_plan_to_svg_path_data(&plan_b),
                "SVG path layers for StrokePattern::{:?} must be deterministic",
                pattern
            );
        }

        // 2. For outlined sketchy shapes, Solid / Dashed / Dotted yield distinct render plans & SVG.
        let make_sketchy = |pattern| SketchElement {
            id: 2,
            page_index: 0,
            seed,
            kind: kind_sketchy.clone(),
            style: SketchStyle {
                stroke,
                fill,
                fill_style,
                stroke_pattern: pattern,
                stroke_width_pt: 2.0,
                ..SketchStyle::default()
            },
        };
        let solid_plan = build_render_plan(&make_sketchy(StrokePattern::Solid));
        let dashed_plan = build_render_plan(&make_sketchy(StrokePattern::Dashed));
        let dotted_plan = build_render_plan(&make_sketchy(StrokePattern::Dotted));
        prop_assert_ne!(
            &solid_plan,
            &dashed_plan,
            "Solid and Dashed patterns must produce distinct geometry"
        );
        prop_assert_ne!(
            &solid_plan,
            &dotted_plan,
            "Solid and Dotted patterns must produce distinct geometry"
        );
        prop_assert_ne!(
            &dashed_plan,
            &dotted_plan,
            "Dashed and Dotted patterns must produce distinct geometry"
        );
        prop_assert_ne!(
            render_plan_to_svg_path_data(&dashed_plan),
            render_plan_to_svg_path_data(&dotted_plan),
            "Dashed and Dotted SVG layers must differ"
        );

        // 3. SketchDocument::translate_element preserves seed & pattern while shifting bbox by (shift_x, shift_y).
        let mut doc = SketchDocument::new();
        doc.add_element(SketchElement {
            id: 42,
            page_index: 0,
            seed,
            kind: kind_any,
            style: SketchStyle {
                stroke,
                fill,
                fill_style,
                stroke_pattern,
                stroke_width_pt: 2.0,
                ..SketchStyle::default()
            },
        });
        let before_bbox = build_render_plan(&doc.elements[0]).bounding_box_pt;
        prop_assert!(
            doc.translate_element(42, shift_x, shift_y),
            "translate_element must succeed for finite shift and existing id"
        );
        prop_assert_eq!(
            doc.elements[0].seed,
            seed,
            "translate_element must preserve element seed"
        );
        prop_assert_eq!(
            doc.elements[0].style.stroke_pattern,
            stroke_pattern,
            "translate_element must preserve stroke_pattern"
        );

        let after_bbox = build_render_plan(&doc.elements[0]).bounding_box_pt;
        let tol = 1e-2_f32;
        prop_assert!(
            (after_bbox.left - (before_bbox.left + shift_x)).abs() <= tol,
            "translated bbox left {} != {} + {} (tol {tol})",
            after_bbox.left,
            before_bbox.left,
            shift_x
        );
        prop_assert!(
            (after_bbox.right - (before_bbox.right + shift_x)).abs() <= tol,
            "translated bbox right {} != {} + {} (tol {tol})",
            after_bbox.right,
            before_bbox.right,
            shift_x
        );
        prop_assert!(
            (after_bbox.top - (before_bbox.top + shift_y)).abs() <= tol,
            "translated bbox top {} != {} + {} (tol {tol})",
            after_bbox.top,
            before_bbox.top,
            shift_y
        );
        prop_assert!(
            (after_bbox.bottom - (before_bbox.bottom + shift_y)).abs() <= tol,
            "translated bbox bottom {} != {} + {} (tol {tol})",
            after_bbox.bottom,
            before_bbox.bottom,
            shift_y
        );
    }
}

fn any_u64() -> impl Strategy<Value = u64> {
    proptest::num::u64::ANY
}

struct TestRng(u64);

impl TestRng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn next_range(&mut self, min: f32, max: f32) -> f32 {
        let unit =
            f32::from(u16::try_from(self.next_u64() & 0xFFFF).unwrap_or(0)) / f32::from(u16::MAX);
        min + (max - min) * unit
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive constructor across all 7 SketchKind variants for Miri smoke coverage"
)]
fn build_miri_test_element(step: u64, rng: &mut TestRng) -> SketchElement {
    let fills = [
        FillStyle::None,
        FillStyle::Solid,
        FillStyle::Hachure,
        FillStyle::CrossHatch,
    ];
    let fonts = [SketchFontFamily::HandLettered, SketchFontFamily::Roboto];
    let arrows = [
        ArrowHeadStyle::None,
        ArrowHeadStyle::Single,
        ArrowHeadStyle::Double,
    ];

    let left = rng.next_range(20.0, 220.0);
    let top = rng.next_range(20.0, 320.0);
    let bounds = PageRectPt {
        left,
        top,
        right: left + rng.next_range(40.0, 140.0),
        bottom: top + rng.next_range(35.0, 120.0),
    };
    let fill_style = fills[usize::try_from(step % 4).unwrap_or(0)];
    let font = fonts[usize::try_from(step % 2).unwrap_or(0)];
    let arrow = arrows[usize::try_from(step % 3).unwrap_or(0)];
    let page_index = u32::try_from(step % 3).unwrap_or(0);

    let kind = match step % 7 {
        0 => SketchKind::Ink {
            samples: vec![
                InkSample {
                    point: Point2D { x: left, y: top },
                    pressure: 0.25,
                    timestamp_ms: 0,
                },
                InkSample {
                    point: Point2D {
                        x: f32::midpoint(left, bounds.right),
                        y: top + 18.0,
                    },
                    pressure: 0.8,
                    timestamp_ms: 10,
                },
                InkSample {
                    point: Point2D {
                        x: bounds.right,
                        y: bounds.bottom,
                    },
                    pressure: 0.5,
                    timestamp_ms: 20,
                },
            ],
        },
        1 => SketchKind::Line {
            start: Point2D { x: left, y: top },
            end: Point2D {
                x: bounds.right,
                y: bounds.bottom,
            },
            arrow,
        },
        2 => SketchKind::Rectangle {
            bounds,
            corner_radius_pt: if step.is_multiple_of(2) { 0.0 } else { 8.0 },
            rotation_deg: 0.0,
        },
        3 => SketchKind::Ellipse {
            bounds,
            rotation_deg: 0.0,
        },
        4 => SketchKind::Diamond {
            bounds,
            rotation_deg: 0.0,
        },
        5 => SketchKind::Callout {
            bounds,
            tail: Some(Point2D {
                x: f32::midpoint(bounds.left, bounds.right),
                y: bounds.bottom + 24.0,
            }),
            text: String::from("Miri callout"),
            font,
            font_size_pt: 12.0,
            rotation_deg: 0.0,
        },
        _ => SketchKind::FreeText {
            bounds,
            text: String::from("Miri note"),
            font,
            font_size_pt: 13.0,
            rotation_deg: 0.0,
        },
    };

    SketchElement {
        id: step + 1,
        page_index,
        seed: rng.next_u64(),
        kind,
        style: SketchStyle {
            stroke: Rgba8::new(25, 45, 75, 255),
            fill: Some(Rgba8::new(59, 130, 246, 160)),
            fill_style,
            stroke_pattern: StrokePattern::Solid,
            stroke_width_pt: 2.0,
            roughness: 1.0,
            bowing: 1.0,
            opacity: 0.9,
        },
    }
}

/// Deterministic pure-Rust stress test compatible with Miri isolation (no `proptest`,
/// `getrandom`, or OS/filesystem calls).
#[test]
fn miri_randomized_sketch_geometry_and_svg_invariants() {
    let mut rng = TestRng(0x517C_C1B7_2722_0A95);
    let mut doc = SketchDocument::new();

    for step in 0..35u64 {
        let element = build_miri_test_element(step, &mut rng);

        let plan = build_render_plan(&element);
        assert!(
            !plan.paths.is_empty() || plan.text.is_some(),
            "every element must produce render paths or text"
        );
        assert!(plan.bounding_box_pt.left.is_finite());
        assert!(plan.bounding_box_pt.right.is_finite());

        let svg = render_plan_to_svg_path_data(&plan);
        for (cmd, _, _) in &svg {
            assert!(!cmd.is_empty(), "SVG path command string must be non-empty");
        }

        if let SketchKind::Ink { ref samples } = element.kind {
            let pred = predict_next_ink_sample(samples, 16);
            assert!(pred.is_some(), "ink prediction must return Some");
            if let (Some(last), Some(p)) = (samples.last(), pred) {
                let d = ((p.x - last.point.x).powi(2) + (p.y - last.point.y).powi(2)).sqrt();
                assert!(d <= 24.0 + 1e-3, "ink tip prediction must clamp to 24pt");
            }
        }

        doc.add_element(element);
    }

    let json_res = serde_json::to_string(&doc);
    assert!(json_res.is_ok(), "SketchDocument must serialize to JSON");
    if let Ok(json) = json_res {
        let roundtrip: Result<SketchDocument, _> = serde_json::from_str(&json);
        assert_eq!(
            roundtrip.ok(),
            Some(doc.clone()),
            "SketchDocument JSON roundtrip must be lossless"
        );
    }

    let page1_count = doc.elements_on_page(1).count();
    let erased = doc.erase_intersecting(0, Point2D { x: 100.0, y: 100.0 }, 500.0);
    assert!(
        erased.iter().all(|e| e.page_index == 0),
        "erasing page 0 must never remove elements from other pages"
    );
    assert_eq!(
        doc.elements_on_page(1).count(),
        page1_count,
        "page 1 count must be unchanged after erasing page 0"
    );
}

#[cfg(miri)]
fn assert_point_close(a: Point2D, b: Point2D, tol: f32, context: &str) {
    assert!(
        (a.x - b.x).abs() <= tol && (a.y - b.y).abs() <= tol,
        "{context}: point ({}, {}) != ({}, {}) within {tol}",
        a.x,
        a.y,
        b.x,
        b.y
    );
}

fn assert_plans_deterministic(
    plan_a: &kite_sketch::ElementRenderPlan,
    plan_b: &kite_sketch::ElementRenderPlan,
    pattern: StrokePattern,
) {
    #[cfg(not(miri))]
    {
        assert_eq!(
            plan_a, plan_b,
            "StrokePattern::{pattern:?} must be bit-identical"
        );
        assert_eq!(
            render_plan_to_svg_path_data(plan_a),
            render_plan_to_svg_path_data(plan_b),
            "SVG output for StrokePattern::{pattern:?} must be bit-identical"
        );
    }
    #[cfg(miri)]
    {
        // Miri intentionally perturbs host transcendental math (`f32::sin_cos`) by a few ULPs
        // per call; verify structural identity and tight coordinate agreement.
        assert_eq!(
            plan_a.paths.len(),
            plan_b.paths.len(),
            "StrokePattern::{pattern:?} path count must match under Miri"
        );
        for (pa, pb) in plan_a.paths.iter().zip(plan_b.paths.iter()) {
            assert_eq!(pa.stroke, pb.stroke, "stroke style must match");
            assert_eq!(pa.fill, pb.fill, "fill style must match");
            assert_eq!(pa.ops.len(), pb.ops.len(), "op count must match");
            for (op_a, op_b) in pa.ops.iter().zip(pb.ops.iter()) {
                match (*op_a, *op_b) {
                    (VectorOp::MoveTo(p1), VectorOp::MoveTo(p2))
                    | (VectorOp::LineTo(p1), VectorOp::LineTo(p2)) => {
                        assert_point_close(p1, p2, 1e-3, "Miri trig ULP jitter");
                    }
                    (
                        VectorOp::CubicTo {
                            c1: c1a,
                            c2: c2a,
                            to: ta,
                        },
                        VectorOp::CubicTo {
                            c1: c1b,
                            c2: c2b,
                            to: tb,
                        },
                    ) => {
                        assert_point_close(c1a, c1b, 1e-3, "Miri cubic c1");
                        assert_point_close(c2a, c2b, 1e-3, "Miri cubic c2");
                        assert_point_close(ta, tb, 1e-3, "Miri cubic to");
                    }
                    (VectorOp::Close, VectorOp::Close) => {}
                    _ => panic!("VectorOp variants diverged under Miri"),
                }
            }
        }
        assert_eq!(
            plan_a.text, plan_b.text,
            "text layout must match under Miri"
        );
    }
}

/// Miri-compatible deterministic verification of `StrokePattern::{Solid, Dashed, Dotted}`
/// determinism and `SketchDocument::translate_element` seed + bounding-box preservation.
#[test]
fn miri_stroke_pattern_determinism_and_translate_preserves_seed_and_bbox() {
    let mut rng = TestRng(0xA5A5_5A5A_1234_9876);
    let patterns = [
        StrokePattern::Solid,
        StrokePattern::Dashed,
        StrokePattern::Dotted,
    ];
    let shift_x = 31.25_f32;
    let shift_y = -18.5_f32;

    for step in 0..14u64 {
        let mut base = build_miri_test_element(step, &mut rng);
        let original_seed = base.seed;
        let pattern = patterns[usize::try_from(step % 3).unwrap_or(0)];
        base.style.stroke_pattern = pattern;

        let plan_a = build_render_plan(&base);
        let plan_b = build_render_plan(&base);
        assert_plans_deterministic(&plan_a, &plan_b, pattern);

        let before_bbox = plan_a.bounding_box_pt;
        let mut doc = SketchDocument::new();
        doc.add_element(base);
        assert!(
            doc.translate_element(step + 1, shift_x, shift_y),
            "translate_element must succeed for existing element"
        );
        assert_eq!(
            doc.elements[0].seed, original_seed,
            "translate_element must preserve seed"
        );
        assert_eq!(
            doc.elements[0].style.stroke_pattern, pattern,
            "translate_element must preserve stroke_pattern"
        );

        let after_bbox = build_render_plan(&doc.elements[0]).bounding_box_pt;
        let tol = 1e-2_f32;
        assert!(
            (after_bbox.left - (before_bbox.left + shift_x)).abs() <= tol,
            "translated bbox left must shift by shift_x"
        );
        assert!(
            (after_bbox.right - (before_bbox.right + shift_x)).abs() <= tol,
            "translated bbox right must shift by shift_x"
        );
        assert!(
            (after_bbox.top - (before_bbox.top + shift_y)).abs() <= tol,
            "translated bbox top must shift by shift_y"
        );
        assert!(
            (after_bbox.bottom - (before_bbox.bottom + shift_y)).abs() <= tol,
            "translated bbox bottom must shift by shift_y"
        );
    }
}
