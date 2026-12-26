//! Embedded typography (`PatrickHand-Regular` and `Roboto-Regular`), `skrifa`-based
//! text layout, and OpenType glyph subsetting for portable PDF `/AP` embedding.

use std::collections::{BTreeMap, HashMap};

use kite_core_types::{PageRectPt, Rgba8};
use skrifa::{
    instance::{LocationRef, Size},
    outline::{DrawSettings, OutlinePen},
    FontRef, GlyphId, MetadataProvider,
};
use subsetter::{subset, GlyphRemapper};

use crate::{PositionedGlyph, SketchError, SketchFontFamily, TextLayoutPlan};

const PATRICK_HAND_TTF: &[u8] = include_bytes!("../../../assets/fonts/PatrickHand-Regular.ttf");
const ROBOTO_TTF: &[u8] = include_bytes!("../../../assets/fonts/Roboto-Regular.ttf");
const VIRGIL_OTF: &[u8] = include_bytes!("../../../assets/fonts/Virgil-Regular.otf");
const FIRACODE_TTF: &[u8] = include_bytes!("../../../assets/fonts/FiraCode-Regular.ttf");

/// Real Y-up glyph ink bounds at `1.0 em` measured via `skrifa` outline contours.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlyphInkBoundsEm {
    /// Left ink edge in em units relative to glyph origin.
    pub x_min: f32,
    /// Bottom ink edge in em units (Y-up; negative for descenders).
    pub y_min: f32,
    /// Right ink edge in em units.
    pub x_max: f32,
    /// Top ink edge in em units (Y-up).
    pub y_max: f32,
    /// Font ascender matching [`layout_text`]'s baseline placement (`>= 0.78 em`).
    pub ascent_em: f32,
}

#[derive(Default)]
struct InkBboxPen {
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    has_pt: bool,
}

impl InkBboxPen {
    fn include(&mut self, x: f32, y: f32) {
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        if self.has_pt {
            self.min_x = self.min_x.min(x);
            self.max_x = self.max_x.max(x);
            self.min_y = self.min_y.min(y);
            self.max_y = self.max_y.max(y);
        } else {
            self.min_x = x;
            self.max_x = x;
            self.min_y = y;
            self.max_y = y;
            self.has_pt = true;
        }
    }
}

impl OutlinePen for InkBboxPen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.include(x, y);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.include(x, y);
    }

    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.include(cx0, cy0);
        self.include(x, y);
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.include(cx0, cy0);
        self.include(cx1, cy1);
        self.include(x, y);
    }

    fn close(&mut self) {}
}

/// Returns `true` when `family`'s embedded cmap contains every non-whitespace char in `text`.
#[must_use]
pub fn font_covers_text(family: SketchFontFamily, text: &str) -> bool {
    let Ok(font_ref) = FontRef::new(font_bytes(family)) else {
        return false;
    };
    let charmap = font_ref.charmap();
    text.chars()
        .filter(|c| !c.is_whitespace())
        .all(|c| charmap.map(c).is_some())
}

/// Selects `preferred` when it covers all chars in `text`, otherwise falls back to
/// [`SketchFontFamily::FiraCode`] (43/44 STEM coverage) so live Slint overlays never show tofu.
#[must_use]
pub fn select_stem_font_family(preferred: SketchFontFamily, text: &str) -> SketchFontFamily {
    if font_covers_text(preferred, text) {
        preferred
    } else if font_covers_text(SketchFontFamily::FiraCode, text) {
        SketchFontFamily::FiraCode
    } else {
        preferred
    }
}

/// Measures the tight Y-up ink bounds of `ch` at `1.0 em` in `family` (with `FiraCode` fallback).
#[must_use]
pub fn glyph_ink_bounds_em(family: SketchFontFamily, ch: char) -> Option<GlyphInkBoundsEm> {
    if ch == '∝' {
        return Some(GlyphInkBoundsEm {
            x_min: 0.08,
            y_min: 0.07,
            x_max: 0.88,
            y_max: 0.53,
            ascent_em: 0.78,
        });
    }
    let primary = FontRef::new(font_bytes(family)).ok()?;
    let fallback = FontRef::new(font_bytes(SketchFontFamily::FiraCode)).ok()?;
    let (active_font, gid) = primary
        .charmap()
        .map(ch)
        .filter(|g| primary.outline_glyphs().get(*g).is_some())
        .map(|g| (&primary, g))
        .or_else(|| {
            fallback
                .charmap()
                .map(ch)
                .filter(|g| fallback.outline_glyphs().get(*g).is_some())
                .map(|g| (&fallback, g))
        })?;

    let outline = active_font.outline_glyphs().get(gid)?;
    let mut pen = InkBboxPen::default();
    let settings = DrawSettings::unhinted(Size::new(1.0), LocationRef::default());
    let _ = outline.draw(settings, &mut pen);
    if !pen.has_pt {
        return None;
    }
    let metrics = primary.metrics(Size::new(1.0), LocationRef::default());
    let ascent_em = metrics.ascent.abs().max(0.78);
    Some(GlyphInkBoundsEm {
        x_min: pen.min_x,
        y_min: pen.min_y,
        x_max: pen.max_x,
        y_max: pen.max_y,
        ascent_em,
    })
}

/// Computes `(font_family, font_size_pt, centered_bounds_pt)` for a converted STEM glyph
/// using real `skrifa` ink bounds so tall glyphs (`∫`) stay inside their replacement box
/// and x-height/descender glyphs (`γ`, `μ`, `α`) sit dead-center inside `source_rect`.
#[must_use]
pub fn fit_stem_glyph_box(
    preferred_font: SketchFontFamily,
    symbol: &str,
    source_rect: PageRectPt,
    min_pt: f32,
    max_pt: f32,
) -> (SketchFontFamily, f32, PageRectPt) {
    let font = select_stem_font_family(preferred_font, symbol);
    let raw_w = (source_rect.right - source_rect.left).abs().max(1.0);
    let raw_h = (source_rect.bottom - source_rect.top).abs().max(1.0);
    let cx = f32::midpoint(source_rect.left, source_rect.right);
    let cy = f32::midpoint(source_rect.top, source_rect.bottom);

    let mut chars = symbol.chars();
    if let (Some(ch), None) = (chars.next(), chars.next()) {
        if let Some(ink) = glyph_ink_bounds_em(font, ch) {
            let ink_h = (ink.y_max - ink.y_min).max(0.15);
            let ink_w = (ink.x_max - ink.x_min).max(0.15);
            let fit_h = raw_h / ink_h;
            let fit_w = (raw_w / ink_w) * 1.15;
            let size_pt = fit_h.min(fit_w).clamp(min_pt, max_pt);

            let ink_cx_pt = f32::midpoint(ink.x_min, ink.x_max) * size_pt;
            let ink_cy_from_top_pt =
                (ink.ascent_em - f32::midpoint(ink.y_min, ink.y_max)) * size_pt;

            let left = cx - ink_cx_pt;
            let top = cy - ink_cy_from_top_pt;
            let pad = 2.0_f32;
            let right = left + ink.x_max.max(0.5) * size_pt + pad;
            let bottom = top + (ink.ascent_em - ink.y_min).max(1.0) * size_pt + pad;
            return (
                font,
                size_pt,
                PageRectPt {
                    left,
                    top,
                    right: right.max(left + 8.0),
                    bottom: bottom.max(top + 8.0),
                },
            );
        }
    }

    let size_pt = (raw_h * 0.85).clamp(min_pt, max_pt);
    let target_w = raw_w.max(size_pt * 0.85);
    let target_h = raw_h.max(size_pt * 1.15);
    (
        font,
        size_pt,
        PageRectPt {
            left: cx - target_w * 0.5,
            top: cy - target_h * 0.5,
            right: cx + target_w * 0.5,
            bottom: cy + target_h * 0.5,
        },
    )
}

/// Returns the embedded raw OpenType/TrueType bytes for `family`.
pub fn font_bytes(family: SketchFontFamily) -> &'static [u8] {
    match family {
        SketchFontFamily::HandLettered => PATRICK_HAND_TTF,
        SketchFontFamily::Roboto => ROBOTO_TTF,
        SketchFontFamily::Virgil => VIRGIL_OTF,
        SketchFontFamily::FiraCode => FIRACODE_TTF,
    }
}

/// Output of [`subset_font_for_glyphs`] for embedding a CID TrueType font in a PDF.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubsetFontOutput {
    /// Subsetted TrueType font bytes ready for PDF `/FontFile2` embedding.
    pub subset_bytes: Vec<u8>,
    /// Mapping from original font glyph ID to remapped subset glyph ID (`0..num_gids`).
    pub gid_map: HashMap<u16, u16>,
    /// Font ascender normalized to 1000-unit PDF glyph space (positive).
    pub ascent_units: i16,
    /// Font descender normalized to 1000-unit PDF glyph space (negative).
    pub descent_units: i16,
    /// Original font `unitsPerEm` value from the `head` table.
    pub units_per_em: u16,
    /// Remapped `(new_gid, width_1000)` entries in 1000-unit PDF glyph space.
    pub widths_1000: Vec<(u16, u16)>,
    /// Remapped `(new_gid, unicode)` entries for constructing a PDF `/ToUnicode` `CMap`.
    pub to_unicode_entries: Vec<(u16, char)>,
}

/// Lays out `text` within `bounds_pt` using `skrifa` glyph metrics and word wrapping.
pub fn layout_text(
    text: &str,
    font: SketchFontFamily,
    font_size_pt: f32,
    color: Rgba8,
    bounds_pt: PageRectPt,
) -> TextLayoutPlan {
    let norm_bounds = normalize_rect(bounds_pt);
    let size_pt = font_size_pt.max(1.0);

    let Ok(font_ref) = FontRef::new(font_bytes(font)) else {
        return TextLayoutPlan {
            glyphs: Vec::new(),
            wrapped_lines: Vec::new(),
            font,
            font_size_pt: size_pt,
            color,
            bounds_pt: norm_bounds,
            rotation_deg: 0.0,
        };
    };

    let size = Size::new(size_pt);
    let metrics = font_ref.metrics(size, LocationRef::default());
    let charmap = font_ref.charmap();
    let glyph_metrics = font_ref.glyph_metrics(size, LocationRef::default());

    let ascent = metrics.ascent.abs().max(size_pt * 0.78);
    let descent = metrics.descent.abs().max(size_pt * 0.20);
    let line_height = (ascent + descent + metrics.leading.max(0.0)).max(size_pt * 1.15);
    let max_width = (norm_bounds.right - norm_bounds.left).max(size_pt);
    let line_right = norm_bounds.left + max_width;

    let mut glyphs = Vec::new();
    let mut wrapped_lines = Vec::new();
    let mut baseline_y = norm_bounds.top + ascent;

    for raw_line in text.split('\n') {
        let mut cursor_x = norm_bounds.left;
        let mut wrapped_line = false;
        let mut current_line = String::new();

        for token in tokenize_line(raw_line) {
            if token.is_whitespace {
                if wrapped_line && (cursor_x - norm_bounds.left).abs() < 0.01 {
                    continue;
                }
                for ch in token.text.chars() {
                    let gid = charmap.map(ch).unwrap_or(GlyphId::NOTDEF);
                    let original_gid = u16::try_from(gid.to_u32()).unwrap_or(0);
                    let advance_pt = glyph_metrics.advance_width(gid).unwrap_or(size_pt * 0.35);
                    if cursor_x + advance_pt <= line_right + 0.01 {
                        glyphs.push(PositionedGlyph {
                            original_gid,
                            unicode: ch,
                            x_pt: cursor_x,
                            y_pt: baseline_y,
                            advance_pt,
                        });
                        current_line.push(ch);
                        cursor_x += advance_pt;
                    }
                }
                continue;
            }

            let mut measured = Vec::new();
            let mut token_width = 0.0_f32;
            for ch in token.text.chars() {
                let gid = charmap.map(ch).unwrap_or(GlyphId::NOTDEF);
                let original_gid = u16::try_from(gid.to_u32()).unwrap_or(0);
                let advance_pt = glyph_metrics.advance_width(gid).unwrap_or(size_pt * 0.5);
                token_width += advance_pt;
                measured.push((ch, original_gid, advance_pt));
            }

            if cursor_x > norm_bounds.left + 0.01 && cursor_x + token_width > line_right + 0.01 {
                wrapped_lines.push(std::mem::take(&mut current_line));
                cursor_x = norm_bounds.left;
                baseline_y += line_height;
                wrapped_line = true;
            }

            for (ch, original_gid, advance_pt) in measured {
                if cursor_x > norm_bounds.left + 0.01 && cursor_x + advance_pt > line_right + 0.01 {
                    wrapped_lines.push(std::mem::take(&mut current_line));
                    cursor_x = norm_bounds.left;
                    baseline_y += line_height;
                    wrapped_line = true;
                }

                glyphs.push(PositionedGlyph {
                    original_gid,
                    unicode: ch,
                    x_pt: cursor_x,
                    y_pt: baseline_y,
                    advance_pt,
                });
                current_line.push(ch);
                cursor_x += advance_pt;
            }
        }

        wrapped_lines.push(current_line);
        baseline_y += line_height;
    }

    TextLayoutPlan {
        glyphs,
        wrapped_lines,
        font,
        font_size_pt: size_pt,
        color,
        bounds_pt: norm_bounds,
        rotation_deg: 0.0,
    }
}

/// Subsets the embedded OpenType font for `family` to retain only `.notdef` and `glyphs`.
///
/// `glyphs` is a slice of `(original_gid, unicode)` pairs typically collected from
/// [`TextLayoutPlan::glyphs`].
///
/// # Errors
/// Returns [`SketchError::FontSubset`] if the embedded font cannot be parsed or
/// `subsetter::subset` fails.
pub fn subset_font_for_glyphs(
    family: SketchFontFamily,
    glyphs: &[(u16, char)],
) -> Result<SubsetFontOutput, SketchError> {
    let data = font_bytes(family);
    let font_ref = FontRef::new(data)
        .map_err(|err| SketchError::FontSubset(format!("failed to parse font: {err}")))?;

    let mut char_by_gid: BTreeMap<u16, char> = BTreeMap::new();
    for &(orig_gid, ch) in glyphs {
        char_by_gid.entry(orig_gid).or_insert(ch);
    }

    let mut remapper = GlyphRemapper::new();
    for &orig_gid in char_by_gid.keys() {
        remapper.remap(orig_gid);
    }

    let subset_bytes = subset(data, 0, &remapper)
        .map_err(|err| SketchError::FontSubset(format!("subsetter failed: {err}")))?;

    let unscaled_metrics = font_ref.metrics(Size::unscaled(), LocationRef::default());
    let upem = unscaled_metrics.units_per_em.max(1);
    let upem_f = f32::from(upem);

    let ascent_units = round_to_i16((unscaled_metrics.ascent.abs() * 1000.0) / upem_f);
    let descent_units = round_to_i16(-((unscaled_metrics.descent.abs() * 1000.0) / upem_f));

    let unscaled_glyph_metrics = font_ref.glyph_metrics(Size::unscaled(), LocationRef::default());

    let mut gid_map = HashMap::new();
    let mut widths_1000 = Vec::new();
    let mut to_unicode_entries = Vec::new();

    for orig_gid in remapper.remapped_gids() {
        let Some(new_gid) = remapper.get(orig_gid) else {
            continue;
        };
        gid_map.insert(orig_gid, new_gid);

        let adv_unscaled = unscaled_glyph_metrics
            .advance_width(GlyphId::from(orig_gid))
            .unwrap_or(0.0);
        let adv_scaled = round_to_u16(((adv_unscaled * 1000.0) / upem_f).max(0.0));
        widths_1000.push((new_gid, adv_scaled));

        if orig_gid != 0 {
            if let Some(&ch) = char_by_gid.get(&orig_gid) {
                to_unicode_entries.push((new_gid, ch));
            }
        }
    }

    Ok(SubsetFontOutput {
        subset_bytes,
        gid_map,
        ascent_units,
        descent_units,
        units_per_em: upem,
        widths_1000,
        to_unicode_entries,
    })
}

struct LineToken<'a> {
    text: &'a str,
    is_whitespace: bool,
}

fn tokenize_line(line: &str) -> Vec<LineToken<'_>> {
    let clean = line.trim_end_matches('\r');
    let mut tokens = Vec::new();
    let mut chars = clean.char_indices().peekable();

    while let Some(&(start, first_ch)) = chars.peek() {
        let is_ws = first_ch.is_whitespace();
        let mut end = clean.len();

        while let Some(&(idx, ch)) = chars.peek() {
            if ch.is_whitespace() != is_ws {
                end = idx;
                break;
            }
            chars.next();
        }

        tokens.push(LineToken {
            text: &clean[start..end],
            is_whitespace: is_ws,
        });
    }

    tokens
}

fn normalize_rect(rect: PageRectPt) -> PageRectPt {
    PageRectPt {
        left: rect.left.min(rect.right),
        top: rect.top.min(rect.bottom),
        right: rect.left.max(rect.right),
        bottom: rect.top.max(rect.bottom),
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "value is explicitly clamped to i16::MIN..=i16::MAX after rounding"
)]
fn round_to_i16(value: f32) -> i16 {
    let clamped = value
        .round()
        .clamp(f32::from(i16::MIN), f32::from(i16::MAX));
    clamped as i16
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is explicitly clamped to 0..=u16::MAX after rounding"
)]
fn round_to_u16(value: f32) -> u16 {
    let clamped = value.round().clamp(0.0, f32::from(u16::MAX));
    clamped as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_text_wraps_and_positions_both_font_families() {
        let bounds = PageRectPt {
            left: 10.0,
            top: 20.0,
            right: 110.0,
            bottom: 200.0,
        };
        let color = Rgba8::new(15, 23, 42, 255);

        for family in [
            SketchFontFamily::HandLettered,
            SketchFontFamily::Roboto,
            SketchFontFamily::Virgil,
            SketchFontFamily::FiraCode,
        ] {
            let plan = layout_text(
                "Hello KitePDF Sketch Vector Engine",
                family,
                14.0,
                color,
                bounds,
            );
            assert!(
                !plan.glyphs.is_empty(),
                "layout_text should produce positioned glyphs for {family:?}"
            );
            let distinct_lines: std::collections::BTreeSet<i32> = plan
                .glyphs
                .iter()
                .map(|g| round_to_i16(g.y_pt * 10.0).into())
                .collect();
            assert!(
                distinct_lines.len() >= 2,
                "narrow 100pt box should wrap text across multiple lines for {family:?}"
            );
            assert_eq!(
                plan.wrapped_lines.len(),
                distinct_lines.len(),
                "wrapped_lines count must match distinct glyph baseline count for {family:?}"
            );

            let mut grouped: std::collections::BTreeMap<i32, String> =
                std::collections::BTreeMap::new();
            for g in &plan.glyphs {
                grouped
                    .entry(round_to_i16(g.y_pt * 10.0).into())
                    .or_default()
                    .push(g.unicode);
            }
            let glyph_lines: Vec<String> = grouped.into_values().collect();
            assert_eq!(
                plan.wrapped_lines, glyph_lines,
                "wrapped_lines must match exact glyph line breaks for {family:?}"
            );

            for glyph in &plan.glyphs {
                assert!(
                    glyph.x_pt >= bounds.left - 0.1 && glyph.x_pt <= bounds.right + 0.1,
                    "glyph x_pt={} escaped horizontal bounds",
                    glyph.x_pt
                );
            }
        }
    }

    #[test]
    fn layout_text_preserves_explicit_empty_lines_in_wrapped_lines() {
        let bounds = PageRectPt {
            left: 0.0,
            top: 0.0,
            right: 300.0,
            bottom: 200.0,
        };
        let plan = layout_text(
            "Line one\n\nLine three",
            SketchFontFamily::Roboto,
            14.0,
            Rgba8::new(0, 0, 0, 255),
            bounds,
        );
        assert_eq!(
            plan.wrapped_lines,
            vec![
                String::from("Line one"),
                String::new(),
                String::from("Line three"),
            ]
        );
    }

    #[test]
    fn subset_font_for_glyphs_produces_smaller_valid_ttf_with_mappings() {
        let bounds = PageRectPt {
            left: 0.0,
            top: 0.0,
            right: 300.0,
            bottom: 100.0,
        };
        let plan = layout_text(
            "KitePDF 2026!",
            SketchFontFamily::HandLettered,
            16.0,
            Rgba8::new(0, 0, 0, 255),
            bounds,
        );
        let pairs: Vec<(u16, char)> = plan
            .glyphs
            .iter()
            .map(|g| (g.original_gid, g.unicode))
            .collect();

        let subset_res = subset_font_for_glyphs(SketchFontFamily::HandLettered, &pairs);
        assert!(
            subset_res.is_ok(),
            "subsetting embedded font must succeed: {:?}",
            subset_res.as_ref().err()
        );
        let Ok(subset_out) = subset_res else {
            return;
        };

        assert!(
            subset_out.subset_bytes.len() < font_bytes(SketchFontFamily::HandLettered).len(),
            "subsetted font ({} B) should be smaller than full font ({} B)",
            subset_out.subset_bytes.len(),
            font_bytes(SketchFontFamily::HandLettered).len()
        );
        assert!(
            subset_out.ascent_units > 0 && subset_out.descent_units < 0,
            "normalized ascent={} and descent={} must have opposite PDF signs",
            subset_out.ascent_units,
            subset_out.descent_units
        );
        assert_eq!(
            subset_out.gid_map.get(&0).copied(),
            Some(0),
            ".notdef glyph 0 must stay mapped to 0"
        );
        for &(orig_gid, ch) in &pairs {
            let new_gid_opt = subset_out.gid_map.get(&orig_gid).copied();
            assert!(
                new_gid_opt.is_some(),
                "every input glyph ({orig_gid}) must be present in gid_map"
            );
            let Some(new_gid) = new_gid_opt else {
                continue;
            };
            assert!(
                subset_out
                    .widths_1000
                    .iter()
                    .any(|&(gid, _)| gid == new_gid),
                "widths_1000 missing remapped gid {new_gid}"
            );
            if orig_gid != 0 {
                assert!(
                    subset_out
                        .to_unicode_entries
                        .iter()
                        .any(|&(gid, c)| gid == new_gid && c == ch),
                    "to_unicode_entries missing ({new_gid}, {ch:?})"
                );
            }
        }
    }

    #[test]
    fn skrifa_ink_bounds_center_integral_gamma_mu_and_select_firacode_for_equiv() {
        assert_eq!(
            select_stem_font_family(SketchFontFamily::HandLettered, "≡"),
            SketchFontFamily::FiraCode
        );
        assert_eq!(
            select_stem_font_family(SketchFontFamily::Roboto, "≡"),
            SketchFontFamily::FiraCode
        );

        let src = PageRectPt {
            left: 100.0,
            top: 200.0,
            right: 130.0,
            bottom: 248.0,
        };
        let (font_int, size_int, box_int) =
            fit_stem_glyph_box(SketchFontFamily::FiraCode, "∫", src, 6.0, 256.0);
        assert_eq!(font_int, SketchFontFamily::FiraCode);
        let ink_int = glyph_ink_bounds_em(font_int, '∫').expect("integral ink bounds");
        let rendered_h = (ink_int.y_max - ink_int.y_min) * size_int;
        assert!(
            rendered_h <= (src.bottom - src.top) + 0.5,
            "integral ink height {rendered_h} must fit within source height {}",
            src.bottom - src.top
        );
        let ink_cy = box_int.top
            + (ink_int.ascent_em - f32::midpoint(ink_int.y_min, ink_int.y_max)) * size_int;
        assert!((ink_cy - f32::midpoint(src.top, src.bottom)).abs() < 0.5);

        for sym in ["α", "γ", "μ"] {
            let (fam, sz, b) = fit_stem_glyph_box(SketchFontFamily::FiraCode, sym, src, 6.0, 256.0);
            let ch = sym.chars().next().expect("single char");
            let ink = glyph_ink_bounds_em(fam, ch).expect("glyph ink bounds");
            let cy = b.top + (ink.ascent_em - f32::midpoint(ink.y_min, ink.y_max)) * sz;
            let cx = b.left + f32::midpoint(ink.x_min, ink.x_max) * sz;
            assert!((cy - f32::midpoint(src.top, src.bottom)).abs() < 0.5);
            assert!((cx - f32::midpoint(src.left, src.right)).abs() < 0.5);
        }
    }
}
