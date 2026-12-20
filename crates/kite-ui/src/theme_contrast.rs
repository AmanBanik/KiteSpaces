//! WCAG AA (`>= 4.5:1`) contrast verification across all 6 adaptive 5-stop palettes
//! (`Deep Ocean`, `Aurora Night`, `Matcha Latte`, `Coral Reef`, `Grape Soda`, `Neon Citrus`)
//! in both Light and Dark modes (`OBS-034, 035, 039`).

#![expect(
    clippy::unreadable_literal,
    reason = "hex literals mirror CSS #RRGGBB colors verbatim from ui/theme.slint"
)]

/// Palette token triplet `(accent_hex, accent_fg_hex, chrome_surface_hex)` for contrast checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PaletteContrastSpec {
    /// Human-readable palette name.
    pub name: &'static str,
    /// `true` for Dark mode, `false` for Light mode.
    pub dark_mode: bool,
    /// Primary accent hex (`#RRGGBB`).
    pub accent: u32,
    /// Foreground text hex rendered on top of `accent`.
    pub accent_fg: u32,
    /// Base text hex rendered on top of `chrome_bg`.
    pub text_primary: u32,
    /// Opaque RGB component of `chrome_bg`.
    pub chrome_bg: u32,
}

/// All 12 `(palette, mode)` combinations matching `crates/kite-ui/ui/theme.slint`.
pub const ALL_PALETTE_SPECS: [PaletteContrastSpec; 12] = [
    // Deep Ocean
    PaletteContrastSpec {
        name: "Deep Ocean",
        dark_mode: true,
        accent: 0x4db5ff,
        accent_fg: 0x071c36,
        text_primary: 0xf2f4f8,
        chrome_bg: 0x101b36,
    },
    PaletteContrastSpec {
        name: "Deep Ocean",
        dark_mode: false,
        accent: 0x1446a0,
        accent_fg: 0xffffff,
        text_primary: 0x182635,
        chrome_bg: 0xf7fbff,
    },
    // Aurora Night
    PaletteContrastSpec {
        name: "Aurora Night",
        dark_mode: true,
        accent: 0x4ff0b4,
        accent_fg: 0x0b1033,
        text_primary: 0xf2f4f8,
        chrome_bg: 0x121847,
    },
    PaletteContrastSpec {
        name: "Aurora Night",
        dark_mode: false,
        accent: 0x3b1e8a,
        accent_fg: 0xffffff,
        text_primary: 0x182635,
        chrome_bg: 0xf6fdfa,
    },
    // Matcha Latte
    PaletteContrastSpec {
        name: "Matcha Latte",
        dark_mode: true,
        accent: 0xa9c97a,
        accent_fg: 0x16261b,
        text_primary: 0xf2f4f8,
        chrome_bg: 0x1d3123,
    },
    PaletteContrastSpec {
        name: "Matcha Latte",
        dark_mode: false,
        accent: 0x4d783c,
        accent_fg: 0xffffff,
        text_primary: 0x182635,
        chrome_bg: 0xfaf7ed,
    },
    // Coral Reef
    PaletteContrastSpec {
        name: "Coral Reef",
        dark_mode: true,
        accent: 0xff6f61,
        accent_fg: 0x240915,
        text_primary: 0xf2f4f8,
        chrome_bg: 0x2b1624,
    },
    PaletteContrastSpec {
        name: "Coral Reef",
        dark_mode: false,
        accent: 0xc92a58,
        accent_fg: 0xffffff,
        text_primary: 0x182635,
        chrome_bg: 0xfff9f5,
    },
    // Grape Soda
    PaletteContrastSpec {
        name: "Grape Soda",
        dark_mode: true,
        accent: 0xc084fc,
        accent_fg: 0x1e0a3d,
        text_primary: 0xf2f4f8,
        chrome_bg: 0x1e0d42,
    },
    PaletteContrastSpec {
        name: "Grape Soda",
        dark_mode: false,
        accent: 0x7e22ce,
        accent_fg: 0xffffff,
        text_primary: 0x182635,
        chrome_bg: 0xfbf8ff,
    },
    // Neon Citrus
    PaletteContrastSpec {
        name: "Neon Citrus",
        dark_mode: true,
        accent: 0x4fe08a,
        accent_fg: 0x07242e,
        text_primary: 0xf2f4f8,
        chrome_bg: 0x0c2936,
    },
    PaletteContrastSpec {
        name: "Neon Citrus",
        dark_mode: false,
        accent: 0x0a5c7a,
        accent_fg: 0xffffff,
        text_primary: 0x182635,
        chrome_bg: 0xf8fcf7,
    },
];

fn linear_channel(byte: u32) -> f64 {
    let s = f64::from(byte) / 255.0;
    if s <= 0.03928 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Computes WCAG 2.1 relative luminance for a `0xRRGGBB` sRGB color.
pub fn relative_luminance(rgb: u32) -> f64 {
    let r = linear_channel((rgb >> 16) & 0xff);
    let g = linear_channel((rgb >> 8) & 0xff);
    let b = linear_channel(rgb & 0xff);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Computes WCAG 2.1 contrast ratio (`1.0..=21.0`) between two `0xRRGGBB` colors.
pub fn wcag_contrast_ratio(fg: u32, bg: u32) -> f64 {
    let l1 = relative_luminance(fg);
    let l2 = relative_luminance(bg);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (hi + 0.05) / (lo + 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_six_palettes_meet_wcag_aa_in_light_and_dark_modes() {
        for spec in ALL_PALETTE_SPECS {
            let btn_ratio = wcag_contrast_ratio(spec.accent_fg, spec.accent);
            assert!(
                btn_ratio >= 4.5,
                "{} (dark={}) accent button contrast {:.2} < 4.5:1",
                spec.name,
                spec.dark_mode,
                btn_ratio
            );
            let text_ratio = wcag_contrast_ratio(spec.text_primary, spec.chrome_bg);
            assert!(
                text_ratio >= 4.5,
                "{} (dark={}) chrome text contrast {:.2} < 4.5:1",
                spec.name,
                spec.dark_mode,
                text_ratio
            );
        }
    }
}
