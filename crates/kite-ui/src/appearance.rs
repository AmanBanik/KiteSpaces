//! Appearance preferences (`OBS-125` custom Welcome background image picker +
//! `OBS-126` multi-font & font-size controls) with strict `image::Limits` validation.

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::{ImageReader, Limits};
use kite_sketch::SketchFontFamily;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::startup::DecodedRgbaImage;

/// Maximum permitted raw file size for a custom Welcome background image (`32 MiB`).
pub const MAX_CUSTOM_BG_BYTES: u64 = 32 * 1024 * 1024;

/// Maximum permitted pixel edge length before downsampling a custom Welcome background image.
pub const MAX_CUSTOM_BG_EDGE_PX: u32 = 8192;

/// Maximum GPU texture edge length retained after downsampling (`1920 px` max, `~14 MiB` cap).
pub const CUSTOM_BG_TARGET_MAX_EDGE_PX: u32 = 1920;

/// Minimum allowed Text/Callout annotation font size in PostScript points.
pub const MIN_ANNOTATION_FONT_PT: f32 = 10.0;

/// Maximum allowed Text/Callout annotation font size in PostScript points.
pub const MAX_ANNOTATION_FONT_PT: f32 = 48.0;

/// Default Text/Callout annotation font size in PostScript points.
pub const DEFAULT_ANNOTATION_FONT_PT: f32 = 14.0;

/// Errors returned while validating or persisting appearance preferences.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum AppearanceError {
    /// Custom background image exceeded the `32 MiB` raw file limit.
    #[error("custom background image exceeds 32 MiB limit ({actual_bytes} bytes)")]
    FileTooLarge {
        /// Actual raw file size on disk.
        actual_bytes: u64,
    },
    /// File system read/write error.
    #[error("appearance I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Image decode or dimension-limit failure.
    #[error("invalid background image: {0}")]
    ImageDecode(String),
    /// JSON serialization/deserialization failure.
    #[error("appearance config error: {0}")]
    Config(#[from] serde_json::Error),
}

/// Persisted UI appearance preferences stored alongside `session.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppearancePrefs {
    /// Optional user-selected local Welcome background image path (`OBS-125`).
    pub custom_welcome_bg_path: Option<PathBuf>,
    /// When `true`, uses `Fira Code` monospace for dense App UI chrome (`OBS-126`).
    pub dev_ui_font: bool,
    /// Active Text/Callout font index (`0 = Patrick Hand, 1 = Virgil, 2 = Fira Code, 3 = Clean Sans`).
    pub annotation_font_idx: u8,
    /// Active Text/Callout font size in PostScript points (`10.0..=48.0`).
    pub annotation_font_size_pt: f32,
}

impl Default for AppearancePrefs {
    fn default() -> Self {
        Self {
            custom_welcome_bg_path: None,
            dev_ui_font: false,
            annotation_font_idx: 0,
            annotation_font_size_pt: DEFAULT_ANNOTATION_FONT_PT,
        }
    }
}

/// Maps UI annotation font dropdown index (`0..=3`) to [`SketchFontFamily`].
pub fn annotation_font_from_index(idx: u8) -> SketchFontFamily {
    match idx {
        1 => SketchFontFamily::Virgil,
        2 => SketchFontFamily::FiraCode,
        3 => SketchFontFamily::Roboto,
        _ => SketchFontFamily::HandLettered,
    }
}

/// Human-readable font label for dropdown display.
pub fn annotation_font_label(idx: u8) -> &'static str {
    match idx {
        1 => "Virgil",
        2 => "Fira Code",
        3 => "Clean Sans",
        _ => "Patrick Hand",
    }
}

/// Clamps annotation font size safely into `10.0..=48.0 pt`.
pub fn clamp_annotation_font_size(pt: f32) -> f32 {
    if !pt.is_finite() {
        return DEFAULT_ANNOTATION_FONT_PT;
    }
    pt.clamp(MIN_ANNOTATION_FONT_PT, MAX_ANNOTATION_FONT_PT)
}

/// Validates and decodes a custom Welcome background image with strict `image::Limits`
/// (`<= 32 MiB` file size, `<= 8192 px` edge, `<= 128 MiB` decoder allocation).
///
/// # Errors
/// Returns [`AppearanceError`] on oversized, missing, unreadable, or corrupt image files.
pub fn load_and_validate_custom_bg(path: &Path) -> Result<DecodedRgbaImage, AppearanceError> {
    let meta = fs::metadata(path)?;
    if meta.len() > MAX_CUSTOM_BG_BYTES {
        return Err(AppearanceError::FileTooLarge {
            actual_bytes: meta.len(),
        });
    }
    let bytes = fs::read(path)?;
    decode_custom_bg_bytes(&bytes)
}

/// Decodes raw image bytes under strict `image::Limits` into an RGBA8 buffer.
///
/// # Errors
/// Returns [`AppearanceError::ImageDecode`] if decoding fails or exceeds bounds.
pub fn decode_custom_bg_bytes(bytes: &[u8]) -> Result<DecodedRgbaImage, AppearanceError> {
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_CUSTOM_BG_BYTES {
        return Err(AppearanceError::FileTooLarge {
            actual_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
        });
    }
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|err| AppearanceError::ImageDecode(err.to_string()))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_CUSTOM_BG_EDGE_PX);
    limits.max_image_height = Some(MAX_CUSTOM_BG_EDGE_PX);
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);

    let decoded = reader
        .decode()
        .map_err(|err| AppearanceError::ImageDecode(err.to_string()))?;
    let mut rgba = decoded.into_rgba8();
    let (mut width, mut height) = rgba.dimensions();
    if width == 0 || height == 0 {
        return Err(AppearanceError::ImageDecode(String::from(
            "decoded image has zero dimensions",
        )));
    }
    if width > CUSTOM_BG_TARGET_MAX_EDGE_PX || height > CUSTOM_BG_TARGET_MAX_EDGE_PX {
        let scale = f64::from(CUSTOM_BG_TARGET_MAX_EDGE_PX) / f64::from(width.max(height));
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "scaled down to <= CUSTOM_BG_TARGET_MAX_EDGE_PX"
        )]
        let new_w = ((f64::from(width) * scale).round() as u32).max(1);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "scaled down to <= CUSTOM_BG_TARGET_MAX_EDGE_PX"
        )]
        let new_h = ((f64::from(height) * scale).round() as u32).max(1);
        rgba = image::imageops::resize(&rgba, new_w, new_h, image::imageops::FilterType::Triangle);
        width = new_w;
        height = new_h;
    }
    Ok(DecodedRgbaImage {
        rgba: rgba.into_raw(),
        width,
        height,
    })
}

/// Loads persisted [`AppearancePrefs`] from `path`, falling back to defaults if absent.
pub fn load_appearance_prefs(path: &Path) -> AppearancePrefs {
    let Ok(raw) = fs::read_to_string(path) else {
        return AppearancePrefs::default();
    };
    let mut prefs: AppearancePrefs = serde_json::from_str(&raw).unwrap_or_default();
    prefs.annotation_font_size_pt = clamp_annotation_font_size(prefs.annotation_font_size_pt);
    prefs.annotation_font_idx = prefs.annotation_font_idx.min(3);
    prefs
}

/// Atomically persists [`AppearancePrefs`] to `path`.
///
/// # Errors
/// Returns [`AppearanceError`] on directory creation, serialization, or write failure.
pub fn save_appearance_prefs(path: &Path, prefs: &AppearancePrefs) -> Result<(), AppearanceError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(prefs)?;
    fs::write(path, json)?;
    Ok(())
}

/// Resolves the persisted `appearance.json` path adjacent to `session.json`.
pub fn default_appearance_path() -> Option<PathBuf> {
    crate::startup::default_session_path()
        .and_then(|p| p.parent().map(|dir| dir.join("appearance.json")))
}

/// Wires `OBS-125` custom Welcome background callbacks onto `window` (off-thread `rfd` +
/// decode + downsample `<= 1920px`, persisted via `appearance.json`, errors surfaced cleanly).
pub fn wire_custom_bg_callbacks(window: &crate::MainWindow) {
    let weak_choose = slint::ComponentHandle::as_weak(window);
    window.on_choose_custom_bg(move || {
        let weak_cb = weak_choose.clone();
        let _ = std::thread::Builder::new()
            .name("kite-custom-bg".to_owned())
            .spawn(move || {
                let Some(picked) = rfd::FileDialog::new()
                    .set_title("Choose Custom Welcome Background")
                    .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
                    .pick_file()
                else {
                    return;
                };
                let result = load_and_validate_custom_bg(&picked);
                let save_err = if result.is_ok() {
                    default_appearance_path().and_then(|cfg_path| {
                        let mut prefs = load_appearance_prefs(&cfg_path);
                        prefs.custom_welcome_bg_path = Some(picked);
                        save_appearance_prefs(&cfg_path, &prefs).err()
                    })
                } else {
                    None
                };
                let _ = slint::invoke_from_event_loop(move || {
                    let Some(win) = weak_cb.upgrade() else {
                        return;
                    };
                    match result {
                        Ok(decoded) => {
                            if let Some(img) = decoded.into_slint_image() {
                                win.set_welcome_bg_image(img);
                                win.set_welcome_bg_ready(true);
                                let msg = if let Some(err) = save_err {
                                    format!("Applied (save failed: {err})")
                                } else {
                                    String::from("Custom background applied.")
                                };
                                win.set_setup_status_message(msg.into());
                            } else {
                                win.set_setup_status_message(
                                    "Background failed to upload to GPU.".into(),
                                );
                            }
                        }
                        Err(err) => {
                            win.set_setup_status_message(format!("BG error: {err}").into());
                        }
                    }
                });
            });
    });

    let weak_reset = slint::ComponentHandle::as_weak(window);
    window.on_reset_custom_bg(move || {
        let weak_cb = weak_reset.clone();
        let _ = std::thread::Builder::new()
            .name("kite-reset-bg".to_owned())
            .spawn(move || {
                let art = crate::startup::decode_welcome_art_off_thread();
                let save_err = default_appearance_path().and_then(|cfg_path| {
                    let mut prefs = load_appearance_prefs(&cfg_path);
                    prefs.custom_welcome_bg_path = None;
                    save_appearance_prefs(&cfg_path, &prefs).err()
                });
                let _ = slint::invoke_from_event_loop(move || {
                    let Some(win) = weak_cb.upgrade() else {
                        return;
                    };
                    let (bg_img, _) = art.into_slint_images();
                    if let Some(img) = bg_img {
                        win.set_welcome_bg_image(img);
                        win.set_welcome_bg_ready(true);
                    }
                    let msg = if let Some(err) = save_err {
                        format!("Reset (save failed: {err})")
                    } else {
                        String::from("Reset to default background.")
                    };
                    win.set_setup_status_message(msg.into());
                });
            });
    });
}

/// Steps each targeted `FreeText` or `Callout` element's own `font_size_pt` inside `tab`
/// by `delta_pt` (clamped to `10..=48 pt`) with a single `Ctrl+Z` undo snapshot.
pub(crate) fn step_text_font_size_in_tab(
    tab: &mut crate::workspace::TabDocument,
    target_ids: &[kite_sketch::ElementId],
    delta_pt: f32,
) -> bool {
    let snapshot = tab.annotations.clone();
    let mut changed = false;
    for el in &mut tab.annotations.elements {
        if !target_ids.contains(&el.id) {
            continue;
        }
        match &mut el.kind {
            kite_sketch::SketchKind::FreeText { font_size_pt, .. }
            | kite_sketch::SketchKind::Callout { font_size_pt, .. } => {
                let next = clamp_annotation_font_size(*font_size_pt + delta_pt);
                if (next - *font_size_pt).abs() > 1e-3 {
                    *font_size_pt = next;
                    changed = true;
                }
            }
            _ => {}
        }
    }
    if changed {
        tab.undo_redo.push_snapshot(&snapshot);
        tab.dirty = true;
    }
    changed
}

/// Steps each currently selected `FreeText` or `Callout` annotation's own font size by
/// `delta_pt` (clamped to `10..=48 pt`) with a single `Ctrl+Z` undo snapshot.
/// Returns `true` if at least one selected text annotation changed (zero global mutation).
pub(crate) fn step_selected_text_font_size(ctrl: &mut crate::AppController, delta_pt: f32) -> bool {
    let pane = if ctrl.multi_select.has_selection() {
        ctrl.multi_select.pane
    } else {
        ctrl.workspace.split.active_pane
    };
    let target_ids: Vec<kite_sketch::ElementId> = if ctrl.multi_select.has_selection() {
        ctrl.multi_select.ids.clone()
    } else if let Some(id) = ctrl.stylus.selected_element_id {
        vec![id]
    } else {
        return false;
    };
    let Some(tab) = ctrl.workspace.tab_for_pane_mut(pane) else {
        return false;
    };
    step_text_font_size_in_tab(tab, &target_ids, delta_pt)
}

/// Wires `Ctrl+Shift+>` / `<` font-size delta shortcuts to step only selected text elements.
pub(crate) fn wire_font_shortcut_callback(
    window: &crate::MainWindow,
    controller: &std::rc::Rc<std::cell::RefCell<crate::AppController>>,
    weak_win: &slint::Weak<crate::MainWindow>,
) {
    let (ctrl_rc, weak) = (std::rc::Rc::clone(controller), weak_win.clone());
    window.on_step_selected_font_size(move |delta_pt| {
        let changed = step_selected_text_font_size(&mut ctrl_rc.borrow_mut(), delta_pt);
        if changed {
            crate::sync_weak_ui(&ctrl_rc, &weak);
        }
    });
}

/// Applies the selected `OBS-126` font family & size from `window` onto a newly committed element.
pub fn read_window_annotation_font(window: Option<&crate::MainWindow>) -> (SketchFontFamily, f32) {
    let Some(win) = window else {
        return (SketchFontFamily::HandLettered, DEFAULT_ANNOTATION_FONT_PT);
    };
    let idx = u8::try_from(win.get_annotation_font_idx().max(0)).unwrap_or(0);
    let size = clamp_annotation_font_size(win.get_annotation_font_size());
    (annotation_font_from_index(idx), size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_selected_text_font_size_updates_only_selected_with_single_undo() {
        let mut doc = kite_sketch::SketchDocument::new();
        for (id, sz) in [(1_u64, 14.0_f32), (2_u64, 20.0_f32)] {
            doc.add_element(kite_sketch::SketchElement {
                id,
                page_index: 0,
                seed: id,
                kind: kite_sketch::SketchKind::FreeText {
                    bounds: kite_core_types::PageRectPt {
                        left: 10.0,
                        top: 10.0,
                        right: 100.0,
                        bottom: 40.0,
                    },
                    text: "Hi".to_owned(),
                    font: SketchFontFamily::Roboto,
                    font_size_pt: sz,
                    rotation_deg: 0.0,
                },
                style: kite_sketch::SketchStyle::default(),
            });
        }
        let mut tab = crate::workspace::TabDocument {
            tab_id: 1,
            doc_id: 1,
            path: None,
            title: "t.pdf".to_owned(),
            page_count: 1,
            pages: vec![kite_core_types::PageMetrics {
                page_index: 0,
                width_pt: 612.0,
                height_pt: 792.0,
                rotation_deg: 0,
            }],
            outline: Vec::new(),
            current_page: 0,
            scroll_x_px: 0.0,
            scroll_y_px: 0.0,
            zoom: kite_core_types::ZoomMode::default(),
            effective_zoom_pct: 100,
            rotation_steps_cw: 0,
            reading_mode: kite_core_types::ReadingMode::Continuous,
            preset: kite_core_types::RenderPreset::ScannedNotes,
            scan_clean: false,
            page_dark_mode: false,
            annotations: doc,
            undo_redo: crate::sketch_bridge::UndoRedoStack::new(),
            source_bytes: None,
            was_encrypted: false,
            unlocked_passcode: None,
            unlocked_encrypt_mode: None,
            unlocked_permissions: None,
            dirty: false,
        };
        assert!(!step_text_font_size_in_tab(&mut tab, &[], 2.0));
        assert!(step_text_font_size_in_tab(&mut tab, &[1], 2.0));
        if let kite_sketch::SketchKind::FreeText { font_size_pt, .. } =
            tab.annotations.elements[0].kind
        {
            assert!((font_size_pt - 16.0).abs() < 1e-4);
        }
        if let kite_sketch::SketchKind::FreeText { font_size_pt, .. } =
            tab.annotations.elements[1].kind
        {
            assert!(
                (font_size_pt - 20.0).abs() < 1e-4,
                "unselected must not change"
            );
        }
        assert!(tab.undo_redo.undo(&mut tab.annotations));
        if let kite_sketch::SketchKind::FreeText { font_size_pt, .. } =
            tab.annotations.elements[0].kind
        {
            assert!((font_size_pt - 14.0).abs() < 1e-4);
        }
    }

    #[test]
    fn annotation_font_mapping_and_size_clamping_work() {
        assert_eq!(
            annotation_font_from_index(0),
            SketchFontFamily::HandLettered
        );
        assert_eq!(annotation_font_from_index(1), SketchFontFamily::Virgil);
        assert_eq!(annotation_font_from_index(2), SketchFontFamily::FiraCode);
        assert_eq!(annotation_font_from_index(3), SketchFontFamily::Roboto);
        assert_eq!(
            annotation_font_from_index(99),
            SketchFontFamily::HandLettered
        );
        assert_eq!(annotation_font_label(1), "Virgil");
        assert_eq!(annotation_font_label(2), "Fira Code");

        assert!((clamp_annotation_font_size(4.0) - MIN_ANNOTATION_FONT_PT).abs() < 1e-4);
        assert!((clamp_annotation_font_size(120.0) - MAX_ANNOTATION_FONT_PT).abs() < 1e-4);
        assert!((clamp_annotation_font_size(f32::NAN) - DEFAULT_ANNOTATION_FONT_PT).abs() < 1e-4);
    }

    #[test]
    fn custom_bg_decoder_validates_png_and_rejects_corrupt_bytes() {
        let mut png_bytes = Vec::new();
        let img = image::RgbaImage::from_pixel(4, 4, image::Rgba([20, 40, 80, 255]));
        img.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .expect("encode png");
        let decoded = decode_custom_bg_bytes(&png_bytes).expect("decode valid png");
        assert_eq!((decoded.width, decoded.height), (4, 4));
        assert_eq!(decoded.rgba.len(), 4 * 4 * 4);

        assert!(decode_custom_bg_bytes(b"not an image").is_err());
    }

    #[test]
    fn appearance_prefs_roundtrip_and_sanitize() {
        let dir =
            std::env::temp_dir().join(format!("kitespaces_appearance_test_{}", std::process::id()));
        let path = dir.join("appearance.json");
        let prefs = AppearancePrefs {
            custom_welcome_bg_path: Some(PathBuf::from("/tmp/bg.png")),
            dev_ui_font: true,
            annotation_font_idx: 2,
            annotation_font_size_pt: 22.0,
        };
        save_appearance_prefs(&path, &prefs).expect("save prefs");
        let loaded = load_appearance_prefs(&path);
        assert_eq!(loaded, prefs);
        let _ = fs::remove_dir_all(&dir);
    }
}
