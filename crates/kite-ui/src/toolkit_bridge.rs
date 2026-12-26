//! Bridges between `kite-crypto`, `kite-utils`, native `rfd` file pickers,
//! and `KitePDF`'s Password Protection and Offline Document Toolkit modals.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use kite_core_types::{DocId, DocumentMetadata, EngineError, OutlineNode, PageIndex, PageMetrics};
use kite_crypto::{
    decrypt_pdf_bytes, encrypt_pdf_bytes, inspect_encryption_status, live_validation_status,
    CryptoError, EncryptOptions, EncryptionInfo, PasscodeProgress, ProtectionMode,
};
use kite_pdf_engine::PdfEngine;
use kite_sketch::{pdf_export, SketchDocument};
use kite_utils::{
    export_pages_as_images, export_pdf_to_pptx, images_to_pdf, merge_pdfs,
    reorder_split_delete_pages, ExportImageFormat, ExportPagesOptions, ImageInput,
    ImagesToPdfOptions, MergeSource, PageEditOp, PageSizePreset, PptxExportMode,
};
use rfd::FileDialog;
use zeroize::Zeroizing;

use crate::UiError;

/// Maximum quick 6-character passcode length.
const QUICK_MAX_LEN: usize = 6;
/// Minimum strong passphrase length.
const STRONG_MIN_LEN: usize = 10;
/// Maximum strong passphrase length.
const STRONG_MAX_LEN: usize = 128;
/// Default JPEG quality used when exporting PDF pages to JPEG.
const DEFAULT_JPEG_QUALITY: u8 = 90;
/// Maximum number of expanded output pages permitted in a single Page Surgery expression.
const MAX_SURGERY_OUTPUT_PAGES: usize = 10_000;
/// Maximum file size (256 MiB) permitted before reading an entire file into toolkit memory.
const MAX_TOOLKIT_FILE_BYTES: u64 = 256 * 1024 * 1024;

static ATOMIC_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Atomically writes `bytes` to `path` via an exclusive temporary file in `path.parent()`
/// followed by `flush` and `fs::rename`.
///
/// Releases `PDFium`'s streaming OS `File` handle prior to an atomic in-place overwrite
/// on Windows (avoids `MoveFileExW` `ERROR_ACCESS_DENIED`). Returns `true` if closed.
pub(crate) fn release_engine_handle_for_overwrite(
    engine: Option<&PdfEngine>,
    tabs: &[crate::workspace::TabDocument],
    tab: &crate::workspace::TabDocument,
    output_path: &Path,
) -> bool {
    let same_path = tab.path.as_deref().is_some_and(|p| p == output_path);
    let unique_owner = tabs.iter().filter(|t| t.doc_id == tab.doc_id).count() <= 1;
    if same_path && unique_owner {
        if let Some(eng) = engine {
            let _ = eng.close_document(tab.doc_id);
            return true;
        }
    }
    false
}

/// Writes `tab`'s annotated (or re-encrypted) PDF bytes to `output_path` atomically.
pub(crate) fn write_saved_tab_bytes(
    tab: &crate::workspace::TabDocument,
    plaintext_bytes: &[u8],
    output_path: &Path,
) -> Result<(), UiError> {
    if tab.was_encrypted {
        if let Some(ref secret) = tab.unlocked_passcode {
            let mode = tab
                .unlocked_encrypt_mode
                .unwrap_or(ProtectionMode::StrongPassphrase);
            let perms = tab.unlocked_permissions.unwrap_or_default();
            let opts = EncryptOptions {
                user_passcode: secret.0.clone(),
                owner_passphrase: None,
                mode,
                permissions: perms,
                encrypt_metadata: true,
            };
            protect_and_save_pdf(
                None,
                Some(plaintext_bytes),
                &tab.annotations,
                output_path,
                &opts,
            )?;
            return Ok(());
        }
    }
    crate::sketch_bridge::save_tab_annotations_to_path(
        tab.path.as_deref(),
        tab.source_bytes.as_deref(),
        output_path,
        &tab.annotations,
    )?;
    Ok(())
}

/// # Errors
/// Returns an [`std::io::Error`] if creating, writing, flushing, or renaming the file fails.
pub(crate) fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;

    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());

    for attempt in 0..64_u8 {
        let seq = ATOMIC_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp_path = parent.join(format!(".kitepdf_tmp_{pid}_{nanos}_{seq}"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(mut file) => {
                let write_res = file.write_all(bytes).and_then(|()| file.flush());
                drop(file);
                if let Err(err) = write_res {
                    let _ = std::fs::remove_file(&tmp_path);
                    return Err(err);
                }
                if let Err(err) = std::fs::rename(&tmp_path, path) {
                    let _ = std::fs::remove_file(&tmp_path);
                    return Err(err);
                }
                return Ok(());
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists && attempt < 63 => {}
            Err(err) => return Err(err),
        }
    }

    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to allocate unique temporary file for atomic write",
    ))
}

fn read_bounded_file(path: &Path) -> std::io::Result<Vec<u8>> {
    let meta = std::fs::metadata(path)?;
    if meta.len() > MAX_TOOLKIT_FILE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "File '{}' ({} bytes) exceeds 256 MiB toolkit limit ({MAX_TOOLKIT_FILE_BYTES} bytes)",
                path.display(),
                meta.len()
            ),
        ));
    }
    std::fs::read(path)
}

/// Real-time UI validation state computed via [`kite_crypto::live_validation_status`].
#[derive(Debug, Clone, PartialEq)]
pub struct PasscodeValidationUi {
    /// Raw progress counters from `kite-crypto`.
    pub progress: PasscodeProgress,
    /// Whether the current input satisfies the active [`ProtectionMode`].
    pub is_valid: bool,
    /// Whether disallowed characters or out-of-range counts were observed.
    pub has_invalid_chars: bool,
    /// Human-readable live status pill text (e.g., `"Letters 2/3 · Digits 3/3"`).
    pub label: String,
    /// Normalized strength ratio in `0.0..=1.0` for the strong passphrase meter.
    pub strength_ratio: f32,
    /// Strength meter caption shown in `StrongPassphrase` mode.
    pub strength_label: String,
}

impl PasscodeValidationUi {
    /// Evaluates live UI feedback for `raw` under `mode` without storing or logging secrets.
    pub fn evaluate(raw: &str, mode: ProtectionMode) -> Self {
        let progress = live_validation_status(raw, mode);

        match mode {
            ProtectionMode::QuickPermutation6 => Self::evaluate_quick(progress),
            ProtectionMode::StrongPassphrase => Self::evaluate_strong(raw, progress),
            _ => Self {
                progress,
                is_valid: progress.is_valid,
                has_invalid_chars: progress.invalid_chars > 0,
                label: String::from("Unsupported protection mode"),
                strength_ratio: 0.0,
                strength_label: String::new(),
            },
        }
    }

    fn evaluate_quick(progress: PasscodeProgress) -> Self {
        let has_invalid_chars = progress.invalid_chars > 0
            || progress.length > QUICK_MAX_LEN
            || progress.letters > 3
            || progress.digits > 3;
        let label = if progress.invalid_chars > 0 {
            format!(
                "Letters {}/3 · Digits {}/3 ({} invalid)",
                progress.letters, progress.digits, progress.invalid_chars
            )
        } else {
            format!(
                "Letters {}/3 · Digits {}/3",
                progress.letters, progress.digits
            )
        };
        let matched_units = progress.letters.min(3) + progress.digits.min(3);
        let strength_ratio = if progress.is_valid {
            1.0
        } else {
            let units_u8 = u8::try_from(matched_units).unwrap_or(6);
            f32::from(units_u8) / 6.0
        };
        let strength_label = if progress.is_valid {
            String::from("Valid 6-char permutation")
        } else if progress.invalid_chars > 0 {
            String::from("Use only ASCII letters and digits")
        } else {
            String::from("Need 3 letters and 3 digits in any order")
        };

        Self {
            progress,
            is_valid: progress.is_valid,
            has_invalid_chars,
            label,
            strength_ratio,
            strength_label,
        }
    }

    fn evaluate_strong(raw: &str, progress: PasscodeProgress) -> Self {
        let len = progress.length;
        let (strength_ratio, strength_label, has_invalid_chars) = if len == 0 {
            (0.0, String::from("Enter 10–128 characters"), false)
        } else if len < STRONG_MIN_LEN {
            let missing = STRONG_MIN_LEN.saturating_sub(len);
            let len_u8 = u8::try_from(len).unwrap_or(10);
            (
                (f32::from(len_u8) / 10.0) * 0.28,
                format!("Too short ({missing} more needed)"),
                false,
            )
        } else if len > STRONG_MAX_LEN {
            (0.0, String::from("Exceeds 128-character limit"), true)
        } else {
            let variety = count_char_classes(raw);
            let len_bonus =
                (f32::from(u8::try_from(len.min(32)).unwrap_or(32)) - 10.0) / 22.0 * 0.45;
            let class_bonus = f32::from(variety) / 4.0 * 0.55;
            let ratio = (len_bonus + class_bonus).clamp(0.32, 1.0);
            let tier = if ratio >= 0.82 {
                "Very Strong"
            } else if ratio >= 0.62 {
                "Strong"
            } else if ratio >= 0.45 {
                "Good"
            } else {
                "Moderate"
            };
            (ratio, format!("Strength: {tier}"), false)
        };

        let label = if len > STRONG_MAX_LEN {
            format!("{len} / {STRONG_MAX_LEN} chars (too long)")
        } else if progress.is_valid {
            format!("{len} / {STRONG_MAX_LEN} chars · Ready")
        } else {
            format!("{len} / {STRONG_MAX_LEN} chars")
        };

        Self {
            progress,
            is_valid: progress.is_valid,
            has_invalid_chars,
            label,
            strength_ratio,
            strength_label,
        }
    }
}

fn count_char_classes(raw: &str) -> u8 {
    let mut has_lower = false;
    let mut has_upper = false;
    let mut has_digit = false;
    let mut has_symbol = false;
    for ch in raw.chars() {
        if ch.is_ascii_lowercase() {
            has_lower = true;
        } else if ch.is_ascii_uppercase() {
            has_upper = true;
        } else if ch.is_ascii_digit() {
            has_digit = true;
        } else {
            has_symbol = true;
        }
    }
    u8::from(has_lower) + u8::from(has_upper) + u8::from(has_digit) + u8::from(has_symbol)
}

/// Parses a 1-based Page Surgery expression (e.g., `"1-3, 5r90, 4"` or `"5-1"`)
/// into 0-based [`PageEditOp`] directives.
///
/// # Errors
/// Returns a descriptive error string if `page_count == 0`, `spec` is empty,
/// any segment is malformed, any page number is outside `1..=page_count`,
/// or a rotation suffix is not one of `r0`, `r90`, `r180`, `r270`.
pub fn parse_page_surgery_spec(spec: &str, page_count: u32) -> Result<Vec<PageEditOp>, String> {
    if page_count == 0 {
        return Err(String::from("Document has zero pages"));
    }
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(String::from("Page surgery expression cannot be empty"));
    }

    let mut ops = Vec::new();
    for raw_seg in trimmed.split(',') {
        let seg = raw_seg.trim();
        if seg.is_empty() {
            return Err(String::from("Empty segment in page expression"));
        }

        let (range_part, rotate_cw_deg) = split_rotation_suffix(seg)?;
        let remaining = MAX_SURGERY_OUTPUT_PAGES.saturating_sub(ops.len());
        let pages =
            parse_one_based_range_or_single_bounded(range_part, page_count, Some(remaining))?;
        if ops.len().saturating_add(pages.len()) > MAX_SURGERY_OUTPUT_PAGES {
            return Err(format!(
                "Page surgery expression exceeds maximum of {MAX_SURGERY_OUTPUT_PAGES} output pages"
            ));
        }
        for page_one_based in pages {
            ops.push(PageEditOp {
                page_index: page_one_based - 1,
                rotate_cw_deg,
            });
        }
    }

    if ops.is_empty() {
        return Err(String::from("No pages selected in expression"));
    }
    Ok(ops)
}

fn split_rotation_suffix(seg: &str) -> Result<(&str, u16), String> {
    if let Some(pos) = seg.rfind(['r', 'R']) {
        let base = seg[..pos].trim();
        let rot_str = seg[pos + 1..].trim();
        if base.is_empty() {
            return Err(format!("Missing page number before rotation in '{seg}'"));
        }
        let deg: u16 = rot_str.parse().map_err(|_| {
            format!("Invalid rotation '{rot_str}' in '{seg}' (use r0, r90, r180, or r270)")
        })?;
        if !matches!(deg, 0 | 90 | 180 | 270) {
            return Err(format!(
                "Unsupported rotation '{deg}' in '{seg}' (use r0, r90, r180, or r270)"
            ));
        }
        Ok((base, deg))
    } else {
        Ok((seg, 0))
    }
}

fn parse_one_based_range_or_single(part: &str, page_count: u32) -> Result<Vec<u32>, String> {
    parse_one_based_range_or_single_bounded(part, page_count, None)
}

fn parse_one_based_range_or_single_bounded(
    part: &str,
    page_count: u32,
    max_pages: Option<usize>,
) -> Result<Vec<u32>, String> {
    let trimmed = part.trim();
    if let Some((lhs_raw, rhs_raw)) = trimmed.split_once('-') {
        if rhs_raw.contains('-') {
            return Err(format!("Invalid page range '{trimmed}'"));
        }
        let start = parse_one_based_page(lhs_raw.trim(), page_count)?;
        let end = parse_one_based_page(rhs_raw.trim(), page_count)?;
        let span = usize::try_from(start.abs_diff(end))
            .unwrap_or(usize::MAX)
            .saturating_add(1);
        if let Some(limit) = max_pages {
            if span > limit {
                return Err(format!(
                    "Page surgery expression exceeds maximum of {MAX_SURGERY_OUTPUT_PAGES} output pages"
                ));
            }
        }
        if start <= end {
            Ok((start..=end).collect())
        } else {
            Ok((end..=start).rev().collect())
        }
    } else {
        let page = parse_one_based_page(trimmed, page_count)?;
        if max_pages.is_some_and(|limit| limit == 0) {
            return Err(format!(
                "Page surgery expression exceeds maximum of {MAX_SURGERY_OUTPUT_PAGES} output pages"
            ));
        }
        Ok(vec![page])
    }
}

fn parse_one_based_page(token: &str, page_count: u32) -> Result<u32, String> {
    if token.is_empty() {
        return Err(String::from("Missing page number"));
    }
    let page: u32 = token
        .parse()
        .map_err(|_| format!("Invalid page number '{token}'"))?;
    if page == 0 {
        return Err(String::from("Page numbers are 1-based; 0 is invalid"));
    }
    if page > page_count {
        return Err(format!(
            "Page {page} exceeds document page count ({page_count})"
        ));
    }
    Ok(page)
}

/// Parses a 1-based page selection (`"all"` or `"1-3, 5"`) into deduplicated 0-based [`PageIndex`] values.
///
/// # Errors
/// Returns a descriptive error string if `page_count == 0`, `spec` is empty,
/// or any page/range token is invalid or out of bounds.
pub fn parse_page_range_list(spec: &str, page_count: u32) -> Result<Vec<PageIndex>, String> {
    if page_count == 0 {
        return Err(String::from("Document has zero pages"));
    }
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(String::from("Page range cannot be empty"));
    }
    if trimmed.eq_ignore_ascii_case("all") {
        return Ok((0..page_count).collect());
    }

    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw_seg in trimmed.split(',') {
        let seg = raw_seg.trim();
        if seg.is_empty() {
            return Err(String::from("Empty segment in page range"));
        }
        for page_one_based in parse_one_based_range_or_single(seg, page_count)? {
            let zero_based = page_one_based - 1;
            if seen.insert(zero_based) {
                out.push(zero_based);
            }
        }
    }

    if out.is_empty() {
        return Err(String::from("No pages selected"));
    }
    Ok(out)
}

/// Resolves raw PDF bytes from in-memory bytes or a disk file path.
///
/// # Errors
/// Returns [`UiError::NoSourcePdf`] if neither source is available,
/// or [`UiError::Io`] if reading `source_path` fails.
pub fn resolve_pdf_bytes(
    source_path: Option<&Path>,
    source_bytes: Option<&[u8]>,
) -> Result<Vec<u8>, UiError> {
    if let Some(bytes) = source_bytes {
        return Ok(bytes.to_vec());
    }
    if let Some(path) = source_path {
        return Ok(read_bounded_file(path)?);
    }
    Err(UiError::NoSourcePdf)
}

/// Encrypts the active document (embedding any unsaved Sketch-Vector annotations)
/// using AES-256 (`V=5, R=6`) and writes the protected PDF to `output_path`.
///
/// # Errors
/// Returns [`UiError::NoSourcePdf`] if the document has no backing source,
/// [`UiError::Sketch`] if annotation embedding fails,
/// [`UiError::Crypto`] if passcode validation or AES-256 encryption fails,
/// or [`UiError::Io`] on read/write failure.
pub fn protect_and_save_pdf(
    source_path: Option<&Path>,
    source_bytes: Option<&[u8]>,
    annotations: &SketchDocument,
    output_path: &Path,
    opts: &EncryptOptions,
) -> Result<PathBuf, UiError> {
    let base_bytes = resolve_pdf_bytes(source_path, source_bytes)?;
    let pdf_bytes = if annotations.elements.is_empty() {
        base_bytes
    } else {
        pdf_export::save_annotations_to_pdf_bytes(&base_bytes, annotations)?
    };

    let encrypted = encrypt_pdf_bytes(&pdf_bytes, opts)?;
    atomic_write_bytes(output_path, &encrypted)?;
    Ok(output_path.to_path_buf())
}

/// Outcome of attempting to open a PDF that may require a password.
#[non_exhaustive]
#[derive(Debug)]
pub enum OpenPdfOutcome {
    /// Document opened and ready to mount in a workspace tab.
    Opened {
        /// Registered engine document ID.
        doc_id: DocId,
        /// Extracted PDF metadata.
        metadata: DocumentMetadata,
        /// Per-page physical metrics.
        pages: Vec<PageMetrics>,
        /// Extracted bookmark/outline tree.
        outline: Vec<OutlineNode>,
        /// Imported `KiteMeta` Sketch-Vector annotations (if present).
        annotations: SketchDocument,
        /// Plaintext decrypted bytes when opened via `kite_crypto::decrypt_pdf_bytes`.
        source_bytes: Option<Vec<u8>>,
        /// Whether the document was unlocked via cryptographic decryption or a PDF password.
        was_encrypted: bool,
    },
    /// Document is encrypted and needs a user/owner password prompt.
    PasswordRequired {
        /// Path to the encrypted PDF waiting to be unlocked.
        path: PathBuf,
        /// Inspected encryption metadata header, if readable.
        info: Option<EncryptionInfo>,
    },
}

/// Opens `raw_or_decrypted_bytes` in `engine` for display, stripping `/KiteMeta`-owned
/// annotations when `annotations` is non-empty so `PDFium` does not render duplicate
/// `/AP` pixels beneath `SketchOverlay`.
///
/// # Errors
/// Returns [`UiError::Sketch`] if stripping `/KiteMeta` annotations fails,
/// or [`UiError::Engine`] if `engine.open_bytes` fails.
pub fn open_pdf_display_in_engine(
    engine: &PdfEngine,
    raw_or_decrypted_bytes: &[u8],
    annotations: &SketchDocument,
) -> Result<(DocId, DocumentMetadata, Vec<PageMetrics>, Vec<OutlineNode>), UiError> {
    let display_bytes = if annotations.elements.is_empty() {
        raw_or_decrypted_bytes.to_vec()
    } else {
        pdf_export::strip_kite_annotations_from_pdf_bytes(raw_or_decrypted_bytes)?
    };
    let (doc_id, metadata, pages) = engine.open_bytes(display_bytes, None)?;
    let outline = engine.outline_tree(doc_id).unwrap_or_default();
    Ok((doc_id, metadata, pages, outline))
}

/// Opens a PDF file at `path`, inspecting encryption or handling [`EngineError::EncryptedDocument`]
/// so the UI can cleanly prompt for a password without leaking secrets.
///
/// # Errors
/// Returns [`UiError::Crypto`] when `password` is rejected (`CryptoError::WrongPassword`)
/// or decryption fails, [`UiError::Sketch`] if embedded `/KiteMeta` annotations are malformed
/// or stripping them for display fails, [`UiError::Engine`] on `PDFium` load errors, or
/// [`UiError::Io`] on disk errors.
pub fn open_possibly_encrypted_pdf(
    engine: &PdfEngine,
    path: &Path,
    password: Option<&Zeroizing<String>>,
) -> Result<OpenPdfOutcome, UiError> {
    if let Some(secret) = password {
        let raw_bytes = read_bounded_file(path)?;
        match decrypt_pdf_bytes(&raw_bytes, secret) {
            Ok(decrypted) => {
                let annotations = pdf_export::import_annotations_from_pdf_bytes(&decrypted)?;
                let (doc_id, metadata, pages, outline) =
                    open_pdf_display_in_engine(engine, &decrypted, &annotations)?;
                return Ok(OpenPdfOutcome::Opened {
                    doc_id,
                    metadata,
                    pages,
                    outline,
                    annotations,
                    source_bytes: Some(decrypted),
                    was_encrypted: true,
                });
            }
            Err(CryptoError::WrongPassword) => {
                return Err(UiError::Crypto(CryptoError::WrongPassword));
            }
            Err(CryptoError::UnsupportedEncryption(_) | CryptoError::MalformedPdf(_)) => {
                match engine.open_file_secret(path, Some(secret.clone())) {
                    Ok((doc_id, metadata, pages)) => {
                        let outline = engine.outline_tree(doc_id).unwrap_or_default();
                        return Ok(OpenPdfOutcome::Opened {
                            doc_id,
                            metadata,
                            pages,
                            outline,
                            annotations: SketchDocument::new(),
                            source_bytes: None,
                            was_encrypted: true,
                        });
                    }
                    Err(EngineError::EncryptedDocument) => {
                        return Err(UiError::Crypto(CryptoError::WrongPassword));
                    }
                    Err(err) => return Err(UiError::Engine(err)),
                }
            }
            Err(err) => return Err(UiError::Crypto(err)),
        }
    }

    match engine.open_file(path, None) {
        Ok((doc_id, metadata, pages)) => {
            let bytes = match read_bounded_file(path) {
                Ok(bytes) => bytes,
                Err(err) => {
                    let _ = engine.close_document(doc_id);
                    return Err(UiError::Io(err));
                }
            };
            let annotations = match pdf_export::import_annotations_from_pdf_bytes(&bytes) {
                Ok(annotations) => annotations,
                Err(err) => {
                    let _ = engine.close_document(doc_id);
                    return Err(UiError::Sketch(err));
                }
            };
            if annotations.elements.is_empty() {
                let outline = engine.outline_tree(doc_id).unwrap_or_default();
                Ok(OpenPdfOutcome::Opened {
                    doc_id,
                    metadata,
                    pages,
                    outline,
                    annotations,
                    source_bytes: None,
                    was_encrypted: false,
                })
            } else {
                let _ = engine.close_document(doc_id);
                let (stripped_doc_id, stripped_metadata, stripped_pages, outline) =
                    open_pdf_display_in_engine(engine, &bytes, &annotations)?;
                Ok(OpenPdfOutcome::Opened {
                    doc_id: stripped_doc_id,
                    metadata: stripped_metadata,
                    pages: stripped_pages,
                    outline,
                    annotations,
                    source_bytes: None,
                    was_encrypted: false,
                })
            }
        }
        Err(EngineError::EncryptedDocument) => {
            let info = read_bounded_file(path)
                .ok()
                .and_then(|bytes| inspect_encryption_status(&bytes).ok());
            Ok(OpenPdfOutcome::PasswordRequired {
                path: path.to_path_buf(),
                info,
            })
        }
        Err(err) => Err(UiError::Engine(err)),
    }
}

/// Opens a PDF document directly from pre-read `raw_bytes` (already hydrated off the UI
/// thread), inspecting encryption without repeating synchronous disk reads on the UI thread.
///
/// # Errors
/// Returns [`UiError::Crypto`], [`UiError::Sketch`], or [`UiError::Engine`] on failure.
pub fn open_possibly_encrypted_pdf_from_bytes(
    engine: &PdfEngine,
    path: &Path,
    raw_bytes: &[u8],
    password: Option<&Zeroizing<String>>,
) -> Result<OpenPdfOutcome, UiError> {
    if let Some(secret) = password {
        match decrypt_pdf_bytes(raw_bytes, secret) {
            Ok(decrypted) => {
                let annotations = pdf_export::import_annotations_from_pdf_bytes(&decrypted)?;
                let (doc_id, metadata, pages, outline) =
                    open_pdf_display_in_engine(engine, &decrypted, &annotations)?;
                return Ok(OpenPdfOutcome::Opened {
                    doc_id,
                    metadata,
                    pages,
                    outline,
                    annotations,
                    source_bytes: Some(decrypted),
                    was_encrypted: true,
                });
            }
            Err(CryptoError::WrongPassword) => {
                return Err(UiError::Crypto(CryptoError::WrongPassword));
            }
            Err(CryptoError::UnsupportedEncryption(_) | CryptoError::MalformedPdf(_)) => {
                match engine.open_bytes(raw_bytes.to_vec(), Some(secret.as_str())) {
                    Ok((doc_id, metadata, pages)) => {
                        let outline = engine.outline_tree(doc_id).unwrap_or_default();
                        return Ok(OpenPdfOutcome::Opened {
                            doc_id,
                            metadata,
                            pages,
                            outline,
                            annotations: SketchDocument::new(),
                            source_bytes: None,
                            was_encrypted: true,
                        });
                    }
                    Err(EngineError::EncryptedDocument) => {
                        return Err(UiError::Crypto(CryptoError::WrongPassword));
                    }
                    Err(err) => return Err(UiError::Engine(err)),
                }
            }
            Err(err) => return Err(UiError::Crypto(err)),
        }
    }

    if let Ok(info) = inspect_encryption_status(raw_bytes) {
        if info.is_encrypted {
            return Ok(OpenPdfOutcome::PasswordRequired {
                path: path.to_path_buf(),
                info: Some(info),
            });
        }
    }

    // Prefer streaming disk-backed `open_file` for local unencrypted PDFs so `PDFium`
    // does not pin a full duplicate `source_byte_buffer` in RAM for every open tab.
    let open_res = if path.is_file() {
        engine.open_file(path, None)
    } else {
        engine.open_bytes(raw_bytes.to_vec(), None)
    };
    match open_res {
        Ok((doc_id, metadata, pages)) => {
            let annotations = match pdf_export::import_annotations_from_pdf_bytes(raw_bytes) {
                Ok(annotations) => annotations,
                Err(err) => {
                    let _ = engine.close_document(doc_id);
                    return Err(UiError::Sketch(err));
                }
            };
            if annotations.elements.is_empty() {
                let outline = engine.outline_tree(doc_id).unwrap_or_default();
                Ok(OpenPdfOutcome::Opened {
                    doc_id,
                    metadata,
                    pages,
                    outline,
                    annotations,
                    source_bytes: None,
                    was_encrypted: false,
                })
            } else {
                let _ = engine.close_document(doc_id);
                let (stripped_doc_id, stripped_metadata, stripped_pages, outline) =
                    open_pdf_display_in_engine(engine, raw_bytes, &annotations)?;
                Ok(OpenPdfOutcome::Opened {
                    doc_id: stripped_doc_id,
                    metadata: stripped_metadata,
                    pages: stripped_pages,
                    outline,
                    annotations,
                    source_bytes: None,
                    was_encrypted: false,
                })
            }
        }
        Err(EngineError::EncryptedDocument) => {
            let info = inspect_encryption_status(raw_bytes).ok();
            Ok(OpenPdfOutcome::PasswordRequired {
                path: path.to_path_buf(),
                info,
            })
        }
        Err(err) => Err(UiError::Engine(err)),
    }
}

/// Opens a native multi-file picker for selecting PDFs to merge.
pub fn pick_merge_pdfs() -> Vec<PathBuf> {
    FileDialog::new()
        .set_title("Select PDF Files to Merge")
        .add_filter("PDF Documents", &["pdf"])
        .pick_files()
        .unwrap_or_default()
}

/// Opens a native multi-file picker for selecting `PNG`, `JPEG`, or `WebP` images.
pub fn pick_image_files() -> Vec<PathBuf> {
    FileDialog::new()
        .set_title("Select Images for PDF")
        .add_filter("Image Files", &["png", "jpg", "jpeg", "webp"])
        .pick_files()
        .unwrap_or_default()
}

/// Opens a native folder picker for batch exporting page images.
pub fn pick_export_folder() -> Option<PathBuf> {
    FileDialog::new()
        .set_title("Choose Output Folder for Page Images")
        .pick_folder()
}

/// Opens a native save-file dialog for exporting a `.pptx` presentation.
pub fn pick_save_pptx(default_name: &str) -> Option<PathBuf> {
    let file_name = crate::dialogs::sanitize_dialog_filename(default_name, "slides", "pptx");
    FileDialog::new()
        .set_title("Export PDF to PowerPoint (.pptx)")
        .add_filter("PowerPoint Presentation", &["pptx"])
        .set_file_name(file_name)
        .save_file()
}

/// Merges the PDF files at `paths` in order and writes the merged PDF to `output_path`.
///
/// # Errors
/// Returns [`UiError::Io`] on read/write failure or [`UiError::Utils`] if merging fails.
pub fn merge_pdf_files(paths: &[PathBuf], output_path: &Path) -> Result<PathBuf, UiError> {
    let mut sources = Vec::with_capacity(paths.len());
    for path in paths {
        let pdf_bytes = read_bounded_file(path)?;
        sources.push(MergeSource {
            pdf_bytes,
            pages: None,
        });
    }
    let merged = merge_pdfs(&sources)?;
    atomic_write_bytes(output_path, &merged)?;
    Ok(output_path.to_path_buf())
}

/// Applies a 1-based Page Surgery expression to the source PDF and writes the result to `output_path`.
///
/// Returns `(output_path, kept_page_count)`.
///
/// # Errors
/// Returns [`UiError::Utils`] on invalid expression or PDF surgery failure,
/// [`UiError::Sketch`] if annotation embedding fails, or [`UiError::Io`] on disk failure.
pub fn apply_page_surgery_to_file(
    source_path: Option<&Path>,
    source_bytes: Option<&[u8]>,
    annotations: &SketchDocument,
    spec: &str,
    page_count: u32,
    output_path: &Path,
) -> Result<(PathBuf, usize), UiError> {
    let ops = parse_page_surgery_spec(spec, page_count)
        .map_err(|msg| UiError::Utils(kite_utils::UtilsError::PdfParse(msg)))?;
    let base_bytes = resolve_pdf_bytes(source_path, source_bytes)?;
    let pdf_bytes = if annotations.elements.is_empty() {
        base_bytes
    } else {
        pdf_export::save_annotations_to_pdf_bytes(&base_bytes, annotations)?
    };
    let out_bytes = reorder_split_delete_pages(&pdf_bytes, &ops)?;
    atomic_write_bytes(output_path, &out_bytes)?;
    Ok((output_path.to_path_buf(), ops.len()))
}

/// Compiles `image_paths` into a multi-page PDF using `preset` and writes to `output_path`.
///
/// Returns `(output_path, page_count)`.
///
/// # Errors
/// Returns [`UiError::Io`] on file read/write failure or [`UiError::Utils`] if image decoding or PDF assembly fails.
pub fn compile_images_to_pdf_file(
    image_paths: &[PathBuf],
    preset: PageSizePreset,
    output_path: &Path,
) -> Result<(PathBuf, usize), UiError> {
    let mut inputs = Vec::with_capacity(image_paths.len());
    for path in image_paths {
        let bytes = read_bounded_file(path)?;
        let label = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image")
            .to_owned();
        inputs.push(ImageInput { bytes, label });
    }
    let opts = ImagesToPdfOptions {
        page_size: preset,
        margin_pt: if matches!(preset, PageSizePreset::FitImage) {
            0.0
        } else {
            24.0
        },
    };
    let pdf_bytes = images_to_pdf(&inputs, &opts)?;
    atomic_write_bytes(output_path, &pdf_bytes)?;
    Ok((output_path.to_path_buf(), inputs.len()))
}

/// Exports selected PDF pages from `doc_id` to `PNG`, `WebP`, or `JPEG` files inside `out_dir`.
///
/// # Errors
/// Returns [`UiError::Utils`] if `range_spec` is invalid or rendering/encoding fails.
pub fn export_pdf_pages_as_images(
    engine: &PdfEngine,
    doc_id: DocId,
    page_count: u32,
    range_spec: &str,
    dpi: u16,
    format: ExportImageFormat,
    out_dir: &Path,
) -> Result<Vec<PathBuf>, UiError> {
    let pages = parse_page_range_list(range_spec, page_count)
        .map_err(|msg| UiError::Utils(kite_utils::UtilsError::PdfParse(msg)))?;
    let opts = ExportPagesOptions {
        pages,
        dpi,
        format,
        jpeg_quality: DEFAULT_JPEG_QUALITY,
    };
    Ok(export_pages_as_images(engine, doc_id, &opts, out_dir)?)
}

/// Borrowing view of an open tab's PDF backing source and Sketch-Vector annotations.
#[derive(Debug, Clone, Copy)]
pub struct PdfTabSource<'a> {
    /// Backing filesystem path, if opened from disk.
    pub path: Option<&'a Path>,
    /// In-memory PDF bytes, if held by the tab.
    pub bytes: Option<&'a [u8]>,
    /// Unsaved or imported Sketch-Vector annotations to embed before export.
    pub annotations: &'a SketchDocument,
}

/// Exports the active PDF document to an ECMA-376 `.pptx` presentation at `output_path`.
///
/// # Errors
/// Returns [`UiError::NoSourcePdf`] if neither `source.bytes` nor `source.path` is available,
/// [`UiError::Sketch`] if embedding annotations fails, [`UiError::Utils`] on `.pptx` export failure,
/// or [`UiError::Io`] on disk read failure.
pub fn export_pdf_to_pptx_file(
    engine: &PdfEngine,
    doc_id: DocId,
    source: PdfTabSource<'_>,
    mode: PptxExportMode,
    dpi: u16,
    output_path: &Path,
) -> Result<PathBuf, UiError> {
    let base_bytes = resolve_pdf_bytes(source.path, source.bytes)?;
    let pdf_bytes = if source.annotations.elements.is_empty() {
        base_bytes
    } else {
        pdf_export::save_annotations_to_pdf_bytes(&base_bytes, source.annotations)?
    };
    export_pdf_to_pptx(engine, doc_id, &pdf_bytes, mode, dpi, output_path)?;
    Ok(output_path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use kite_core_types::{PageRectPt, Point2D, Rgba8};
    use kite_crypto::PdfPermissions;
    use kite_pdf_engine::PdfEngineConfig;
    use kite_sketch::{SketchElement, SketchKind, SketchStyle};
    use lopdf::content::{Content, Operation};
    use lopdf::{dictionary, Document, Object, Stream};

    use super::*;

    fn temp_test_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "kitepdf_ui_{prefix}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn build_sample_pdf_bytes(page_count: u32) -> Vec<u8> {
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        });
        let resources_id = doc.add_object(dictionary! {
            "Font" => dictionary! { "F1" => font_id },
        });

        let mut kids = Vec::new();
        for idx in 0..page_count {
            let content = Content {
                operations: vec![
                    Operation::new("BT", vec![]),
                    Operation::new("Tf", vec!["F1".into(), 12.into()]),
                    Operation::new("Td", vec![72.into(), 720.into()]),
                    Operation::new(
                        "Tj",
                        vec![Object::string_literal(format!("Page {}", idx + 1))],
                    ),
                    Operation::new("ET", vec![]),
                ],
            };
            let content_id = doc.add_object(Stream::new(
                dictionary! {},
                content.encode().expect("encode content"),
            ));
            let single_page_id = doc.add_object(dictionary! {
                "Type" => "Page",
                "Parent" => pages_id,
                "Contents" => content_id,
            });
            kids.push(Object::from(single_page_id));
        }

        let pages_dict = dictionary! {
            "Type" => "Pages",
            "Kids" => kids,
            "Count" => i64::from(page_count),
            "Resources" => resources_id,
            "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
        };
        doc.objects.insert(pages_id, Object::Dictionary(pages_dict));
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        });
        doc.trailer.set("Root", catalog_id);

        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).expect("save sample pdf");
        bytes
    }

    #[test]
    fn parses_page_surgery_expressions_and_rejects_invalid_tokens() {
        let ops = parse_page_surgery_spec("1-3, 5r90, 4", 5).expect("valid surgery spec");
        assert_eq!(
            ops,
            vec![
                PageEditOp {
                    page_index: 0,
                    rotate_cw_deg: 0,
                },
                PageEditOp {
                    page_index: 1,
                    rotate_cw_deg: 0,
                },
                PageEditOp {
                    page_index: 2,
                    rotate_cw_deg: 0,
                },
                PageEditOp {
                    page_index: 4,
                    rotate_cw_deg: 90,
                },
                PageEditOp {
                    page_index: 3,
                    rotate_cw_deg: 0,
                },
            ]
        );

        let rev_rot = parse_page_surgery_spec("4-2R180, 1r270", 5).expect("reverse and rotate");
        assert_eq!(
            rev_rot,
            vec![
                PageEditOp {
                    page_index: 3,
                    rotate_cw_deg: 180,
                },
                PageEditOp {
                    page_index: 2,
                    rotate_cw_deg: 180,
                },
                PageEditOp {
                    page_index: 1,
                    rotate_cw_deg: 180,
                },
                PageEditOp {
                    page_index: 0,
                    rotate_cw_deg: 270,
                },
            ]
        );

        assert!(parse_page_surgery_spec("", 5).is_err());
        assert!(parse_page_surgery_spec("1", 0).is_err());
        assert!(parse_page_surgery_spec("0, 1", 5).is_err());
        assert!(parse_page_surgery_spec("6", 5).is_err());
        assert!(parse_page_surgery_spec("2r45", 5).is_err());
        assert!(parse_page_surgery_spec("1, , 2", 5).is_err());

        let at_cap = parse_page_surgery_spec("1-10000", 10_000).expect("cap boundary allowed");
        assert_eq!(at_cap.len(), MAX_SURGERY_OUTPUT_PAGES);
        assert!(
            parse_page_surgery_spec("1-10001", 20_000).is_err(),
            "single range exceeding 10_000 pages must be rejected"
        );
        assert!(
            parse_page_surgery_spec("1-6000, 1-4001", 10_000).is_err(),
            "cumulative output pages exceeding 10_000 must be rejected"
        );
    }

    #[test]
    fn atomic_write_bytes_replaces_target_without_stray_temp_files() {
        let dir = temp_test_dir("atomic_write");
        let target = dir.join("out.pdf");

        atomic_write_bytes(&target, b"first").expect("initial atomic write");
        assert_eq!(
            std::fs::read(&target).expect("read initial"),
            b"first",
            "initial payload matches"
        );

        atomic_write_bytes(&target, b"second").expect("overwrite atomic write");
        assert_eq!(
            std::fs::read(&target).expect("read overwritten"),
            b"second",
            "overwritten payload matches"
        );

        let entries: Vec<_> = std::fs::read_dir(&dir)
            .expect("list dir")
            .filter_map(Result::ok)
            .collect();
        assert_eq!(entries.len(), 1, "no leftover temporary files remain");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_page_range_list_with_all_and_deduplication() {
        let all = parse_page_range_list("all", 4).expect("all pages");
        assert_eq!(all, vec![0, 1, 2, 3]);

        let subset = parse_page_range_list("1-3, 5, 2", 6).expect("subset");
        assert_eq!(subset, vec![0, 1, 2, 4]);

        assert!(parse_page_range_list("", 4).is_err());
        assert!(parse_page_range_list("all", 0).is_err());
        assert!(parse_page_range_list("0-2", 4).is_err());
        assert!(parse_page_range_list("5", 4).is_err());
    }

    #[test]
    fn passcode_validation_ui_tracks_quick_and_strong_modes() {
        let partial = PasscodeValidationUi::evaluate("a1", ProtectionMode::QuickPermutation6);
        assert!(!partial.is_valid);
        assert!(!partial.has_invalid_chars);
        assert_eq!(partial.label, "Letters 1/3 · Digits 1/3");

        let invalid = PasscodeValidationUi::evaluate("a1!", ProtectionMode::QuickPermutation6);
        assert!(!invalid.is_valid);
        assert!(invalid.has_invalid_chars);

        let valid = PasscodeValidationUi::evaluate("9xK2m4", ProtectionMode::QuickPermutation6);
        assert!(valid.is_valid);
        assert!(!valid.has_invalid_chars);
        assert_eq!(valid.label, "Letters 3/3 · Digits 3/3");

        let short = PasscodeValidationUi::evaluate("short", ProtectionMode::StrongPassphrase);
        assert!(!short.is_valid);
        assert!(short.strength_ratio < 0.3);

        let strong = PasscodeValidationUi::evaluate(
            "KitePDF-Strong-2026!",
            ProtectionMode::StrongPassphrase,
        );
        assert!(strong.is_valid);
        assert!(strong.strength_ratio >= 0.6);

        let over =
            PasscodeValidationUi::evaluate(&"x".repeat(129), ProtectionMode::StrongPassphrase);
        assert!(!over.is_valid);
        assert!(over.has_invalid_chars);
    }

    #[test]
    fn protect_and_unlock_pdf_roundtrip_via_bridge() {
        let dir = temp_test_dir("protect_unlock");
        let plain_path = dir.join("plain.pdf");
        let locked_path = dir.join("locked.pdf");
        let plain_bytes = build_sample_pdf_bytes(2);
        std::fs::write(&plain_path, &plain_bytes).expect("write plain pdf");

        let mut sketch = SketchDocument::new();
        sketch.add_element(SketchElement {
            id: 1,
            page_index: 0,
            seed: 7,
            kind: SketchKind::Rectangle {
                bounds: PageRectPt {
                    left: 40.0,
                    top: 40.0,
                    right: 140.0,
                    bottom: 90.0,
                },
                corner_radius_pt: 2.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                stroke: Rgba8::new(10, 132, 255, 255),
                ..SketchStyle::default()
            },
        });

        let opts = EncryptOptions {
            user_passcode: Zeroizing::new(String::from("9xK2m4")),
            owner_passphrase: None,
            mode: ProtectionMode::QuickPermutation6,
            permissions: PdfPermissions::default(),
            encrypt_metadata: true,
        };
        let saved = protect_and_save_pdf(Some(&plain_path), None, &sketch, &locked_path, &opts)
            .expect("protect pdf");
        assert_eq!(saved, locked_path);

        let encrypted_bytes = std::fs::read(&locked_path).expect("read locked pdf");
        let info = inspect_encryption_status(&encrypted_bytes).expect("inspect header");
        assert!(info.is_encrypted);
        assert_eq!(info.version, Some(5));
        assert_eq!(info.revision, Some(6));
        assert_eq!(info.key_length_bits, Some(256));

        let engine = PdfEngine::new(PdfEngineConfig::default()).expect("init PdfEngine");
        let prompt = open_possibly_encrypted_pdf(&engine, &locked_path, None)
            .expect("detect encrypted document");
        assert!(matches!(prompt, OpenPdfOutcome::PasswordRequired { .. }));

        let wrong_pw = Zeroizing::new(String::from("9xK2m5"));
        let wrong_res = open_possibly_encrypted_pdf(&engine, &locked_path, Some(&wrong_pw));
        assert!(matches!(
            wrong_res,
            Err(UiError::Crypto(CryptoError::WrongPassword))
        ));

        let right_pw = Zeroizing::new(String::from("9xK2m4"));
        let unlocked = open_possibly_encrypted_pdf(&engine, &locked_path, Some(&right_pw))
            .expect("unlock with valid passcode");
        match unlocked {
            OpenPdfOutcome::Opened {
                doc_id,
                metadata,
                annotations,
                source_bytes,
                was_encrypted,
                ..
            } => {
                assert_eq!(metadata.page_count, 2);
                assert_eq!(annotations.elements.len(), 1);
                assert!(source_bytes.is_some());
                assert!(was_encrypted);
                let _ = engine.close_document(doc_id);
                let _ = Point2D { x: 0.0, y: 0.0 };
            }
            OpenPdfOutcome::PasswordRequired { .. } => {
                panic!("expected unlocked document, got password prompt");
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn annotated_plaintext_pdf_strips_kite_meta_on_display_open() {
        let dir = temp_test_dir("annotated_plain");
        let plain_bytes = build_sample_pdf_bytes(2);
        let mut sketch = SketchDocument::new();
        sketch.add_element(SketchElement {
            id: 1,
            page_index: 0,
            seed: 7,
            kind: SketchKind::Rectangle {
                bounds: PageRectPt {
                    left: 40.0,
                    top: 40.0,
                    right: 140.0,
                    bottom: 90.0,
                },
                corner_radius_pt: 2.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle {
                stroke: Rgba8::new(10, 132, 255, 255),
                ..SketchStyle::default()
            },
        });

        let annotated_plain_path = dir.join("annotated_plain.pdf");
        let annotated_plain_bytes =
            pdf_export::save_annotations_to_pdf_bytes(&plain_bytes, &sketch)
                .expect("embed sketch into plain pdf");
        std::fs::write(&annotated_plain_path, &annotated_plain_bytes)
            .expect("write annotated plain pdf");

        let engine = PdfEngine::new(PdfEngineConfig::default()).expect("init PdfEngine");
        let opened_plain = open_possibly_encrypted_pdf(&engine, &annotated_plain_path, None)
            .expect("open annotated plain pdf");
        let OpenPdfOutcome::Opened {
            doc_id,
            metadata,
            annotations,
            source_bytes,
            was_encrypted,
            ..
        } = opened_plain
        else {
            panic!("expected opened unencrypted document, got password prompt");
        };
        assert_eq!(metadata.page_count, 2);
        assert_eq!(annotations.elements.len(), 1);
        assert!(source_bytes.is_none());
        assert!(!was_encrypted);
        let _ = engine.close_document(doc_id);

        let (display_id, display_meta, display_pages, _outline) =
            open_pdf_display_in_engine(&engine, &annotated_plain_bytes, &sketch)
                .expect("open display pdf with stripped annotations");
        assert_eq!(display_meta.page_count, 2);
        assert_eq!(display_pages.len(), 2);
        let _ = engine.close_document(display_id);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_possibly_encrypted_pdf_surfaces_malformed_kite_meta_errors() {
        let dir = temp_test_dir("malformed_meta");
        let malformed_path = dir.join("malformed_kitemeta.pdf");

        let plain_bytes = build_sample_pdf_bytes(1);
        let mut doc = Document::load_mem(&plain_bytes).expect("load sample pdf");
        let first_page_id = *doc.get_pages().values().next().expect("at least one page");
        let bad_annot_id = doc.add_object(dictionary! {
            "Type" => "Annot",
            "Subtype" => "Ink",
            "Rect" => vec![0.into(), 0.into(), 10.into(), 10.into()],
            "KiteMeta" => Object::string_literal("{not valid json"),
        });
        {
            let page_dict = doc
                .get_object_mut(first_page_id)
                .and_then(Object::as_dict_mut)
                .expect("page dictionary");
            page_dict.set("Annots", vec![Object::from(bad_annot_id)]);
        }
        let mut malformed_bytes = Vec::new();
        doc.save_to(&mut malformed_bytes)
            .expect("save malformed pdf");
        std::fs::write(&malformed_path, &malformed_bytes).expect("write malformed pdf");

        let engine = PdfEngine::new(PdfEngineConfig::default()).expect("init PdfEngine");
        let res = open_possibly_encrypted_pdf(&engine, &malformed_path, None);
        assert!(matches!(res, Err(UiError::Sketch(_))));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
