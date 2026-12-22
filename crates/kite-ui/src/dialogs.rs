//! Native OS file dialogs for opening and saving PDF documents via `rfd`.

use std::path::PathBuf;

use rfd::FileDialog;

/// Maximum character length allowed for a sanitized dialog filename stem.
const MAX_DIALOG_STEM_CHARS: usize = 96;

/// Returns a user-facing basename label for `path`, falling back to its full display string.
pub fn path_display_label(path: &std::path::Path) -> String {
    path.file_name()
        .and_then(|n| n.to_str())
        .map_or_else(|| path.display().to_string(), ToOwned::to_owned)
}

/// Opens a native multi-file picker filtered to PDF documents (`*.pdf`).
///
/// Returns an empty vector if the user cancels the dialog.
pub fn pick_open_pdfs() -> Vec<PathBuf> {
    FileDialog::new()
        .set_title("Open PDF Document(s)")
        .add_filter("PDF Documents", &["pdf"])
        .pick_files()
        .unwrap_or_default()
}

/// Opens a native save-file dialog pre-populated with `default_name` and filtered to `*.pdf`.
///
/// Returns `None` if the user cancels the dialog.
pub fn pick_save_pdf(default_name: &str) -> Option<PathBuf> {
    let file_name = sanitize_dialog_filename(default_name, "document", "pdf");
    FileDialog::new()
        .set_title("Save PDF Document")
        .add_filter("PDF Document", &["pdf"])
        .set_file_name(file_name)
        .save_file()
}

/// Sanitizes an untrusted filename or document title into a safe single-component filename
/// ending with `.{required_ext}` for native save dialogs.
pub fn sanitize_dialog_filename(raw: &str, fallback_stem: &str, required_ext: &str) -> String {
    let ext = required_ext.trim().trim_start_matches('.');
    let stem = sanitize_stem(raw, ext);
    let final_stem = if stem.is_empty() {
        let fb = sanitize_stem(fallback_stem, ext);
        if fb.is_empty() {
            String::from("document")
        } else {
            fb
        }
    } else {
        stem
    };

    if ext.is_empty() {
        final_stem
    } else {
        format!("{final_stem}.{ext}")
    }
}

fn sanitize_stem(raw: &str, ext: &str) -> String {
    let no_ctrl: String = raw.chars().filter(|&c| !c.is_control()).collect();
    let basename = no_ctrl.rsplit(['/', '\\']).next().unwrap_or("").trim();

    let mut collapsed = basename.to_owned();
    while collapsed.contains("..") {
        collapsed = collapsed.replace("..", "");
    }

    let without_ext = if ext.is_empty() {
        collapsed.as_str()
    } else {
        let suffix = format!(".{ext}");
        let lower_len = collapsed.len();
        let suffix_len = suffix.len();
        if lower_len >= suffix_len
            && collapsed
                .get(lower_len - suffix_len..)
                .is_some_and(|tail| tail.eq_ignore_ascii_case(&suffix))
        {
            &collapsed[..lower_len - suffix_len]
        } else {
            collapsed.as_str()
        }
    };

    let stripped = without_ext.trim_matches(|c: char| c == '.' || c.is_whitespace());
    let replaced: String = stripped
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, ' ' | '-' | '_' | '.' | '(' | ')') {
                c
            } else {
                '_'
            }
        })
        .collect();

    let trimmed = replaced.trim_matches(|c: char| c == '.' || c.is_whitespace());
    let truncated: String = trimmed.chars().take(MAX_DIALOG_STEM_CHARS).collect();
    truncated
        .trim_matches(|c: char| c == '.' || c.is_whitespace())
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_normal_and_empty_dialog_filenames() {
        assert_eq!(
            sanitize_dialog_filename("notes.pdf", "document", "pdf"),
            "notes.pdf",
            "preserves clean .pdf filename"
        );
        assert_eq!(
            sanitize_dialog_filename("notes.PDF", "document", "pdf"),
            "notes.pdf",
            "normalizes uppercase .PDF suffix without duplicating extension"
        );
        assert_eq!(
            sanitize_dialog_filename("lecture_01", "document", "pdf"),
            "lecture_01.pdf",
            "appends required extension when missing"
        );
        assert_eq!(
            sanitize_dialog_filename("   ", "document", "pdf"),
            "document.pdf",
            "falls back when input is whitespace"
        );
        assert_eq!(
            sanitize_dialog_filename("", "slides", "pptx"),
            "slides.pptx",
            "falls back when input is empty"
        );
    }

    #[test]
    fn strips_traversal_control_chars_and_truncates_long_stems() {
        assert_eq!(
            sanitize_dialog_filename("../../evil\n.pdf", "document", "pdf"),
            "evil.pdf",
            "strips Unix traversal and newline control character"
        );
        assert_eq!(
            sanitize_dialog_filename("..\\..\\secret\\payload\0.pptx", "slides", "pptx"),
            "payload.pptx",
            "strips Windows traversal and NUL byte"
        );
        assert_eq!(
            sanitize_dialog_filename("..", "document", "pdf"),
            "document.pdf",
            "dot-dot alone falls back safely"
        );
        assert_eq!(
            sanitize_dialog_filename(".hidden.pdf", "document", "pdf"),
            "hidden.pdf",
            "strips leading dot"
        );
        assert_eq!(
            sanitize_dialog_filename("my:bad*file?.pdf", "document", "pdf"),
            "my_bad_file_.pdf",
            "replaces unsafe filesystem characters"
        );

        let long_name = format!("{}.pdf", "a".repeat(150));
        let sanitized = sanitize_dialog_filename(&long_name, "document", "pdf");
        assert_eq!(
            sanitized,
            format!("{}.pdf", "a".repeat(MAX_DIALOG_STEM_CHARS)),
            "truncates stem to 96 chars before appending extension"
        );
    }
}
