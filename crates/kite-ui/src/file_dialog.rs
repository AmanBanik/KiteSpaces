//! Non-blocking native file dialog launcher and bounded background PDF loader.
//!
//! Ensures native OS open/save pickers and cloud-placeholder hydration (e.g.
//! OneDrive/Dropbox files-on-demand) never block the Slint UI event loop, while
//! protecting against stacked dialogs from rapid double-clicks.

use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tracing::warn;

use crate::dialogs::{pick_open_pdfs, pick_save_pdf, sanitize_dialog_filename};

/// Maximum PDF byte size (`256 MiB`) permitted for async file-dialog loading.
pub const MAX_ASYNC_PDF_BYTES: u64 = 256 * 1024 * 1024;

/// RAII lock guard that clears an active file-dialog flag when dropped.
#[derive(Debug)]
pub struct DialogLockGuard {
    flag: Arc<AtomicBool>,
}

impl Drop for DialogLockGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

/// Mutual-exclusion guard preventing duplicate open or save dialogs from stacking.
#[derive(Debug, Clone, Default)]
pub struct FileDialogGuard {
    open_active: Arc<AtomicBool>,
    save_active: Arc<AtomicBool>,
}

impl FileDialogGuard {
    /// Creates a new idle [`FileDialogGuard`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Attempts to acquire the open-dialog lock, returning `None` if already active.
    pub fn try_acquire_open_guard(&self) -> Option<DialogLockGuard> {
        try_acquire_flag(&self.open_active)
    }

    /// Returns `true` while an open-file dialog or its background read is active.
    pub fn is_open_active(&self) -> bool {
        self.open_active.load(Ordering::Acquire)
    }

    /// Attempts to acquire the save-dialog lock, returning `None` if already active.
    pub fn try_acquire_save_guard(&self) -> Option<DialogLockGuard> {
        try_acquire_flag(&self.save_active)
    }

    /// Returns `true` while a save-file dialog is active.
    pub fn is_save_active(&self) -> bool {
        self.save_active.load(Ordering::Acquire)
    }

    /// Spawns a background `kite-file-dialog` thread to show the native multi-PDF
    /// open picker, hydrate/read selected PDFs off the UI thread, and deliver
    /// [`LoadedPdfFile`] results on the Slint event loop.
    ///
    /// Returns `false` immediately if an open dialog is already active or if
    /// spawning the background thread fails.
    pub fn try_spawn_open_pdfs<F>(&self, on_done: F) -> bool
    where
        F: FnOnce(Vec<LoadedPdfFile>) + Send + 'static,
    {
        let Some(guard) = self.try_acquire_open_guard() else {
            return false;
        };

        let spawn_res = std::thread::Builder::new()
            .name(String::from("kite-file-dialog"))
            .spawn(move || {
                let active_guard = guard;
                let paths = pick_open_pdfs();
                let loaded = load_paths_blocking(&paths);
                drop(active_guard);

                if let Err(err) = slint::invoke_from_event_loop(move || {
                    on_done(loaded);
                }) {
                    warn!("failed to marshal open-dialog results to UI event loop: {err}");
                }
            });

        if let Err(err) = spawn_res {
            warn!("failed to spawn open-dialog background thread: {err}");
            return false;
        }
        true
    }

    /// Spawns a background `kite-file-dialog` thread to show the native save-PDF
    /// dialog pre-populated with a sanitized `default_name`, and delivers the
    /// chosen destination path on the Slint event loop.
    ///
    /// Returns `false` immediately if a save dialog is already active or if
    /// spawning the background thread fails.
    pub fn try_spawn_save_pdf<F>(&self, default_name: &str, on_done: F) -> bool
    where
        F: FnOnce(Option<PathBuf>) + Send + 'static,
    {
        let Some(guard) = self.try_acquire_save_guard() else {
            return false;
        };
        let sanitized_name = sanitize_dialog_filename(default_name, "document", "pdf");

        let spawn_res = std::thread::Builder::new()
            .name(String::from("kite-file-dialog"))
            .spawn(move || {
                let active_guard = guard;
                let chosen = pick_save_pdf(&sanitized_name);
                drop(active_guard);

                if let Err(err) = slint::invoke_from_event_loop(move || {
                    on_done(chosen);
                }) {
                    warn!("failed to marshal save-dialog result to UI event loop: {err}");
                }
            });

        if let Err(err) = spawn_res {
            warn!("failed to spawn save-dialog background thread: {err}");
            return false;
        }
        true
    }
}

/// Result of reading a single selected or dropped PDF path off the UI thread.
#[derive(Debug)]
pub struct LoadedPdfFile {
    /// Filesystem path that was requested for loading.
    pub path: PathBuf,
    /// Shared raw PDF bytes on success, or a human-readable error message.
    pub result: Result<Arc<[u8]>, String>,
}

/// Reads a PDF file from `path` into shared immutable bytes while enforcing the
/// [`MAX_ASYNC_PDF_BYTES`] (`256 MiB`) size limit.
///
/// # Errors
/// Returns a descriptive error string if `path` cannot be inspected, is not a
/// regular file, exceeds [`MAX_ASYNC_PDF_BYTES`], or fails to read.
pub fn read_pdf_bytes_bounded(path: &Path) -> Result<Arc<[u8]>, String> {
    let meta = std::fs::metadata(path)
        .map_err(|err| format!("Failed to inspect '{}': {err}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("'{}' is not a regular file", path.display()));
    }
    if meta.len() > MAX_ASYNC_PDF_BYTES {
        return Err(format!(
            "PDF '{}' ({} bytes) exceeds 256 MiB limit ({MAX_ASYNC_PDF_BYTES} bytes)",
            path.display(),
            meta.len()
        ));
    }

    let file = std::fs::File::open(path)
        .map_err(|err| format!("Failed to open '{}': {err}", path.display()))?;
    let initial_cap = usize::try_from(meta.len()).unwrap_or(0);
    let mut bytes = Vec::with_capacity(initial_cap);
    let mut limited = file.take(MAX_ASYNC_PDF_BYTES.saturating_add(1));
    limited
        .read_to_end(&mut bytes)
        .map_err(|err| format!("Failed to read '{}': {err}", path.display()))?;

    let read_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if read_len > MAX_ASYNC_PDF_BYTES {
        return Err(format!(
            "PDF '{}' exceeds 256 MiB limit ({MAX_ASYNC_PDF_BYTES} bytes)",
            path.display()
        ));
    }

    Ok(Arc::from(bytes))
}

/// Spawns a background reader thread for recent-file, drag-and-drop, or CLI
/// PDF paths, delivering [`LoadedPdfFile`] results on the Slint event loop.
pub fn spawn_load_paths<F>(paths: Vec<PathBuf>, on_done: F)
where
    F: FnOnce(Vec<LoadedPdfFile>) + Send + 'static,
{
    spawn_load_paths_with(paths, on_done, |loaded, cb| {
        if let Err(err) = slint::invoke_from_event_loop(move || cb(loaded)) {
            warn!("failed to marshal loaded PDF files to UI event loop: {err}");
        }
    });
}

fn try_acquire_flag(flag: &Arc<AtomicBool>) -> Option<DialogLockGuard> {
    if flag
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        Some(DialogLockGuard {
            flag: Arc::clone(flag),
        })
    } else {
        None
    }
}

fn load_paths_blocking(paths: &[PathBuf]) -> Vec<LoadedPdfFile> {
    paths
        .iter()
        .map(|path| LoadedPdfFile {
            path: path.clone(),
            result: read_pdf_bytes_bounded(path),
        })
        .collect()
}

fn spawn_load_paths_with<F, D>(paths: Vec<PathBuf>, on_done: F, dispatch: D)
where
    F: FnOnce(Vec<LoadedPdfFile>) + Send + 'static,
    D: FnOnce(Vec<LoadedPdfFile>, F) + Send + 'static,
{
    let spawn_res = std::thread::Builder::new()
        .name(String::from("kite-file-dialog"))
        .spawn(move || {
            let loaded = load_paths_blocking(&paths);
            dispatch(loaded, on_done);
        });

    if let Err(err) = spawn_res {
        warn!("failed to spawn background PDF loader thread: {err}");
    }
}

/// Validates that an external link URI uses a permitted scheme (`http`, `https`, or `mailto`)
/// and contains no control characters.
///
/// # Errors
/// Returns a static reason string if validation fails.
pub fn validate_external_uri(uri: &str) -> Result<&str, &'static str> {
    if uri.chars().any(|c| matches!(c, '\r' | '\n' | '\0')) {
        return Err("disallowed control character in URI");
    }
    let trimmed = uri.trim();
    let lower = trimmed.to_ascii_lowercase();
    if trimmed.is_empty()
        || !(lower.starts_with("http://")
            || lower.starts_with("https://")
            || lower.starts_with("mailto:"))
    {
        return Err("disallowed URI scheme");
    }
    Ok(trimmed)
}

/// Validates `uri` and launches the platform handler safely without shell interpolation.
///
/// # Errors
/// Returns an error string if the URI scheme is disallowed or spawning the OS handler fails.
pub fn sanitize_and_open_external_uri(uri: &str) -> Result<(), String> {
    let trimmed = validate_external_uri(uri).map_err(str::to_owned)?;
    #[cfg(target_os = "linux")]
    let spawn_res = std::process::Command::new("xdg-open").arg(trimmed).spawn();
    #[cfg(target_os = "macos")]
    let spawn_res = std::process::Command::new("open").arg(trimmed).spawn();
    #[cfg(target_os = "windows")]
    let spawn_res = std::process::Command::new("rundll32")
        .args(["url.dll,FileProtocolHandler", trimmed])
        .spawn();
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    let spawn_res: Result<std::process::Child, std::io::Error> = Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "unsupported OS",
    ));
    spawn_res.map(|_| ()).map_err(|e| e.to_string())
}

/// Parses dropped plain-text URI lists (`file://...` or plain paths) into [`PathBuf`] entries.
pub fn parse_dropped_pdf_paths(raw: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let path_str = if trimmed
            .get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case("file://"))
        {
            let rest = &trimmed[7..];
            let without_host = if rest
                .get(..10)
                .is_some_and(|h| h.eq_ignore_ascii_case("localhost/"))
            {
                &rest[9..]
            } else {
                rest
            };
            let decoded = decode_percent_utf8(without_host);
            let bytes = decoded.as_bytes();
            if bytes.len() >= 3
                && bytes[0] == b'/'
                && bytes[1].is_ascii_alphabetic()
                && bytes[2] == b':'
            {
                decoded[1..].to_owned()
            } else {
                decoded
            }
        } else {
            trimmed.to_owned()
        };
        if !path_str.is_empty() {
            out.push(PathBuf::from(path_str));
        }
    }
    out
}

fn decode_percent_utf8(input: &str) -> String {
    let raw = input.as_bytes();
    let mut bytes = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'%' && i + 2 < raw.len() {
            if let (Some(hi), Some(lo)) = (hex_val(raw[i + 1]), hex_val(raw[i + 2])) {
                bytes.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        bytes.push(raw[i]);
        i += 1;
    }
    String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

const fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use super::*;

    #[test]
    fn parses_dropped_pdf_uris_and_validates_external_uris() {
        let dropped = parse_dropped_pdf_paths(
            "file:///tmp/my%20notes%2B1.pdf\n# comment\nfile://localhost/tmp/second.pdf\n/tmp/plain.pdf",
        );
        assert_eq!(
            dropped,
            vec![
                PathBuf::from("/tmp/my notes+1.pdf"),
                PathBuf::from("/tmp/second.pdf"),
                PathBuf::from("/tmp/plain.pdf"),
            ]
        );

        assert!(validate_external_uri("javascript:alert(1)").is_err());
        assert!(validate_external_uri("https://example.com\n").is_err());
        assert_eq!(
            validate_external_uri("https://example.com/docs?page=2"),
            Ok("https://example.com/docs?page=2")
        );
    }

    fn unique_temp_path(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!(
            "kitepdf_file_dialog_{label}_{}_{nanos}.pdf",
            std::process::id()
        ))
    }

    #[test]
    fn file_dialog_guard_enforces_mutual_exclusion_and_raii_drop() {
        let guard = FileDialogGuard::new();
        assert!(!guard.is_open_active(), "open guard starts idle");
        assert!(!guard.is_save_active(), "save guard starts idle");

        let open_lock = guard.try_acquire_open_guard();
        assert!(open_lock.is_some(), "first open guard acquisition succeeds");
        assert!(guard.is_open_active(), "open guard reports active");
        assert!(
            guard.try_acquire_open_guard().is_none(),
            "second concurrent open acquisition is rejected"
        );

        // Save guard remains independent of open guard.
        let save_lock = guard.try_acquire_save_guard();
        assert!(save_lock.is_some(), "save guard acquisition succeeds");
        assert!(guard.is_save_active(), "save guard reports active");
        assert!(
            guard.try_acquire_save_guard().is_none(),
            "second concurrent save acquisition is rejected"
        );

        drop(open_lock);
        assert!(!guard.is_open_active(), "drop releases open guard");
        assert!(
            guard.try_acquire_open_guard().is_some(),
            "open guard can be re-acquired after drop"
        );
        assert!(
            !guard.is_open_active(),
            "temporary open guard drops immediately when not bound"
        );

        drop(save_lock);
        assert!(!guard.is_save_active(), "drop releases save guard");
    }

    #[test]
    fn read_pdf_bytes_bounded_handles_valid_missing_and_directory_paths() {
        let valid_path = unique_temp_path("valid");
        let payload = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n%%EOF";
        std::fs::write(&valid_path, payload).expect("write temp pdf");

        let read_res = read_pdf_bytes_bounded(&valid_path);
        let _ = std::fs::remove_file(&valid_path);
        let bytes = read_res.expect("valid temp file should load");
        assert_eq!(&*bytes, payload, "loaded bytes match temp file contents");

        let missing_path = unique_temp_path("missing");
        let missing_err = read_pdf_bytes_bounded(&missing_path)
            .expect_err("missing path must return descriptive error");
        assert!(
            missing_err.contains("Failed to inspect"),
            "missing file error describes metadata failure: {missing_err}"
        );

        let dir_err = read_pdf_bytes_bounded(&std::env::temp_dir())
            .expect_err("directory path must be rejected");
        assert!(
            dir_err.contains("not a regular file"),
            "directory error states regular-file requirement: {dir_err}"
        );
    }

    #[test]
    fn spawn_load_paths_reads_mixed_valid_and_missing_files_off_thread() {
        let valid_path = unique_temp_path("spawn_ok");
        let missing_path = unique_temp_path("spawn_missing");
        let payload = b"%PDF-1.4\n%async-load-test";
        std::fs::write(&valid_path, payload).expect("write valid temp file");

        let (tx, rx) = mpsc::channel();
        let (meta_tx, meta_rx) = mpsc::channel();
        let caller_thread_id = std::thread::current().id();

        spawn_load_paths_with(
            vec![valid_path.clone(), missing_path.clone()],
            move |loaded| {
                let _ = tx.send(loaded);
            },
            move |loaded, cb| {
                let worker_id = std::thread::current().id();
                let worker_name = std::thread::current().name().map(str::to_owned);
                let _ = meta_tx.send((worker_id, worker_name));
                cb(loaded);
            },
        );

        let (worker_id, worker_name) = meta_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("background loader must report worker thread metadata");
        let loaded = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("background loader must deliver results");
        let _ = std::fs::remove_file(&valid_path);

        assert_ne!(
            worker_id, caller_thread_id,
            "file loading must execute on a background thread"
        );
        assert_eq!(
            worker_name.as_deref(),
            Some("kite-file-dialog"),
            "worker thread uses expected name"
        );
        assert_eq!(loaded.len(), 2, "returns one entry per requested path");
        assert_eq!(loaded[0].path, valid_path);
        let ok_bytes = loaded[0]
            .result
            .as_ref()
            .expect("valid file succeeds in background loader");
        assert_eq!(&**ok_bytes, payload);

        assert_eq!(loaded[1].path, missing_path);
        assert!(
            loaded[1].result.is_err(),
            "missing file produces per-file error without failing batch"
        );
    }
}
