//! OS print-spool bridge for PDF documents on Linux (`lp`/`lpr`) and Windows.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use thiserror::Error;

/// Monotonic counter ensuring unique temporary PDF names across concurrent print calls.
static TEMP_PRINT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Errors returned when validating or spooling a [`PrintRequest`].
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum PrintError {
    /// Neither a filesystem path nor an in-memory PDF buffer was provided.
    #[error("no document path or PDF byte buffer provided for printing")]
    NoDocumentSource,

    /// Requested copy count was zero.
    #[error("print copy count must be at least 1")]
    InvalidCopies,

    /// Requested 1-based inclusive page range was zero or inverted.
    #[error("invalid 1-based page range {start}..={end}")]
    InvalidPageRange {
        /// First requested 1-based page number.
        start: u32,
        /// Last requested 1-based page number.
        end: u32,
    },

    /// OS print spooler rejected the job or was unavailable.
    #[error("print spooler failed: {0}")]
    SpoolFailed(String),

    /// Underlying filesystem or process I/O error.
    #[error("print I/O error: {0}")]
    Io(#[from] io::Error),
}

/// Parameters describing a PDF print job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrintRequest {
    /// Backing PDF file path on disk, if available.
    pub path: Option<PathBuf>,
    /// In-memory PDF bytes (used when no disk path is available).
    pub bytes: Option<Vec<u8>>,
    /// Optional 1-based inclusive page range `(start, end)`.
    pub page_range: Option<(u32, u32)>,
    /// Number of copies to print (must be `>= 1`).
    pub copies: u16,
    /// Whether to scale pages to fit the target paper margins.
    pub scale_to_fit: bool,
    /// Whether flattened annotations should be included when printing.
    pub include_annotations: bool,
}

/// Validates a [`PrintRequest`] before invoking any OS print spooler.
///
/// # Errors
/// Returns:
/// - [`PrintError::NoDocumentSource`] if both `path` and non-empty `bytes` are absent.
/// - [`PrintError::InvalidCopies`] if `copies == 0`.
/// - [`PrintError::InvalidPageRange`] if `page_range` has `start == 0`, `end == 0`, or `start > end`.
pub fn validate_print_request(req: &PrintRequest) -> Result<(), PrintError> {
    let has_bytes = req.bytes.as_ref().is_some_and(|b| !b.is_empty());
    if req.path.is_none() && !has_bytes {
        return Err(PrintError::NoDocumentSource);
    }
    if req.copies == 0 {
        return Err(PrintError::InvalidCopies);
    }
    if let Some((start, end)) = req.page_range {
        if start == 0 || end == 0 || start > end {
            return Err(PrintError::InvalidPageRange { start, end });
        }
    }
    Ok(())
}

/// Builds CUPS `lp` CLI arguments for a validated [`PrintRequest`] and `target_path`.
///
/// Uses `-n <copies>`, `-P <start>-<end>` when `page_range` is set, `-o fit-to-page` when
/// `scale_to_fit` is enabled, and appends `"--"` followed by `target_path` so dash-prefixed
/// filenames cannot be parsed as options.
///
/// # Errors
/// Returns any validation error from [`validate_print_request`].
pub fn build_linux_lp_args(
    req: &PrintRequest,
    target_path: &Path,
) -> Result<Vec<String>, PrintError> {
    validate_print_request(req)?;

    let mut args = vec!["-n".to_owned(), req.copies.to_string()];
    if let Some((start, end)) = req.page_range {
        args.push("-P".to_owned());
        args.push(format!("{start}-{end}"));
    }
    if req.scale_to_fit {
        args.push("-o".to_owned());
        args.push("fit-to-page".to_owned());
    }
    args.push("--".to_owned());
    args.push(target_path.to_string_lossy().into_owned());
    Ok(args)
}

/// Validates and dispatches `req` to the host operating system's print spooler.
///
/// Writes a temporary PDF file when `bytes` is provided without `path` and cleans it up
/// once the print command returns.
///
/// # Errors
/// Returns validation errors from [`validate_print_request`], [`PrintError::Io`] if writing
/// a temporary PDF fails, or [`PrintError::SpoolFailed`] if the OS print spooler fails.
pub fn print_document(req: &PrintRequest) -> Result<(), PrintError> {
    validate_print_request(req)?;

    let mut temp_guard: Option<TempPrintFile> = None;
    let target_path: PathBuf = if let Some(ref path) = req.path {
        path.clone()
    } else if let Some(ref bytes) = req.bytes {
        let temp = TempPrintFile::create(bytes)?;
        let path = temp.path().to_path_buf();
        temp_guard = Some(temp);
        path
    } else {
        return Err(PrintError::NoDocumentSource);
    };

    spool_to_os(req, &target_path, temp_guard)
}

struct TempPrintFile(PathBuf);

impl TempPrintFile {
    fn create(bytes: &[u8]) -> io::Result<Self> {
        const MAX_TEMP_ATTEMPTS: usize = 16;

        let dir = std::env::temp_dir();
        let pid = std::process::id();

        for _ in 0..MAX_TEMP_ATTEMPTS {
            let seq = TEMP_PRINT_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let path = dir.join(format!("kitepdf_print_{pid}_{seq}_{nanos}.pdf"));

            let mut opts = fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }

            match opts.open(&path) {
                Ok(mut file) => {
                    let write_res = file.write_all(bytes).and_then(|()| file.flush());
                    drop(file);
                    if let Err(err) = write_res {
                        let _ = fs::remove_file(&path);
                        return Err(err);
                    }
                    return Ok(Self(path));
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
                Err(err) => return Err(err),
            }
        }

        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "unable to create unique temporary print file after 16 attempts",
        ))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempPrintFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[cfg(not(target_os = "windows"))]
fn spool_to_os(
    req: &PrintRequest,
    target_path: &Path,
    _temp_guard: Option<TempPrintFile>,
) -> Result<(), PrintError> {
    use std::process::Command;

    let lp_args = build_linux_lp_args(req, target_path)?;
    match Command::new("lp").args(&lp_args).output() {
        Ok(output) if output.status.success() => return Ok(()),
        Ok(output) => {
            let lp_err = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            let lpr_args = build_linux_lpr_args(req, target_path);
            if let Ok(lpr_out) = Command::new("lpr").args(&lpr_args).output() {
                if lpr_out.status.success() {
                    return Ok(());
                }
                let lpr_err_msg = String::from_utf8_lossy(&lpr_out.stderr).trim().to_owned();
                return Err(PrintError::SpoolFailed(format!(
                    "lp failed ({lp_err}); lpr failed ({lpr_err_msg})"
                )));
            }
            return Err(PrintError::SpoolFailed(format!("lp failed: {lp_err}")));
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(PrintError::Io(err)),
    }

    let lpr_args = build_linux_lpr_args(req, target_path);
    match Command::new("lpr").args(&lpr_args).output() {
        Ok(output) if output.status.success() => Ok(()),
        Ok(output) => {
            let lpr_err = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            Err(PrintError::SpoolFailed(format!("lpr failed: {lpr_err}")))
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Err(PrintError::SpoolFailed(
            "neither `lp` nor `lpr` print spooler was found on PATH".to_owned(),
        )),
        Err(err) => Err(PrintError::Io(err)),
    }
}

#[cfg(not(target_os = "windows"))]
fn build_linux_lpr_args(req: &PrintRequest, target_path: &Path) -> Vec<String> {
    let mut args = vec!["-#".to_owned(), req.copies.to_string()];
    if req.scale_to_fit {
        args.push("-o".to_owned());
        args.push("fit-to-page".to_owned());
    }
    args.push("--".to_owned());
    args.push(target_path.to_string_lossy().into_owned());
    args
}

#[cfg(target_os = "windows")]
fn windows_powershell_path() -> PathBuf {
    let root = std::env::var_os("SystemRoot")
        .filter(|val| !val.is_empty())
        .map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
    root.join("System32")
        .join("WindowsPowerShell")
        .join("v1.0")
        .join("powershell.exe")
}

#[cfg(any(target_os = "windows", test))]
#[derive(Debug, Clone, Copy)]
enum PrintWaitMode {
    FireAndForget,
    WaitForTempCleanup,
}

/// Returns the PowerShell `Start-Process` command used on Windows.
///
/// Only waits off-thread when a temporary PDF must stay on disk until the viewer exits.
#[cfg(any(target_os = "windows", test))]
fn windows_print_ps_command(mode: PrintWaitMode) -> &'static str {
    match mode {
        PrintWaitMode::WaitForTempCleanup => {
            "Start-Process -FilePath $env:KITEPDF_PRINT_PATH -Verb Print -Wait"
        }
        PrintWaitMode::FireAndForget => {
            "Start-Process -FilePath $env:KITEPDF_PRINT_PATH -Verb Print"
        }
    }
}

#[cfg(target_os = "windows")]
fn spool_to_os(
    _req: &PrintRequest,
    target_path: &Path,
    temp_guard: Option<TempPrintFile>,
) -> Result<(), PrintError> {
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let powershell = windows_powershell_path();
    let mode = if temp_guard.is_some() {
        PrintWaitMode::WaitForTempCleanup
    } else {
        PrintWaitMode::FireAndForget
    };
    let ps_cmd = windows_print_ps_command(mode);
    let owned_path = target_path.to_path_buf();
    std::thread::Builder::new()
        .name("kite-win-print".to_owned())
        .spawn(move || {
            let _keep_temp = temp_guard;
            let _ = Command::new(&powershell)
                .creation_flags(CREATE_NO_WINDOW)
                .args(["-NoProfile", "-NonInteractive", "-Command", ps_cmd])
                .env("KITEPDF_PRINT_PATH", owned_path)
                .status();
        })
        .map_err(|err| {
            PrintError::SpoolFailed(format!("failed to spawn Windows print worker: {err}"))
        })?;
    Ok(())
}

/// Parses a 1-based print dialog page range (`"all"` mode `!= 1` returns `Ok(None)`).
///
/// # Errors
/// Returns [`PrintError::InvalidPageRange`] when the range is empty, malformed, or out of bounds.
pub fn parse_print_page_range(
    mode: i32,
    range_text: &str,
    page_count: u32,
) -> Result<Option<(u32, u32)>, PrintError> {
    if mode != 1 {
        return Ok(None);
    }
    let trimmed = range_text.trim();
    if trimmed.is_empty() {
        return Err(PrintError::InvalidPageRange { start: 0, end: 0 });
    }
    let (start_str, end_str) = match trimmed.split_once('-') {
        Some((s, e)) => (s.trim(), e.trim()),
        None => (trimmed, trimmed),
    };
    let start: u32 = start_str
        .parse()
        .map_err(|_| PrintError::InvalidPageRange { start: 0, end: 0 })?;
    let end: u32 = end_str
        .parse()
        .map_err(|_| PrintError::InvalidPageRange { start, end: 0 })?;
    if start == 0 || end == 0 || start > end || end > page_count.max(1) {
        return Err(PrintError::InvalidPageRange { start, end });
    }
    Ok(Some((start, end)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_request() -> PrintRequest {
        PrintRequest {
            path: Some(PathBuf::from("/tmp/sample.pdf")),
            bytes: None,
            page_range: Some((2, 5)),
            copies: 3,
            scale_to_fit: true,
            include_annotations: true,
        }
    }

    #[test]
    fn validates_request_invariants() {
        assert!(validate_print_request(&valid_request()).is_ok());

        let mut no_source = valid_request();
        no_source.path = None;
        no_source.bytes = Some(Vec::new());
        assert!(matches!(
            validate_print_request(&no_source),
            Err(PrintError::NoDocumentSource)
        ));

        let mut zero_copies = valid_request();
        zero_copies.copies = 0;
        assert!(matches!(
            validate_print_request(&zero_copies),
            Err(PrintError::InvalidCopies)
        ));

        let mut bad_range = valid_request();
        bad_range.page_range = Some((5, 2));
        assert!(matches!(
            validate_print_request(&bad_range),
            Err(PrintError::InvalidPageRange { start: 5, end: 2 })
        ));

        let mut zero_page = valid_request();
        zero_page.page_range = Some((0, 3));
        assert!(matches!(
            validate_print_request(&zero_page),
            Err(PrintError::InvalidPageRange { start: 0, end: 3 })
        ));
    }

    #[test]
    fn builds_linux_lp_arguments() {
        let req = valid_request();
        let args = build_linux_lp_args(&req, Path::new("/tmp/doc.pdf")).expect("valid args");
        assert_eq!(
            args,
            vec![
                "-n",
                "3",
                "-P",
                "2-5",
                "-o",
                "fit-to-page",
                "--",
                "/tmp/doc.pdf",
            ]
        );

        let minimal = PrintRequest {
            path: None,
            bytes: Some(vec![b'%', b'P', b'D', b'F']),
            page_range: None,
            copies: 1,
            scale_to_fit: false,
            include_annotations: false,
        };
        let min_args =
            build_linux_lp_args(&minimal, Path::new("-dash-prefixed.pdf")).expect("minimal args");
        assert_eq!(min_args, vec!["-n", "1", "--", "-dash-prefixed.pdf"]);
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn builds_linux_lpr_arguments_with_end_of_options_marker() {
        let req = valid_request();
        let args = build_linux_lpr_args(&req, Path::new("-dash.pdf"));
        assert_eq!(
            args,
            vec!["-#", "3", "-o", "fit-to-page", "--", "-dash.pdf"]
        );

        let minimal = PrintRequest {
            path: Some(PathBuf::from("/tmp/plain.pdf")),
            bytes: None,
            page_range: None,
            copies: 2,
            scale_to_fit: false,
            include_annotations: false,
        };
        assert_eq!(
            build_linux_lpr_args(&minimal, Path::new("/tmp/plain.pdf")),
            vec!["-#", "2", "--", "/tmp/plain.pdf"]
        );
    }

    #[cfg(unix)]
    #[test]
    fn temp_print_file_uses_private_mode_and_cleans_up_on_drop() {
        use std::os::unix::fs::PermissionsExt;

        let payload = b"%PDF-1.5\n%test\n";
        let temp_path = {
            let temp = TempPrintFile::create(payload).expect("create temp print file");
            let path = temp.path().to_path_buf();
            assert!(path.exists());

            let meta = fs::metadata(&path).expect("stat temp print file");
            assert_eq!(meta.permissions().mode() & 0o777, 0o600);
            assert_eq!(fs::read(&path).expect("read temp print file"), payload);
            path
        };

        assert!(!temp_path.exists());
    }

    #[test]
    fn windows_print_command_uses_filepath_and_only_waits_for_temp_files() {
        assert_eq!(
            windows_print_ps_command(PrintWaitMode::FireAndForget),
            "Start-Process -FilePath $env:KITEPDF_PRINT_PATH -Verb Print"
        );
        assert_eq!(
            windows_print_ps_command(PrintWaitMode::WaitForTempCleanup),
            "Start-Process -FilePath $env:KITEPDF_PRINT_PATH -Verb Print -Wait"
        );
    }
}
