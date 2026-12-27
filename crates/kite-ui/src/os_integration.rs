//! CLI argument parser and user-scoped OS default-PDF-viewer registration
//! for Linux (XDG `.desktop` + `xdg-mime`) and Windows (`HKCU\Software\Classes`).

#[cfg(target_os = "linux")]
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use clap::{Parser, ValueEnum};
use kite_core_types::RenderPreset;
use thiserror::Error;

/// Command-line options accepted by the `kitespaces` desktop binary.
#[derive(Debug, Clone, Parser)]
#[command(
    name = "kitespaces",
    about = "KiteSpaces — Lightweight iGPU PDF Reader & Sketch Studio"
)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "CLI flags map 1:1 to clap boolean options"
)]
pub struct CliArgs {
    /// PDF file paths to open immediately on startup.
    pub files: Vec<PathBuf>,

    /// Default document rendering optimization preset.
    #[arg(long, value_enum, default_value_t = CliPreset::Typed)]
    pub preset: CliPreset,

    /// Register `KitePDF` as the current user's default PDF viewer without admin rights.
    #[arg(long)]
    pub register_default_viewer: bool,

    /// Remove `KitePDF`'s user-scoped default PDF viewer registration.
    #[arg(long)]
    pub unregister_default_viewer: bool,

    /// Print selected `LowPower` WGPU adapter info and exit.
    #[arg(long)]
    pub print_adapter_info: bool,

    /// Perform headless startup validation and exit.
    #[arg(long)]
    pub headless_check: bool,

    /// Launch the v1.00 Setup & Appearance preview dialog on startup.
    #[arg(long)]
    pub setup: bool,

    /// Print startup milestone timings in milliseconds to stderr (and log file on Windows).
    #[arg(long)]
    pub diag_startup: bool,

    /// Write startup milestone timings to the specified log file path.
    #[arg(long, value_name = "PATH")]
    pub diag_log: Option<PathBuf>,
}

/// CLI-facing rendering preset selector mapped to [`RenderPreset`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliPreset {
    /// Crisp subpixel/grayscale text hinting for LaTeX and academic papers.
    Typed,
    /// High-quality image resampling for presentation slides.
    Presentation,
    /// Balanced base rasterization for scanned notes.
    Scanned,
}

impl From<CliPreset> for RenderPreset {
    fn from(value: CliPreset) -> Self {
        match value {
            CliPreset::Typed => Self::TypedAcademic,
            CliPreset::Presentation => Self::PresentationGraphics,
            CliPreset::Scanned => Self::ScannedNotes,
        }
    }
}

/// Errors produced when registering or unregistering OS default-viewer integration.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum OsIntegrationError {
    /// Could not resolve `XDG_DATA_HOME` or `HOME` for user-scoped installation.
    #[error("could not determine user home or XDG data directory")]
    MissingHomeDirectory,

    /// Supplied executable path was empty or could not be represented cleanly.
    #[error("executable path is empty or invalid")]
    InvalidExecutablePath,

    /// Operation is unsupported on the current operating system.
    #[error("OS integration action is unsupported on this platform")]
    UnsupportedPlatform,

    /// External OS registration tool exited with a failure status.
    #[error("OS registration command failed: {0}")]
    CommandFailed(String),

    /// Filesystem or process I/O error.
    #[error("OS integration I/O error: {0}")]
    Io(#[from] io::Error),
}

/// Validates that an executable path is non-empty and free of newline or NUL injection bytes.
fn validate_exec_path(exec_path: &Path) -> Result<(), OsIntegrationError> {
    if exec_path.as_os_str().is_empty() {
        return Err(OsIntegrationError::InvalidExecutablePath);
    }
    if exec_path
        .as_os_str()
        .as_encoded_bytes()
        .iter()
        .any(|&b| matches!(b, b'\r' | b'\n' | 0))
    {
        return Err(OsIntegrationError::InvalidExecutablePath);
    }
    Ok(())
}

/// Formats a valid XDG `.desktop` entry registering `KitePDF` for `application/pdf`.
pub fn build_linux_desktop_entry(exec_path: &Path) -> String {
    let sanitized: String = exec_path
        .to_string_lossy()
        .chars()
        .filter(|&c| !matches!(c, '\r' | '\n' | '\0') && !c.is_control())
        .collect();
    let needs_quotes = sanitized.chars().any(char::is_whitespace)
        || sanitized.contains('"')
        || sanitized.contains('\\')
        || sanitized.contains('$')
        || sanitized.contains('`');
    let escaped_common = sanitized
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('`', "\\`")
        .replace('$', "$$")
        .replace('%', "%%");
    let exec_field = if needs_quotes {
        format!("\"{escaped_common}\"")
    } else {
        escaped_common
    };

    format!(
        "[Desktop Entry]\n\
         Version=1.0\n\
         Type=Application\n\
         Name=KiteSpaces\n\
         Comment=Lightweight iGPU PDF Reader & Sketch Studio\n\
         Exec={exec_field} %F\n\
         Icon=kitespaces\n\
         Terminal=false\n\
         NoDisplay=false\n\
         Categories=Office;Viewer;\n\
         MimeType=application/pdf;\n\
         StartupNotify=true\n\
         StartupWMClass=kitespaces\n"
    )
}

/// Installs a user-scoped XDG `.desktop` entry for `KitePDF` and sets it as default for
/// `application/pdf` when `xdg-mime` is available.
///
/// # Errors
/// Returns [`OsIntegrationError::UnsupportedPlatform`] on non-Linux targets,
/// [`OsIntegrationError::InvalidExecutablePath`] if `exec_path` is empty or contains `\r`, `\n`, or `\0`,
/// [`OsIntegrationError::MissingHomeDirectory`] if `XDG_DATA_HOME`/`HOME` is unset,
/// or [`OsIntegrationError::Io`] on filesystem write failure.
pub fn install_linux_default_viewer(exec_path: &Path) -> Result<PathBuf, OsIntegrationError> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = exec_path;
        Err(OsIntegrationError::UnsupportedPlatform)
    }

    #[cfg(target_os = "linux")]
    {
        validate_exec_path(exec_path)?;
        let data_home = linux_xdg_data_home()?;
        let desktop_path = install_linux_desktop_entry_in(&data_home, exec_path)?;
        best_effort_linux_mime_sync(&desktop_path);
        Ok(desktop_path)
    }
}

/// Removes the user-scoped XDG `.desktop` entry installed by [`install_linux_default_viewer`].
///
/// # Errors
/// Returns [`OsIntegrationError::UnsupportedPlatform`] on non-Linux targets,
/// [`OsIntegrationError::MissingHomeDirectory`] if `XDG_DATA_HOME`/`HOME` is unset,
/// or [`OsIntegrationError::Io`] if removing an existing `.desktop` file fails.
pub fn uninstall_linux_default_viewer() -> Result<(), OsIntegrationError> {
    #[cfg(not(target_os = "linux"))]
    {
        Err(OsIntegrationError::UnsupportedPlatform)
    }

    #[cfg(target_os = "linux")]
    {
        let data_home = linux_xdg_data_home()?;
        uninstall_linux_desktop_entry_in(&data_home)?;
        Ok(())
    }
}

/// Builds user-scoped Windows registry `(key_path, value_name, value_data)` entries under
/// `HKCU\Software` requiring zero administrator elevation.
///
/// Includes the `KiteSpaces.PDF` `ProgID` (matching the per-machine MSI registration),
/// `Applications\kitespaces.exe\FriendlyAppName`, and `Capabilities` / `RegisteredApplications`
/// so Windows 11 Settings -> Default apps displays and searches **`KiteSpaces`** properly.
pub fn build_windows_progid_entries(exec_path: &Path) -> Vec<(String, String, String)> {
    let exec_str: String = exec_path
        .to_string_lossy()
        .chars()
        .filter(|&c| !matches!(c, '\r' | '\n' | '\0') && !c.is_control())
        .collect();
    let app_name = exec_str
        .rsplit(['\\', '/'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("kitespaces.exe");
    let app_key = format!(r"HKCU\Software\Classes\Applications\{app_name}");
    vec![
        (
            r"HKCU\Software\Classes\KiteSpaces.PDF".to_owned(),
            String::new(),
            "KiteSpaces Document".to_owned(),
        ),
        (
            r"HKCU\Software\Classes\KiteSpaces.PDF".to_owned(),
            "FriendlyTypeName".to_owned(),
            "KiteSpaces Document".to_owned(),
        ),
        (
            r"HKCU\Software\Classes\KiteSpaces.PDF\DefaultIcon".to_owned(),
            String::new(),
            format!("\"{exec_str}\",0"),
        ),
        (
            r"HKCU\Software\Classes\KiteSpaces.PDF\shell\open\command".to_owned(),
            String::new(),
            format!("\"{exec_str}\" \"%1\""),
        ),
        (
            r"HKCU\Software\Classes\.pdf\OpenWithProgids".to_owned(),
            "KiteSpaces.PDF".to_owned(),
            String::new(),
        ),
        (
            app_key.clone(),
            "FriendlyAppName".to_owned(),
            "KiteSpaces".to_owned(),
        ),
        (
            format!(r"{app_key}\DefaultIcon"),
            String::new(),
            format!("\"{exec_str}\",0"),
        ),
        (
            format!(r"{app_key}\shell\open\command"),
            String::new(),
            format!("\"{exec_str}\" \"%1\""),
        ),
        (
            format!(r"{app_key}\SupportedTypes"),
            ".pdf".to_owned(),
            String::new(),
        ),
        (
            r"HKCU\Software\KiteSpaces\Capabilities".to_owned(),
            "ApplicationName".to_owned(),
            "KiteSpaces".to_owned(),
        ),
        (
            r"HKCU\Software\KiteSpaces\Capabilities".to_owned(),
            "ApplicationDescription".to_owned(),
            "Lightweight iGPU PDF Reader & Sketch Studio".to_owned(),
        ),
        (
            r"HKCU\Software\KiteSpaces\Capabilities".to_owned(),
            "ApplicationIcon".to_owned(),
            format!("\"{exec_str}\",0"),
        ),
        (
            r"HKCU\Software\KiteSpaces\Capabilities\FileAssociations".to_owned(),
            ".pdf".to_owned(),
            "KiteSpaces.PDF".to_owned(),
        ),
        (
            r"HKCU\Software\RegisteredApplications".to_owned(),
            "KiteSpaces".to_owned(),
            r"Software\KiteSpaces\Capabilities".to_owned(),
        ),
    ]
}

/// Parses the string value payload from `reg.exe query <key> (/v <name> | /ve)` stdout.
pub fn parse_reg_query_value_output(stdout: &str) -> Option<String> {
    for line in stdout.lines() {
        let trimmed = line.trim();
        for reg_type in ["REG_SZ", "REG_EXPAND_SZ"] {
            if let Some(idx) = trimmed.find(reg_type) {
                let after = trimmed.get(idx + reg_type.len()..)?.trim();
                return Some(after.to_owned());
            }
        }
    }
    None
}

/// Checks whether a Windows `shell\open\command` registry string resolves to `exec_path`
/// (case-insensitive, normalizing `/` and `\`, ignoring surrounding quotes and trailing args).
pub fn hklm_command_matches_exec(command_value: &str, exec_path: &Path) -> bool {
    let trimmed = command_value.trim();
    let candidate = if let Some(rest) = trimmed.strip_prefix('"') {
        let Some(end) = rest.find('"') else {
            return false;
        };
        rest.get(..end).unwrap_or_default()
    } else {
        trimmed.split_whitespace().next().unwrap_or_default()
    };
    if candidate.is_empty() {
        return false;
    }
    let norm_cand = candidate.replace('/', "\\").to_ascii_lowercase();
    let norm_exec = exec_path
        .to_string_lossy()
        .trim()
        .replace('/', "\\")
        .to_ascii_lowercase();
    !norm_exec.is_empty() && norm_cand == norm_exec
}

/// Registers `KiteSpaces`'s `ProgID` and Default Apps capabilities under `HKCU\Software`
/// using `reg.exe` without elevation.
///
/// When machine-wide `HKLM` registration (installed by the MSI) already points to the running
/// executable, skips writing duplicate `HKCU` keys and cleans up any stale `HKCU` duplicates
/// left by earlier builds so Windows 11 Settings -> Default apps displays a single **`KiteSpaces`**
/// entry.
///
/// # Errors
/// Returns [`OsIntegrationError::UnsupportedPlatform`] on non-Windows platforms,
/// [`OsIntegrationError::InvalidExecutablePath`] if `exec_path` is empty or contains `\r`, `\n`, or `\0`,
/// [`OsIntegrationError::CommandFailed`] if `reg.exe` returns a non-zero exit code,
/// or [`OsIntegrationError::Io`] if invoking `reg.exe` fails.
pub fn install_windows_default_viewer(exec_path: &Path) -> Result<(), OsIntegrationError> {
    #[cfg(not(target_os = "windows"))]
    {
        let _ = exec_path;
        Err(OsIntegrationError::UnsupportedPlatform)
    }

    #[cfg(target_os = "windows")]
    {
        validate_exec_path(exec_path)?;
        if is_hklm_registered_for_exec(exec_path) {
            // MSI already registered this exact binary under HKLM; drop any stale HKCU duplicates.
            cleanup_hkcu_default_viewer_entries_best_effort();
            notify_windows_assoc_changed();
            return Ok(());
        }
        // Best-effort cleanup of legacy KitePDF.Document HKCU registration from earlier builds.
        let _ = run_windows_reg_delete(&[
            "delete",
            r"HKCU\Software\Classes\.pdf\OpenWithProgids",
            "/v",
            "KitePDF.Document",
            "/f",
        ]);
        let _ =
            run_windows_reg_delete(&["delete", r"HKCU\Software\Classes\KitePDF.Document", "/f"]);
        for (key_path, value_name, value_data) in build_windows_progid_entries(exec_path) {
            run_windows_reg_add(&key_path, &value_name, &value_data)?;
        }
        notify_windows_assoc_changed();
        Ok(())
    }
}

/// Removes `KiteSpaces`'s `ProgID` and Default Apps registration under `HKCU\Software`
/// using `reg.exe` (including legacy `KitePDF.Document` keys if present).
///
/// # Errors
/// Returns [`OsIntegrationError::UnsupportedPlatform`] on non-Windows platforms, or
/// [`OsIntegrationError::Io`] / [`OsIntegrationError::CommandFailed`] if registry cleanup fails.
pub fn uninstall_windows_default_viewer() -> Result<(), OsIntegrationError> {
    #[cfg(not(target_os = "windows"))]
    {
        Err(OsIntegrationError::UnsupportedPlatform)
    }

    #[cfg(target_os = "windows")]
    {
        run_windows_reg_delete(&[
            "delete",
            r"HKCU\Software\RegisteredApplications",
            "/v",
            "KiteSpaces",
            "/f",
        ])?;
        run_windows_reg_delete(&["delete", r"HKCU\Software\KiteSpaces\Capabilities", "/f"])?;
        run_windows_reg_delete(&[
            "delete",
            r"HKCU\Software\Classes\Applications\kitespaces.exe",
            "/f",
        ])?;
        run_windows_reg_delete(&[
            "delete",
            r"HKCU\Software\Classes\.pdf\OpenWithProgids",
            "/v",
            "KiteSpaces.PDF",
            "/f",
        ])?;
        run_windows_reg_delete(&["delete", r"HKCU\Software\Classes\KiteSpaces.PDF", "/f"])?;
        run_windows_reg_delete(&[
            "delete",
            r"HKCU\Software\Classes\.pdf\OpenWithProgids",
            "/v",
            "KitePDF.Document",
            "/f",
        ])?;
        run_windows_reg_delete(&["delete", r"HKCU\Software\Classes\KitePDF.Document", "/f"])?;
        notify_windows_assoc_changed();
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn linux_xdg_data_home() -> Result<PathBuf, OsIntegrationError> {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(xdg));
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(home).join(".local/share"));
    }
    Err(OsIntegrationError::MissingHomeDirectory)
}

#[cfg(target_os = "linux")]
const LINUX_ICON_256_PNG: &[u8] = include_bytes!("../../../assets/icons/kitespaces-icon-256.png");

#[cfg(target_os = "linux")]
fn install_linux_desktop_entry_in(
    data_home: &Path,
    exec_path: &Path,
) -> Result<PathBuf, OsIntegrationError> {
    validate_exec_path(exec_path)?;
    let apps_dir = data_home.join("applications");
    fs::create_dir_all(&apps_dir)?;
    let icon_dir = data_home
        .join("icons")
        .join("hicolor")
        .join("256x256")
        .join("apps");
    fs::create_dir_all(&icon_dir)?;
    let icon_path = icon_dir.join("kitespaces.png");
    crate::toolkit_bridge::atomic_write_bytes(&icon_path, LINUX_ICON_256_PNG)?;
    let desktop_path = apps_dir.join("kitespaces.desktop");
    let content = build_linux_desktop_entry(exec_path);
    crate::toolkit_bridge::atomic_write_bytes(&desktop_path, content.as_bytes())?;
    // Best-effort cleanup of legacy kitepdf.desktop/kitepdf.png to avoid duplicate launcher entries.
    let _ = fs::remove_file(apps_dir.join("kitepdf.desktop"));
    let _ = fs::remove_file(icon_dir.join("kitepdf.png"));
    Ok(desktop_path)
}

#[cfg(target_os = "linux")]
fn uninstall_linux_desktop_entry_in(data_home: &Path) -> Result<(), OsIntegrationError> {
    let apps_dir = data_home.join("applications");
    let icon_dir = data_home
        .join("icons")
        .join("hicolor")
        .join("256x256")
        .join("apps");
    for path in [
        apps_dir.join("kitespaces.desktop"),
        apps_dir.join("kitepdf.desktop"),
        icon_dir.join("kitespaces.png"),
        icon_dir.join("kitepdf.png"),
    ] {
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(OsIntegrationError::Io(err)),
        }
    }
    let _ = std::process::Command::new("update-desktop-database")
        .arg(&apps_dir)
        .output();
    Ok(())
}

#[cfg(target_os = "linux")]
fn best_effort_linux_mime_sync(desktop_path: &Path) {
    use std::process::Command;

    if let Err(err) = Command::new("xdg-mime")
        .args(["default", "kitespaces.desktop", "application/pdf"])
        .output()
    {
        tracing::debug!("xdg-mime invocation skipped or failed: {err}");
    }
    if let Some(apps_dir) = desktop_path.parent() {
        if let Err(err) = Command::new("update-desktop-database")
            .arg(apps_dir)
            .output()
        {
            tracing::debug!("update-desktop-database skipped or failed: {err}");
        }
    }
}

#[cfg(target_os = "windows")]
fn windows_reg_exe_path() -> PathBuf {
    let sys_root = std::env::var_os("SystemRoot")
        .filter(|v| !v.is_empty())
        .map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
    sys_root.join("System32").join("reg.exe")
}

#[cfg(target_os = "windows")]
fn run_windows_reg_add(
    key_path: &str,
    value_name: &str,
    value_data: &str,
) -> Result<(), OsIntegrationError> {
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let mut cmd = Command::new(windows_reg_exe_path());
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd.args(["add", key_path]);
    if value_name.is_empty() {
        cmd.arg("/ve");
    } else {
        cmd.args(["/v", value_name]);
    }
    cmd.args(["/t", "REG_SZ", "/d", value_data, "/f"]);

    let output = cmd.output()?;
    if output.status.success() {
        Ok(())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        Err(OsIntegrationError::CommandFailed(format!(
            "reg.exe add {key_path} failed: {stderr}"
        )))
    }
}

#[cfg(target_os = "windows")]
fn run_windows_reg_query_value(key_path: &str, value_name: &str) -> Option<String> {
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let mut cmd = Command::new(windows_reg_exe_path());
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd.args(["query", key_path]);
    if value_name.is_empty() {
        cmd.arg("/ve");
    } else {
        cmd.args(["/v", value_name]);
    }
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_reg_query_value_output(&stdout)
}

#[cfg(target_os = "windows")]
fn is_hklm_registered_for_exec(exec_path: &Path) -> bool {
    let reg_app =
        run_windows_reg_query_value(r"HKLM\Software\RegisteredApplications", "KiteSpaces");
    let progid_cmd = run_windows_reg_query_value(
        r"HKLM\Software\Classes\KiteSpaces.PDF\shell\open\command",
        "",
    );
    let app_cmd = run_windows_reg_query_value(
        r"HKLM\Software\Classes\Applications\kitespaces.exe\shell\open\command",
        "",
    );
    let reg_ok = reg_app
        .as_deref()
        .is_some_and(|v| v.eq_ignore_ascii_case(r"Software\KiteSpaces\Capabilities"));
    let progid_ok = progid_cmd
        .as_deref()
        .is_some_and(|v| hklm_command_matches_exec(v, exec_path));
    let app_ok = app_cmd
        .as_deref()
        .is_some_and(|v| hklm_command_matches_exec(v, exec_path));
    reg_ok && progid_ok && app_ok
}

#[cfg(target_os = "windows")]
fn cleanup_hkcu_default_viewer_entries_best_effort() {
    for args in [
        &[
            "delete",
            r"HKCU\Software\RegisteredApplications",
            "/v",
            "KiteSpaces",
            "/f",
        ][..],
        &["delete", r"HKCU\Software\KiteSpaces\Capabilities", "/f"][..],
        &[
            "delete",
            r"HKCU\Software\Classes\Applications\kitespaces.exe",
            "/f",
        ][..],
        &[
            "delete",
            r"HKCU\Software\Classes\.pdf\OpenWithProgids",
            "/v",
            "KiteSpaces.PDF",
            "/f",
        ][..],
        &["delete", r"HKCU\Software\Classes\KiteSpaces.PDF", "/f"][..],
        &[
            "delete",
            r"HKCU\Software\Classes\.pdf\OpenWithProgids",
            "/v",
            "KitePDF.Document",
            "/f",
        ][..],
        &["delete", r"HKCU\Software\Classes\KitePDF.Document", "/f"][..],
    ] {
        let _ = run_windows_reg_delete(args);
    }
}

#[cfg(target_os = "windows")]
fn notify_windows_assoc_changed() {
    const SHCNE_ASSOCCHANGED: i32 = 0x0800_0000;
    const SHCNF_IDLIST: u32 = 0x0000;
    #[link(name = "shell32")]
    extern "system" {
        fn SHChangeNotify(
            w_event_id: i32,
            u_flags: u32,
            dw_item1: *const core::ffi::c_void,
            dw_item2: *const core::ffi::c_void,
        );
    }
    // SAFETY: `SHChangeNotify` with `SHCNE_ASSOCCHANGED | SHCNF_IDLIST` explicitly accepts null pointers.
    unsafe {
        SHChangeNotify(
            SHCNE_ASSOCCHANGED,
            SHCNF_IDLIST,
            core::ptr::null(),
            core::ptr::null(),
        );
    }
}

#[cfg(target_os = "windows")]
fn run_windows_reg_delete(args: &[&str]) -> Result<(), OsIntegrationError> {
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let output = Command::new(windows_reg_exe_path())
        .creation_flags(CREATE_NO_WINDOW)
        .args(args)
        .output()?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
    if stderr.contains("unable to find") || stderr.contains("ERROR: The system was unable to find")
    {
        return Ok(());
    }
    Err(OsIntegrationError::CommandFailed(format!(
        "reg.exe delete failed: {stderr}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cli_args_and_maps_presets() {
        let args = CliArgs::try_parse_from([
            "kitespaces",
            "--preset",
            "scanned",
            "--headless-check",
            "lecture.pdf",
            "notes.pdf",
        ])
        .expect("valid CLI args");

        assert_eq!(args.files.len(), 2);
        assert_eq!(RenderPreset::from(args.preset), RenderPreset::ScannedNotes);
        assert!(args.headless_check, "headless_check parsed");
        assert!(!args.register_default_viewer, "default false");
        assert!(!args.unregister_default_viewer, "default false");
        assert!(!args.print_adapter_info, "default false");
        assert!(!args.setup, "setup flag default false");

        let setup_args =
            CliArgs::try_parse_from(["kitepdf", "--setup"]).expect("valid --setup args");
        assert!(setup_args.setup, "setup flag parsed");
    }

    #[test]
    fn builds_valid_linux_desktop_entry() {
        let entry = build_linux_desktop_entry(Path::new("/usr/local/bin/kitepdf"));
        assert!(
            entry.contains("Exec=/usr/local/bin/kitepdf %F"),
            "Exec line contains %F"
        );
        assert!(
            entry.contains("MimeType=application/pdf;"),
            "MIME type registered"
        );
        assert!(entry.contains("NoDisplay=false"), "NoDisplay=false present");
        assert!(
            entry.contains("Categories=Office;Viewer;"),
            "Categories present"
        );

        let spaced = build_linux_desktop_entry(Path::new("/opt/Kite PDF/kitepdf"));
        assert!(
            spaced.contains("Exec=\"/opt/Kite PDF/kitepdf\" %F"),
            "spaces in path are quoted"
        );

        let special = build_linux_desktop_entry(Path::new("/opt/bin/kite$app`100%\r\n"));
        assert!(
            !special.contains('\r') && !special.lines().any(|l| l.starts_with("Injected")),
            "control characters are stripped from Exec"
        );
        assert!(
            special.contains("Exec=\"/opt/bin/kite$$app\\`100%%\" %F"),
            "dollar, backtick, and percent are escaped per XDG desktop spec"
        );
    }

    #[test]
    fn validate_exec_path_rejects_empty_and_control_injection() {
        assert!(matches!(
            validate_exec_path(Path::new("")),
            Err(OsIntegrationError::InvalidExecutablePath)
        ));
        assert!(matches!(
            validate_exec_path(Path::new("/usr/bin/kitepdf\nExec=evil")),
            Err(OsIntegrationError::InvalidExecutablePath)
        ));
        assert!(matches!(
            validate_exec_path(Path::new("/usr/bin/kitepdf\r")),
            Err(OsIntegrationError::InvalidExecutablePath)
        ));
        assert!(matches!(
            validate_exec_path(Path::new("/usr/bin/kitepdf\0")),
            Err(OsIntegrationError::InvalidExecutablePath)
        ));
        assert!(
            validate_exec_path(Path::new("/usr/bin/kitepdf")).is_ok(),
            "clean path validates"
        );
    }

    #[test]
    fn builds_non_elevated_windows_hkcu_progid_entries() {
        let entries = build_windows_progid_entries(Path::new(r"C:\Users\dev\kitespaces.exe"));
        assert!(
            entries
                .iter()
                .all(|(key, _, _)| key.starts_with(r"HKCU\Software\")),
            "all registry keys are user-scoped HKCU"
        );
        assert!(
            entries
                .iter()
                .any(|(key, _, _)| key == r"HKCU\Software\Classes\KiteSpaces.PDF"),
            "KiteSpaces.PDF ProgID root entry present"
        );
        assert!(
            entries.iter().any(|(key, name, _)| {
                key == r"HKCU\Software\Classes\.pdf\OpenWithProgids" && name == "KiteSpaces.PDF"
            }),
            ".pdf OpenWithProgids entry present"
        );
        assert!(
            entries.iter().any(|(key, name, val)| {
                key == r"HKCU\Software\Classes\Applications\kitespaces.exe"
                    && name == "FriendlyAppName"
                    && val == "KiteSpaces"
            }),
            "FriendlyAppName entry present"
        );
        assert!(
            entries.iter().any(|(key, name, val)| {
                key == r"HKCU\Software\RegisteredApplications"
                    && name == "KiteSpaces"
                    && val == r"Software\KiteSpaces\Capabilities"
            }),
            "RegisteredApplications entry present"
        );
        assert!(
            entries.iter().any(|(key, name, val)| {
                key == r"HKCU\Software\KiteSpaces\Capabilities\FileAssociations"
                    && name == ".pdf"
                    && val == "KiteSpaces.PDF"
            }),
            "Capabilities FileAssociations entry present"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_desktop_entry_install_and_uninstall_roundtrip() {
        let temp_root =
            std::env::temp_dir().join(format!("kitespaces_xdg_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_root);
        let apps_dir = temp_root.join("applications");
        let icon_dir = temp_root
            .join("icons")
            .join("hicolor")
            .join("256x256")
            .join("apps");
        fs::create_dir_all(&apps_dir).expect("create apps dir");
        fs::create_dir_all(&icon_dir).expect("create icon dir");
        let stale_desktop = apps_dir.join("kitepdf.desktop");
        let stale_icon = icon_dir.join("kitepdf.png");
        fs::write(&stale_desktop, "stale").expect("write stale desktop");
        fs::write(&stale_icon, b"stale").expect("write stale icon");

        let installed =
            install_linux_desktop_entry_in(&temp_root, Path::new("/usr/bin/kitespaces"))
                .expect("install in temp XDG dir");
        assert_eq!(
            installed.file_name().and_then(|n| n.to_str()),
            Some("kitespaces.desktop"),
            "canonical desktop filename is kitespaces.desktop"
        );
        assert!(installed.exists(), "desktop file written");
        let icon_file = icon_dir.join("kitespaces.png");
        assert!(icon_file.exists(), "hicolor 256px app icon written");
        assert!(!stale_desktop.exists(), "legacy kitepdf.desktop removed");
        assert!(!stale_icon.exists(), "legacy kitepdf.png removed");
        let content = fs::read_to_string(&installed).expect("read desktop file");
        assert!(
            content.contains("Icon=kitespaces") && content.contains("StartupWMClass=kitespaces"),
            "desktop entry sets canonical Icon and StartupWMClass"
        );

        let cr_err = install_linux_desktop_entry_in(&temp_root, Path::new("/usr/bin/kite\rpdf"))
            .expect_err("CR in exec_path must be rejected");
        assert!(
            matches!(cr_err, OsIntegrationError::InvalidExecutablePath),
            "CR returns InvalidExecutablePath"
        );

        let lf_err =
            install_linux_desktop_entry_in(&temp_root, Path::new("/usr/bin/kite\nName=Evil"))
                .expect_err("LF in exec_path must be rejected");
        assert!(
            matches!(lf_err, OsIntegrationError::InvalidExecutablePath),
            "LF returns InvalidExecutablePath"
        );

        uninstall_linux_desktop_entry_in(&temp_root).expect("uninstall in temp XDG dir");
        assert!(!installed.exists(), "desktop file removed");
        assert!(!icon_file.exists(), "hicolor 256px app icon removed");

        let _ = fs::remove_dir_all(&temp_root);
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn windows_registration_returns_unsupported_on_non_windows() {
        let err = install_windows_default_viewer(Path::new("/usr/bin/kitepdf"))
            .expect_err("must return UnsupportedPlatform on Linux");
        assert!(matches!(err, OsIntegrationError::UnsupportedPlatform));

        let un_err = uninstall_windows_default_viewer()
            .expect_err("must return UnsupportedPlatform on Linux");
        assert!(matches!(un_err, OsIntegrationError::UnsupportedPlatform));
    }

    #[test]
    fn parses_reg_query_value_and_matches_hklm_exec() {
        let sample_default = "\r\nHKEY_LOCAL_MACHINE\\Software\\Classes\\KiteSpaces.PDF\\shell\\open\\command\r\n    (Default)    REG_SZ    \"C:\\Program Files\\KiteSpaces\\kitespaces.exe\" \"%1\"\r\n";
        let val = parse_reg_query_value_output(sample_default).expect("parsed REG_SZ value");
        assert_eq!(val, r#""C:\Program Files\KiteSpaces\kitespaces.exe" "%1""#);
        assert!(
            hklm_command_matches_exec(
                &val,
                Path::new(r"c:\program files\kitespaces\kitespaces.exe")
            ),
            "case-insensitive quoted path with spaces matches"
        );
        assert!(
            !hklm_command_matches_exec(&val, Path::new(r"D:\Portable\kitespaces.exe")),
            "portable binary path does not match MSI HKLM path"
        );
        let sample_named = "HKEY_LOCAL_MACHINE\\Software\\RegisteredApplications\n    KiteSpaces    REG_EXPAND_SZ    Software\\KiteSpaces\\Capabilities\n";
        assert_eq!(
            parse_reg_query_value_output(sample_named).as_deref(),
            Some(r"Software\KiteSpaces\Capabilities"),
            "parsed REG_EXPAND_SZ named value"
        );
        assert!(
            parse_reg_query_value_output(
                "ERROR: The system was unable to find the specified registry key or value."
            )
            .is_none(),
            "missing key returns None"
        );
    }

    #[test]
    fn cli_parses_diag_startup_flag() {
        let default_args =
            CliArgs::try_parse_from(["kitespaces"]).expect("default CLI args parse cleanly");
        assert!(
            !default_args.diag_startup,
            "diag_startup defaults to false when omitted"
        );

        let diag_args =
            CliArgs::try_parse_from(["kitespaces", "--diag-startup", "--diag-log", "startup.log"])
                .expect("--diag-startup and --diag-log parse cleanly");
        assert!(
            diag_args.diag_startup,
            "--diag-startup sets diag_startup to true"
        );
        assert_eq!(
            diag_args.diag_log,
            Some(PathBuf::from("startup.log")),
            "--diag-log parses provided log path"
        );
    }
}
