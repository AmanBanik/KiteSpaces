//! Fast cold-startup instrumentation and off-thread bootstrap worker for `KitePDF`.
//!
//! Keeps `MainWindow::new()` and `window.show()` free of synchronous `PDFium` probing and
//! welcome-artwork decoding by offloading both to a background `kite-bootstrap-worker` thread
//! and marshaling the results back onto the Slint event loop.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use kite_core_types::EngineError;
use kite_pdf_engine::{PdfEngine, PdfEngineConfig};
use kite_sketch::SketchFontFamily;
use slint::{Image, Rgba8Pixel, SharedPixelBuffer};
use tracing::{info, warn};

use crate::gpu::{low_power_wgpu_settings, probe_low_power_adapters};
use crate::UiError;

const WELCOME_BG_BYTES: &[u8] = include_bytes!("../../../assets/branding/v1_00_identity_bg.jpg");
const WELCOME_ICON_BYTES: &[u8] = include_bytes!("../../../assets/icons/kitespaces-icon-256.png");

/// Logging mode for [`StartupTimer`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartupDiagMode {
    /// Record structured tracing milestones quietly.
    Silent,
    /// Print human-readable `[kitespaces startup +<ms> ms]` milestones to `stderr`.
    Enabled,
}

/// Monotonic startup milestone timer for measuring cold launch latency.
#[derive(Debug, Clone)]
pub struct StartupTimer {
    t0: Instant,
    diag_mode: StartupDiagMode,
    log_file: Option<Arc<Mutex<File>>>,
}

impl StartupTimer {
    /// Creates a new [`StartupTimer`] anchored at `t0` with the chosen diagnostic mode.
    pub fn new(t0: Instant, diag_mode: StartupDiagMode) -> Self {
        Self::with_log_path(t0, diag_mode, None)
    }

    /// Creates a [`StartupTimer`] that additionally writes flushed milestones to `log_path`
    /// when `diag_mode` is [`StartupDiagMode::Enabled`], falling back to the platform default
    /// `%TEMP%\kitespaces_startup.log` on Windows if no explicit path is provided.
    pub fn with_log_path(
        t0: Instant,
        diag_mode: StartupDiagMode,
        explicit_log_path: Option<&Path>,
    ) -> Self {
        let resolved_path: Option<PathBuf> = if let Some(path) = explicit_log_path {
            Some(path.to_path_buf())
        } else if cfg!(target_os = "windows") && diag_mode == StartupDiagMode::Enabled {
            Some(std::env::temp_dir().join("kitespaces_startup.log"))
        } else {
            None
        };
        let log_file = resolved_path.and_then(|path| {
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&path)
                .ok()
                .map(|file| Arc::new(Mutex::new(file)))
        });
        Self {
            t0,
            diag_mode,
            log_file,
        }
    }

    /// Returns elapsed wall-clock time since `t0` in milliseconds.
    pub fn elapsed_ms(&self) -> f64 {
        self.t0.elapsed().as_secs_f64() * 1000.0
    }

    /// Records a named startup `milestone`, logging to `tracing`, `stderr`, and any configured
    /// diagnostic log file when `--diag-startup` or `--diag-log` is enabled.
    pub fn mark(&self, milestone: &str) {
        let ms = self.elapsed_ms();
        if self.diag_mode == StartupDiagMode::Enabled {
            let line = format_milestone_line(ms, milestone);
            let mut stderr = std::io::stderr().lock();
            let _ = writeln!(stderr, "{line}");
            if let Some(ref sink) = self.log_file {
                if let Ok(mut file) = sink.lock() {
                    let _ = writeln!(file, "{line}");
                    let _ = file.flush();
                }
            }
        }
        info!(elapsed_ms = ms, milestone, "startup milestone");
    }
}

fn format_milestone_line(elapsed_ms: f64, milestone: &str) -> String {
    format!("[kitespaces startup +{elapsed_ms:.1} ms] {milestone}")
}

/// Raw tightly-packed RGBA8 pixel buffer decoded off the UI thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedRgbaImage {
    /// Tightly packed RGBA8 pixel data (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
}

impl DecodedRgbaImage {
    /// Converts this pixel buffer into a Slint [`Image`], returning `None` if dimensions
    /// are zero or the byte length does not match `width * height * 4`.
    pub fn into_slint_image(self) -> Option<Image> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let expected_len = usize::try_from(self.width)
            .ok()?
            .checked_mul(usize::try_from(self.height).ok()?)?
            .checked_mul(4)?;
        if self.rgba.len() != expected_len {
            return None;
        }
        let pixel_buf =
            SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(&self.rgba, self.width, self.height);
        Some(Image::from_rgba8(pixel_buf))
    }
}

/// Decoded welcome-screen background and icon artwork prepared off the UI thread.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DecodedWelcomeArt {
    /// Decoded halftone welcome background image, if available.
    pub bg: Option<DecodedRgbaImage>,
    /// Decoded 256px application icon image, if available.
    pub icon: Option<DecodedRgbaImage>,
}

impl DecodedWelcomeArt {
    /// Converts the decoded background and icon buffers into Slint [`Image`] handles.
    pub fn into_slint_images(self) -> (Option<Image>, Option<Image>) {
        (
            self.bg.and_then(DecodedRgbaImage::into_slint_image),
            self.icon.and_then(DecodedRgbaImage::into_slint_image),
        )
    }
}

fn decode_rgba_bytes(bytes: &[u8], asset_label: &str) -> Option<DecodedRgbaImage> {
    match image::load_from_memory(bytes) {
        Ok(decoded) => {
            let rgba_img = decoded.into_rgba8();
            let (width, height) = rgba_img.dimensions();
            if width == 0 || height == 0 {
                warn!(
                    asset = asset_label,
                    "decoded welcome artwork has zero dimensions"
                );
                return None;
            }
            Some(DecodedRgbaImage {
                rgba: rgba_img.into_raw(),
                width,
                height,
            })
        }
        Err(err) => {
            warn!(
                asset = asset_label,
                error = %err,
                "failed to decode embedded welcome artwork"
            );
            None
        }
    }
}

/// Decodes the embedded welcome background JPEG and app icon PNG into RGBA8 buffers.
pub fn decode_welcome_art_off_thread() -> DecodedWelcomeArt {
    DecodedWelcomeArt {
        bg: decode_rgba_bytes(WELCOME_BG_BYTES, "v1_00_identity_bg.jpg"),
        icon: decode_rgba_bytes(WELCOME_ICON_BYTES, "kitespaces-icon-256.png"),
    }
}

/// Combined result produced by the off-thread cold-startup bootstrap worker.
#[derive(Debug)]
pub struct BootstrapPayload {
    /// Result of initializing the `PDFium` rendering worker pool.
    pub engine_result: Result<PdfEngine, EngineError>,
    /// Decoded welcome background and icon artwork buffers.
    pub welcome_art: DecodedWelcomeArt,
    /// Duration spent initializing `PdfEngine` in milliseconds.
    pub engine_ms: f64,
    /// Total duration of [`run_bootstrap_work`] in milliseconds.
    pub bootstrap_ms: f64,
}

/// Executes `PDFium` engine initialization and welcome-artwork decoding synchronously
/// on the caller's thread (intended for background execution).
pub fn run_bootstrap_work(timer: &StartupTimer) -> BootstrapPayload {
    let bootstrap_start = Instant::now();

    let engine_start = Instant::now();
    // Enforce a tightened 20 MiB / radius-1 tile budget at startup so 5 tabs + Split View
    // + Pin/OCR stay strictly under the 500 MB OS RSS ceiling on shared-memory iGPUs.
    let engine_cfg = PdfEngineConfig {
        cache_config: kite_core_types::CacheConfig {
            max_bytes: 20 * 1024 * 1024,
            window_radius: 1,
        },
        ..PdfEngineConfig::default()
    };
    let engine_result = PdfEngine::new(engine_cfg);
    let engine_ms = engine_start.elapsed().as_secs_f64() * 1000.0;
    timer.mark("bootstrap: pdf engine initialized");

    let mut welcome_art = decode_welcome_art_off_thread();
    // Restore persisted OBS-125 custom Welcome background off-thread before sending payload.
    if let Some(cfg_path) = crate::appearance::default_appearance_path() {
        let prefs = crate::appearance::load_appearance_prefs(&cfg_path);
        if let Some(custom_path) = prefs.custom_welcome_bg_path {
            if let Ok(custom_bg) = crate::appearance::load_and_validate_custom_bg(&custom_path) {
                welcome_art.bg = Some(custom_bg);
            }
        }
    }
    timer.mark("bootstrap: welcome artwork decoded");

    let bootstrap_ms = bootstrap_start.elapsed().as_secs_f64() * 1000.0;
    BootstrapPayload {
        engine_result,
        welcome_art,
        engine_ms,
        bootstrap_ms,
    }
}

/// Spawns the `kite-bootstrap-worker` background thread to run [`run_bootstrap_work`]
/// and delivers the resulting [`BootstrapPayload`] onto the Slint UI event loop.
pub fn spawn_bootstrap_worker<F>(timer: StartupTimer, on_ready: F)
where
    F: FnOnce(BootstrapPayload) + Send + 'static,
{
    let spawn_result = thread::Builder::new()
        .name("kite-bootstrap-worker".to_owned())
        .spawn(move || {
            let payload = run_bootstrap_work(&timer);
            if let Err(err) = slint::invoke_from_event_loop(move || {
                on_ready(payload);
            }) {
                warn!(
                    error = %err,
                    "failed to deliver bootstrap payload to Slint event loop"
                );
            }
        });

    if let Err(err) = spawn_result {
        warn!(
            error = %err,
            "failed to spawn kite-bootstrap-worker thread"
        );
    }
}

/// Registers bundled fonts into Slint's shared `fontique` collection with `system_fonts: false`.
///
/// MUST be called **before** `BackendSelector::select()` (`select_low_power_backend_with_timer`):
/// `i-slint-core/font_collection.rs:33` skips spawning its `~3.3–4.5 s` `C:\Windows\Fonts`
/// background scan (which otherwise blocks first frame paint on `worker.join()`) whenever
/// `PENDING` is already populated prior to `SlintContext` creation.
pub fn register_sketch_fonts_with_slint() {
    use slint::fontique_012::fontique::{self, GenericFamily};

    let mut collection = fontique::Collection::new(fontique::CollectionOptions {
        shared: true,
        system_fonts: false,
    });
    let mut sans_family = None;
    let mut mono_family = None;
    let mut sketch_family = None;
    for family in [
        SketchFontFamily::Roboto,
        SketchFontFamily::HandLettered,
        SketchFontFamily::Virgil,
        SketchFontFamily::FiraCode,
    ] {
        let bytes = kite_sketch::fonts::font_bytes(family);
        let blob = fontique::Blob::new(Arc::new(bytes));
        let registered = collection.register_fonts(blob, None);
        if let Some((fid, _)) = registered.first() {
            match family {
                SketchFontFamily::Roboto => sans_family = Some(*fid),
                SketchFontFamily::HandLettered => sketch_family = Some(*fid),
                SketchFontFamily::FiraCode => mono_family = Some(*fid),
                _ => {}
            }
        }
    }
    if let Some(fid) = sans_family {
        collection.set_generic_families(GenericFamily::SansSerif, std::iter::once(fid));
        collection.set_generic_families(GenericFamily::SystemUi, std::iter::once(fid));
        collection.set_generic_families(GenericFamily::UiSansSerif, std::iter::once(fid));
    }
    if let Some(fid) = mono_family.or(sans_family) {
        collection.set_generic_families(GenericFamily::Monospace, std::iter::once(fid));
        collection.set_generic_families(GenericFamily::UiMonospace, std::iter::once(fid));
    }
    if let Some(fid) = sketch_family {
        collection.set_generic_families(GenericFamily::Cursive, std::iter::once(fid));
    }
    let _ = slint::fontique_012::set_shared_collection(collection);
}

/// Resolves the platform-default persisted session JSON path (preserving legacy `KitePDF`
/// directory keys for backward compatibility across the brand rename).
pub fn default_session_path() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    if let Some(appdata) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(appdata).join("KitePDF").join("session.json"));
    }

    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("kitepdf").join("session.json"));
    }
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(|home| {
            PathBuf::from(home)
                .join(".config")
                .join("kitepdf")
                .join("session.json")
        })
}

/// Prints low-power WGPU adapter selection diagnostics to `stdout`.
///
/// # Errors
/// Returns [`UiError::Io`] if writing to `stdout` fails.
pub fn handle_print_adapter_info() -> Result<(), UiError> {
    let settings = low_power_wgpu_settings();
    let adapters = probe_low_power_adapters();
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "KitePDF WGPU PowerPreference: {:?}",
        settings.power_preference
    )?;
    if adapters.is_empty() {
        writeln!(out, "No WGPU adapters detected.")?;
    } else {
        for (idx, adapter) in adapters.iter().enumerate() {
            writeln!(
                out,
                "[{idx}] {} | type={:?} | backend={:?} | vendor=0x{:04x} | device=0x{:04x} | low_power_igpu={}",
                adapter.name,
                adapter.device_type,
                adapter.backend,
                adapter.vendor,
                adapter.device_id,
                adapter.is_integrated_or_low_power
            )?;
        }
    }
    Ok(())
}

/// Registers `KitePDF` as the current user's default PDF viewer without admin privileges.
///
/// # Errors
/// Returns [`UiError`] on platform or filesystem registration failure.
pub fn handle_register_default_viewer() -> Result<(), UiError> {
    let exe_path = std::env::current_exe()?;
    #[cfg(target_os = "linux")]
    {
        let desktop_path = crate::os_integration::install_linux_default_viewer(&exe_path)?;
        info!(path = %desktop_path.display(), "registered KitePDF Linux desktop entry");
        Ok(())
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        crate::os_integration::install_windows_default_viewer(&exe_path)?;
        info!("registered KiteSpaces Windows HKCU ProgID");
        // Windows 11 blocks silent default-app changes; open Settings straight to Default Apps.
        let _ = std::process::Command::new("explorer.exe")
            .arg("ms-settings:defaultapps")
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
        Ok(())
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = exe_path;
        Err(UiError::OsIntegration(
            crate::os_integration::OsIntegrationError::UnsupportedPlatform,
        ))
    }
}

/// Removes `KitePDF`'s user-scoped default PDF viewer registration.
///
/// # Errors
/// Returns [`UiError`] on platform or filesystem unregistration failure.
pub fn handle_unregister_default_viewer() -> Result<(), UiError> {
    #[cfg(target_os = "linux")]
    {
        crate::os_integration::uninstall_linux_default_viewer()?;
        Ok(())
    }
    #[cfg(target_os = "windows")]
    {
        crate::os_integration::uninstall_windows_default_viewer()?;
        Ok(())
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        Err(UiError::OsIntegration(
            crate::os_integration::OsIntegrationError::UnsupportedPlatform,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_timer_formats_milestones_and_measures_elapsed() {
        let formatted = format_milestone_line(12.34, "window shown");
        assert_eq!(
            formatted, "[kitespaces startup +12.3 ms] window shown",
            "milestone line must follow [kitespaces startup +<ms> ms] <milestone> format"
        );

        let timer = StartupTimer::new(Instant::now(), StartupDiagMode::Silent);
        assert!(timer.elapsed_ms() >= 0.0, "elapsed_ms must be non-negative");
        timer.mark("unit test milestone");

        let log_path = std::env::temp_dir().join(format!(
            "kitespaces_startup_timer_test_{}.log",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&log_path);
        let file_timer =
            StartupTimer::with_log_path(Instant::now(), StartupDiagMode::Enabled, Some(&log_path));
        file_timer.mark("window_shown");
        let content = std::fs::read_to_string(&log_path).expect("startup log file written");
        let _ = std::fs::remove_file(&log_path);
        assert!(
            content.contains("window_shown"),
            "startup log file must contain flushed milestone line"
        );
    }

    #[test]
    fn decode_welcome_art_off_thread_produces_valid_rgba_buffers() {
        let art = decode_welcome_art_off_thread();

        let bg = art
            .bg
            .as_ref()
            .expect("embedded welcome background JPEG must decode");
        assert!(
            bg.width > 0 && bg.height > 0,
            "welcome background must have non-zero dimensions"
        );
        let expected_bg_len = (bg.width as usize) * (bg.height as usize) * 4;
        assert_eq!(
            bg.rgba.len(),
            expected_bg_len,
            "welcome background RGBA buffer length must equal width * height * 4"
        );

        let icon = art
            .icon
            .as_ref()
            .expect("embedded welcome icon PNG must decode");
        assert!(
            icon.width > 0 && icon.height > 0,
            "welcome icon must have non-zero dimensions"
        );
        let expected_icon_len = (icon.width as usize) * (icon.height as usize) * 4;
        assert_eq!(
            icon.rgba.len(),
            expected_icon_len,
            "welcome icon RGBA buffer length must equal width * height * 4"
        );
    }

    #[test]
    fn decoded_rgba_image_rejects_mismatched_buffer_without_panicking() {
        let invalid = DecodedRgbaImage {
            rgba: vec![0_u8; 3],
            width: 2,
            height: 2,
        };
        assert!(
            invalid.into_slint_image().is_none(),
            "mismatched RGBA byte length must safely yield None"
        );

        let zero_dim = DecodedRgbaImage {
            rgba: Vec::new(),
            width: 0,
            height: 4,
        };
        assert!(
            zero_dim.into_slint_image().is_none(),
            "zero-dimension image must safely yield None"
        );
    }
}
