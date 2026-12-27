//! Build script compiling `ui/main_window.slint`, setting Linux `$ORIGIN` rpath,
//! and staging the target `PDFium` shared library beside Cargo's binary output.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=ui");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=KITEPDF_PDFIUM_DIR");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        println!(
            "cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN:$ORIGIN/../lib:$ORIGIN/../lib/kitepdf"
        );
    }

    if target_os == "windows" {
        embed_windows_resources();
    }

    stage_pdfium_library(&target_os);

    if let Err(err) = slint_build::compile("ui/main_window.slint") {
        println!("cargo:error=slint-build failed: {err}");
        std::process::exit(1);
    }
}

fn embed_windows_resources() {
    let manifest_dir = if let Some(dir) = env::var_os("CARGO_MANIFEST_DIR") {
        PathBuf::from(dir)
    } else {
        println!("cargo:error=CARGO_MANIFEST_DIR not set while embedding Windows resources");
        std::process::exit(1);
    };
    let icon_path = manifest_dir
        .join("..")
        .join("..")
        .join("assets")
        .join("icons")
        .join("kitespaces.ico");
    println!("cargo:rerun-if-changed={}", icon_path.display());

    let mut res = winresource::WindowsResource::new();
    res.set_icon(&icon_path.to_string_lossy());
    res.set("ProductName", "KiteSpaces");
    res.set("FileDescription", "KiteSpaces");
    let pkg_version = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".to_owned());
    let major: u64 = env::var("CARGO_PKG_VERSION_MAJOR")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let minor: u64 = env::var("CARGO_PKG_VERSION_MINOR")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let patch: u64 = env::var("CARGO_PKG_VERSION_PATCH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let file_version = format!("{major}.{minor}.{patch}.0");
    let packed_version = (major << 48) | (minor << 32) | (patch << 16);
    res.set("ProductVersion", &pkg_version);
    res.set("FileVersion", &file_version);
    res.set("OriginalFilename", "kitespaces.exe");
    res.set("InternalName", "kitespaces");
    res.set("CompanyName", "Aman Banik");
    res.set("LegalCopyright", "Copyright (c) 2026 Aman Banik");
    // Explicit numeric VS_FIXEDFILEINFO derived dynamically from CARGO_PKG_VERSION.
    res.set_version_info(winresource::VersionInfo::PRODUCTVERSION, packed_version);
    res.set_version_info(winresource::VersionInfo::FILEVERSION, packed_version);

    if let Err(err) = res.compile() {
        println!("cargo:error=failed to embed Windows icon/VERSIONINFO resources: {err}");
        std::process::exit(1);
    }
}

fn pdfium_target_info(target_os: &str) -> Option<(&'static str, &'static str)> {
    match target_os {
        "linux" => Some(("linux", "libpdfium.so")),
        "windows" => Some(("windows", "pdfium.dll")),
        _ => None,
    }
}

fn resolve_pdfium_source(os_slug: &str, lib_filename: &str) -> Option<PathBuf> {
    if let Some(override_dir) = env::var_os("KITEPDF_PDFIUM_DIR").filter(|val| !val.is_empty()) {
        let p = PathBuf::from(override_dir);
        return Some(if p.is_file() { p } else { p.join(lib_filename) });
    }

    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR")?);
    Some(
        manifest_dir
            .join("..")
            .join("..")
            .join("vendor")
            .join("pdfium")
            .join(format!("chromium-8179-{os_slug}-x64"))
            .join(lib_filename),
    )
}

fn resolve_target_profile_dir(out_dir: &Path) -> Option<PathBuf> {
    if out_dir.file_name() != Some(OsStr::new("out")) {
        return None;
    }
    for ancestor in out_dir.ancestors().skip(1).take(4) {
        if ancestor.file_name() == Some(OsStr::new("build")) {
            return ancestor.parent().map(Path::to_path_buf);
        }
    }
    None
}

fn stage_pdfium_library(target_os: &str) {
    let Some((os_slug, lib_filename)) = pdfium_target_info(target_os) else {
        return;
    };
    let Some(src_lib) = resolve_pdfium_source(os_slug, lib_filename) else {
        return;
    };
    if !src_lib.is_file() {
        return;
    }

    println!("cargo:rerun-if-changed={}", src_lib.display());

    let Some(out_dir) = env::var_os("OUT_DIR").map(PathBuf::from) else {
        return;
    };
    let Some(profile_dir) = resolve_target_profile_dir(&out_dir) else {
        return;
    };
    if !profile_dir.is_dir() {
        return;
    }

    let dest_lib = profile_dir.join(lib_filename);
    let src_len = fs::metadata(&src_lib).ok().map(|m| m.len());
    let dest_len = fs::metadata(&dest_lib).ok().map(|m| m.len());
    if src_len.is_some() && src_len != dest_len {
        if let Err(err) = fs::copy(&src_lib, &dest_lib) {
            println!(
                "cargo:warning=failed staging PDFium '{}' to '{}': {err}",
                src_lib.display(),
                dest_lib.display()
            );
        }
    }
}
