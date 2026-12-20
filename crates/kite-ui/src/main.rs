#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

//! `KiteSpaces` desktop binary entrypoint.

use std::io::Write;
use std::time::Instant;

use clap::Parser;
use kite_ui::os_integration::CliArgs;

fn main() {
    let t0 = Instant::now();
    let cli = CliArgs::parse();
    if let Err(err) = kite_ui::run_app_with_start(cli, t0) {
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "kitespaces error: {err}");
        std::process::exit(1);
    }
}
