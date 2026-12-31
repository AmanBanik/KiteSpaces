## Summary

<!-- Briefly describe what changed and why. Link any related issue (`Fixes #123`). -->

## Type of Change

- [ ] Bug fix
- [ ] Feature (small, focused, offline-first)
- [ ] Performance / memory improvement
- [ ] Packaging / CI
- [ ] Documentation

## Testing Environment

- **OS & version:** <!-- e.g., Windows 11 24H2 / Ubuntu 24.04 (Wayland or X11) -->
- **KiteSpaces version / branch:** <!-- e.g., v1.0.1 / v1.00 -->
- **Package / build:** <!-- e.g., cargo run, .msi, .zip, .deb, .AppImage -->

## Checklist

- [ ] `cargo fmt --all -- --check` passes (if Rust changed)
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes (if Rust changed)
- [ ] `cargo test --workspace` passes (or note which targeted tests were run)
- [ ] No large binaries, `.so`/`.dll` files, model weights, secrets, or local paths committed
- [ ] Kept `#![forbid(unsafe_code)]` intact on pure-Rust crates and zero `.unwrap()`/`.expect()` in non-test production code
- [ ] License-compatible with `MIT OR Apache-2.0` (`THIRD_PARTY_NOTICES.md` / `deny.toml` updated if adding dependencies or assets)
- [ ] Docs / README updated if user-facing behavior, CLI flags, or packaging changed

## Screenshots / Notes

<!-- Optional: attach screenshots, benchmark deltas, or anything reviewers should pay extra attention to. -->
