# Contributing to KiteSpaces

Thanks for your interest in contributing to **KiteSpaces**! We welcome bug reports, focused fixes, tests, documentation improvements, and thoughtful features that respect the project's lightweight, offline-first soul.

---

## 1. Product Philosophy & Anti-Bloat Rule

Every feature in KiteSpaces has to earn its place in **RAM**, **disk footprint**, **startup latency**, and **UI simplicity**.

Before proposing or building anything, ask:
> *"Will real people genuinely reach for this in a fast, lightweight PDF reader and sketch studio?"*

- **Keep it focused:** Reading cleanly, sketching crisply, solving math/OCR offline on demand, encrypting documents, and performing essential PDF surgery belong here.
- **No gimmick bloat:** We will **not** merge unrelated weight — for example, **no built-in speech-to-text, cloud sync daemons, embedded web browsers, or always-on background AI services** inside a lightweight PDF viewer.
- **Open an issue first** for anything beyond a small bug fix or doc edit so we can align on scope before you invest time writing code.

---

## 2. AI Agents & Product Judgment Policy

- **AI coding agents are explicitly allowed.** Using them for boilerplate, refactoring, test generation, or debugging is completely fine.
- **Human creativity, taste, and judgment come first.** Every contributor is personally accountable for their entire diff — understand every line you submit, test it locally, and explain *why* the change makes KiteSpaces better.
- **No unreviewed PR dumps.** Blindly generated refactors, unnecessary dependencies, speculative abstractions, or feature-bloat PRs will be closed without merge.

---

## 3. Non-Negotiable Engineering Guardrails

1. **Memory Safety:** Keep `#![forbid(unsafe_code)]` intact on all 6 pure-Rust crates:
   - `kite-core-types`
   - `kite-crypto`
   - `kite-ml`
   - `kite-sketch`
   - `kite-tile-cache`
   - `kite-utils`
   - Any PR adding or modifying `unsafe` / `extern` blocks in `crates/kite-pdf-engine` or `crates/kite-ui` requires **explicit maintainer review** and documented `// SAFETY:` invariants.
2. **No Panics in Production:** Zero `.unwrap()` or `.expect()` calls in non-test production code. Handle errors explicitly and propagate typed errors cleanly.
3. **Power & Memory Discipline:**
   - Preserve `wgpu::PowerPreference::LowPower` (integrated GPU first; zero discrete-GPU wake on idle).
   - Respect bounded tile/image caching (`512×512` sliding window) and damage-driven rendering (`0%` idle spin).
   - Heavy optional ML runtimes (like `ONNX Runtime`) must stay strictly lazy-loaded on demand.
4. **Modularity:** Keep `crates/kite-ui/src/lib.rs` compact (strictly under the `6,560`-line guardrail); extract cohesive helpers/modules instead of growing `lib.rs`.
5. **Zero Telemetry & Zero Secrets:** Never introduce analytics, phone-home network calls, API keys, local user paths, or leaked build/model artifacts into Git.
6. **Naming & License Hygiene:** Keep product naming neutral (no third-party whiteboard brand names in code, comments, UI, or commits) and ensure any new dependency or asset is license-compatible with `MIT OR Apache-2.0` (`deny.toml` + `THIRD_PARTY_NOTICES.md`).

---

## 4. Required Verification Checks

Before opening a pull request, run and confirm these pass cleanly:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check
cargo run -p kite-ui --bin kitespaces -- --headless-check
```

If you touch Windows-specific code, also verify the Windows cross-check target when available:

```bash
cargo clippy --workspace --all-targets --target x86_64-pc-windows-gnu -- -D warnings
```

---

## 5. Commit & PR Style

- Use clear Conventional Commit prefixes (`feat(...)`, `fix(...)`, `perf(...)`, `docs(...)`, `test(...)`, `chore(...)`).
- Keep PRs small, focused, and linear — one logical change per PR with tests covering any bug fix or behavioral change.
- Describe **what changed**, **why**, and **how you verified it** (especially if the change affects rendering, DPI scaling, memory, startup time, or OS integration).

---

*Curated_With_Compute*
