//! Pure-Rust workspace state machine: multi-tab documents, split panes,
//! Exam-Mode Pin Snippets, zoom calculations, and JSON session persistence.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use kite_core_types::{
    DocId, DocumentMetadata, OutlineNode, PageIndex, PageMetrics, PinSnippetSpec, ReadingMode,
    RenderPreset, SplitOrientation, ZoomMode, MAX_ZOOM_PCT, MIN_ZOOM_PCT,
};
use kite_sketch::SketchDocument;
use serde::{Deserialize, Serialize};

use crate::sketch_bridge::UndoRedoStack;

/// Minimum allowed split ratio for either reading pane.
const MIN_SPLIT_RATIO: f32 = 0.2;
/// Maximum allowed split ratio for either reading pane.
const MAX_SPLIT_RATIO: f32 = 0.8;
/// Default split ratio when splitting evenly.
const DEFAULT_SPLIT_RATIO: f32 = 0.5;
/// Minimum allowed opacity for Exam-Mode Pin Snippet cards.
const MIN_PIN_OPACITY: f32 = 0.2;
/// Maximum allowed opacity for Exam-Mode Pin Snippet cards.
const MAX_PIN_OPACITY: f32 = 1.0;
/// Minimum width/height in pixels for a resized Pin Snippet card.
const MIN_PIN_EXTENT_PX: f32 = 48.0;
/// Maximum number of Back or Forward navigation jump entries retained per tab.
const MAX_NAV_HISTORY: usize = 64;

/// Navigation jump destination recorded for Back / Forward reading history.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavJumpEntry {
    /// Zero-based page index of the jump location.
    pub page_index: PageIndex,
    /// Vertical scroll offset in device-independent pixels.
    pub scroll_y_px: f32,
}

/// Bounded Back / Forward navigation jump stacks for a single document tab.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TabNavHistory {
    /// Previously visited locations pushed before navigating away (most recent last).
    pub back_history: Vec<NavJumpEntry>,
    /// Locations popped by [`Self::jump_back`] available for [`Self::jump_forward`].
    pub forward_history: Vec<NavJumpEntry>,
}

impl TabNavHistory {
    /// Records `from` onto the Back stack, deduplicating near-identical consecutive entries
    /// (`same page_index` and `|scroll_y_px - prev| < 2.0`), capping at 64 entries, and
    /// clearing the Forward stack.
    pub fn record_nav_jump(&mut self, from: NavJumpEntry) {
        if !from.scroll_y_px.is_finite() {
            return;
        }
        let sanitized = NavJumpEntry {
            page_index: from.page_index,
            scroll_y_px: from.scroll_y_px.max(0.0),
        };
        if let Some(prev) = self.back_history.last() {
            if prev.page_index == sanitized.page_index
                && (sanitized.scroll_y_px - prev.scroll_y_px).abs() < 2.0
            {
                self.forward_history.clear();
                return;
            }
        }
        if self.back_history.len() >= MAX_NAV_HISTORY {
            let overflow = self.back_history.len() + 1 - MAX_NAV_HISTORY;
            self.back_history.drain(0..overflow);
        }
        self.back_history.push(sanitized);
        self.forward_history.clear();
    }

    /// Pops the most recent Back entry, pushes `current` onto the Forward stack, and returns
    /// the popped Back target if available.
    pub fn jump_back(&mut self, current: NavJumpEntry) -> Option<NavJumpEntry> {
        let target = self.back_history.pop()?;
        let safe_current = NavJumpEntry {
            page_index: current.page_index,
            scroll_y_px: if current.scroll_y_px.is_finite() {
                current.scroll_y_px.max(0.0)
            } else {
                0.0
            },
        };
        if self.forward_history.len() >= MAX_NAV_HISTORY {
            let overflow = self.forward_history.len() + 1 - MAX_NAV_HISTORY;
            self.forward_history.drain(0..overflow);
        }
        self.forward_history.push(safe_current);
        Some(target)
    }

    /// Pops the most recent Forward entry, pushes `current` onto the Back stack, and returns
    /// the popped Forward target if available.
    pub fn jump_forward(&mut self, current: NavJumpEntry) -> Option<NavJumpEntry> {
        let target = self.forward_history.pop()?;
        let safe_current = NavJumpEntry {
            page_index: current.page_index,
            scroll_y_px: if current.scroll_y_px.is_finite() {
                current.scroll_y_px.max(0.0)
            } else {
                0.0
            },
        };
        if self.back_history.len() >= MAX_NAV_HISTORY {
            let overflow = self.back_history.len() + 1 - MAX_NAV_HISTORY;
            self.back_history.drain(0..overflow);
        }
        self.back_history.push(safe_current);
        Some(target)
    }

    /// Returns `true` when at least one Back navigation target exists.
    #[must_use]
    pub fn can_go_back(&self) -> bool {
        !self.back_history.is_empty()
    }

    /// Returns `true` when at least one Forward navigation target exists.
    #[must_use]
    pub fn can_go_forward(&self) -> bool {
        !self.forward_history.is_empty()
    }
}

/// Computes the anchored `(scroll_x_px, scroll_y_px)` after a cursor-centered zoom from
/// `old_pct` to `new_pct` so the document point under `(cursor_x, cursor_y)` stays fixed.
#[must_use]
pub fn compute_cursor_zoom_scroll(
    old_scroll_x: f32,
    old_scroll_y: f32,
    old_pct: u16,
    new_pct: u16,
    cursor_x: f32,
    cursor_y: f32,
) -> (f32, f32) {
    let sx = if old_scroll_x.is_finite() {
        old_scroll_x.max(0.0)
    } else {
        0.0
    };
    let sy = if old_scroll_y.is_finite() {
        old_scroll_y.max(0.0)
    } else {
        0.0
    };
    let cx = if cursor_x.is_finite() {
        cursor_x.max(0.0)
    } else {
        0.0
    };
    let cy = if cursor_y.is_finite() {
        cursor_y.max(0.0)
    } else {
        0.0
    };
    let scale_ratio = f32::from(new_pct) / f32::from(old_pct.max(1));
    let anchored_x = ((sx + cx) * scale_ratio - cx).max(0.0);
    let anchored_y = ((sy + cy) * scale_ratio - cy).max(0.0);
    (anchored_x, anchored_y)
}

/// Session-unique identifier for an open workspace tab.
pub type TabId = u64;

/// Reading pane slot inside a split or single-pane workspace.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PaneId {
    /// Primary (left or top) reading pane.
    Primary,
    /// Secondary (right or bottom) reading pane shown when split mode is active.
    Secondary,
}

/// Secret string wrapper that scrubs memory on drop and redacts [`std::fmt::Debug`] output.
#[derive(Clone, PartialEq, Eq)]
pub struct RedactedSecret(pub zeroize::Zeroizing<String>);

impl std::fmt::Debug for RedactedSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[REDACTED]")
    }
}

/// Per-tab document view state and metadata.
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent per-tab rendering, dirty, and encryption state flags"
)]
pub struct TabDocument {
    /// Session-unique tab identifier.
    pub tab_id: TabId,
    /// Underlying engine document identifier.
    pub doc_id: DocId,
    /// Backing filesystem path, if opened from disk.
    pub path: Option<PathBuf>,
    /// Display title for the tab strip.
    pub title: String,
    /// Total number of pages in the document.
    pub page_count: u32,
    /// Per-page physical metrics in PostScript points.
    pub pages: Vec<PageMetrics>,
    /// Extracted hierarchical bookmark/outline tree.
    pub outline: Vec<OutlineNode>,
    /// Currently focused zero-based page index.
    pub current_page: PageIndex,
    /// Horizontal scroll offset in device-independent pixels.
    pub scroll_x_px: f32,
    /// Vertical scroll offset in device-independent pixels.
    pub scroll_y_px: f32,
    /// Active zoom policy (`CustomPct`, `FitWidth`, or `FitPage`).
    pub zoom: ZoomMode,
    /// Last resolved zoom percentage clamped to `MIN_ZOOM_PCT..=MAX_ZOOM_PCT`.
    pub effective_zoom_pct: u16,
    /// Additional user clockwise rotation in 90-degree increments (`0..4`).
    pub rotation_steps_cw: u8,
    /// Page layout mode (`Continuous`, `SinglePage`, or `TwoPageSpread`).
    pub reading_mode: ReadingMode,
    /// Document rendering optimization preset.
    pub preset: RenderPreset,
    /// Enable pure-Rust classical CV scan cleanup (contrast & background whitening).
    pub scan_clean: bool,
    /// Enable diagram-preserving dark-mode luminance inversion on visible PDF pages.
    pub page_dark_mode: bool,
    /// Sketch-Vector annotations belonging to this document tab.
    pub annotations: SketchDocument,
    /// Per-tab undo/redo snapshot history for annotation edits.
    pub undo_redo: UndoRedoStack,
    /// Backing raw PDF bytes when opened from memory without a filesystem path.
    pub source_bytes: Option<Vec<u8>>,
    /// Whether the document has unsaved edits or annotations.
    pub dirty: bool,
    /// Whether the document was originally opened from an encrypted PDF.
    pub was_encrypted: bool,
    /// Passcode used to unlock an encrypted PDF, preserved for re-encryption on save.
    pub unlocked_passcode: Option<RedactedSecret>,
    /// Passcode protection mode active when the encrypted PDF was unlocked.
    pub unlocked_encrypt_mode: Option<kite_crypto::ProtectionMode>,
    /// Usage permissions preserved from the unlocked encrypted PDF.
    pub unlocked_permissions: Option<kite_crypto::PdfPermissions>,
}

/// Split-pane layout state for side-by-side or stacked comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitState {
    /// Whether split-pane mode is currently visible.
    pub enabled: bool,
    /// Divider orientation (`Horizontal` or `Vertical`).
    pub orientation: SplitOrientation,
    /// Fractional size of the primary pane clamped to `0.2..=0.8`.
    pub ratio: f32,
    /// Pane that currently receives keyboard and toolbar commands.
    pub active_pane: PaneId,
    /// Tab assigned to the primary pane.
    pub primary_tab: Option<TabId>,
    /// Tab assigned to the secondary pane.
    pub secondary_tab: Option<TabId>,
}

impl Default for SplitState {
    fn default() -> Self {
        Self {
            enabled: false,
            orientation: SplitOrientation::default(),
            ratio: DEFAULT_SPLIT_RATIO,
            active_pane: PaneId::Primary,
            primary_tab: None,
            secondary_tab: None,
        }
    }
}

/// Floating Exam-Mode Pin Snippet card positioned over the reading canvas.
#[derive(Debug, Clone, PartialEq)]
pub struct PinSnippetItem {
    /// Source document, page, region, and opacity specification.
    pub spec: PinSnippetSpec,
    /// Left offset in viewport pixels.
    pub x_px: f32,
    /// Top offset in viewport pixels.
    pub y_px: f32,
    /// Card width in viewport pixels.
    pub width_px: f32,
    /// Card height in viewport pixels.
    pub height_px: f32,
    /// User-visible card label.
    pub title: String,
}

/// User theme mode controlling light/dark UI appearance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ThemePreference {
    /// Automatically follow the host OS dark/light preference.
    #[default]
    System,
    /// Force crisp macOS-inspired light surfaces.
    Light,
    /// Force layered obsidian dark surfaces.
    Dark,
}

impl ThemePreference {
    /// Converts this theme preference to its Slint UI index (`0=System`, `1=Light`, `2=Dark`).
    pub fn to_index(self) -> i32 {
        match self {
            Self::System => 0,
            Self::Light => 1,
            Self::Dark => 2,
        }
    }

    /// Advances `System -> Light -> Dark -> System`.
    #[must_use]
    pub fn cycle(self) -> Self {
        match self {
            Self::System => Self::Light,
            Self::Light => Self::Dark,
            Self::Dark => Self::System,
        }
    }
}

/// User-selectable adaptive 5-stop color theme presets for `KitePDF`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum AccentPreset {
    /// Deep Ocean (`#E0F7FF` -> `#0A1A4A`) — default signature `KitePDF` palette.
    #[default]
    #[serde(alias = "KiteBlue")]
    DeepOcean,
    /// Aurora Night (`#0B1033` -> `#D6FFE9`) — cosmic twilight with mint glow.
    #[serde(alias = "Indigo")]
    AuroraNight,
    /// Matcha Latte (`#F7F3E3` -> `#24452C`) — warm paper cream and forest sage.
    #[serde(alias = "Mint")]
    MatchaLatte,
    /// Coral Reef (`#FFE5D9` -> `#6B1E4F`) — warm peach sunset and deep plum.
    #[serde(alias = "Coral")]
    CoralReef,
    /// Grape Soda (`#F3E8FF` -> `#2E1065`) — electric lavender and royal amethyst.
    GrapeSoda,
    /// Neon Citrus (`#F4FF61` -> `#0A5C7A`) — high-voltage lime and deep teal.
    #[serde(alias = "Teal")]
    NeonCitrus,
}

impl AccentPreset {
    /// Converts this accent preset to its Slint UI index (`0..=5`).
    #[must_use]
    pub fn to_index(self) -> i32 {
        match self {
            Self::DeepOcean => 0,
            Self::AuroraNight => 1,
            Self::MatchaLatte => 2,
            Self::CoralReef => 3,
            Self::GrapeSoda => 4,
            Self::NeonCitrus => 5,
        }
    }

    /// Resolves a Slint UI index (`0..=5`) into an [`AccentPreset`].
    #[must_use]
    pub fn from_index(index: i32) -> Option<Self> {
        match index {
            0 => Some(Self::DeepOcean),
            1 => Some(Self::AuroraNight),
            2 => Some(Self::MatchaLatte),
            3 => Some(Self::CoralReef),
            4 => Some(Self::GrapeSoda),
            5 => Some(Self::NeonCitrus),
            _ => None,
        }
    }

    /// Returns the human-readable palette name shown in setup and theme selectors.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::DeepOcean => "Deep Ocean",
            Self::AuroraNight => "Aurora Night",
            Self::MatchaLatte => "Matcha Latte",
            Self::CoralReef => "Coral Reef",
            Self::GrapeSoda => "Grape Soda",
            Self::NeonCitrus => "Neon Citrus",
        }
    }

    /// Cycles through all six curated 5-stop accent palettes.
    #[must_use]
    pub fn cycle(self) -> Self {
        match self {
            Self::DeepOcean => Self::AuroraNight,
            Self::AuroraNight => Self::MatchaLatte,
            Self::MatchaLatte => Self::CoralReef,
            Self::CoralReef => Self::GrapeSoda,
            Self::GrapeSoda => Self::NeonCitrus,
            Self::NeonCitrus => Self::DeepOcean,
        }
    }
}

/// Complete pure-Rust workspace state for tabs, split panes, pins, and UI toggles.
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent workspace UI & handwriting conversion flags"
)]
pub struct WorkspaceState {
    /// Ordered list of open document tabs.
    pub tabs: Vec<TabDocument>,
    /// Currently selected tab in the active pane.
    pub active_tab: Option<TabId>,
    /// Dual-pane comparison layout state.
    pub split: SplitState,
    /// Floating Exam-Mode Pin Snippet cards.
    pub pins: Vec<PinSnippetItem>,
    /// Theme preference (`System`, `Light`, or `Dark`, defaulting to `System`).
    pub theme_preference: ThemePreference,
    /// Curated macOS-style vivid accent tint.
    pub accent_preset: AccentPreset,
    /// Fallback/explicit dark-mode flag synchronized with `theme_preference`.
    pub dark_mode: bool,
    /// Whether the outline/search sidebar is expanded (defaults to `false`).
    pub sidebar_open: bool,
    /// Whether distraction-free Zen mode is enabled (defaults to `false`).
    pub zen_mode: bool,
    /// Whether live pen-up strokes automatically beautify into crisp symbols/text.
    pub auto_beautify_writing: bool,
    /// Up to 5 recently opened local PDF paths (most recent first).
    pub recent_files: Vec<PathBuf>,
    nav_histories: HashMap<TabId, TabNavHistory>,
    next_tab_id: TabId,
}

impl Default for WorkspaceState {
    fn default() -> Self {
        Self {
            tabs: Vec::new(),
            active_tab: None,
            split: SplitState::default(),
            pins: Vec::new(),
            theme_preference: ThemePreference::default(),
            accent_preset: AccentPreset::default(),
            dark_mode: true,
            sidebar_open: false,
            zen_mode: false,
            auto_beautify_writing: false,
            recent_files: Vec::new(),
            nav_histories: HashMap::new(),
            next_tab_id: 1,
        }
    }
}

impl WorkspaceState {
    /// Creates a new default workspace state with dark mode enabled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a file path in [`Self::recent_files`] (most-recent first, capped at 5).
    pub fn record_recent_file(&mut self, path: &Path) {
        self.recent_files.retain(|p| p != path);
        self.recent_files.insert(0, path.to_path_buf());
        if self.recent_files.len() > 5 {
            self.recent_files.truncate(5);
        }
    }

    /// Opens a document in a new tab, activates it, and returns its assigned [`TabId`].
    pub fn open_tab(
        &mut self,
        doc_id: DocId,
        path: Option<PathBuf>,
        metadata: &DocumentMetadata,
        pages: Vec<PageMetrics>,
        outline: Vec<OutlineNode>,
    ) -> TabId {
        let tab_id = self.next_tab_id;
        self.next_tab_id = self.next_tab_id.saturating_add(1);

        let title = derive_tab_title(metadata, path.as_deref());
        let pages_len_u32 = u32::try_from(pages.len()).unwrap_or(u32::MAX);
        let page_count = metadata.page_count.max(pages_len_u32);

        let tab = TabDocument {
            tab_id,
            doc_id,
            path,
            title,
            page_count,
            pages,
            outline,
            current_page: 0,
            scroll_x_px: 0.0,
            scroll_y_px: 0.0,
            zoom: ZoomMode::default(),
            effective_zoom_pct: 100,
            rotation_steps_cw: 0,
            reading_mode: ReadingMode::default(),
            preset: RenderPreset::default(),
            scan_clean: false,
            page_dark_mode: false,
            annotations: SketchDocument::new(),
            undo_redo: UndoRedoStack::new(),
            source_bytes: None,
            dirty: false,
            was_encrypted: false,
            unlocked_passcode: None,
            unlocked_encrypt_mode: None,
            unlocked_permissions: None,
        };

        self.tabs.push(tab);
        self.active_tab = Some(tab_id);

        if self.split.enabled && self.split.active_pane == PaneId::Secondary {
            self.split.secondary_tab = Some(tab_id);
        } else {
            self.split.primary_tab = Some(tab_id);
        }

        tab_id
    }

    /// Closes the tab identified by `tab_id` and returns its [`DocId`] if found.
    pub fn close_tab(&mut self, tab_id: TabId) -> Option<DocId> {
        let idx = self.tabs.iter().position(|t| t.tab_id == tab_id)?;
        let removed = self.tabs.remove(idx);
        self.nav_histories.remove(&tab_id);

        let fallback_tab = if self.tabs.is_empty() {
            None
        } else {
            let next_idx = idx.min(self.tabs.len().saturating_sub(1));
            self.tabs.get(next_idx).map(|t| t.tab_id)
        };

        if self.active_tab == Some(tab_id) {
            self.active_tab = fallback_tab;
        }

        if self.split.primary_tab == Some(tab_id) {
            self.split.primary_tab = self.active_tab.or(fallback_tab);
        }
        if self.split.secondary_tab == Some(tab_id) {
            self.split.secondary_tab = self
                .tabs
                .iter()
                .map(|t| t.tab_id)
                .find(|&id| Some(id) != self.split.primary_tab)
                .or(fallback_tab);
        }

        if self.tabs.is_empty() {
            self.split.enabled = false;
            self.split.active_pane = PaneId::Primary;
            self.split.primary_tab = None;
            self.split.secondary_tab = None;
        }

        Some(removed.doc_id)
    }

    /// Moves a tab from `from_idx` to `to_idx`. Returns `false` if either index is out of bounds.
    pub fn reorder_tab(&mut self, from_idx: usize, to_idx: usize) -> bool {
        if from_idx >= self.tabs.len() || to_idx >= self.tabs.len() {
            return false;
        }
        if from_idx != to_idx {
            let tab = self.tabs.remove(from_idx);
            self.tabs.insert(to_idx, tab);
        }
        true
    }

    /// Activates the tab identified by `tab_id` in the active pane.
    ///
    /// Returns `false` if no open tab has `tab_id`.
    pub fn select_tab(&mut self, tab_id: TabId) -> bool {
        if !self.tabs.iter().any(|t| t.tab_id == tab_id) {
            return false;
        }
        self.active_tab = Some(tab_id);
        match self.split.active_pane {
            PaneId::Primary => self.split.primary_tab = Some(tab_id),
            PaneId::Secondary => {
                if self.split.enabled {
                    self.split.secondary_tab = Some(tab_id);
                } else {
                    self.split.primary_tab = Some(tab_id);
                }
            }
        }
        true
    }

    /// Returns a reference to the currently active tab document, if any.
    pub fn active_tab_doc(&self) -> Option<&TabDocument> {
        let active_id = self.active_tab?;
        self.tabs.iter().find(|t| t.tab_id == active_id)
    }

    /// Returns a mutable reference to the currently active tab document, if any.
    pub fn active_tab_doc_mut(&mut self) -> Option<&mut TabDocument> {
        let active_id = self.active_tab?;
        self.tabs.iter_mut().find(|t| t.tab_id == active_id)
    }

    /// Returns the active tab if it has unsaved changes, or the first dirty open tab.
    pub fn active_or_any_dirty_tab(&self) -> Option<&TabDocument> {
        if let Some(active) = self.active_tab_doc() {
            if active.dirty {
                return Some(active);
            }
        }
        self.tabs.iter().find(|t| t.dirty)
    }

    /// Returns `(tab_id, title)` pairs for all open tabs that have unsaved changes.
    pub fn dirty_tabs(&self) -> Vec<(TabId, String)> {
        self.tabs
            .iter()
            .filter(|t| t.dirty)
            .map(|t| (t.tab_id, t.title.clone()))
            .collect()
    }

    /// Records a Back navigation jump origin `from` for `tab_id` if the tab is open.
    pub fn record_nav_jump(&mut self, tab_id: TabId, from: NavJumpEntry) {
        if !self.tabs.iter().any(|t| t.tab_id == tab_id) {
            return;
        }
        self.nav_histories
            .entry(tab_id)
            .or_default()
            .record_nav_jump(from);
    }

    /// Jumps Back in `tab_id`'s history, recording `current` onto the Forward stack.
    pub fn jump_back(&mut self, tab_id: TabId, current: NavJumpEntry) -> Option<NavJumpEntry> {
        self.nav_histories.get_mut(&tab_id)?.jump_back(current)
    }

    /// Jumps Forward in `tab_id`'s history, recording `current` onto the Back stack.
    pub fn jump_forward(&mut self, tab_id: TabId, current: NavJumpEntry) -> Option<NavJumpEntry> {
        self.nav_histories.get_mut(&tab_id)?.jump_forward(current)
    }

    /// Returns `true` if `tab_id` has at least one Back navigation jump entry.
    #[must_use]
    pub fn can_go_back(&self, tab_id: TabId) -> bool {
        self.nav_histories
            .get(&tab_id)
            .is_some_and(TabNavHistory::can_go_back)
    }

    /// Returns `true` if `tab_id` has at least one Forward navigation jump entry.
    #[must_use]
    pub fn can_go_forward(&self, tab_id: TabId) -> bool {
        self.nav_histories
            .get(&tab_id)
            .is_some_and(TabNavHistory::can_go_forward)
    }

    /// Returns an immutable reference to `tab_id`'s navigation jump history, if any.
    #[must_use]
    pub fn nav_history(&self, tab_id: TabId) -> Option<&TabNavHistory> {
        self.nav_histories.get(&tab_id)
    }

    /// Returns a reference to the tab assigned to `pane`, if any.
    pub fn tab_for_pane(&self, pane: PaneId) -> Option<&TabDocument> {
        if self.tabs.is_empty() {
            return None;
        }
        let tab_id = match pane {
            PaneId::Primary => {
                if self.split.enabled {
                    self.split.primary_tab
                } else {
                    self.split.primary_tab.or(self.active_tab)
                }
            }
            PaneId::Secondary => self.split.secondary_tab,
        }?;
        self.tabs.iter().find(|t| t.tab_id == tab_id)
    }

    /// Returns a mutable reference to the tab assigned to `pane`, if any.
    pub fn tab_for_pane_mut(&mut self, pane: PaneId) -> Option<&mut TabDocument> {
        if self.tabs.is_empty() {
            return None;
        }
        let tab_id = match pane {
            PaneId::Primary => {
                if self.split.enabled {
                    self.split.primary_tab
                } else {
                    self.split.primary_tab.or(self.active_tab)
                }
            }
            PaneId::Secondary => self.split.secondary_tab,
        }?;
        self.tabs.iter_mut().find(|t| t.tab_id == tab_id)
    }

    /// Assigns `tab_id` to `pane`. Returns `false` if `tab_id` does not exist.
    pub fn set_pane_tab(&mut self, pane: PaneId, tab_id: TabId) -> bool {
        if !self.tabs.iter().any(|t| t.tab_id == tab_id) {
            return false;
        }
        match pane {
            PaneId::Primary => self.split.primary_tab = Some(tab_id),
            PaneId::Secondary => self.split.secondary_tab = Some(tab_id),
        }
        if self.split.active_pane == pane {
            self.active_tab = Some(tab_id);
        }
        true
    }

    /// Toggles split-pane mode or switches its orientation.
    ///
    /// - When `orientation` is `None`, flips `split.enabled`.
    /// - When `orientation` is `Some(o)`, enables split mode with `o` if disabled or
    ///   using a different orientation, and disables split mode if already using `o`.
    pub fn toggle_split(&mut self, orientation: Option<SplitOrientation>) {
        match orientation {
            None => {
                self.split.enabled = !self.split.enabled;
            }
            Some(orient) => {
                if self.split.enabled && self.split.orientation == orient {
                    self.split.enabled = false;
                } else {
                    self.split.enabled = true;
                    self.split.orientation = orient;
                }
            }
        }

        if self.split.enabled {
            if self.split.primary_tab.is_none() {
                self.split.primary_tab = self
                    .active_tab
                    .filter(|&id| Some(id) != self.split.secondary_tab)
                    .or_else(|| {
                        self.tabs
                            .iter()
                            .map(|t| t.tab_id)
                            .find(|&id| Some(id) != self.split.secondary_tab)
                    })
                    .or(self.active_tab)
                    .or(self.split.secondary_tab);
            }
            if self.split.secondary_tab.is_none() {
                self.split.secondary_tab = self
                    .tabs
                    .iter()
                    .map(|t| t.tab_id)
                    .find(|&id| Some(id) != self.split.primary_tab)
                    .or(self.split.primary_tab);
            }
        } else {
            self.split.active_pane = PaneId::Primary;
            if let Some(primary) = self.split.primary_tab {
                self.active_tab = Some(primary);
            } else if let Some(secondary) = self.split.secondary_tab {
                self.split.primary_tab = Some(secondary);
                self.split.secondary_tab = None;
                self.active_tab = Some(secondary);
            }
        }
    }

    /// Closes one split pane and collapses the workspace back to single-pane mode.
    ///
    /// Returns `false` if split mode is not currently enabled.
    pub fn close_split_pane(&mut self, pane: PaneId) -> bool {
        if !self.split.enabled {
            return false;
        }
        match pane {
            PaneId::Secondary => {
                self.split.enabled = false;
                self.split.active_pane = PaneId::Primary;
                if let Some(p) = self.split.primary_tab {
                    self.active_tab = Some(p);
                }
            }
            PaneId::Primary => {
                if self.split.secondary_tab.is_some() {
                    self.split.primary_tab = self.split.secondary_tab;
                    self.split.secondary_tab = None;
                }
                self.split.enabled = false;
                self.split.active_pane = PaneId::Primary;
                self.active_tab = self.split.primary_tab;
            }
        }
        true
    }

    /// Updates the split divider ratio, clamping finite values to `0.2..=0.8`.
    pub fn set_split_ratio(&mut self, ratio: f32) {
        if ratio.is_finite() {
            self.split.ratio = ratio.clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
        }
    }

    /// Computes the clamped effective zoom percentage (`MIN_ZOOM_PCT..=MAX_ZOOM_PCT`)
    /// for a given [`ZoomMode`], page metrics, clockwise rotation, and viewport size.
    pub fn compute_effective_zoom_pct(
        mode: ZoomMode,
        page: &PageMetrics,
        rotation_steps_cw: u8,
        viewport_width_px: f32,
        viewport_height_px: f32,
    ) -> u16 {
        match mode {
            ZoomMode::CustomPct(pct) => pct.clamp(MIN_ZOOM_PCT, MAX_ZOOM_PCT),
            ZoomMode::FitWidth => {
                let (eff_width_pt, _) = oriented_page_points(page, rotation_steps_cw);
                if !eff_width_pt.is_finite()
                    || eff_width_pt <= 0.0
                    || !viewport_width_px.is_finite()
                    || viewport_width_px <= 0.0
                {
                    return 100;
                }
                round_and_clamp_zoom_pct((viewport_width_px / eff_width_pt) * 100.0)
            }
            ZoomMode::FitPage => {
                let (eff_width_pt, eff_height_pt) = oriented_page_points(page, rotation_steps_cw);
                if !eff_width_pt.is_finite()
                    || !eff_height_pt.is_finite()
                    || eff_width_pt <= 0.0
                    || eff_height_pt <= 0.0
                    || !viewport_width_px.is_finite()
                    || !viewport_height_px.is_finite()
                    || viewport_width_px <= 0.0
                    || viewport_height_px <= 0.0
                {
                    return 100;
                }
                let scale_w = viewport_width_px / eff_width_pt;
                let scale_h = viewport_height_px / eff_height_pt;
                round_and_clamp_zoom_pct(scale_w.min(scale_h) * 100.0)
            }
            _ => 100,
        }
    }

    /// Applies `mode` to the tab displayed in `pane` and updates its effective zoom percentage.
    pub fn set_pane_zoom(
        &mut self,
        pane: PaneId,
        mode: ZoomMode,
        viewport_width_px: f32,
        viewport_height_px: f32,
    ) -> Option<u16> {
        let tab = self.tab_for_pane_mut(pane)?;
        let current_page_idx = usize::try_from(tab.current_page).ok();
        let page_opt = current_page_idx
            .and_then(|idx| tab.pages.get(idx))
            .or_else(|| tab.pages.first());

        let effective = match (mode, page_opt) {
            (ZoomMode::CustomPct(pct), _) => pct.clamp(MIN_ZOOM_PCT, MAX_ZOOM_PCT),
            (_, Some(active_page)) => Self::compute_effective_zoom_pct(
                mode,
                active_page,
                tab.rotation_steps_cw,
                viewport_width_px,
                viewport_height_px,
            ),
            (_, None) => 100,
        };

        tab.zoom = mode;
        tab.effective_zoom_pct = effective;
        Some(effective)
    }

    /// Rotates the tab displayed in `pane` clockwise by 90 degrees.
    pub fn rotate_pane_cw(&mut self, pane: PaneId) {
        if let Some(tab) = self.tab_for_pane_mut(pane) {
            tab.rotation_steps_cw = (tab.rotation_steps_cw + 1) % 4;
        }
    }

    /// Sets the reading layout mode for the tab displayed in `pane`.
    pub fn set_reading_mode(&mut self, pane: PaneId, mode: ReadingMode) {
        if let Some(tab) = self.tab_for_pane_mut(pane) {
            tab.reading_mode = mode;
        }
    }

    /// Sets the rendering optimization preset for the tab displayed in `pane`.
    pub fn set_preset(&mut self, pane: PaneId, preset: RenderPreset) {
        if let Some(tab) = self.tab_for_pane_mut(pane) {
            tab.preset = preset;
        }
    }

    /// Adds a floating Exam-Mode Pin Snippet card, clamping its opacity to `0.2..=1.0`.
    pub fn add_pin(&mut self, mut pin: PinSnippetItem) {
        pin.spec.opacity = clamp_pin_opacity(pin.spec.opacity);
        self.pins.push(pin);
    }

    /// Moves the Pin Snippet card matching `id` by `(dx, dy)` within `(bounds_w, bounds_h)`.
    pub fn move_pin(&mut self, id: u64, dx: f32, dy: f32, bounds_w: f32, bounds_h: f32) {
        let Some(pin) = self.pins.iter_mut().find(|p| p.spec.id == id) else {
            return;
        };
        let safe_bounds_w = if bounds_w.is_finite() {
            bounds_w.max(0.0)
        } else {
            0.0
        };
        let safe_bounds_h = if bounds_h.is_finite() {
            bounds_h.max(0.0)
        } else {
            0.0
        };
        let max_x = (safe_bounds_w - pin.width_px).max(0.0);
        let max_y = (safe_bounds_h - pin.height_px).max(0.0);
        let delta_x = if dx.is_finite() { dx } else { 0.0 };
        let delta_y = if dy.is_finite() { dy } else { 0.0 };

        pin.x_px = (pin.x_px + delta_x).clamp(0.0, max_x);
        pin.y_px = (pin.y_px + delta_y).clamp(0.0, max_y);
    }

    /// Resizes the Pin Snippet card matching `id` by `(dw, dh)` within `(bounds_w, bounds_h)`.
    pub fn resize_pin(&mut self, id: u64, dw: f32, dh: f32, bounds_w: f32, bounds_h: f32) {
        let Some(pin) = self.pins.iter_mut().find(|p| p.spec.id == id) else {
            return;
        };
        let safe_bounds_w = if bounds_w.is_finite() {
            bounds_w.max(1.0)
        } else {
            MIN_PIN_EXTENT_PX
        };
        let safe_bounds_h = if bounds_h.is_finite() {
            bounds_h.max(1.0)
        } else {
            MIN_PIN_EXTENT_PX
        };
        let min_w = MIN_PIN_EXTENT_PX.min(safe_bounds_w);
        let min_h = MIN_PIN_EXTENT_PX.min(safe_bounds_h);
        let max_w = (safe_bounds_w - pin.x_px).max(min_w);
        let max_h = (safe_bounds_h - pin.y_px).max(min_h);

        if dw.is_finite() {
            pin.width_px = (pin.width_px + dw).clamp(min_w, max_w);
        }
        if dh.is_finite() {
            pin.height_px = (pin.height_px + dh).clamp(min_h, max_h);
        }
    }

    /// Sets the opacity of the Pin Snippet card matching `id`, clamped to `0.2..=1.0`.
    pub fn set_pin_opacity(&mut self, id: u64, opacity: f32) {
        if !opacity.is_finite() {
            return;
        }
        if let Some(pin) = self.pins.iter_mut().find(|p| p.spec.id == id) {
            pin.spec.opacity = opacity.clamp(MIN_PIN_OPACITY, MAX_PIN_OPACITY);
        }
    }

    /// Removes the Pin Snippet card matching `id`. Returns `true` if a card was removed.
    pub fn remove_pin(&mut self, id: u64) -> bool {
        let Some(idx) = self.pins.iter().position(|p| p.spec.id == id) else {
            return false;
        };
        self.pins.remove(idx);
        true
    }

    /// Captures a serializable [`SessionSnapshot`] representing a clean exit (`unclean_exit: false`).
    pub fn to_snapshot(&self) -> SessionSnapshot {
        self.build_snapshot(SessionExitMarker::Clean)
    }

    /// Captures a serializable [`SessionSnapshot`] marked active (`unclean_exit: true`) for crash recovery.
    pub fn to_active_snapshot(&self) -> SessionSnapshot {
        self.build_snapshot(SessionExitMarker::ActiveOrUnclean)
    }

    fn build_snapshot(&self, exit_marker: SessionExitMarker) -> SessionSnapshot {
        let mut open_paths = Vec::new();
        let mut tabs = Vec::new();
        let mut active_index = 0usize;

        for tab in &self.tabs {
            if let Some(ref path) = tab.path {
                if self.active_tab == Some(tab.tab_id) {
                    active_index = open_paths.len();
                }
                open_paths.push(path.clone());
                tabs.push(SessionTabState {
                    path: path.clone(),
                    page_index: tab.current_page,
                    zoom_pct: tab.effective_zoom_pct,
                });
            }
        }

        SessionSnapshot {
            open_paths,
            tabs,
            active_index,
            dark_mode: self.dark_mode,
            theme_mode: Some(self.theme_preference),
            accent: self.accent_preset,
            auto_beautify_writing: self.auto_beautify_writing,
            recent_files: self.recent_files.clone(),
            unclean_exit: exit_marker == SessionExitMarker::ActiveOrUnclean,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionExitMarker {
    Clean,
    ActiveOrUnclean,
}

const fn default_session_zoom_pct() -> u16 {
    100
}

/// Serializable per-tab reading state for crash-safe session recovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionTabState {
    /// Local PDF file path.
    pub path: PathBuf,
    /// Zero-based active page index at snapshot time.
    #[serde(default)]
    pub page_index: PageIndex,
    /// Effective zoom percentage (`25..=600`).
    #[serde(default = "default_session_zoom_pct")]
    pub zoom_pct: u16,
}

/// Serializable workspace session snapshot for crash-safe tab restoration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSnapshot {
    /// Ordered file paths of open tabs at snapshot time (kept for backward compatibility).
    pub open_paths: Vec<PathBuf>,
    /// Per-tab path, page index, and zoom state at snapshot time.
    #[serde(default)]
    pub tabs: Vec<SessionTabState>,
    /// Zero-based index into `open_paths` of the active tab.
    pub active_index: usize,
    /// Persisted dark-mode preference (kept for backward compatibility).
    pub dark_mode: bool,
    /// Persisted 3-way theme mode (`System`, `Light`, or `Dark`).
    #[serde(default)]
    pub theme_mode: Option<ThemePreference>,
    /// Persisted macOS accent tint preset.
    #[serde(default)]
    pub accent: AccentPreset,
    /// Whether live pen-up handwriting conversion is enabled.
    #[serde(default)]
    pub auto_beautify_writing: bool,
    /// Most recently opened local PDF paths (capped at 5).
    #[serde(default)]
    pub recent_files: Vec<PathBuf>,
    /// True while a session is running cleanly or left behind by an unclean/forced exit.
    #[serde(default)]
    pub unclean_exit: bool,
}

impl SessionSnapshot {
    /// Returns per-tab saved state, falling back cleanly to `open_paths` for legacy snapshots.
    pub fn effective_tabs(&self) -> Vec<SessionTabState> {
        if !self.tabs.is_empty() {
            return self.tabs.clone();
        }
        self.open_paths
            .iter()
            .cloned()
            .map(|path| SessionTabState {
                path,
                page_index: 0,
                zoom_pct: 100,
            })
            .collect()
    }
}

/// Persists `snap` as pretty-printed JSON at `path`, creating parent directories if needed.
///
/// # Errors
/// Returns an [`io::Error`] if serialization, directory creation, or file writing fails.
pub fn save_session(path: &Path, snap: &SessionSnapshot) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let bytes = serde_json::to_vec_pretty(snap).map_err(io::Error::other)?;
    crate::toolkit_bridge::atomic_write_bytes(path, &bytes)
}

/// Loads a [`SessionSnapshot`] from a JSON file at `path`.
///
/// Always forces `auto_beautify_writing` to `false` on load so live pen-up
/// handwriting beautification never activates unexpectedly across sessions.
///
/// # Errors
/// Returns an [`io::Error`] if the file cannot be read or contains invalid JSON.
pub fn load_session(path: &Path) -> io::Result<SessionSnapshot> {
    let bytes = fs::read(path)?;
    let mut snapshot: SessionSnapshot = serde_json::from_slice(&bytes)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    snapshot.auto_beautify_writing = false;
    Ok(snapshot)
}

fn derive_tab_title(metadata: &DocumentMetadata, path: Option<&Path>) -> String {
    if let Some(ref title) = metadata.title {
        let trimmed = title.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    if let Some(file_path) = path {
        if let Some(name) = file_path.file_name().and_then(|n| n.to_str()) {
            if !name.is_empty() {
                return name.to_owned();
            }
        }
    }
    "Untitled Document".to_owned()
}

fn oriented_page_points(page: &PageMetrics, rotation_steps_cw: u8) -> (f32, f32) {
    if rotation_steps_cw % 2 == 1 {
        (page.height_pt, page.width_pt)
    } else {
        (page.width_pt, page.height_pt)
    }
}

fn round_and_clamp_zoom_pct(raw_pct: f32) -> u16 {
    if !raw_pct.is_finite() {
        return 100;
    }
    let clamped = raw_pct
        .round()
        .clamp(f32::from(MIN_ZOOM_PCT), f32::from(MAX_ZOOM_PCT));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped is verified finite, rounded, and bounded within MIN_ZOOM_PCT..=MAX_ZOOM_PCT"
    )]
    let zoom_u16 = clamped as u16;
    zoom_u16
}

fn clamp_pin_opacity(opacity: f32) -> f32 {
    if opacity.is_finite() {
        opacity.clamp(MIN_PIN_OPACITY, MAX_PIN_OPACITY)
    } else {
        MAX_PIN_OPACITY
    }
}

#[cfg(test)]
mod tests {
    use kite_core_types::PageRectPt;

    use super::*;

    fn sample_page(width_pt: f32, height_pt: f32) -> PageMetrics {
        PageMetrics {
            page_index: 0,
            width_pt,
            height_pt,
            rotation_deg: 0,
        }
    }

    fn sample_meta(title: Option<&str>, page_count: u32) -> DocumentMetadata {
        DocumentMetadata {
            title: title.map(str::to_owned),
            page_count,
            ..DocumentMetadata::default()
        }
    }

    #[test]
    fn tab_lifecycle_open_reorder_select_and_close() {
        let mut ws = WorkspaceState::new();
        assert!(ws.dark_mode, "workspace defaults to dark mode");
        assert!(!ws.sidebar_open, "sidebar defaults closed");
        assert!(!ws.zen_mode, "zen mode defaults disabled");

        let t1 = ws.open_tab(
            10,
            Some(PathBuf::from("/docs/alpha.pdf")),
            &sample_meta(None, 4),
            vec![sample_page(600.0, 800.0)],
            Vec::new(),
        );
        let t2 = ws.open_tab(
            20,
            Some(PathBuf::from("/docs/beta.pdf")),
            &sample_meta(Some("Beta Paper"), 2),
            vec![sample_page(600.0, 800.0)],
            Vec::new(),
        );

        assert_eq!(ws.tabs.len(), 2);
        assert_eq!(ws.active_tab, Some(t2));
        assert_eq!(ws.tabs[0].title, "alpha.pdf");
        assert_eq!(ws.tabs[1].title, "Beta Paper");

        assert!(ws.reorder_tab(1, 0), "valid reorder succeeds");
        assert_eq!(ws.tabs[0].tab_id, t2);
        assert!(!ws.reorder_tab(0, 99), "out-of-bounds reorder fails");

        assert!(ws.select_tab(t1), "existing tab selection succeeds");
        assert_eq!(ws.active_tab_doc().map(|t| t.doc_id), Some(10));
        assert!(!ws.select_tab(9999), "unknown tab selection fails");

        assert_eq!(ws.close_tab(t1), Some(10));
        assert_eq!(ws.active_tab, Some(t2));
        assert_eq!(ws.close_tab(t2), Some(20));
        assert_eq!(ws.active_tab, None);
        assert!(ws.tabs.is_empty(), "all tabs closed");
    }

    #[test]
    fn split_pane_zoom_rotation_and_presets() {
        let mut ws = WorkspaceState::new();
        let t1 = ws.open_tab(
            1,
            None,
            &sample_meta(Some("Doc A"), 1),
            vec![sample_page(500.0, 1000.0)],
            Vec::new(),
        );
        let t2 = ws.open_tab(
            2,
            None,
            &sample_meta(Some("Doc B"), 1),
            vec![sample_page(800.0, 600.0)],
            Vec::new(),
        );

        assert!(ws.set_pane_tab(PaneId::Primary, t1));
        assert!(ws.set_pane_tab(PaneId::Secondary, t2));
        ws.toggle_split(Some(SplitOrientation::Horizontal));
        assert!(ws.split.enabled, "split enabled");
        ws.set_split_ratio(0.95);
        assert!(
            (ws.split.ratio - 0.8).abs() < 1e-5,
            "split ratio clamped to 0.8"
        );
        ws.set_split_ratio(0.05);
        assert!(
            (ws.split.ratio - 0.2).abs() < 1e-5,
            "split ratio clamped to 0.2"
        );

        let z_width = ws.set_pane_zoom(PaneId::Primary, ZoomMode::FitWidth, 1000.0, 800.0);
        assert_eq!(z_width, Some(200));

        ws.rotate_pane_cw(PaneId::Primary);
        let z_rot = ws.set_pane_zoom(PaneId::Primary, ZoomMode::FitWidth, 1000.0, 800.0);
        assert_eq!(z_rot, Some(100));

        let z_page = ws.set_pane_zoom(PaneId::Secondary, ZoomMode::FitPage, 400.0, 600.0);
        assert_eq!(z_page, Some(50));

        ws.set_reading_mode(PaneId::Secondary, ReadingMode::TwoPageSpread);
        ws.set_preset(PaneId::Secondary, RenderPreset::ScannedNotes);
        let sec = ws.tab_for_pane(PaneId::Secondary).expect("secondary tab");
        assert_eq!(sec.reading_mode, ReadingMode::TwoPageSpread);
        assert_eq!(sec.preset, RenderPreset::ScannedNotes);
    }

    #[test]
    fn pin_snippet_bounds_opacity_and_removal() {
        let mut ws = WorkspaceState::new();
        ws.add_pin(PinSnippetItem {
            spec: PinSnippetSpec {
                id: 7,
                doc_id: 1,
                page_index: 0,
                region_pt: PageRectPt {
                    left: 0.0,
                    top: 0.0,
                    right: 100.0,
                    bottom: 80.0,
                },
                opacity: 1.5,
            },
            x_px: 20.0,
            y_px: 20.0,
            width_px: 200.0,
            height_px: 120.0,
            title: "Theorem 1".to_owned(),
        });

        assert!((ws.pins[0].spec.opacity - 1.0).abs() < 1e-5);
        ws.move_pin(7, 1000.0, -50.0, 500.0, 400.0);
        assert!((ws.pins[0].x_px - 300.0).abs() < 1e-5);
        assert!(ws.pins[0].y_px.abs() < 1e-5);

        ws.resize_pin(7, -500.0, 600.0, 500.0, 400.0);
        assert!((ws.pins[0].width_px - MIN_PIN_EXTENT_PX).abs() < 1e-5);
        assert!((ws.pins[0].height_px - 400.0).abs() < 1e-5);

        ws.set_pin_opacity(7, 0.05);
        assert!((ws.pins[0].spec.opacity - 0.2).abs() < 1e-5);

        assert!(ws.remove_pin(7), "pin removed");
        assert!(!ws.remove_pin(7), "removing missing pin returns false");
    }

    #[test]
    fn session_snapshot_roundtrip() {
        let mut ws = WorkspaceState::new();
        ws.dark_mode = false;
        ws.theme_preference = ThemePreference::Light;
        ws.accent_preset = AccentPreset::AuroraNight;
        let _t1 = ws.open_tab(
            1,
            Some(PathBuf::from("/tmp/one.pdf")),
            &sample_meta(None, 1),
            Vec::new(),
            Vec::new(),
        );
        let _t_mem = ws.open_tab(2, None, &sample_meta(None, 1), Vec::new(), Vec::new());
        let _t2 = ws.open_tab(
            3,
            Some(PathBuf::from("/tmp/two.pdf")),
            &sample_meta(None, 1),
            Vec::new(),
            Vec::new(),
        );

        let snap = ws.to_snapshot();
        assert_eq!(
            snap.open_paths,
            vec![PathBuf::from("/tmp/one.pdf"), PathBuf::from("/tmp/two.pdf")]
        );
        assert_eq!(snap.active_index, 1);
        assert!(!snap.dark_mode, "dark_mode false preserved");
        assert_eq!(snap.theme_mode, Some(ThemePreference::Light));
        assert_eq!(snap.accent, AccentPreset::AuroraNight);

        let temp_file =
            std::env::temp_dir().join(format!("kitepdf_session_test_{}.json", std::process::id()));
        save_session(&temp_file, &snap).expect("save session");
        let loaded = load_session(&temp_file).expect("load session");
        let _ = fs::remove_file(&temp_file);
        assert_eq!(loaded, snap);
    }

    #[test]
    fn theme_and_accent_cycling_roundtrips() {
        let mut t = ThemePreference::default();
        assert_eq!(t, ThemePreference::System);
        t = t.cycle();
        assert_eq!(t, ThemePreference::Light);
        t = t.cycle();
        assert_eq!(t, ThemePreference::Dark);
        t = t.cycle();
        assert_eq!(t, ThemePreference::System);

        let mut a = AccentPreset::default();
        assert_eq!(a, AccentPreset::DeepOcean);
        for (idx, expected) in [
            AccentPreset::AuroraNight,
            AccentPreset::MatchaLatte,
            AccentPreset::CoralReef,
            AccentPreset::GrapeSoda,
            AccentPreset::NeonCitrus,
            AccentPreset::DeepOcean,
        ]
        .into_iter()
        .enumerate()
        {
            a = a.cycle();
            assert_eq!(a, expected);
            assert_eq!(
                AccentPreset::from_index(a.to_index()),
                Some(a),
                "index roundtrip for {idx}"
            );
            assert_ne!(a.label(), "");
        }
        assert!(AccentPreset::from_index(99).is_none());

        let legacy: AccentPreset = serde_json::from_str("\"KiteBlue\"").expect("legacy alias");
        assert_eq!(legacy, AccentPreset::DeepOcean);
        let legacy_teal: AccentPreset = serde_json::from_str("\"Teal\"").expect("legacy alias");
        assert_eq!(legacy_teal, AccentPreset::NeonCitrus);
    }

    #[test]
    fn redacted_secret_and_tab_encryption_defaults() {
        let secret = RedactedSecret(zeroize::Zeroizing::new(String::from("9xK2m4")));
        let debug_str = format!("{secret:?}");
        assert_eq!(debug_str, "[REDACTED]", "debug must redact secret");
        assert!(
            !debug_str.contains("9xK2m4"),
            "debug must never leak secret characters"
        );

        let mut ws = WorkspaceState::new();
        let t1 = ws.open_tab(
            1,
            Some(PathBuf::from("/docs/locked.pdf")),
            &sample_meta(Some("Locked"), 1),
            vec![sample_page(595.0, 842.0)],
            Vec::new(),
        );
        let tab = ws.active_tab_doc().expect("active tab");
        assert_eq!(tab.tab_id, t1);
        assert!(tab.scroll_x_px.abs() < f32::EPSILON, "scroll_x defaults 0");
        assert!(!tab.was_encrypted, "was_encrypted defaults false");
        assert!(tab.unlocked_passcode.is_none());
        assert!(tab.unlocked_encrypt_mode.is_none());
        assert!(tab.unlocked_permissions.is_none());
    }

    #[test]
    fn dirty_tab_helpers_prioritize_active_then_any() {
        let mut ws = WorkspaceState::new();
        let t1 = ws.open_tab(
            1,
            None,
            &sample_meta(Some("First"), 1),
            vec![sample_page(595.0, 842.0)],
            Vec::new(),
        );
        let t2 = ws.open_tab(
            2,
            None,
            &sample_meta(Some("Second"), 1),
            vec![sample_page(595.0, 842.0)],
            Vec::new(),
        );

        assert!(ws.active_or_any_dirty_tab().is_none(), "clean workspace");
        assert!(ws.dirty_tabs().is_empty(), "no dirty tabs initially");

        ws.tabs[0].dirty = true;
        assert_eq!(
            ws.active_or_any_dirty_tab().map(|t| t.tab_id),
            Some(t1),
            "falls back to non-active dirty tab"
        );

        ws.tabs[1].dirty = true;
        assert!(ws.select_tab(t2));
        assert_eq!(
            ws.active_or_any_dirty_tab().map(|t| t.tab_id),
            Some(t2),
            "prefers active dirty tab"
        );
        assert_eq!(
            ws.dirty_tabs(),
            vec![(t1, String::from("First")), (t2, String::from("Second"))]
        );
    }

    #[test]
    fn nav_jump_history_dedup_and_back_forward() {
        let mut ws = WorkspaceState::new();
        let t1 = ws.open_tab(
            1,
            None,
            &sample_meta(Some("History"), 100),
            vec![sample_page(595.0, 842.0)],
            Vec::new(),
        );
        assert!(!ws.can_go_back(t1));
        assert!(!ws.can_go_forward(t1));

        // Deduplicates consecutive jumps on same page within 2.0px
        ws.record_nav_jump(
            t1,
            NavJumpEntry {
                page_index: 2,
                scroll_y_px: 100.0,
            },
        );
        ws.record_nav_jump(
            t1,
            NavJumpEntry {
                page_index: 2,
                scroll_y_px: 101.5,
            },
        );
        assert_eq!(
            ws.nav_history(t1).map(|h| h.back_history.len()),
            Some(1),
            "near-duplicate consecutive jump is deduplicated"
        );

        // Non-finite jump ignored
        ws.record_nav_jump(
            t1,
            NavJumpEntry {
                page_index: 3,
                scroll_y_px: f32::NAN,
            },
        );
        assert_eq!(ws.nav_history(t1).map(|h| h.back_history.len()), Some(1));

        // Jump back & forward swaps current position cleanly
        ws.record_nav_jump(
            t1,
            NavJumpEntry {
                page_index: 5,
                scroll_y_px: 420.0,
            },
        );
        assert!(ws.can_go_back(t1));
        assert!(!ws.can_go_forward(t1));

        let back = ws
            .jump_back(
                t1,
                NavJumpEntry {
                    page_index: 12,
                    scroll_y_px: 980.0,
                },
            )
            .expect("back target");
        assert_eq!(
            back,
            NavJumpEntry {
                page_index: 5,
                scroll_y_px: 420.0,
            }
        );
        assert!(ws.can_go_back(t1));
        assert!(ws.can_go_forward(t1));

        let fwd = ws.jump_forward(t1, back).expect("forward target");
        assert_eq!(
            fwd,
            NavJumpEntry {
                page_index: 12,
                scroll_y_px: 980.0,
            }
        );
        assert!(!ws.can_go_forward(t1));

        // New jump clears forward history
        let _ = ws.jump_back(
            t1,
            NavJumpEntry {
                page_index: 12,
                scroll_y_px: 980.0,
            },
        );
        assert!(ws.can_go_forward(t1));
        ws.record_nav_jump(
            t1,
            NavJumpEntry {
                page_index: 8,
                scroll_y_px: 600.0,
            },
        );
        assert!(!ws.can_go_forward(t1), "new jump clears forward history");
    }

    #[test]
    fn nav_jump_history_cap_and_close_cleanup() {
        let mut ws = WorkspaceState::new();
        let t1 = ws.open_tab(
            1,
            None,
            &sample_meta(Some("HistoryCap"), 120),
            vec![sample_page(595.0, 842.0)],
            Vec::new(),
        );

        // Cap at 64 entries, dropping oldest
        for i in 0_u16..80 {
            ws.record_nav_jump(
                t1,
                NavJumpEntry {
                    page_index: u32::from(i) + 10,
                    scroll_y_px: f32::from(i) * 10.0,
                },
            );
        }
        let hist = ws.nav_history(t1).expect("history present");
        assert_eq!(hist.back_history.len(), 64, "back stack capped at 64");
        assert_eq!(hist.back_history[0].page_index, 10 + 16);
        assert_eq!(hist.back_history[63].page_index, 10 + 79);

        // Closing tab cleans up nav_histories
        assert_eq!(ws.close_tab(t1), Some(1));
        assert!(ws.nav_history(t1).is_none());
    }

    #[test]
    fn cursor_zoom_scroll_anchors_point_under_cursor() {
        // Point under cursor at 100%: doc_x = 120 + 300 = 420, doc_y = 240 + 180 = 420
        // At 200%: doc_x = 840 -> new_sx = 840 - 300 = 540; doc_y = 840 -> new_sy = 840 - 180 = 660
        let (sx, sy) = compute_cursor_zoom_scroll(120.0, 240.0, 100, 200, 300.0, 180.0);
        assert!((sx - 540.0).abs() < 1e-4);
        assert!((sy - 660.0).abs() < 1e-4);

        // Zooming back to 100% restores original scroll
        let (rx, ry) = compute_cursor_zoom_scroll(sx, sy, 200, 100, 300.0, 180.0);
        assert!((rx - 120.0).abs() < 1e-4);
        assert!((ry - 240.0).abs() < 1e-4);

        // Zooming out near origin clamps to 0.0 and ignores non-finite inputs cleanly
        let (cx, cy) = compute_cursor_zoom_scroll(10.0, 10.0, 200, 50, 200.0, 200.0);
        assert!(cx.abs() < 1e-5 && cy.abs() < 1e-5);
        let (nx, ny) = compute_cursor_zoom_scroll(f32::NAN, f32::INFINITY, 0, 100, f32::NAN, 50.0);
        assert!(nx.is_finite() && ny.is_finite());
    }

    #[test]
    fn session_snapshot_tracks_tab_pages_and_unclean_exit_flag() {
        let mut ws = WorkspaceState::new();
        let t1 = ws.open_tab(
            1,
            Some(PathBuf::from("/docs/alpha.pdf")),
            &sample_meta(Some("Alpha"), 12),
            vec![sample_page(595.0, 842.0); 12],
            Vec::new(),
        );
        if let Some(t) = ws.tab_for_pane_mut(PaneId::Primary) {
            t.current_page = 7;
            t.effective_zoom_pct = 135;
        }
        let active_snap = ws.to_active_snapshot();
        assert!(active_snap.unclean_exit);
        assert_eq!(active_snap.tabs.len(), 1);
        assert_eq!(active_snap.tabs[0].page_index, 7);
        assert_eq!(active_snap.tabs[0].zoom_pct, 135);
        assert_eq!(active_snap.effective_tabs().len(), 1);
        assert_eq!(t1, 1);

        let clean_snap = ws.to_snapshot();
        assert!(!clean_snap.unclean_exit);

        let legacy_json = r#"{
            "open_paths": ["/docs/legacy.pdf"],
            "active_index": 0,
            "dark_mode": true
        }"#;
        let legacy: SessionSnapshot = serde_json::from_str(legacy_json).expect("parse legacy json");
        assert!(!legacy.unclean_exit);
        let legacy_tabs = legacy.effective_tabs();
        assert_eq!(legacy_tabs.len(), 1);
        assert_eq!(legacy_tabs[0].path, PathBuf::from("/docs/legacy.pdf"));
        assert_eq!(legacy_tabs[0].page_index, 0);
        assert_eq!(legacy_tabs[0].zoom_pct, 100);
    }

    #[test]
    fn load_session_always_forces_auto_beautify_writing_false() {
        let mut ws = WorkspaceState::new();
        ws.auto_beautify_writing = true;
        let _t1 = ws.open_tab(
            1,
            Some(PathBuf::from("/docs/beautify.pdf")),
            &sample_meta(Some("Beautify"), 1),
            Vec::new(),
            Vec::new(),
        );
        let snap = ws.to_snapshot();
        assert!(snap.auto_beautify_writing);

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let temp_file = std::env::temp_dir().join(format!(
            "kitepdf_auto_beautify_restore_{}_{}.json",
            std::process::id(),
            nanos
        ));
        save_session(&temp_file, &snap).expect("save session with auto_beautify_writing=true");

        let raw_json = fs::read_to_string(&temp_file).expect("read saved session JSON");
        assert!(
            raw_json.contains("\"auto_beautify_writing\": true"),
            "serialized JSON contains auto_beautify_writing: true"
        );

        let loaded = load_session(&temp_file).expect("load session");
        let _ = fs::remove_file(&temp_file);
        assert!(
            !loaded.auto_beautify_writing,
            "load_session must force auto_beautify_writing=false on restore"
        );
    }

    #[test]
    fn zero_tab_split_open_into_secondary_and_primary_avoids_duplicate_assignment() {
        let mut ws = WorkspaceState::new();
        assert!(
            !ws.auto_beautify_writing,
            "auto_beautify_writing defaults false"
        );

        // Enable split with zero tabs: neither pane has a document and no deadlock occurs.
        ws.toggle_split(Some(SplitOrientation::Horizontal));
        assert!(ws.split.enabled);
        assert!(ws.tab_for_pane(PaneId::Primary).is_none());
        assert!(ws.tab_for_pane(PaneId::Secondary).is_none());

        // Focus secondary pane and open a document: only secondary_tab is bound.
        ws.split.active_pane = PaneId::Secondary;
        let t_sec = ws.open_tab(
            101,
            Some(PathBuf::from("/docs/secondary.pdf")),
            &sample_meta(Some("Secondary Doc"), 3),
            vec![sample_page(600.0, 800.0)],
            Vec::new(),
        );
        assert_eq!(ws.split.secondary_tab, Some(t_sec));
        assert_eq!(
            ws.split.primary_tab, None,
            "opening into secondary pane must not overwrite empty primary_tab"
        );
        assert!(
            ws.tab_for_pane(PaneId::Primary).is_none(),
            "empty primary pane must not mirror active secondary tab"
        );
        assert_eq!(
            ws.tab_for_pane(PaneId::Secondary).map(|t| t.tab_id),
            Some(t_sec)
        );

        // Focus primary pane and open a document: only primary_tab is bound.
        ws.split.active_pane = PaneId::Primary;
        let t_pri = ws.open_tab(
            102,
            Some(PathBuf::from("/docs/primary.pdf")),
            &sample_meta(Some("Primary Doc"), 5),
            vec![sample_page(600.0, 800.0)],
            Vec::new(),
        );
        assert_eq!(ws.split.primary_tab, Some(t_pri));
        assert_eq!(ws.split.secondary_tab, Some(t_sec));
        assert_eq!(
            ws.tab_for_pane(PaneId::Primary).map(|t| t.tab_id),
            Some(t_pri)
        );
        assert_eq!(
            ws.tab_for_pane(PaneId::Secondary).map(|t| t.tab_id),
            Some(t_sec)
        );
    }

    #[test]
    fn close_split_pane_handles_primary_promotion_and_secondary_collapse() {
        let mut ws = WorkspaceState::new();
        assert!(
            !ws.close_split_pane(PaneId::Primary),
            "closing split pane when split disabled returns false"
        );

        let t1 = ws.open_tab(
            1,
            None,
            &sample_meta(Some("Doc 1"), 1),
            vec![sample_page(600.0, 800.0)],
            Vec::new(),
        );
        let t2 = ws.open_tab(
            2,
            None,
            &sample_meta(Some("Doc 2"), 1),
            vec![sample_page(600.0, 800.0)],
            Vec::new(),
        );

        assert!(ws.set_pane_tab(PaneId::Primary, t1));
        assert!(ws.set_pane_tab(PaneId::Secondary, t2));
        ws.toggle_split(Some(SplitOrientation::Horizontal));
        ws.split.active_pane = PaneId::Secondary;

        // Closing Secondary collapses split and keeps Primary active.
        assert!(ws.close_split_pane(PaneId::Secondary));
        assert!(!ws.split.enabled);
        assert_eq!(ws.split.active_pane, PaneId::Primary);
        assert_eq!(ws.active_tab, Some(t1));
        assert_eq!(ws.split.primary_tab, Some(t1));

        // Re-enable split and close Primary: Secondary promotes into Primary.
        ws.toggle_split(Some(SplitOrientation::Vertical));
        assert!(ws.set_pane_tab(PaneId::Primary, t1));
        assert!(ws.set_pane_tab(PaneId::Secondary, t2));
        assert!(ws.close_split_pane(PaneId::Primary));
        assert!(!ws.split.enabled);
        assert_eq!(ws.split.active_pane, PaneId::Primary);
        assert_eq!(ws.split.primary_tab, Some(t2));
        assert_eq!(ws.split.secondary_tab, None);
        assert_eq!(ws.active_tab, Some(t2));
        assert_eq!(ws.tab_for_pane(PaneId::Primary).map(|t| t.tab_id), Some(t2));
    }

    #[test]
    fn toggle_split_promotes_secondary_only_tab_when_collapsing() {
        let mut ws = WorkspaceState::new();
        ws.toggle_split(Some(SplitOrientation::Horizontal));
        ws.split.active_pane = PaneId::Secondary;
        let t_sec = ws.open_tab(
            10,
            None,
            &sample_meta(Some("Only Secondary"), 1),
            vec![sample_page(600.0, 800.0)],
            Vec::new(),
        );
        assert_eq!(ws.split.primary_tab, None);

        ws.toggle_split(None);
        assert!(!ws.split.enabled);
        assert_eq!(ws.split.active_pane, PaneId::Primary);
        assert_eq!(ws.split.primary_tab, Some(t_sec));
        assert_eq!(ws.active_tab, Some(t_sec));
        assert_eq!(
            ws.tab_for_pane(PaneId::Primary).map(|t| t.tab_id),
            Some(t_sec)
        );
    }
}
