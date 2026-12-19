//! Split-pane UI projection helpers: pane index mapping, header titles,
//! open-target resolution, pane close/toggle transitions, and loading flags.

use crate::workspace::{PaneId, WorkspaceState};

/// Placeholder title displayed in an empty split pane header.
const EMPTY_PANE_TITLE: &str = "No Document";

/// Resolved display titles for both split-pane headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitPaneTitles {
    /// Title of the document in the primary pane, or `"No Document"`.
    pub primary_title: String,
    /// Title of the document in the secondary pane, or `"No Document"`.
    pub secondary_title: String,
}

/// Tracks independent asynchronous PDF loading indicators for each split pane.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PaneLoadingState {
    /// True while a document load is in progress for the primary pane.
    pub primary: bool,
    /// True while a document load is in progress for the secondary pane.
    pub secondary: bool,
}

impl PaneLoadingState {
    /// Marks `pane` as actively loading a PDF off the UI thread.
    pub fn start_loading(&mut self, pane: PaneId) {
        match pane {
            PaneId::Primary => self.primary = true,
            PaneId::Secondary => self.secondary = true,
        }
    }

    /// Marks `pane` as idle after an async PDF open completes or is canceled.
    pub fn finish_loading(&mut self, pane: PaneId) {
        match pane {
            PaneId::Primary => self.primary = false,
            PaneId::Secondary => self.secondary = false,
        }
    }

    /// Returns whether `pane` currently has a document load in progress.
    pub fn get(self, pane: PaneId) -> bool {
        match pane {
            PaneId::Primary => self.primary,
            PaneId::Secondary => self.secondary,
        }
    }
}

/// Converts a [`PaneId`] to its zero-based UI index (`0` = primary, `1` = secondary).
pub fn pane_index(pane: PaneId) -> usize {
    match pane {
        PaneId::Primary => 0,
        PaneId::Secondary => 1,
    }
}

/// Converts a UI integer pane index into a [`PaneId`] (`1` => `Secondary`, otherwise `Primary`).
pub fn pane_from_index(idx: i32) -> PaneId {
    if idx == 1 {
        PaneId::Secondary
    } else {
        PaneId::Primary
    }
}

/// Computes the primary and secondary header titles for `workspace`.
///
/// Empty panes fall back to `"No Document"`.
pub fn header_titles(workspace: &WorkspaceState) -> SplitPaneTitles {
    let primary_title = workspace
        .tab_for_pane(PaneId::Primary)
        .map_or_else(|| String::from(EMPTY_PANE_TITLE), |tab| tab.title.clone());
    let secondary_title = workspace
        .tab_for_pane(PaneId::Secondary)
        .map_or_else(|| String::from(EMPTY_PANE_TITLE), |tab| tab.title.clone());
    SplitPaneTitles {
        primary_title,
        secondary_title,
    }
}

/// Toggles split-pane mode on `workspace` while preserving its active orientation.
pub fn toggle_split(workspace: &mut WorkspaceState) {
    workspace.toggle_split(None);
}

/// Closes the split pane identified by UI `pane_id` (`0` = primary, `1` = secondary).
///
/// Returns `true` if split mode was active and collapsed, or `false` if split mode
/// was already disabled.
pub fn close_pane(workspace: &mut WorkspaceState, pane_id: i32) -> bool {
    workspace.close_split_pane(pane_from_index(pane_id))
}

/// Resolves which [`PaneId`] should receive a newly opened document.
///
/// If `explicit_pane` is `Some(pane)`, that pane is returned verbatim. Otherwise,
/// when split mode is enabled and `primary_tab` is occupied while `secondary_tab`
/// is empty, [`PaneId::Secondary`] is preferred; in all other split states
/// `workspace.split.active_pane` is returned. When split mode is disabled,
/// [`PaneId::Primary`] is returned.
pub fn resolve_open_target_pane(
    workspace: &WorkspaceState,
    explicit_pane: Option<PaneId>,
) -> PaneId {
    if let Some(pane) = explicit_pane {
        return pane;
    }
    if !workspace.split.enabled {
        return PaneId::Primary;
    }
    if workspace.split.primary_tab.is_some() && workspace.split.secondary_tab.is_none() {
        PaneId::Secondary
    } else {
        workspace.split.active_pane
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use kite_core_types::{DocumentMetadata, PageMetrics};

    use super::*;

    fn sample_meta(title: Option<&str>) -> DocumentMetadata {
        DocumentMetadata {
            title: title.map(str::to_owned),
            page_count: 1,
            ..DocumentMetadata::default()
        }
    }

    fn sample_pages() -> Vec<PageMetrics> {
        vec![PageMetrics {
            page_index: 0,
            width_pt: 595.0,
            height_pt: 842.0,
            rotation_deg: 0,
        }]
    }

    #[test]
    fn pane_index_and_loading_state_roundtrip() {
        assert_eq!(pane_index(PaneId::Primary), 0);
        assert_eq!(pane_index(PaneId::Secondary), 1);
        assert_eq!(pane_from_index(0), PaneId::Primary);
        assert_eq!(pane_from_index(1), PaneId::Secondary);
        assert_eq!(pane_from_index(-1), PaneId::Primary);
        assert_eq!(pane_from_index(42), PaneId::Primary);

        let mut loading = PaneLoadingState::default();
        assert!(!loading.get(PaneId::Primary), "primary starts not loading");
        assert!(
            !loading.get(PaneId::Secondary),
            "secondary starts not loading"
        );

        loading.start_loading(PaneId::Secondary);
        assert!(!loading.get(PaneId::Primary));
        assert!(loading.get(PaneId::Secondary));

        loading.start_loading(PaneId::Primary);
        loading.finish_loading(PaneId::Secondary);
        assert!(loading.get(PaneId::Primary));
        assert!(!loading.get(PaneId::Secondary));
    }

    #[test]
    fn header_titles_use_tab_titles_or_no_document_fallback() {
        let mut ws = WorkspaceState::new();
        assert_eq!(
            header_titles(&ws),
            SplitPaneTitles {
                primary_title: String::from("No Document"),
                secondary_title: String::from("No Document"),
            }
        );

        toggle_split(&mut ws);
        ws.split.active_pane = PaneId::Secondary;
        let _t_sec = ws.open_tab(
            1,
            Some(PathBuf::from("/docs/notes.pdf")),
            &sample_meta(Some("Lecture Notes")),
            sample_pages(),
            Vec::new(),
        );
        assert_eq!(
            header_titles(&ws),
            SplitPaneTitles {
                primary_title: String::from("No Document"),
                secondary_title: String::from("Lecture Notes"),
            }
        );

        ws.split.active_pane = PaneId::Primary;
        let _t_pri = ws.open_tab(
            2,
            Some(PathBuf::from("/docs/slides.pdf")),
            &sample_meta(Some("Slides Deck")),
            sample_pages(),
            Vec::new(),
        );
        assert_eq!(
            header_titles(&ws),
            SplitPaneTitles {
                primary_title: String::from("Slides Deck"),
                secondary_title: String::from("Lecture Notes"),
            }
        );
    }

    #[test]
    fn resolve_open_target_pane_handles_explicit_empty_secondary_and_active_pane() {
        let mut ws = WorkspaceState::new();
        assert_eq!(
            resolve_open_target_pane(&ws, None),
            PaneId::Primary,
            "single-pane mode targets Primary"
        );
        assert_eq!(
            resolve_open_target_pane(&ws, Some(PaneId::Secondary)),
            PaneId::Secondary,
            "explicit pane overrides workspace state"
        );

        // Zero-tab split mode: respects active_pane (Secondary if clicked, Primary otherwise).
        toggle_split(&mut ws);
        assert_eq!(resolve_open_target_pane(&ws, None), PaneId::Primary);
        ws.split.active_pane = PaneId::Secondary;
        assert_eq!(resolve_open_target_pane(&ws, None), PaneId::Secondary);

        // Primary occupied, Secondary empty -> prefers Secondary even if active_pane is Primary.
        ws.split.active_pane = PaneId::Primary;
        let t1 = ws.open_tab(
            1,
            None,
            &sample_meta(Some("Alpha")),
            sample_pages(),
            Vec::new(),
        );
        assert_eq!(ws.split.primary_tab, Some(t1));
        assert_eq!(ws.split.secondary_tab, None);
        assert_eq!(
            resolve_open_target_pane(&ws, None),
            PaneId::Secondary,
            "prefers empty secondary pane when primary already holds a document"
        );

        // Both occupied -> follows split.active_pane.
        let t2 = ws.open_tab(
            2,
            None,
            &sample_meta(Some("Beta")),
            sample_pages(),
            Vec::new(),
        );
        assert!(ws.set_pane_tab(PaneId::Secondary, t2));
        ws.split.active_pane = PaneId::Primary;
        assert_eq!(resolve_open_target_pane(&ws, None), PaneId::Primary);
        ws.split.active_pane = PaneId::Secondary;
        assert_eq!(resolve_open_target_pane(&ws, None), PaneId::Secondary);
    }

    #[test]
    fn toggle_split_and_close_pane_transitions() {
        let mut ws = WorkspaceState::new();
        assert!(
            !close_pane(&mut ws, 0),
            "closing pane when split is off returns false"
        );

        let t1 = ws.open_tab(
            1,
            None,
            &sample_meta(Some("First")),
            sample_pages(),
            Vec::new(),
        );
        let t2 = ws.open_tab(
            2,
            None,
            &sample_meta(Some("Second")),
            sample_pages(),
            Vec::new(),
        );

        toggle_split(&mut ws);
        assert!(ws.split.enabled, "toggle_split enables split mode");
        assert!(ws.set_pane_tab(PaneId::Primary, t1));
        assert!(ws.set_pane_tab(PaneId::Secondary, t2));

        // Closing Secondary (1) keeps First in Primary.
        assert!(close_pane(&mut ws, 1));
        assert!(!ws.split.enabled);
        assert_eq!(ws.active_tab, Some(t1));

        // Re-enable split and close Primary (0): Second promotes to Primary.
        toggle_split(&mut ws);
        assert!(ws.set_pane_tab(PaneId::Primary, t1));
        assert!(ws.set_pane_tab(PaneId::Secondary, t2));
        assert!(close_pane(&mut ws, 0));
        assert!(!ws.split.enabled);
        assert_eq!(ws.split.primary_tab, Some(t2));
        assert_eq!(ws.split.secondary_tab, None);
        assert_eq!(ws.active_tab, Some(t2));
    }
}
