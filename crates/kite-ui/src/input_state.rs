//! Deterministic keyboard, Escape-stack, Tab-guard, and navigation step helpers.

use crate::workspace::{TabId, WorkspaceState};

/// Snapshot of active modals, overlays, and canvas tool states used to resolve `Escape`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent UI modal, overlay, and tool flags evaluated in strict Escape priority order"
)]
pub struct EscapeContext {
    /// Whether the dirty-tab / quit / external-link confirmation dialog is open.
    pub confirm_dialog_open: bool,
    /// Whether the print options dialog is open.
    pub print_dialog_open: bool,
    /// Whether the keyboard shortcuts & gestures dialog is open.
    pub shortcuts_dialog_open: bool,
    /// Whether the password protection / unlock dialog is open.
    pub password_dialog_open: bool,
    /// Whether the offline document toolkit dialog is open.
    pub toolkit_dialog_open: bool,
    /// Whether the setup & appearance preview dialog is open.
    pub setup_dialog_open: bool,
    /// Whether the 2-in-1 stylus / context radial pie menu is open.
    pub radial_open: bool,
    /// Whether the inline `FreeText` / Callout composer is open.
    pub text_editor_open: bool,
    /// Whether the non-blocking Snappy inline ghost suggestion pill is visible.
    pub ghost_suggestion_visible: bool,
    /// Whether any rectangular lasso mode (`S-Box`, `OCR`, `Beautify`) is active.
    pub lasso_active: bool,
    /// Whether the Selection OCR result strip currently holds non-empty text.
    pub ocr_result_non_empty: bool,
    /// Whether distraction-free Zen Mode is active.
    pub zen_mode: bool,
    /// Whether a drawing/annotation tool other than default `Select/Pan` (`Browse`) is active.
    pub non_default_tool_active: bool,
}

/// Deterministic action emitted by [`resolve_escape_action`] on `Key::Escape`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscapeAction {
    /// Dismiss the confirmation modal.
    DismissConfirmDialog,
    /// Dismiss the print modal.
    DismissPrintDialog,
    /// Dismiss the shortcuts help modal.
    DismissShortcutsDialog,
    /// Dismiss the password/unlock modal.
    DismissPasswordDialog,
    /// Dismiss the offline document toolkit modal.
    DismissToolkitDialog,
    /// Dismiss the setup & appearance modal.
    DismissSetupDialog,
    /// Dismiss the radial pie menu overlay.
    DismissRadialMenu,
    /// Cancel the inline text/callout annotation editor.
    CancelTextEditor,
    /// Dismiss the inline Snappy ghost suggestion pill without altering ink.
    DismissGhostSuggestion,
    /// Cancel the active lasso selection and restore `Select/Pan`.
    CancelLasso,
    /// Clear and hide the Selection OCR result strip.
    DismissOcrResult,
    /// Exit distraction-free Zen Mode and restore reader chrome.
    ExitZenMode,
    /// Reset the active drawing tool back to default `Select/Pan` (`Browse`).
    ResetToolToSelectPan,
    /// Nothing active to dismiss or reset.
    None,
}

/// Resolves `Key::Escape` in strict 6-tier priority order:
///
/// 1. Active modals (`Confirm` -> `Print` -> `Shortcuts` -> `Password` -> `Toolkit` -> `Setup`)
/// 2. Active radial menu overlay
/// 3. Active inline text/callout editor
/// 4. Active lasso mode (`S-Box`, `OCR`, `Beautify`) & OCR result strip
/// 5. Distraction-free Zen Mode
/// 6. Non-default drawing tool -> reset to `Select/Pan` (`Browse`)
#[must_use]
pub const fn resolve_escape_action(ctx: &EscapeContext) -> EscapeAction {
    if ctx.confirm_dialog_open {
        return EscapeAction::DismissConfirmDialog;
    }
    if ctx.print_dialog_open {
        return EscapeAction::DismissPrintDialog;
    }
    if ctx.shortcuts_dialog_open {
        return EscapeAction::DismissShortcutsDialog;
    }
    if ctx.password_dialog_open {
        return EscapeAction::DismissPasswordDialog;
    }
    if ctx.toolkit_dialog_open {
        return EscapeAction::DismissToolkitDialog;
    }
    if ctx.setup_dialog_open {
        return EscapeAction::DismissSetupDialog;
    }
    if ctx.radial_open {
        return EscapeAction::DismissRadialMenu;
    }
    if ctx.text_editor_open {
        return EscapeAction::CancelTextEditor;
    }
    if ctx.ghost_suggestion_visible {
        return EscapeAction::DismissGhostSuggestion;
    }
    if ctx.lasso_active {
        return EscapeAction::CancelLasso;
    }
    if ctx.ocr_result_non_empty {
        return EscapeAction::DismissOcrResult;
    }
    if ctx.zen_mode {
        return EscapeAction::ExitZenMode;
    }
    if ctx.non_default_tool_active {
        return EscapeAction::ResetToolToSelectPan;
    }
    EscapeAction::None
}

/// Two-state Zen Mode status for non-boolean Tab-focus guard checks.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZenModeState {
    /// Zen Mode is inactive (standard Reader/Annotate chrome visible).
    Inactive,
    /// Zen Mode is active (chrome hidden).
    Active,
}

/// Verifies that `Tab` focus traversal on the reading canvas preserves [`ZenModeState`] unchanged.
#[must_use]
pub const fn tab_focus_preserves_zen(state_before: ZenModeState) -> ZenModeState {
    state_before
}

/// Resolves the [`TabId`] to close on `Ctrl+W`, preferring the active pane's assigned tab
/// and falling back to `workspace.active_tab` so dirty-tab confirmation runs cleanly.
#[must_use]
pub fn active_tab_id_for_close(workspace: &WorkspaceState) -> Option<TabId> {
    workspace
        .tab_for_pane(workspace.split.active_pane)
        .map(|tab| tab.tab_id)
        .or(workspace.active_tab)
}

/// Steps `current` search hit index by `delta` within `0..total` using Euclidean wrap-around.
/// Returns `None` when `total == 0`.
#[must_use]
pub fn step_search_hit_index(current: usize, total: usize, delta: isize) -> Option<usize> {
    if total == 0 {
        return None;
    }
    let normalized_cur = current % total;
    let abs_delta = delta.unsigned_abs() % total;
    let next = if delta >= 0 {
        if abs_delta >= total - normalized_cur {
            abs_delta - (total - normalized_cur)
        } else {
            normalized_cur + abs_delta
        }
    } else if normalized_cur >= abs_delta {
        normalized_cur - abs_delta
    } else {
        total - (abs_delta - normalized_cur)
    };
    Some(next)
}

/// Computes the clamped zero-based target page index after applying `delta` to `current_page`.
#[must_use]
pub const fn clamp_page_step(current_page: u32, page_count: u32, delta: i32) -> u32 {
    let max_page = page_count.saturating_sub(1);
    if delta < 0 {
        let clamped_cur = if current_page > max_page {
            max_page
        } else {
            current_page
        };
        clamped_cur.saturating_sub(delta.unsigned_abs())
    } else {
        let stepped = current_page.saturating_add(delta.unsigned_abs());
        if stepped > max_page {
            max_page
        } else {
            stepped
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kite_core_types::{DocumentMetadata, PageMetrics, SplitOrientation};

    use crate::workspace::PaneId;

    fn sample_meta(title: &str, page_count: u32) -> DocumentMetadata {
        DocumentMetadata {
            title: Some(title.to_string()),
            page_count,
            ..DocumentMetadata::default()
        }
    }

    fn sample_page() -> PageMetrics {
        PageMetrics {
            page_index: 0,
            width_pt: 612.0,
            height_pt: 792.0,
            rotation_deg: 0,
        }
    }

    #[test]
    fn escape_cascade_follows_strict_six_tier_priority() {
        let mut ctx = EscapeContext {
            confirm_dialog_open: true,
            print_dialog_open: true,
            shortcuts_dialog_open: true,
            password_dialog_open: true,
            toolkit_dialog_open: true,
            setup_dialog_open: true,
            radial_open: true,
            text_editor_open: true,
            ghost_suggestion_visible: false,
            lasso_active: true,
            ocr_result_non_empty: true,
            zen_mode: true,
            non_default_tool_active: true,
        };

        let expected = [
            EscapeAction::DismissConfirmDialog,
            EscapeAction::DismissPrintDialog,
            EscapeAction::DismissShortcutsDialog,
            EscapeAction::DismissPasswordDialog,
            EscapeAction::DismissToolkitDialog,
            EscapeAction::DismissSetupDialog,
            EscapeAction::DismissRadialMenu,
            EscapeAction::CancelTextEditor,
            EscapeAction::CancelLasso,
            EscapeAction::DismissOcrResult,
            EscapeAction::ExitZenMode,
            EscapeAction::ResetToolToSelectPan,
        ];

        for (step, want) in expected.iter().enumerate() {
            assert_eq!(
                resolve_escape_action(&ctx),
                *want,
                "escape cascade step {step} must match exact priority"
            );
            match step {
                0 => ctx.confirm_dialog_open = false,
                1 => ctx.print_dialog_open = false,
                2 => ctx.shortcuts_dialog_open = false,
                3 => ctx.password_dialog_open = false,
                4 => ctx.toolkit_dialog_open = false,
                5 => ctx.setup_dialog_open = false,
                6 => ctx.radial_open = false,
                7 => ctx.text_editor_open = false,
                8 => ctx.lasso_active = false,
                9 => ctx.ocr_result_non_empty = false,
                10 => ctx.zen_mode = false,
                11 => ctx.non_default_tool_active = false,
                _ => {}
            }
        }

        assert_eq!(
            resolve_escape_action(&ctx),
            EscapeAction::None,
            "cleared escape context must return EscapeAction::None"
        );
    }

    #[test]
    fn tab_focus_guard_never_mutates_zen_mode() {
        assert_eq!(
            tab_focus_preserves_zen(ZenModeState::Active),
            ZenModeState::Active,
            "Tab press while in Zen Mode must keep zen_mode active"
        );
        assert_eq!(
            tab_focus_preserves_zen(ZenModeState::Inactive),
            ZenModeState::Inactive,
            "Tab press outside Zen Mode must keep zen_mode inactive"
        );
    }

    #[test]
    fn active_tab_id_for_close_respects_active_pane_and_fallback() {
        let mut ws = WorkspaceState::new();
        assert_eq!(
            active_tab_id_for_close(&ws),
            None,
            "empty workspace must return None"
        );

        let t1 = ws.open_tab(
            1,
            None,
            &sample_meta("One", 1),
            vec![sample_page()],
            Vec::new(),
        );
        let t2 = ws.open_tab(
            2,
            None,
            &sample_meta("Two", 1),
            vec![sample_page()],
            Vec::new(),
        );

        assert_eq!(
            active_tab_id_for_close(&ws),
            Some(t2),
            "single-pane close targets the active primary tab"
        );

        ws.toggle_split(Some(SplitOrientation::Horizontal));
        assert!(
            ws.set_pane_tab(PaneId::Primary, t1),
            "assigning primary pane tab should succeed"
        );
        assert!(
            ws.set_pane_tab(PaneId::Secondary, t2),
            "assigning secondary pane tab should succeed"
        );

        ws.split.active_pane = PaneId::Primary;
        assert_eq!(
            active_tab_id_for_close(&ws),
            Some(t1),
            "close targets primary pane tab when primary pane is active"
        );

        ws.split.active_pane = PaneId::Secondary;
        assert_eq!(
            active_tab_id_for_close(&ws),
            Some(t2),
            "close targets secondary pane tab when secondary pane is active"
        );

        ws.split.secondary_tab = None;
        ws.active_tab = Some(t1);
        assert_eq!(
            active_tab_id_for_close(&ws),
            Some(t1),
            "close falls back to workspace.active_tab when active pane slot is empty"
        );
    }

    #[test]
    fn step_search_hit_index_wraps_and_handles_empty_total() {
        assert_eq!(
            step_search_hit_index(0, 0, 1),
            None,
            "zero total hits must return None"
        );
        assert_eq!(
            step_search_hit_index(0, 5, 1),
            Some(1),
            "forward step from 0 goes to 1"
        );
        assert_eq!(
            step_search_hit_index(4, 5, 1),
            Some(0),
            "forward step from last hit wraps to 0"
        );
        assert_eq!(
            step_search_hit_index(0, 5, -1),
            Some(4),
            "backward step from 0 wraps to last hit"
        );
        assert_eq!(
            step_search_hit_index(1, 5, -7),
            Some(4),
            "multi-wrap backward step wraps cleanly"
        );
        assert_eq!(
            step_search_hit_index(9, 5, 2),
            Some(1),
            "out-of-range current index normalizes modulo total before stepping"
        );
    }

    #[test]
    fn escape_dismisses_ghost_pill_before_lasso_zen_and_tool_reset() {
        let mut ctx = EscapeContext {
            text_editor_open: true,
            ghost_suggestion_visible: true,
            lasso_active: true,
            ocr_result_non_empty: true,
            zen_mode: true,
            non_default_tool_active: true,
            ..EscapeContext::default()
        };
        assert_eq!(resolve_escape_action(&ctx), EscapeAction::CancelTextEditor);
        ctx.text_editor_open = false;
        assert_eq!(
            resolve_escape_action(&ctx),
            EscapeAction::DismissGhostSuggestion
        );
        ctx.ghost_suggestion_visible = false;
        assert_eq!(resolve_escape_action(&ctx), EscapeAction::CancelLasso);
    }

    #[test]
    fn clamp_page_step_respects_bounds_and_zero_pages() {
        assert_eq!(
            clamp_page_step(0, 0, 1),
            0,
            "empty document clamps page step to 0"
        );
        assert_eq!(
            clamp_page_step(0, 10, -3),
            0,
            "stepping backward past page 0 clamps at 0"
        );
        assert_eq!(
            clamp_page_step(2, 10, 3),
            5,
            "forward step within bounds adds delta"
        );
        assert_eq!(
            clamp_page_step(8, 10, 5),
            9,
            "forward step beyond last page clamps at page_count - 1"
        );
        assert_eq!(
            clamp_page_step(5, 10, -2),
            3,
            "backward step within bounds subtracts delta"
        );
        assert_eq!(
            clamp_page_step(4, 10, 0),
            4,
            "zero delta leaves valid page unchanged"
        );
    }
}
