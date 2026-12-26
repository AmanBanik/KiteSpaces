//! Contextual Selection Action Menu (`Track B` Feature #8).
//!
//! Opens a frosted `KiteDropdown` (`active-menu == 9`) with *Change Color, Font,
//! Snappy Convert, Delete* when the user right-clicks or 2-finger taps **on an active
//! selection** (single element or `MultiSelect` lasso group) instead of the generic
//! Radial Wheel — respecting mutual exclusion and the `250 ms` PTP dedup window.

use std::cell::RefCell;
use std::rc::Rc;

use kite_core_types::PageRectPt;
use kite_sketch::{ElementId, SketchDocument, SketchKind};

use crate::sketch_bridge::viewport_px_to_page_pt_2d;
use crate::snappy_ghost::{pane_local_to_canvas_offset, SplitLayoutMode};
use crate::stylus;
use crate::transform::selection_bbox_and_ids;
use crate::workspace::PaneId;
use crate::{pane_to_index, AppController, MainWindow};

/// Padding around the active selection bbox when matching right-click / 2-finger tap hits.
const SELECTION_HIT_PAD_PT: f32 = 8.0;

/// Two-variant trigger source replacing raw `bool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SecondaryTrigger {
    /// Mouse right-click or stylus barrel button.
    RightClickOrBarrel,
    /// Two-finger trackpad/touchscreen tap.
    TwoFingerTap,
}

/// Capabilities exposed in the contextual selection menu for `ids`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SelectionMenuCaps {
    /// Whether at least one selected element is freehand ink (`Snappy Convert`).
    pub has_ink: bool,
    /// Whether at least one selected element is `FreeText` or `Callout` (`Font`).
    pub has_text: bool,
}

/// Computes available contextual actions for the target element IDs.
#[must_use]
pub fn selection_caps(doc: &SketchDocument, ids: &[ElementId]) -> SelectionMenuCaps {
    let mut caps = SelectionMenuCaps::default();
    for elem in &doc.elements {
        if !ids.contains(&elem.id) {
            continue;
        }
        match elem.kind {
            SketchKind::Ink { .. } => caps.has_ink = true,
            SketchKind::FreeText { .. } | SketchKind::Callout { .. } => caps.has_text = true,
            _ => {}
        }
    }
    caps
}

fn rect_contains_padded(r: PageRectPt, x: f32, y: f32, pad: f32) -> bool {
    x >= r.left - pad && x <= r.right + pad && y >= r.top - pad && y <= r.bottom + pad
}

/// Attempts to open the contextual selection menu (`active-menu == 9`) if the pointer
/// hit lies inside the currently active single or lasso group selection.
///
/// Returns `true` when consumed (either menu opened OR duplicate PTP right-click suppressed),
/// or `false` to fall through to the generic drawing Radial Wheel.
pub(crate) fn try_open_on_secondary(
    ctrl: &mut AppController,
    win: Option<&MainWindow>,
    pane: PaneId,
    x_px: f32,
    y_px: f32,
    trigger: SecondaryTrigger,
) -> bool {
    if trigger == SecondaryTrigger::RightClickOrBarrel
        && stylus::suppress_recent_two_finger_barrel(250)
    {
        return true;
    }

    let pane_idx = pane_to_index(pane);
    let Some((scroll_x, scroll_y, rot, sel_info, caps)) =
        ctrl.workspace.tab_for_pane(pane).and_then(|t| {
            let info = selection_bbox_and_ids(ctrl, pane, &t.annotations)?;
            let caps = selection_caps(&t.annotations, &info.1);
            Some((
                t.scroll_x_px,
                t.scroll_y_px,
                t.rotation_steps_cw,
                info,
                caps,
            ))
        })
    else {
        return false;
    };

    let (page_index, _ids, bbox) = sel_info;
    let Some((hit_page, pt)) = viewport_px_to_page_pt_2d(
        &ctrl.pane_layouts[pane_idx],
        scroll_x,
        scroll_y,
        rot,
        x_px,
        y_px,
    ) else {
        return false;
    };
    if hit_page != page_index || !rect_contains_padded(bbox, pt.x, pt.y, SELECTION_HIT_PAD_PT) {
        return false;
    }

    if trigger == SecondaryTrigger::TwoFingerTap {
        stylus::record_two_finger_radial_open();
    }
    ctrl.stylus.close_radial_menu();
    if let Some(window) = win {
        let split_mode = if ctrl.workspace.split.enabled {
            SplitLayoutMode::Split
        } else {
            SplitLayoutMode::Single
        };
        let (ox, oy) = pane_local_to_canvas_offset(
            split_mode,
            ctrl.workspace.split.orientation,
            pane,
            ctrl.pane_viewports[0],
        );
        let top_bar_offset = if ctrl.workspace.zen_mode { 0.0 } else { 44.0 };
        let sidebar_offset = if ctrl.workspace.sidebar_open && !ctrl.workspace.zen_mode {
            268.0
        } else {
            0.0
        };
        window.set_menu_anchor_x(x_px + ox + sidebar_offset);
        window.set_menu_anchor_y(y_px + oy + top_bar_offset);
        window.set_menu_anchor_w(0.0);
        window.set_sel_menu_has_ink(caps.has_ink);
        window.set_sel_menu_has_text(caps.has_text);
        window.set_active_menu(9);
    }
    true
}

/// Wires contextual selection menu actions (`0` Color, `1` Font, `2` Snappy Convert, `3` Delete).
pub(crate) fn wire_callbacks(
    window: &MainWindow,
    controller: &Rc<RefCell<AppController>>,
    weak_win: &slint::Weak<MainWindow>,
) {
    let (ctrl_rc, weak) = (Rc::clone(controller), weak_win.clone());
    window.on_sel_menu_action(move |action| {
        match action {
            // 0 = Change Color -> open Style popover (`active-menu == 5`)
            0 => {
                if let Some(win) = weak.upgrade() {
                    win.set_active_menu(5);
                }
            }
            // 1 = Font -> open Text/Font popover (`active-menu == 4`)
            1 => {
                if let Some(win) = weak.upgrade() {
                    win.set_active_menu(4);
                }
            }
            // 2 = Snappy Convert (group or single selected ink)
            2 => {
                let banner = {
                    let mut ctrl = ctrl_rc.borrow_mut();
                    if ctrl.multi_select.has_selection() {
                        let ids = ctrl.multi_select.ids.clone();
                        let pane = ctrl.multi_select.pane;
                        let mut next_id = ctrl.next_element_id;
                        let res = ctrl.workspace.tab_for_pane_mut(pane).map(|tab| {
                            crate::multi_select::convert_selected_group(tab, &ids, &mut next_id)
                        });
                        ctrl.next_element_id = next_id;
                        match res {
                            Some(Ok(summary)) => {
                                ctrl.multi_select.clear();
                                Some(crate::snappy_controller::format_beautify_banner(&summary))
                            }
                            Some(Err(err)) => Some(format!("Snappy Convert: {err}")),
                            None => None,
                        }
                    } else {
                        let pane = ctrl.workspace.split.active_pane;
                        let preferred = ctrl.stylus.selected_element_id;
                        let mut next_id = ctrl.next_element_id;
                        let mut ml = std::mem::take(&mut ctrl.ml);
                        let res = ctrl.workspace.tab_for_pane_mut(pane).map(|tab| {
                            ml.beautify_tab_writing(
                                tab,
                                None,
                                preferred,
                                &mut next_id,
                                kite_ml::BeautifyConfig::default(),
                            )
                        });
                        ctrl.ml = ml;
                        ctrl.next_element_id = next_id;
                        match res {
                            Some(Ok(summary)) => {
                                ctrl.stylus.clear_selection();
                                Some(crate::snappy_controller::format_beautify_banner(&summary))
                            }
                            Some(Err(err)) => Some(format!("Snappy Convert: {err}")),
                            None => None,
                        }
                    }
                };
                if let Some(msg) = banner {
                    ctrl_rc.borrow_mut().status_banner = msg;
                }
                crate::sync_weak_ui(&ctrl_rc, &weak);
            }
            // 3 = Delete (group or single selected element)
            3 => {
                let _ = crate::delete_selected_active_tab(&ctrl_rc);
                crate::sync_weak_ui(&ctrl_rc, &weak);
            }
            _ => {}
        }
    });
}

#[cfg(test)]
mod tests {
    use kite_core_types::Point2D;
    use kite_sketch::{InkSample, SketchElement, SketchFontFamily, SketchStyle};

    use super::*;

    #[test]
    fn selection_caps_detects_ink_and_text_in_group() {
        let mut doc = SketchDocument::new();
        doc.add_element(SketchElement {
            id: 1,
            page_index: 0,
            seed: 1,
            kind: SketchKind::Ink {
                samples: vec![InkSample {
                    point: Point2D { x: 10.0, y: 10.0 },
                    pressure: 0.8,
                    timestamp_ms: 0,
                }],
            },
            style: SketchStyle::default(),
        });
        doc.add_element(SketchElement {
            id: 2,
            page_index: 0,
            seed: 2,
            kind: SketchKind::FreeText {
                bounds: PageRectPt {
                    left: 30.0,
                    top: 10.0,
                    right: 60.0,
                    bottom: 30.0,
                },
                text: "α".to_owned(),
                font: SketchFontFamily::Roboto,
                font_size_pt: 16.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });

        let caps_ink = selection_caps(&doc, &[1]);
        assert!(caps_ink.has_ink && !caps_ink.has_text);

        let caps_txt = selection_caps(&doc, &[2]);
        assert!(!caps_txt.has_ink && caps_txt.has_text);

        let caps_both = selection_caps(&doc, &[1, 2]);
        assert!(caps_both.has_ink && caps_both.has_text);
    }
}
