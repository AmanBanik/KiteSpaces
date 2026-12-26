//! 2-in-1 touch/stylus pointer separation, palm rejection, 1-frame ink tip
//! prediction, and contextual radial pie menu routing for `KitePDF`.

use std::cell::Cell;
use std::time::{Duration, Instant};

use kite_core_types::{PageIndex, Point2D};
use kite_sketch::{predict_next_ink_sample, ElementId, InkSample, SketchDocument, SketchElement};

/// Default lead time in milliseconds for 1-frame stylus nib prediction (~120 Hz frame).
pub const INK_PREDICTION_LEAD_MS: u64 = 12;

/// Minimum pointer drag distance from radial center before releasing auto-selects a slice
/// (prevents tiny Windows trackpad 2-finger tap jitter from immediately dismissing the wheel).
pub const RADIAL_DRAG_COMMIT_PX: f32 = 32.0;

/// Maximum duration in milliseconds for a 2-finger trackpad/touch tap to open the Radial Wheel.
const TWO_FINGER_TAP_MAX_MS: u64 = 320;

/// Maximum travel in logical pixels per finger for a 2-finger tap (beyond this is a pinch/pan).
const TWO_FINGER_TAP_MAX_MOVE_PX: f32 = 12.0;

/// Inner deadzone radius in logical pixels where the radial pie menu ignores selection.
pub const RADIAL_INNER_DEADZONE_PX: f32 = 18.0;

/// Minimum pointer travel in page points before two consecutive ink samples are recorded.
const MIN_INK_SAMPLE_DELTA_PT: f32 = 0.35;

/// Hit-test tolerance in top-down PDF page points for the `Select` tool.
const SELECT_HIT_TOLERANCE_PT: f32 = 8.0;

/// Palm-rejection hold duration in milliseconds after a stylus lifts off (`PointerPhase::Up`).
const PALM_REJECTION_COOLDOWN_MS: u64 = 450;

/// Minimum pointer drag distance in viewport pixels before a lasso rectangle commits.
const MIN_LASSO_EXTENT_PX: f32 = 12.0;

/// Hardware / logical pointer source classified by the UI input bridge.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PointerKind {
    /// Standard mouse cursor input.
    Mouse,
    /// Capacitive finger touch input (used for pan/zoom unless palm-rejected).
    Touch,
    /// Active stylus nib input (immediate ink / shape / active tool).
    PenNib,
    /// Stylus barrel side-button input (toggles contextual radial pie menu).
    PenBarrel,
    /// Inverted stylus eraser tail (immediate stroke deletion).
    PenEraser,
}

/// Interactive Sketch-Vector / navigation tool selectable from the toolbar or radial menu.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SketchTool {
    /// Passive PDF reading & pane selection mode for mouse input.
    #[default]
    Browse,
    /// Pressure-sensitive freehand Draft-Ink tool.
    Ink,
    /// Hand-drawn arrowed line tool.
    Arrow,
    /// Sketchy rectangle tool.
    Box,
    /// Sketchy diamond tool.
    Diamond,
    /// Sketchy ellipse tool.
    Ellipse,
    /// Freehand text annotation placement tool.
    Text,
    /// Exam-Mode Pin Snippet lasso selection tool.
    Lasso,
    /// Stroke & shape eraser tool.
    Eraser,
    /// Element selection, drag-move, and deletion tool.
    Select,
    /// Sketchy callout bubble with pointer tail and embedded text.
    Callout,
    /// Independent multi-stroke group selection tool (Rect Marquee / Freeform Lasso).
    /// Uses index `12` to avoid colliding with `Line` (`11`) and `Pin/OCR/S-Box Lasso` (`7`).
    MultiSelect,
}

impl SketchTool {
    /// Maps a UI integer tool index (`0..=10`, `12`) to a [`SketchTool`].
    pub fn from_index(idx: i32) -> Option<Self> {
        match idx {
            0 => Some(Self::Browse),
            1 => Some(Self::Ink),
            2 => Some(Self::Arrow),
            3 => Some(Self::Box),
            4 => Some(Self::Diamond),
            5 => Some(Self::Ellipse),
            6 => Some(Self::Text),
            7 => Some(Self::Lasso),
            8 => Some(Self::Eraser),
            9 => Some(Self::Select),
            10 => Some(Self::Callout),
            12 => Some(Self::MultiSelect),
            _ => None,
        }
    }

    /// Returns the UI integer index (`0..=10`) corresponding to this [`SketchTool`].
    pub fn to_index(self) -> i32 {
        match self {
            Self::Browse => 0,
            Self::Ink => 1,
            Self::Arrow => 2,
            Self::Box => 3,
            Self::Diamond => 4,
            Self::Ellipse => 5,
            Self::Text => 6,
            Self::Lasso => 7,
            Self::Eraser => 8,
            Self::Select => 9,
            Self::Callout => 10,
            Self::MultiSelect => 12,
        }
    }

    /// Returns the human-readable short label for toolbar and radial menu display.
    pub fn label(self) -> &'static str {
        match self {
            Self::Browse => "Pan",
            Self::Ink => "Ink",
            Self::Arrow => "Arrow",
            Self::Box => "Box",
            Self::Diamond => "Diamond",
            Self::Ellipse => "Ellipse",
            Self::Text => "Text",
            Self::Lasso => "Lasso",
            Self::Eraser => "Eraser",
            Self::Select => "Select",
            Self::Callout => "Callout",
            Self::MultiSelect => "MultiSelect",
        }
    }
}

/// Definition of a single sector in the 10-slice contextual radial pie menu.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadialSlice {
    /// Zero-based sector index (`0..10`) clockwise starting at top (`-90°`).
    pub index: usize,
    /// Sketch tool activated by this slice.
    pub tool: SketchTool,
    /// Display label rendered inside the slice.
    pub label: &'static str,
    /// Compact glyph / abbreviation rendered above the label.
    pub short_code: &'static str,
    /// Center angle in degrees in screen coordinates (`0°` = right, `-90°` = top).
    pub center_angle_deg: f32,
}

/// Ordered 10-slice radial pie menu definition (`Ink`, `Arrow`, `Box`, `Diamond`,
/// `Ellipse`, `Callout`, `Text`, `Lasso`, `Select`, `Eraser`) arranged clockwise from 12 o'clock.
pub const RADIAL_SLICES: [RadialSlice; 10] = [
    RadialSlice {
        index: 0,
        tool: SketchTool::Ink,
        label: "Ink",
        short_code: "~",
        center_angle_deg: -90.0,
    },
    RadialSlice {
        index: 1,
        tool: SketchTool::Arrow,
        label: "Arrow",
        short_code: "->",
        center_angle_deg: -54.0,
    },
    RadialSlice {
        index: 2,
        tool: SketchTool::Box,
        label: "Box",
        short_code: "[]",
        center_angle_deg: -18.0,
    },
    RadialSlice {
        index: 3,
        tool: SketchTool::Diamond,
        label: "Diamond",
        short_code: "<>",
        center_angle_deg: 18.0,
    },
    RadialSlice {
        index: 4,
        tool: SketchTool::Ellipse,
        label: "Ellipse",
        short_code: "()",
        center_angle_deg: 54.0,
    },
    RadialSlice {
        index: 5,
        tool: SketchTool::Callout,
        label: "Callout",
        short_code: "[]>",
        center_angle_deg: 90.0,
    },
    RadialSlice {
        index: 6,
        tool: SketchTool::Text,
        label: "Text",
        short_code: "Aa",
        center_angle_deg: 126.0,
    },
    RadialSlice {
        index: 7,
        tool: SketchTool::Lasso,
        label: "Lasso",
        short_code: "[]+",
        center_angle_deg: 162.0,
    },
    RadialSlice {
        index: 8,
        tool: SketchTool::Select,
        label: "Select",
        short_code: "Sel",
        center_angle_deg: 198.0,
    },
    RadialSlice {
        index: 9,
        tool: SketchTool::Eraser,
        label: "Eraser",
        short_code: "Del",
        center_angle_deg: 234.0,
    },
];

/// Resolves a pointer displacement `(dx, dy)` from the radial pie menu center
/// to the corresponding [`SketchTool`] slice, or `None` inside the inner deadzone.
pub fn select_radial_slice(dx: f32, dy: f32) -> Option<SketchTool> {
    if !dx.is_finite() || !dy.is_finite() {
        return None;
    }
    let dist_sq = dx * dx + dy * dy;
    if dist_sq < RADIAL_INNER_DEADZONE_PX * RADIAL_INNER_DEADZONE_PX {
        return None;
    }

    // `atan2(dy, dx)` returns 0 rad at +X (right) and -PI/2 at -Y (top).
    // Shift by +90° so 0° sits at 12 o'clock (slice 0: Ink) and increases clockwise.
    let deg_from_top = (dy.atan2(dx).to_degrees() + 90.0).rem_euclid(360.0);
    let shifted = (deg_from_top + 18.0).rem_euclid(360.0);
    let slice_f = (shifted / 36.0).floor().clamp(0.0, 9.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "slice_f is clamped to 0.0..=9.0 and floored"
    )]
    let idx = (slice_f as usize) % RADIAL_SLICES.len();
    Some(RADIAL_SLICES[idx].tool)
}

/// State of the contextual stylus radial pie menu.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadialMenuState {
    /// Whether the radial pie menu is currently visible.
    pub open: bool,
    /// Horizontal center in viewport pixels.
    pub center_x_px: f32,
    /// Vertical center in viewport pixels.
    pub center_y_px: f32,
    /// Active or hovered tool highlighted in the pie menu.
    pub active_tool: SketchTool,
}

impl Default for RadialMenuState {
    fn default() -> Self {
        Self {
            open: false,
            center_x_px: 0.0,
            center_y_px: 0.0,
            active_tool: SketchTool::Ink,
        }
    }
}

/// Lifecycle phase of a pointer / stylus sample.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PointerPhase {
    /// Hover movement without contact.
    Hover,
    /// Initial contact / button press.
    Down,
    /// Drag / motion while pressed.
    Move,
    /// Release / lift-off.
    Up,
    /// OS or windowing input cancellation.
    Cancel,
}

/// Normalized pointer / stylus event delivered to [`StylusRouter`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointerSample {
    /// Device / button classification.
    pub kind: PointerKind,
    /// Event phase (`Hover`, `Down`, `Move`, `Up`, `Cancel`).
    pub phase: PointerPhase,
    /// Pointer X coordinate in viewport-local pixels.
    pub viewport_x_px: f32,
    /// Pointer Y coordinate in viewport-local pixels.
    pub viewport_y_px: f32,
    /// PDF page under the cursor, if any.
    pub page_index: Option<PageIndex>,
    /// Pointer position mapped into top-down PDF page points, if over a page.
    pub page_pt: Option<Point2D>,
    /// Normalized contact pressure (`0.0..=1.0`).
    pub pressure: f32,
    /// Monotonic timestamp in milliseconds.
    pub timestamp_ms: u64,
}

/// High-level action produced by [`StylusRouter::handle_pointer`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum StylusAction {
    /// No state change or hover event.
    None,
    /// Touch input suppressed because stylus proximity/palm rejection is active.
    SuppressedPalmTouch,
    /// Capacitive touch pan delta in viewport pixels.
    TouchPan {
        /// Horizontal scroll delta in pixels.
        dx_px: f32,
        /// Vertical scroll delta in pixels.
        dy_px: f32,
    },
    /// Capacitive touch pinch-zoom gesture.
    TouchPinchZoom {
        /// Multiplicative zoom factor (`>1.0` zooms in, `<1.0` zooms out).
        scale_factor: f32,
        /// Pinch focal center in viewport pixels.
        center_px: Point2D,
    },
    /// Freehand ink stroke updated with 1-frame tip prediction.
    InkStrokeUpdated {
        /// Target PDF page index.
        page_index: PageIndex,
        /// Number of captured raw ink samples in the live stroke.
        sample_count: usize,
        /// 1-frame predicted nib tip position in page points.
        predicted_tip_pt: Option<Point2D>,
    },
    /// Freehand ink stroke finished and ready to commit into [`SketchDocument`].
    InkStrokeCommitted {
        /// Target PDF page index.
        page_index: PageIndex,
        /// Ordered samples captured for the stroke.
        samples: Vec<InkSample>,
    },
    /// Geometric primitive drag updated for live preview.
    ShapePreviewUpdated {
        /// Active geometric tool (`Arrow`, `Box`, `Diamond`, `Ellipse`, `Callout`).
        tool: SketchTool,
        /// Target PDF page index.
        page_index: PageIndex,
        /// Drag anchor in top-down page points.
        start_pt: Point2D,
        /// Current drag endpoint in top-down page points.
        current_pt: Point2D,
    },
    /// Geometric primitive drag finished and ready to commit.
    ShapeCommitted {
        /// Active geometric tool (`Arrow`, `Box`, `Diamond`, `Ellipse`, `Callout`).
        tool: SketchTool,
        /// Target PDF page index.
        page_index: PageIndex,
        /// Drag anchor in top-down page points.
        start_pt: Point2D,
        /// Final drag endpoint in top-down page points.
        end_pt: Point2D,
    },
    /// Text annotation placement requested at `(viewport_x_px, viewport_y_px)` on `page_index`.
    TextPlacementRequested {
        /// Target PDF page index.
        page_index: PageIndex,
        /// Anchor point in top-down page points.
        anchor_pt: Point2D,
        /// Viewport X coordinate for positioning the inline editor.
        viewport_x_px: f32,
        /// Viewport Y coordinate for positioning the inline editor.
        viewport_y_px: f32,
    },
    /// Lasso selection completed in viewport pixels.
    LassoCompleted {
        /// Left edge in viewport pixels.
        vp_x: f32,
        /// Top edge in viewport pixels.
        vp_y: f32,
        /// Selection width in viewport pixels.
        vp_w: f32,
        /// Selection height in viewport pixels.
        vp_h: f32,
    },
    /// Contextual radial pie menu opened, updated, or dismissed.
    RadialMenuUpdated(RadialMenuState),
    /// Eraser deleted intersecting annotations on `page_index`.
    Erased {
        /// Page index where deletions occurred.
        page_index: PageIndex,
        /// Number of elements removed.
        erased_count: usize,
    },
    /// `Select` tool hit-tested at pointer down (selecting an element or clearing selection).
    ElementSelected {
        /// Selected element ID (`None` if empty canvas was clicked).
        element_id: Option<ElementId>,
        /// Target PDF page index if the click landed on a page.
        page_index: Option<PageIndex>,
    },
    /// `Select` tool translated the selected element during drag motion.
    ElementMoved {
        /// Translated element ID.
        element_id: ElementId,
        /// Page index of the translated element.
        page_index: PageIndex,
        /// Horizontal delta applied in top-down page points.
        dx_pt: f32,
        /// Vertical delta applied in top-down page points.
        dy_pt: f32,
    },
    /// `Select` drag gesture completed on pointer up.
    ElementDragCommitted {
        /// Selected element ID.
        element_id: ElementId,
        /// Page index of the element.
        page_index: PageIndex,
        /// `true` if the element moved during this drag gesture.
        moved: bool,
    },
}

#[derive(Debug, Clone)]
enum ActiveGesture {
    TouchPan {
        last_x_px: f32,
        last_y_px: f32,
    },
    Ink {
        page_index: PageIndex,
        samples: Vec<InkSample>,
        predicted_tip_pt: Option<Point2D>,
    },
    Shape {
        tool: SketchTool,
        page_index: PageIndex,
        start_pt: Point2D,
        current_pt: Point2D,
    },
    Lasso {
        start_x_px: f32,
        start_y_px: f32,
        current_x_px: f32,
        current_y_px: f32,
    },
    BarrelHold {
        dragged_beyond_deadzone: bool,
    },
    Eraser {
        erasing: bool,
    },
    SelectDrag {
        element_id: ElementId,
        page_index: PageIndex,
        last_pt: Point2D,
        moved: bool,
    },
}

/// Stateful 2-in-1 pointer router handling stylus/touch separation, palm rejection,
/// 1-frame ink prediction, barrel radial pie menu, and eraser tail deletion.
#[derive(Debug, Clone)]
pub struct StylusRouter {
    /// True while a stylus is hovering or actively contacting the digitizer (palm rejection).
    pub pen_proximity_active: bool,
    /// Contextual radial pie menu state.
    pub radial_menu: RadialMenuState,
    /// Currently selected Sketch-Vector or navigation tool.
    pub active_tool: SketchTool,
    /// Currently selected annotation element ID when using [`SketchTool::Select`].
    pub selected_element_id: Option<ElementId>,
    /// Last pointer position in page points while dragging a selected element.
    pub drag_last_pt: Option<Point2D>,
    /// Platform-agnostic Windows `PT_PEN` barrel/eraser/hover state machine.
    pub barrel_state: StylusBarrelState,
    last_pen_activity_ms: Option<u64>,
    pen_contact_down: bool,
    active_gesture: Option<ActiveGesture>,
}

impl Default for StylusRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl StylusRouter {
    /// Creates a new [`StylusRouter`] initialized in [`SketchTool::Browse`].
    pub fn new() -> Self {
        Self {
            pen_proximity_active: false,
            radial_menu: RadialMenuState::default(),
            active_tool: SketchTool::Browse,
            selected_element_id: None,
            drag_last_pt: None,
            barrel_state: StylusBarrelState::default(),
            last_pen_activity_ms: None,
            pen_contact_down: false,
            active_gesture: None,
        }
    }

    /// Selects `tool` as the active tool and synchronizes `radial_menu.active_tool`.
    pub fn set_active_tool(&mut self, tool: SketchTool) {
        self.active_tool = tool;
        self.radial_menu.active_tool = tool;
        if tool != SketchTool::Select {
            self.clear_selection();
        }
    }

    /// Clears any active element selection and drag anchor.
    pub fn clear_selection(&mut self) {
        self.selected_element_id = None;
        self.drag_last_pt = None;
        if matches!(self.active_gesture, Some(ActiveGesture::SelectDrag { .. })) {
            self.active_gesture = None;
        }
    }

    /// Removes the currently selected element from `doc` and clears selection state.
    pub fn delete_selected(&mut self, doc: &mut SketchDocument) -> Option<SketchElement> {
        let id = self.selected_element_id?;
        self.clear_selection();
        doc.remove_element(id)
    }

    /// Marks stylus proximity active (activating capacitive palm rejection).
    pub fn enter_pen_proximity(&mut self) {
        self.pen_proximity_active = true;
    }

    /// Clears stylus proximity state (e.g., on hardware proximity-leave events).
    pub fn exit_pen_proximity(&mut self) {
        self.pen_proximity_active = false;
        self.pen_contact_down = false;
        self.last_pen_activity_ms = None;
    }

    /// Dismisses the radial pie menu if open.
    pub fn close_radial_menu(&mut self) {
        self.radial_menu.open = false;
        self.barrel_state.reset_radial();
        if matches!(self.active_gesture, Some(ActiveGesture::BarrelHold { .. })) {
            self.active_gesture = None;
        }
    }

    /// Selects a radial slice tool by index (`0..10`) and closes the radial pie menu.
    pub fn select_radial_tool_by_index(&mut self, slice_index: usize) -> Option<SketchTool> {
        let slice = RADIAL_SLICES.get(slice_index)?;
        self.set_active_tool(slice.tool);
        self.close_radial_menu();
        self.active_gesture = None;
        Some(slice.tool)
    }

    /// Returns the active live freehand ink stroke `(page_index, samples, predicted_tip_pt)` if drawing.
    pub fn active_ink_stroke(&self) -> Option<(PageIndex, &[InkSample], Option<Point2D>)> {
        match &self.active_gesture {
            Some(ActiveGesture::Ink {
                page_index,
                samples,
                predicted_tip_pt,
            }) => Some((*page_index, samples.as_slice(), *predicted_tip_pt)),
            _ => None,
        }
    }

    /// Returns the active shape drag preview `(tool, page_index, start_pt, current_pt)` if dragging.
    pub fn active_shape_preview(&self) -> Option<(SketchTool, PageIndex, Point2D, Point2D)> {
        match &self.active_gesture {
            Some(ActiveGesture::Shape {
                tool,
                page_index,
                start_pt,
                current_pt,
            }) => Some((*tool, *page_index, *start_pt, *current_pt)),
            _ => None,
        }
    }

    /// Returns the active lasso rectangle `(x, y, w, h)` in viewport pixels if dragging.
    pub fn active_lasso_rect_px(&self) -> Option<(f32, f32, f32, f32)> {
        match &self.active_gesture {
            Some(ActiveGesture::Lasso {
                start_x_px,
                start_y_px,
                current_x_px,
                current_y_px,
            }) => {
                let x = start_x_px.min(*current_x_px);
                let y = start_y_px.min(*current_y_px);
                let w = (*current_x_px - *start_x_px).abs();
                let h = (*current_y_px - *start_y_px).abs();
                Some((x, y, w, h))
            }
            _ => None,
        }
    }

    /// Processes a pointer/stylus event and returns the resulting [`StylusAction`].
    pub fn handle_pointer(
        &mut self,
        sample: PointerSample,
        doc: &mut SketchDocument,
        eraser_radius_pt: f32,
    ) -> StylusAction {
        match sample.kind {
            PointerKind::PenNib | PointerKind::PenBarrel | PointerKind::PenEraser => {
                self.update_pen_proximity(sample.phase, sample.timestamp_ms);
            }
            PointerKind::Touch => {
                if self.is_palm_rejected(sample.timestamp_ms) {
                    return StylusAction::SuppressedPalmTouch;
                }
            }
            PointerKind::Mouse => {
                if sample.phase == PointerPhase::Hover || sample.phase == PointerPhase::Down {
                    // Explicit mouse interaction clears stale pen hover cooldown.
                    if !self.pen_contact_down {
                        self.pen_proximity_active = false;
                    }
                }
            }
        }

        if sample.phase == PointerPhase::Cancel {
            self.active_gesture = None;
            self.drag_last_pt = None;
            return StylusAction::None;
        }

        match sample.kind {
            PointerKind::Touch => self.handle_touch(sample),
            PointerKind::PenBarrel => self.handle_barrel(sample),
            PointerKind::PenEraser => self.handle_eraser(sample, doc, eraser_radius_pt),
            PointerKind::PenNib => {
                let effective_tool = match self.active_tool {
                    // Picking up the pen nib always inks immediately even if mouse was in Browse.
                    SketchTool::Browse => SketchTool::Ink,
                    other => other,
                };
                self.handle_drawing_pointer(sample, effective_tool, doc, eraser_radius_pt)
            }
            PointerKind::Mouse => {
                if self.radial_menu.open {
                    return self.handle_mouse_with_radial_open(sample);
                }
                if self.active_tool == SketchTool::Browse {
                    return StylusAction::None;
                }
                self.handle_drawing_pointer(sample, self.active_tool, doc, eraser_radius_pt)
            }
        }
    }

    /// Processes a capacitive touch pinch-zoom event while respecting stylus palm rejection.
    pub fn handle_touch_pinch(
        &mut self,
        scale_factor: f32,
        center_px: Point2D,
        timestamp_ms: u64,
    ) -> StylusAction {
        if self.is_palm_rejected(timestamp_ms) {
            return StylusAction::SuppressedPalmTouch;
        }
        if !scale_factor.is_finite() || scale_factor <= 0.0 {
            return StylusAction::None;
        }
        StylusAction::TouchPinchZoom {
            scale_factor,
            center_px,
        }
    }

    fn update_pen_proximity(&mut self, phase: PointerPhase, timestamp_ms: u64) {
        match phase {
            PointerPhase::Hover | PointerPhase::Down | PointerPhase::Move => {
                self.pen_proximity_active = true;
                self.last_pen_activity_ms = Some(timestamp_ms);
                if phase == PointerPhase::Down || phase == PointerPhase::Move {
                    self.pen_contact_down = true;
                }
            }
            PointerPhase::Up => {
                self.pen_contact_down = false;
                self.last_pen_activity_ms = Some(timestamp_ms);
            }
            PointerPhase::Cancel => {
                self.pen_contact_down = false;
                self.pen_proximity_active = false;
                self.last_pen_activity_ms = None;
            }
        }
    }

    fn is_palm_rejected(&mut self, now_ms: u64) -> bool {
        if !self.pen_proximity_active {
            return false;
        }
        if self.pen_contact_down {
            return true;
        }
        if let Some(last_ms) = self.last_pen_activity_ms {
            if now_ms.saturating_sub(last_ms) <= PALM_REJECTION_COOLDOWN_MS {
                return true;
            }
            // Cooldown elapsed after pen lift-off; allow touch pan/zoom again.
            self.pen_proximity_active = false;
            self.last_pen_activity_ms = None;
            return false;
        }
        true
    }

    fn handle_touch(&mut self, sample: PointerSample) -> StylusAction {
        match sample.phase {
            PointerPhase::Down => {
                self.active_gesture = Some(ActiveGesture::TouchPan {
                    last_x_px: sample.viewport_x_px,
                    last_y_px: sample.viewport_y_px,
                });
                StylusAction::None
            }
            PointerPhase::Move => {
                if let Some(ActiveGesture::TouchPan {
                    ref mut last_x_px,
                    ref mut last_y_px,
                }) = self.active_gesture
                {
                    let delta_horiz = sample.viewport_x_px - *last_x_px;
                    let delta_vert = sample.viewport_y_px - *last_y_px;
                    *last_x_px = sample.viewport_x_px;
                    *last_y_px = sample.viewport_y_px;
                    StylusAction::TouchPan {
                        dx_px: delta_horiz,
                        dy_px: delta_vert,
                    }
                } else {
                    StylusAction::None
                }
            }
            PointerPhase::Up | PointerPhase::Cancel | PointerPhase::Hover => {
                if sample.phase == PointerPhase::Up {
                    self.active_gesture = None;
                }
                StylusAction::None
            }
        }
    }

    fn handle_barrel(&mut self, sample: PointerSample) -> StylusAction {
        match sample.phase {
            PointerPhase::Down => {
                if suppress_recent_two_finger_barrel(250) {
                    return StylusAction::None;
                }
                if self.radial_menu.open {
                    let dx = sample.viewport_x_px - self.radial_menu.center_x_px;
                    let dy = sample.viewport_y_px - self.radial_menu.center_y_px;
                    if let Some(tool) = select_radial_slice(dx, dy) {
                        self.set_active_tool(tool);
                    }
                    self.close_radial_menu();
                    self.active_gesture = None;
                } else {
                    self.radial_menu = RadialMenuState {
                        open: true,
                        center_x_px: sample.viewport_x_px,
                        center_y_px: sample.viewport_y_px,
                        active_tool: self.active_tool,
                    };
                    self.active_gesture = Some(ActiveGesture::BarrelHold {
                        dragged_beyond_deadzone: false,
                    });
                }
                StylusAction::RadialMenuUpdated(self.radial_menu)
            }
            PointerPhase::Move | PointerPhase::Hover => {
                if !self.radial_menu.open {
                    return StylusAction::None;
                }
                let dx = sample.viewport_x_px - self.radial_menu.center_x_px;
                let dy = sample.viewport_y_px - self.radial_menu.center_y_px;
                let dist = dx.hypot(dy);
                if let Some(tool) = select_radial_slice(dx, dy) {
                    self.radial_menu.active_tool = tool;
                    if dist >= RADIAL_DRAG_COMMIT_PX {
                        if let Some(ActiveGesture::BarrelHold {
                            ref mut dragged_beyond_deadzone,
                        }) = self.active_gesture
                        {
                            *dragged_beyond_deadzone = true;
                        }
                    }
                    return StylusAction::RadialMenuUpdated(self.radial_menu);
                }
                StylusAction::None
            }
            PointerPhase::Up => {
                let dragged = matches!(
                    self.active_gesture,
                    Some(ActiveGesture::BarrelHold {
                        dragged_beyond_deadzone: true
                    })
                );
                self.active_gesture = None;
                if self.radial_menu.open && dragged {
                    let dx = sample.viewport_x_px - self.radial_menu.center_x_px;
                    let dy = sample.viewport_y_px - self.radial_menu.center_y_px;
                    if let Some(tool) = select_radial_slice(dx, dy) {
                        self.set_active_tool(tool);
                    }
                    self.close_radial_menu();
                    return StylusAction::RadialMenuUpdated(self.radial_menu);
                }
                StylusAction::None
            }
            PointerPhase::Cancel => {
                self.active_gesture = None;
                StylusAction::None
            }
        }
    }

    fn handle_mouse_with_radial_open(&mut self, sample: PointerSample) -> StylusAction {
        let dx = sample.viewport_x_px - self.radial_menu.center_x_px;
        let dy = sample.viewport_y_px - self.radial_menu.center_y_px;
        match sample.phase {
            PointerPhase::Move | PointerPhase::Hover => {
                if let Some(tool) = select_radial_slice(dx, dy) {
                    self.radial_menu.active_tool = tool;
                    return StylusAction::RadialMenuUpdated(self.radial_menu);
                }
                StylusAction::None
            }
            PointerPhase::Down => {
                if let Some(tool) = select_radial_slice(dx, dy) {
                    self.set_active_tool(tool);
                }
                self.close_radial_menu();
                StylusAction::RadialMenuUpdated(self.radial_menu)
            }
            PointerPhase::Up | PointerPhase::Cancel => StylusAction::None,
        }
    }

    fn handle_eraser(
        &mut self,
        sample: PointerSample,
        doc: &mut SketchDocument,
        eraser_radius_pt: f32,
    ) -> StylusAction {
        match sample.phase {
            PointerPhase::Down => {
                self.active_gesture = Some(ActiveGesture::Eraser { erasing: true });
                erase_at_sample(sample, doc, eraser_radius_pt)
            }
            PointerPhase::Move => {
                if matches!(
                    self.active_gesture,
                    Some(ActiveGesture::Eraser { erasing: true })
                ) {
                    erase_at_sample(sample, doc, eraser_radius_pt)
                } else {
                    StylusAction::None
                }
            }
            PointerPhase::Up | PointerPhase::Cancel | PointerPhase::Hover => {
                if sample.phase == PointerPhase::Up {
                    self.active_gesture = None;
                }
                StylusAction::None
            }
        }
    }

    fn handle_drawing_pointer(
        &mut self,
        sample: PointerSample,
        tool: SketchTool,
        doc: &mut SketchDocument,
        eraser_radius_pt: f32,
    ) -> StylusAction {
        if tool == SketchTool::Select {
            return self.handle_select(sample, doc);
        }
        if tool == SketchTool::Eraser {
            return self.handle_eraser(sample, doc, eraser_radius_pt);
        }
        if tool == SketchTool::Lasso {
            return self.handle_lasso(sample);
        }
        if tool == SketchTool::Text {
            if sample.phase == PointerPhase::Down {
                if let (Some(page_index), Some(anchor_pt)) = (sample.page_index, sample.page_pt) {
                    return StylusAction::TextPlacementRequested {
                        page_index,
                        anchor_pt,
                        viewport_x_px: sample.viewport_x_px,
                        viewport_y_px: sample.viewport_y_px,
                    };
                }
            }
            return StylusAction::None;
        }
        if tool == SketchTool::Ink {
            return self.handle_ink(sample);
        }
        self.handle_shape(sample, tool)
    }

    fn handle_ink(&mut self, sample: PointerSample) -> StylusAction {
        match sample.phase {
            PointerPhase::Down => {
                let (Some(page_index), Some(pt)) = (sample.page_index, sample.page_pt) else {
                    return StylusAction::None;
                };
                let ink = InkSample {
                    point: pt,
                    pressure: clamp_pressure(sample.pressure),
                    timestamp_ms: sample.timestamp_ms,
                };
                let samples = vec![ink];
                let predicted_tip_pt = predict_next_ink_sample(&samples, INK_PREDICTION_LEAD_MS);
                self.active_gesture = Some(ActiveGesture::Ink {
                    page_index,
                    samples,
                    predicted_tip_pt,
                });
                StylusAction::InkStrokeUpdated {
                    page_index,
                    sample_count: 1,
                    predicted_tip_pt,
                }
            }
            PointerPhase::Move => {
                let Some(ActiveGesture::Ink {
                    page_index,
                    ref mut samples,
                    ref mut predicted_tip_pt,
                }) = self.active_gesture
                else {
                    return StylusAction::None;
                };
                let Some(pt) = sample.page_pt else {
                    return StylusAction::None;
                };
                if let Some(last) = samples.last() {
                    let dx = pt.x - last.point.x;
                    let dy = pt.y - last.point.y;
                    if (dx * dx + dy * dy) < MIN_INK_SAMPLE_DELTA_PT * MIN_INK_SAMPLE_DELTA_PT {
                        return StylusAction::None;
                    }
                }
                samples.push(InkSample {
                    point: pt,
                    pressure: clamp_pressure(sample.pressure),
                    timestamp_ms: sample.timestamp_ms,
                });
                *predicted_tip_pt = predict_next_ink_sample(samples, INK_PREDICTION_LEAD_MS);
                StylusAction::InkStrokeUpdated {
                    page_index,
                    sample_count: samples.len(),
                    predicted_tip_pt: *predicted_tip_pt,
                }
            }
            PointerPhase::Up => {
                let Some(ActiveGesture::Ink {
                    page_index,
                    mut samples,
                    ..
                }) = self.active_gesture.take()
                else {
                    return StylusAction::None;
                };
                if let Some(pt) = sample.page_pt {
                    let should_push = samples.last().is_none_or(|last| {
                        let dx = pt.x - last.point.x;
                        let dy = pt.y - last.point.y;
                        (dx * dx + dy * dy) > 0.01
                    });
                    if should_push {
                        samples.push(InkSample {
                            point: pt,
                            pressure: clamp_pressure(sample.pressure),
                            timestamp_ms: sample.timestamp_ms,
                        });
                    }
                }
                if samples.is_empty() {
                    StylusAction::None
                } else {
                    StylusAction::InkStrokeCommitted {
                        page_index,
                        samples,
                    }
                }
            }
            PointerPhase::Hover | PointerPhase::Cancel => StylusAction::None,
        }
    }

    fn handle_shape(&mut self, sample: PointerSample, tool: SketchTool) -> StylusAction {
        match sample.phase {
            PointerPhase::Down => {
                let (Some(page_index), Some(pt)) = (sample.page_index, sample.page_pt) else {
                    return StylusAction::None;
                };
                self.active_gesture = Some(ActiveGesture::Shape {
                    tool,
                    page_index,
                    start_pt: pt,
                    current_pt: pt,
                });
                StylusAction::ShapePreviewUpdated {
                    tool,
                    page_index,
                    start_pt: pt,
                    current_pt: pt,
                }
            }
            PointerPhase::Move => {
                let Some(ActiveGesture::Shape {
                    tool: active_tool,
                    page_index,
                    start_pt,
                    ref mut current_pt,
                }) = self.active_gesture
                else {
                    return StylusAction::None;
                };
                if let Some(pt) = sample.page_pt {
                    *current_pt = pt;
                }
                StylusAction::ShapePreviewUpdated {
                    tool: active_tool,
                    page_index,
                    start_pt,
                    current_pt: *current_pt,
                }
            }
            PointerPhase::Up => {
                let Some(ActiveGesture::Shape {
                    tool: active_tool,
                    page_index,
                    start_pt,
                    mut current_pt,
                }) = self.active_gesture.take()
                else {
                    return StylusAction::None;
                };
                if let Some(pt) = sample.page_pt {
                    current_pt = pt;
                }
                let dx = (current_pt.x - start_pt.x).abs();
                let dy = (current_pt.y - start_pt.y).abs();
                if dx < 2.0 && dy < 2.0 {
                    return StylusAction::None;
                }
                StylusAction::ShapeCommitted {
                    tool: active_tool,
                    page_index,
                    start_pt,
                    end_pt: current_pt,
                }
            }
            PointerPhase::Hover | PointerPhase::Cancel => StylusAction::None,
        }
    }

    fn handle_lasso(&mut self, sample: PointerSample) -> StylusAction {
        match sample.phase {
            PointerPhase::Down => {
                self.active_gesture = Some(ActiveGesture::Lasso {
                    start_x_px: sample.viewport_x_px,
                    start_y_px: sample.viewport_y_px,
                    current_x_px: sample.viewport_x_px,
                    current_y_px: sample.viewport_y_px,
                });
                StylusAction::None
            }
            PointerPhase::Move => {
                if let Some(ActiveGesture::Lasso {
                    ref mut current_x_px,
                    ref mut current_y_px,
                    ..
                }) = self.active_gesture
                {
                    *current_x_px = sample.viewport_x_px;
                    *current_y_px = sample.viewport_y_px;
                }
                StylusAction::None
            }
            PointerPhase::Up => {
                let Some(ActiveGesture::Lasso {
                    start_x_px,
                    start_y_px,
                    ..
                }) = self.active_gesture.take()
                else {
                    return StylusAction::None;
                };
                let vp_x = start_x_px.min(sample.viewport_x_px);
                let vp_y = start_y_px.min(sample.viewport_y_px);
                let vp_w = (sample.viewport_x_px - start_x_px).abs();
                let vp_h = (sample.viewport_y_px - start_y_px).abs();
                if vp_w > MIN_LASSO_EXTENT_PX && vp_h > MIN_LASSO_EXTENT_PX {
                    StylusAction::LassoCompleted {
                        vp_x,
                        vp_y,
                        vp_w,
                        vp_h,
                    }
                } else {
                    StylusAction::None
                }
            }
            PointerPhase::Hover | PointerPhase::Cancel => StylusAction::None,
        }
    }

    fn handle_select(&mut self, sample: PointerSample, doc: &mut SketchDocument) -> StylusAction {
        match sample.phase {
            PointerPhase::Down => {
                if let (Some(page_index), Some(pt)) = (sample.page_index, sample.page_pt) {
                    if let Some(hit_id) = doc.hit_test_page(page_index, pt, SELECT_HIT_TOLERANCE_PT)
                    {
                        self.selected_element_id = Some(hit_id);
                        self.drag_last_pt = Some(pt);
                        self.active_gesture = Some(ActiveGesture::SelectDrag {
                            element_id: hit_id,
                            page_index,
                            last_pt: pt,
                            moved: false,
                        });
                        return StylusAction::ElementSelected {
                            element_id: Some(hit_id),
                            page_index: Some(page_index),
                        };
                    }
                    self.clear_selection();
                    return StylusAction::ElementSelected {
                        element_id: None,
                        page_index: Some(page_index),
                    };
                }
                self.clear_selection();
                StylusAction::ElementSelected {
                    element_id: None,
                    page_index: None,
                }
            }
            PointerPhase::Move => {
                let Some(ActiveGesture::SelectDrag {
                    element_id,
                    page_index,
                    ref mut last_pt,
                    ref mut moved,
                }) = self.active_gesture
                else {
                    return StylusAction::None;
                };
                if sample.page_index != Some(page_index) {
                    return StylusAction::None;
                }
                let Some(pt) = sample.page_pt else {
                    return StylusAction::None;
                };
                let horiz_pt = pt.x - last_pt.x;
                let vert_pt = pt.y - last_pt.y;
                if !horiz_pt.is_finite() || !vert_pt.is_finite() {
                    return StylusAction::None;
                }
                if (horiz_pt.abs() > 1e-4 || vert_pt.abs() > 1e-4)
                    && doc.translate_element(element_id, horiz_pt, vert_pt)
                {
                    *last_pt = pt;
                    self.drag_last_pt = Some(pt);
                    *moved = true;
                    return StylusAction::ElementMoved {
                        element_id,
                        page_index,
                        dx_pt: horiz_pt,
                        dy_pt: vert_pt,
                    };
                }
                StylusAction::None
            }
            PointerPhase::Up => {
                let Some(ActiveGesture::SelectDrag {
                    element_id,
                    page_index,
                    last_pt,
                    mut moved,
                }) = self.active_gesture.take()
                else {
                    self.drag_last_pt = None;
                    return StylusAction::None;
                };
                self.drag_last_pt = None;
                if sample.page_index == Some(page_index) {
                    if let Some(pt) = sample.page_pt {
                        let horiz_pt = pt.x - last_pt.x;
                        let vert_pt = pt.y - last_pt.y;
                        if horiz_pt.is_finite()
                            && vert_pt.is_finite()
                            && (horiz_pt.abs() > 1e-4 || vert_pt.abs() > 1e-4)
                            && doc.translate_element(element_id, horiz_pt, vert_pt)
                        {
                            moved = true;
                        }
                    }
                }
                StylusAction::ElementDragCommitted {
                    element_id,
                    page_index,
                    moved,
                }
            }
            PointerPhase::Hover | PointerPhase::Cancel => StylusAction::None,
        }
    }
}

fn erase_at_sample(
    sample: PointerSample,
    doc: &mut SketchDocument,
    eraser_radius_pt: f32,
) -> StylusAction {
    let (Some(page_index), Some(pt)) = (sample.page_index, sample.page_pt) else {
        return StylusAction::None;
    };
    let erased = doc.erase_intersecting(page_index, pt, eraser_radius_pt.max(2.0));
    if erased.is_empty() {
        StylusAction::None
    } else {
        StylusAction::Erased {
            page_index,
            erased_count: erased.len(),
        }
    }
}

fn clamp_pressure(pressure: f32) -> f32 {
    if pressure.is_finite() {
        pressure.clamp(0.05, 1.0)
    } else {
        0.5
    }
}

#[cfg(test)]
mod tests {
    use kite_core_types::Rgba8;
    use kite_sketch::{SketchElement, SketchKind, SketchStyle};

    use super::*;

    fn sample_event(
        kind: PointerKind,
        phase: PointerPhase,
        vp_x: f32,
        vp_y: f32,
        pt: Option<Point2D>,
        timestamp_ms: u64,
    ) -> PointerSample {
        PointerSample {
            kind,
            phase,
            viewport_x_px: vp_x,
            viewport_y_px: vp_y,
            page_index: pt.map(|_| 0),
            page_pt: pt,
            pressure: 0.75,
            timestamp_ms,
        }
    }

    #[test]
    fn radial_slice_selection_maps_all_ten_sectors() {
        assert_eq!(select_radial_slice(0.0, 0.0), None, "center deadzone");
        assert_eq!(select_radial_slice(5.0, -5.0), None, "inside 18px radius");
        assert_eq!(select_radial_slice(0.0, -40.0), Some(SketchTool::Ink));
        assert_eq!(select_radial_slice(-40.0, -40.0), Some(SketchTool::Eraser));

        let expected = [
            SketchTool::Ink,
            SketchTool::Arrow,
            SketchTool::Box,
            SketchTool::Diamond,
            SketchTool::Ellipse,
            SketchTool::Callout,
            SketchTool::Text,
            SketchTool::Lasso,
            SketchTool::Select,
            SketchTool::Eraser,
        ];
        for (idx, tool) in expected.into_iter().enumerate() {
            let slice = RADIAL_SLICES[idx];
            assert_eq!(slice.index, idx);
            assert_eq!(slice.tool, tool);
            let rad = slice.center_angle_deg.to_radians();
            let dx = 48.0 * rad.cos();
            let dy = 48.0 * rad.sin();
            assert_eq!(
                select_radial_slice(dx, dy),
                Some(tool),
                "sector {idx} ({:?} at {} deg) maps cleanly",
                tool,
                slice.center_angle_deg
            );
        }
    }

    #[test]
    fn palm_rejection_suppresses_touch_while_pen_is_in_proximity() {
        let mut router = StylusRouter::new();
        let mut doc = SketchDocument::new();

        let _ = router.handle_pointer(
            sample_event(
                PointerKind::PenNib,
                PointerPhase::Hover,
                120.0,
                120.0,
                Some(Point2D { x: 100.0, y: 100.0 }),
                10,
            ),
            &mut doc,
            8.0,
        );
        assert!(router.pen_proximity_active, "pen hover activates proximity");

        let touch_down = router.handle_pointer(
            sample_event(
                PointerKind::Touch,
                PointerPhase::Down,
                200.0,
                200.0,
                None,
                20,
            ),
            &mut doc,
            8.0,
        );
        assert_eq!(
            touch_down,
            StylusAction::SuppressedPalmTouch,
            "palm rejected"
        );

        let pinch = router.handle_touch_pinch(1.25, Point2D { x: 200.0, y: 200.0 }, 25);
        assert_eq!(pinch, StylusAction::SuppressedPalmTouch, "pinch rejected");

        router.exit_pen_proximity();
        let _ = router.handle_pointer(
            sample_event(
                PointerKind::Touch,
                PointerPhase::Down,
                200.0,
                200.0,
                None,
                30,
            ),
            &mut doc,
            8.0,
        );
        let pan = router.handle_pointer(
            sample_event(
                PointerKind::Touch,
                PointerPhase::Move,
                215.0,
                230.0,
                None,
                40,
            ),
            &mut doc,
            8.0,
        );
        assert_eq!(
            pan,
            StylusAction::TouchPan {
                dx_px: 15.0,
                dy_px: 30.0
            },
            "touch pan resumes once pen leaves proximity"
        );
    }

    #[test]
    fn pen_nib_captures_ink_with_prediction() {
        let mut router = StylusRouter::new();
        let mut doc = SketchDocument::new();

        let a1 = router.handle_pointer(
            sample_event(
                PointerKind::PenNib,
                PointerPhase::Down,
                100.0,
                100.0,
                Some(Point2D { x: 50.0, y: 50.0 }),
                100,
            ),
            &mut doc,
            8.0,
        );
        assert!(
            matches!(
                a1,
                StylusAction::InkStrokeUpdated {
                    page_index: 0,
                    sample_count: 1,
                    predicted_tip_pt: Some(_)
                }
            ),
            "first sample produces update"
        );

        let a2 = router.handle_pointer(
            sample_event(
                PointerKind::PenNib,
                PointerPhase::Move,
                120.0,
                110.0,
                Some(Point2D { x: 70.0, y: 60.0 }),
                116,
            ),
            &mut doc,
            8.0,
        );
        match a2 {
            StylusAction::InkStrokeUpdated {
                predicted_tip_pt: Some(tip),
                sample_count,
                ..
            } => {
                assert_eq!(sample_count, 2, "two samples captured");
                assert!(tip.x > 70.0, "predicted tip leads along +x motion");
            }
            other => panic!("unexpected action: {other:?}"),
        }

        let commit = router.handle_pointer(
            sample_event(
                PointerKind::PenNib,
                PointerPhase::Up,
                130.0,
                115.0,
                Some(Point2D { x: 80.0, y: 65.0 }),
                132,
            ),
            &mut doc,
            8.0,
        );
        assert!(
            matches!(
                commit,
                StylusAction::InkStrokeCommitted { page_index: 0, .. }
            ),
            "pen up commits stroke"
        );
    }

    #[test]
    fn pen_barrel_toggles_and_selects_radial_menu() {
        let mut router = StylusRouter::new();
        let mut doc = SketchDocument::new();

        let barrel_open = router.handle_pointer(
            sample_event(
                PointerKind::PenBarrel,
                PointerPhase::Down,
                300.0,
                260.0,
                None,
                200,
            ),
            &mut doc,
            8.0,
        );
        assert!(
            matches!(barrel_open, StylusAction::RadialMenuUpdated(s) if s.open),
            "barrel press opens radial menu"
        );

        // Hold-drag right-upper into Box slice (-18°) and release
        let _ = router.handle_pointer(
            sample_event(
                PointerKind::PenBarrel,
                PointerPhase::Move,
                357.0,
                241.0,
                None,
                216,
            ),
            &mut doc,
            8.0,
        );
        let barrel_up = router.handle_pointer(
            sample_event(
                PointerKind::PenBarrel,
                PointerPhase::Up,
                357.0,
                241.0,
                None,
                232,
            ),
            &mut doc,
            8.0,
        );
        assert!(
            matches!(barrel_up, StylusAction::RadialMenuUpdated(s) if !s.open && s.active_tool == SketchTool::Box),
            "barrel release selects Box tool and closes menu"
        );
        assert_eq!(router.active_tool, SketchTool::Box, "router tool updated");
    }

    #[test]
    fn pen_eraser_deletes_intersecting_stroke_immediately() {
        let mut router = StylusRouter::new();
        let mut doc = SketchDocument::new();
        doc.add_element(SketchElement {
            id: 1,
            page_index: 0,
            seed: 42,
            kind: SketchKind::Line {
                start: Point2D { x: 20.0, y: 20.0 },
                end: Point2D { x: 120.0, y: 20.0 },
                arrow: kite_sketch::ArrowHeadStyle::None,
            },
            style: SketchStyle {
                stroke: Rgba8::new(10, 20, 30, 255),
                ..SketchStyle::default()
            },
        });

        let action = router.handle_pointer(
            sample_event(
                PointerKind::PenEraser,
                PointerPhase::Down,
                70.0,
                20.0,
                Some(Point2D { x: 70.0, y: 20.0 }),
                50,
            ),
            &mut doc,
            10.0,
        );
        assert_eq!(
            action,
            StylusAction::Erased {
                page_index: 0,
                erased_count: 1
            },
            "eraser tail deletes intersecting stroke"
        );
        assert!(doc.elements.is_empty(), "document is empty after erase");
    }

    #[test]
    fn select_tool_hit_tests_and_drags_preserving_seed() {
        let mut router = StylusRouter::new();
        router.set_active_tool(SketchTool::Select);
        assert_eq!(SketchTool::from_index(9), Some(SketchTool::Select));
        assert_eq!(SketchTool::Select.to_index(), 9);
        assert_eq!(SketchTool::Select.label(), "Select");

        let mut doc = SketchDocument::new();
        doc.add_element(SketchElement {
            id: 42,
            page_index: 0,
            seed: 777,
            kind: SketchKind::Rectangle {
                bounds: kite_core_types::PageRectPt {
                    left: 50.0,
                    top: 60.0,
                    right: 150.0,
                    bottom: 120.0,
                },
                corner_radius_pt: 4.0,
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });

        let down = router.handle_pointer(
            sample_event(
                PointerKind::Mouse,
                PointerPhase::Down,
                54.0,
                62.0,
                Some(Point2D { x: 54.0, y: 62.0 }),
                10,
            ),
            &mut doc,
            8.0,
        );
        assert_eq!(
            down,
            StylusAction::ElementSelected {
                element_id: Some(42),
                page_index: Some(0),
            }
        );
        assert_eq!(router.selected_element_id, Some(42));
        assert_eq!(router.drag_last_pt, Some(Point2D { x: 54.0, y: 62.0 }));

        let mv = router.handle_pointer(
            sample_event(
                PointerKind::Mouse,
                PointerPhase::Move,
                74.0,
                92.0,
                Some(Point2D { x: 74.0, y: 92.0 }),
                20,
            ),
            &mut doc,
            8.0,
        );
        assert_eq!(
            mv,
            StylusAction::ElementMoved {
                element_id: 42,
                page_index: 0,
                dx_pt: 20.0,
                dy_pt: 30.0,
            }
        );

        let up = router.handle_pointer(
            sample_event(
                PointerKind::Mouse,
                PointerPhase::Up,
                74.0,
                92.0,
                Some(Point2D { x: 74.0, y: 92.0 }),
                30,
            ),
            &mut doc,
            8.0,
        );
        assert_eq!(
            up,
            StylusAction::ElementDragCommitted {
                element_id: 42,
                page_index: 0,
                moved: true,
            }
        );
        assert_eq!(router.selected_element_id, Some(42));
        assert_eq!(router.drag_last_pt, None);

        let moved_el = &doc.elements[0];
        assert_eq!(moved_el.seed, 777, "drag translation preserves seed");
        if let SketchKind::Rectangle { bounds, .. } = moved_el.kind {
            assert!((bounds.left - 70.0).abs() < 0.01);
            assert!((bounds.top - 90.0).abs() < 0.01);
        } else {
            panic!("expected rectangle");
        }
    }

    #[test]
    fn select_tool_deletes_selected_and_clears_on_empty_click() {
        let mut router = StylusRouter::new();
        router.set_active_tool(SketchTool::Select);
        let mut doc = SketchDocument::new();
        doc.add_element(SketchElement {
            id: 43,
            page_index: 0,
            seed: 888,
            kind: SketchKind::Ellipse {
                bounds: kite_core_types::PageRectPt {
                    left: 20.0,
                    top: 20.0,
                    right: 60.0,
                    bottom: 60.0,
                },
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });

        let _ = router.handle_pointer(
            sample_event(
                PointerKind::Mouse,
                PointerPhase::Down,
                20.0,
                40.0,
                Some(Point2D { x: 20.0, y: 40.0 }),
                40,
            ),
            &mut doc,
            8.0,
        );
        assert_eq!(router.selected_element_id, Some(43));

        let removed = router.delete_selected(&mut doc);
        assert!(removed.is_some());
        assert_eq!(doc.elements.len(), 0);
        assert_eq!(router.selected_element_id, None);

        doc.add_element(SketchElement {
            id: 44,
            page_index: 0,
            seed: 999,
            kind: SketchKind::Ellipse {
                bounds: kite_core_types::PageRectPt {
                    left: 20.0,
                    top: 20.0,
                    right: 60.0,
                    bottom: 60.0,
                },
                rotation_deg: 0.0,
            },
            style: SketchStyle::default(),
        });
        let _ = router.handle_pointer(
            sample_event(
                PointerKind::Mouse,
                PointerPhase::Down,
                20.0,
                40.0,
                Some(Point2D { x: 20.0, y: 40.0 }),
                45,
            ),
            &mut doc,
            8.0,
        );
        assert_eq!(router.selected_element_id, Some(44));

        let empty_click = router.handle_pointer(
            sample_event(
                PointerKind::Mouse,
                PointerPhase::Down,
                400.0,
                400.0,
                Some(Point2D { x: 400.0, y: 400.0 }),
                50,
            ),
            &mut doc,
            8.0,
        );
        assert_eq!(
            empty_click,
            StylusAction::ElementSelected {
                element_id: None,
                page_index: Some(0),
            }
        );
        assert_eq!(router.selected_element_id, None);
    }

    #[test]
    fn hardware_touch_tracker_extracts_force_pressure_and_pinch() {
        let mut tracker = HardwareTouchTracker::default();
        assert!(!tracker.is_stylus_nib_active());

        let pinch_none = tracker.on_touch_event(
            1,
            PointerPhase::Down,
            Point2D { x: 100.0, y: 100.0 },
            Some(0.45),
        );
        assert!(pinch_none.is_none());
        assert!(tracker.is_stylus_nib_active());
        assert!((tracker.effective_pressure(PointerKind::PenNib) - 0.45).abs() <= 1e-5);

        let _ = tracker.on_touch_event(
            1,
            PointerPhase::Up,
            Point2D { x: 100.0, y: 100.0 },
            Some(0.45),
        );
        assert!(!tracker.is_stylus_nib_active());

        // Two-finger capacitive touch pinch (no force) computes scale factor & center cleanly.
        let _ = tracker.on_touch_event(10, PointerPhase::Down, Point2D { x: 0.0, y: 0.0 }, None);
        let _ = tracker.on_touch_event(11, PointerPhase::Down, Point2D { x: 100.0, y: 0.0 }, None);
        let zoom =
            tracker.on_touch_event(11, PointerPhase::Move, Point2D { x: 150.0, y: 0.0 }, None);
        let Some((scale, center)) = zoom else {
            panic!("expected 2-finger pinch delta");
        };
        assert!((scale - 1.5).abs() <= 1e-4);
        assert!((center.x - 75.0).abs() <= 1e-4);
    }

    #[test]
    fn callout_tool_maps_index_ten_and_commits_shape() {
        assert_eq!(SketchTool::from_index(10), Some(SketchTool::Callout));
        assert_eq!(SketchTool::Callout.to_index(), 10);
        assert_eq!(SketchTool::Callout.label(), "Callout");

        let mut router = StylusRouter::new();
        let mut doc = SketchDocument::new();
        assert_eq!(
            router.select_radial_tool_by_index(5),
            Some(SketchTool::Callout)
        );
        assert_eq!(router.active_tool, SketchTool::Callout);

        let down = router.handle_pointer(
            sample_event(
                PointerKind::Mouse,
                PointerPhase::Down,
                100.0,
                100.0,
                Some(Point2D { x: 100.0, y: 100.0 }),
                10,
            ),
            &mut doc,
            8.0,
        );
        assert_eq!(
            down,
            StylusAction::ShapePreviewUpdated {
                tool: SketchTool::Callout,
                page_index: 0,
                start_pt: Point2D { x: 100.0, y: 100.0 },
                current_pt: Point2D { x: 100.0, y: 100.0 },
            }
        );

        let mv = router.handle_pointer(
            sample_event(
                PointerKind::Mouse,
                PointerPhase::Move,
                220.0,
                170.0,
                Some(Point2D { x: 220.0, y: 170.0 }),
                20,
            ),
            &mut doc,
            8.0,
        );
        assert_eq!(
            mv,
            StylusAction::ShapePreviewUpdated {
                tool: SketchTool::Callout,
                page_index: 0,
                start_pt: Point2D { x: 100.0, y: 100.0 },
                current_pt: Point2D { x: 220.0, y: 170.0 },
            }
        );

        let up = router.handle_pointer(
            sample_event(
                PointerKind::Mouse,
                PointerPhase::Up,
                220.0,
                170.0,
                Some(Point2D { x: 220.0, y: 170.0 }),
                30,
            ),
            &mut doc,
            8.0,
        );
        assert_eq!(
            up,
            StylusAction::ShapeCommitted {
                tool: SketchTool::Callout,
                page_index: 0,
                start_pt: Point2D { x: 100.0, y: 100.0 },
                end_pt: Point2D { x: 220.0, y: 170.0 },
            }
        );
    }
}

#[derive(Debug, Clone, Copy)]
struct ActiveTouchPoint {
    id: u64,
    pos_px: Point2D,
}

/// Tracks OS touch/stylus events (`Force` pressure + two-finger pinch geometry)
/// to feed real digitizer pressure and touch-pinch zoom into [`StylusRouter`].
#[derive(Debug, Clone, Default)]
pub struct HardwareTouchTracker {
    active_contacts: Vec<ActiveTouchPoint>,
    live_stylus_pressure: Option<f32>,
    stylus_nib_active: bool,
    last_pinch_distance_px: Option<f32>,
    contact_starts: Vec<(u64, Point2D, std::time::Instant)>,
    two_finger_tap_started: Option<std::time::Instant>,
    two_finger_tap_center: Option<Point2D>,
    two_finger_tap_invalidated: bool,
    pending_two_finger_tap: Option<Point2D>,
}

impl HardwareTouchTracker {
    /// Updates touch/stylus tracking from an OS touch event and optionally returns
    /// `(scale_factor, center_px)` for a multi-touch two-finger pinch gesture.
    ///
    /// Also records clean 2-finger taps (no significant travel, `< 320 ms`) retrievable via
    /// [`Self::take_two_finger_tap`] so touchscreens & Windows trackpads can summon the Radial Wheel.
    pub fn on_touch_event(
        &mut self,
        touch_id: u64,
        phase: PointerPhase,
        pos_px: Point2D,
        normalized_force: Option<f32>,
    ) -> Option<(f32, Point2D)> {
        if let Some(force) = normalized_force {
            match phase {
                PointerPhase::Down | PointerPhase::Move | PointerPhase::Hover => {
                    self.stylus_nib_active = true;
                    if force.is_finite() {
                        self.live_stylus_pressure = Some(force.clamp(0.15, 1.0));
                    }
                }
                PointerPhase::Up | PointerPhase::Cancel => {
                    self.stylus_nib_active = false;
                    self.live_stylus_pressure = None;
                }
            }
            self.last_pinch_distance_px = None;
            self.two_finger_tap_invalidated = true;
            return None;
        }

        let now = std::time::Instant::now();
        if !self.update_contact_and_tap(touch_id, phase, pos_px, now) {
            return None;
        }

        if self.active_contacts.len() != 2 {
            self.last_pinch_distance_px = None;
            return None;
        }

        let a = self.active_contacts[0].pos_px;
        let b = self.active_contacts[1].pos_px;
        let dist = (a.x - b.x).hypot(a.y - b.y);
        let center = Point2D {
            x: f32::midpoint(a.x, b.x),
            y: f32::midpoint(a.y, b.y),
        };
        if dist < 4.0 {
            return None;
        }
        let scale = self
            .last_pinch_distance_px
            .filter(|&prev| prev >= 4.0)
            .map(|prev| (dist / prev).clamp(0.5, 2.0));
        self.last_pinch_distance_px = Some(dist);
        scale.map(|s| (s, center))
    }

    fn update_contact_and_tap(
        &mut self,
        touch_id: u64,
        phase: PointerPhase,
        pos_px: Point2D,
        now: std::time::Instant,
    ) -> bool {
        match phase {
            PointerPhase::Down => {
                if let Some(existing) = self.active_contacts.iter_mut().find(|c| c.id == touch_id) {
                    existing.pos_px = pos_px;
                } else {
                    self.active_contacts.push(ActiveTouchPoint {
                        id: touch_id,
                        pos_px,
                    });
                    self.contact_starts.push((touch_id, pos_px, now));
                }
                if self.active_contacts.len() == 2 {
                    let a = self.active_contacts[0].pos_px;
                    let b = self.active_contacts[1].pos_px;
                    self.two_finger_tap_started = Some(now);
                    self.two_finger_tap_center = Some(Point2D {
                        x: f32::midpoint(a.x, b.x),
                        y: f32::midpoint(a.y, b.y),
                    });
                    self.two_finger_tap_invalidated = false;
                } else if self.active_contacts.len() > 2 {
                    self.two_finger_tap_invalidated = true;
                }
                true
            }
            PointerPhase::Move => {
                if let Some(existing) = self.active_contacts.iter_mut().find(|c| c.id == touch_id) {
                    existing.pos_px = pos_px;
                } else {
                    self.active_contacts.push(ActiveTouchPoint {
                        id: touch_id,
                        pos_px,
                    });
                }
                if let Some((_, start, _)) = self
                    .contact_starts
                    .iter()
                    .find(|(id, _, _)| *id == touch_id)
                {
                    if (pos_px.x - start.x).hypot(pos_px.y - start.y) > TWO_FINGER_TAP_MAX_MOVE_PX {
                        self.two_finger_tap_invalidated = true;
                    }
                }
                true
            }
            PointerPhase::Up | PointerPhase::Cancel => {
                if phase == PointerPhase::Cancel {
                    self.two_finger_tap_invalidated = true;
                }
                self.active_contacts.retain(|c| c.id != touch_id);
                self.contact_starts.retain(|(id, _, _)| *id != touch_id);
                if self.active_contacts.is_empty() {
                    if let (Some(started), Some(center)) = (
                        self.two_finger_tap_started.take(),
                        self.two_finger_tap_center.take(),
                    ) {
                        if !self.two_finger_tap_invalidated
                            && started.elapsed()
                                <= std::time::Duration::from_millis(TWO_FINGER_TAP_MAX_MS)
                        {
                            self.pending_two_finger_tap = Some(center);
                        }
                    }
                    self.two_finger_tap_invalidated = false;
                }
                self.last_pinch_distance_px = None;
                false
            }
            PointerPhase::Hover => false,
        }
    }

    /// Consumes a completed 2-finger tap center position in logical window pixels.
    pub fn take_two_finger_tap(&mut self) -> Option<Point2D> {
        self.pending_two_finger_tap.take()
    }
}

thread_local! {
    static LAST_TWO_FINGER_RADIAL_AT: std::cell::Cell<Option<std::time::Instant>> =
        const { std::cell::Cell::new(None) };
}

/// Records that a 2-finger tap just opened the Radial Wheel so synthetic Windows PTP
/// `WM_RBUTTONDOWN` events arriving within `250 ms` do not immediately toggle it closed.
pub fn record_two_finger_radial_open() {
    LAST_TWO_FINGER_RADIAL_AT.with(|cell| cell.set(Some(std::time::Instant::now())));
}

/// Returns `true` if a 2-finger tap opened the Radial Wheel within `window_ms`.
pub fn suppress_recent_two_finger_barrel(window_ms: u64) -> bool {
    LAST_TWO_FINGER_RADIAL_AT.with(|cell| {
        cell.get()
            .is_some_and(|t| t.elapsed() <= std::time::Duration::from_millis(window_ms))
    })
}

/// Chrome & split-pane layout offsets used to convert window-space 2-finger tap coordinates
/// into active-pane-local coordinates matching `radial_menu_canvas_coords`.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent UI chrome visibility flags"
)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaneTapLayout {
    /// True while Zen mode hides the top tab bar and sidebar.
    pub zen_mode: bool,
    /// True while the left outline sidebar is visible.
    pub sidebar_open: bool,
    /// True while Split View is active.
    pub split_enabled: bool,
    /// True when Split View lays panes out side-by-side (false = stacked vertically).
    pub split_horizontal: bool,
    /// True when the active pane receiving the tap is the secondary split pane.
    pub is_secondary: bool,
    /// Logical `(width, height)` of the primary pane.
    pub primary_pane_wh: (f32, f32),
}

/// Converts a window-space 2-finger tap coordinate into active-pane-local coordinates
/// matching `radial_menu_canvas_coords`.
pub fn window_tap_to_pane_coords(win_pos: Point2D, layout: PaneTapLayout) -> (f32, f32) {
    let tab_h = if layout.zen_mode { 0.0 } else { 44.0 };
    let side_w = if layout.sidebar_open && !layout.zen_mode {
        260.0
    } else {
        0.0
    };
    let split_hdr = if layout.split_enabled { 28.0 } else { 0.0 };
    let mut x = win_pos.x - side_w;
    let mut y = win_pos.y - tab_h - split_hdr;
    if layout.split_enabled && layout.is_secondary {
        if layout.split_horizontal {
            x -= layout.primary_pane_wh.0 + 5.0;
        } else {
            y -= layout.primary_pane_wh.1 + 5.0;
        }
    }
    (x.max(0.0), y.max(0.0))
}

impl HardwareTouchTracker {
    /// Returns `true` while an active force-capable stylus contact is down.
    pub fn is_stylus_nib_active(&self) -> bool {
        self.stylus_nib_active
    }

    /// Returns live normalized stylus pressure when active, else sensible pointer defaults.
    pub fn effective_pressure(&self, kind: PointerKind) -> f32 {
        match kind {
            PointerKind::PenNib => self.live_stylus_pressure.unwrap_or(0.72),
            _ => 0.65,
        }
    }
}

#[cfg(test)]
mod two_finger_tap_tests {
    use super::*;

    #[test]
    fn two_finger_tap_triggers_once_and_pinch_does_not() {
        let mut tracker = HardwareTouchTracker::default();
        assert_eq!(
            tracker.on_touch_event(1, PointerPhase::Down, Point2D { x: 100.0, y: 100.0 }, None),
            None
        );
        assert_eq!(
            tracker.on_touch_event(2, PointerPhase::Down, Point2D { x: 140.0, y: 100.0 }, None),
            None
        );
        let _ = tracker.on_touch_event(1, PointerPhase::Up, Point2D { x: 102.0, y: 100.0 }, None);
        let _ = tracker.on_touch_event(2, PointerPhase::Up, Point2D { x: 140.0, y: 102.0 }, None);
        let tap = tracker
            .take_two_finger_tap()
            .expect("2-finger tap detected");
        assert!((tap.x - 120.0).abs() < 1.0 && (tap.y - 100.0).abs() < 1.0);
        assert_eq!(tracker.take_two_finger_tap(), None);

        // Pinch (> 12 px move) must NOT emit a 2-finger tap
        let _ = tracker.on_touch_event(3, PointerPhase::Down, Point2D { x: 100.0, y: 100.0 }, None);
        let _ = tracker.on_touch_event(4, PointerPhase::Down, Point2D { x: 140.0, y: 100.0 }, None);
        let _ = tracker.on_touch_event(4, PointerPhase::Move, Point2D { x: 185.0, y: 100.0 }, None);
        let _ = tracker.on_touch_event(3, PointerPhase::Up, Point2D { x: 100.0, y: 100.0 }, None);
        let _ = tracker.on_touch_event(4, PointerPhase::Up, Point2D { x: 185.0, y: 100.0 }, None);
        assert_eq!(tracker.take_two_finger_tap(), None);
    }

    #[test]
    fn barrel_tap_with_small_jitter_keeps_radial_wheel_open() {
        let mut router = StylusRouter::new();
        let mut doc = SketchDocument::new();
        let down = router.handle_pointer(
            PointerSample {
                kind: PointerKind::PenBarrel,
                phase: PointerPhase::Down,
                viewport_x_px: 200.0,
                viewport_y_px: 200.0,
                page_index: Some(0),
                page_pt: Some(Point2D { x: 100.0, y: 100.0 }),
                pressure: 0.5,
                timestamp_ms: 10,
            },
            &mut doc,
            10.0,
        );
        assert!(matches!(down, StylusAction::RadialMenuUpdated(s) if s.open));
        // Slight jitter (22 px > 18 px deadzone, < 32 px commit threshold) must NOT auto-close
        let _ = router.handle_pointer(
            PointerSample {
                kind: PointerKind::PenBarrel,
                phase: PointerPhase::Move,
                viewport_x_px: 222.0,
                viewport_y_px: 200.0,
                page_index: Some(0),
                page_pt: Some(Point2D { x: 122.0, y: 100.0 }),
                pressure: 0.5,
                timestamp_ms: 20,
            },
            &mut doc,
            10.0,
        );
        let _ = router.handle_pointer(
            PointerSample {
                kind: PointerKind::PenBarrel,
                phase: PointerPhase::Up,
                viewport_x_px: 222.0,
                viewport_y_px: 200.0,
                page_index: Some(0),
                page_pt: Some(Point2D { x: 122.0, y: 100.0 }),
                pressure: 0.5,
                timestamp_ms: 30,
            },
            &mut doc,
            10.0,
        );
        assert!(router.radial_menu.open);
    }

    #[test]
    fn window_tap_offsets_and_barrel_suppression_work() {
        let (x, y) = window_tap_to_pane_coords(
            Point2D { x: 800.0, y: 200.0 },
            PaneTapLayout {
                zen_mode: false,
                sidebar_open: false,
                split_enabled: true,
                split_horizontal: true,
                is_secondary: true,
                primary_pane_wh: (500.0, 600.0),
            },
        );
        assert!((x - 295.0).abs() < 0.1 && (y - 128.0).abs() < 0.1);

        record_two_finger_radial_open();
        assert!(suppress_recent_two_finger_barrel(250));
    }
}

// ============================================================================
// Plug-and-Play Generic Windows Ink (`PT_PEN`) Dynamic Stylus State Machine
// ============================================================================

/// Win32 `POINTER_INPUT_TYPE` value for pen/stylus pointers.
pub const WIN_PT_PEN: u32 = 3;
/// Win32 `POINTER_FLAG_INRANGE`: pen is hovering or contacting digitizer.
pub const WIN_POINTER_FLAG_INRANGE: u32 = 0x0002;
/// Win32 `POINTER_FLAG_INCONTACT`: pen nib/eraser is touching glass.
pub const WIN_POINTER_FLAG_INCONTACT: u32 = 0x0004;
/// Win32 `POINTER_FLAG_SECONDBUTTON`: secondary button pressed on contact.
pub const WIN_POINTER_FLAG_SECONDBUTTON: u32 = 0x0020;
/// Win32 `PEN_FLAG_BARREL`: stylus barrel button held.
pub const WIN_PEN_FLAG_BARREL: u32 = 0x0001;
/// Win32 `PEN_FLAG_INVERTED`: stylus flipped to tail/eraser end.
pub const WIN_PEN_FLAG_INVERTED: u32 = 0x0002;
/// Win32 `PEN_FLAG_ERASER`: dedicated eraser button pressed.
pub const WIN_PEN_FLAG_ERASER: u32 = 0x0004;

/// Maximum window between 2 barrel rising edges to open the Radial Wheel while hovering.
pub const BARREL_DOUBLE_CLICK_MS: u64 = 400;
/// Minimum debounce interval between barrel presses stepping Radial Wheel slices.
pub const BARREL_STEP_DEBOUNCE_MS: u64 = 120;
/// Total slices in [`RADIAL_SLICES`].
pub const RADIAL_SLICE_COUNT: usize = RADIAL_SLICES.len();

/// Whether a `PT_PEN` event represents an active packet or `WM_POINTERLEAVE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum WinPenEventKind {
    /// Enter, update, down, or up packet while pointer is active.
    Active,
    /// `WM_POINTERLEAVE` exit notification.
    Leave,
}

/// Whether the Radial Wheel is currently closed or open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RadialWheelStatus {
    /// Radial Wheel is hidden.
    Closed,
    /// Radial Wheel is visible on screen.
    Open,
}

/// Normalized platform-agnostic snapshot decoded from a Win32 `PT_PEN` message.
#[derive(Debug, Clone, Copy, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "1:1 representation of independent Win32 POINTER_FLAG/PEN_FLAG hardware bits"
)]
pub struct WinPenSample {
    /// Logical window-space X coordinate (`px`).
    pub x_px: f32,
    /// Logical window-space Y coordinate (`px`).
    pub y_px: f32,
    /// True when `POINTER_FLAG_INRANGE` is set.
    pub in_range: bool,
    /// True when `POINTER_FLAG_INCONTACT` is set.
    pub in_contact: bool,
    /// True when `PEN_FLAG_BARREL` (or `POINTER_FLAG_SECONDBUTTON` on contact) is set.
    pub barrel: bool,
    /// True when `PEN_FLAG_ERASER` or `PEN_FLAG_INVERTED` is set.
    pub eraser_or_inverted: bool,
    /// Normalized pen pressure in `0.0..=1.0` when reported (`> 0`).
    pub pressure_01: Option<f32>,
    /// Active packet vs `WM_POINTERLEAVE`.
    pub kind: WinPenEventKind,
}

impl WinPenSample {
    /// Decodes raw Win32 `POINTER_INFO::pointerFlags`, `POINTER_PEN_INFO::penFlags`,
    /// and `pressure` (`0..=1024`) into a platform-agnostic [`WinPenSample`].
    #[must_use]
    pub fn from_raw_flags(
        x_px: f32,
        y_px: f32,
        pointer_flags: u32,
        pen_flags: u32,
        pressure: u32,
        kind: WinPenEventKind,
    ) -> Self {
        let leaving = kind == WinPenEventKind::Leave;
        let in_range = !leaving && (pointer_flags & WIN_POINTER_FLAG_INRANGE) != 0;
        let in_contact = !leaving && (pointer_flags & WIN_POINTER_FLAG_INCONTACT) != 0;
        let barrel = (pen_flags & WIN_PEN_FLAG_BARREL) != 0
            || (in_contact && (pointer_flags & WIN_POINTER_FLAG_SECONDBUTTON) != 0);
        let eraser_or_inverted = (pen_flags & (WIN_PEN_FLAG_ERASER | WIN_PEN_FLAG_INVERTED)) != 0;
        #[expect(
            clippy::cast_precision_loss,
            reason = "pressure is clamped to 0..=1024 which is exact in f32"
        )]
        let pressure_01 = if pressure > 0 {
            Some((pressure.min(1024) as f32 / 1024.0).clamp(0.0, 1.0))
        } else {
            None
        };
        Self {
            x_px,
            y_px,
            in_range,
            in_contact,
            barrel,
            eraser_or_inverted,
            pressure_01,
            kind,
        }
    }
}

/// Action emitted by [`StylusBarrelState`] for each decoded `PT_PEN` event.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum StylusBarrelAction {
    /// Fast hover-only update (zero tile recomposition).
    Hover {
        /// Logical window X coordinate.
        x_px: f32,
        /// Logical window Y coordinate.
        y_px: f32,
        /// True when eraser tail/button is active while hovering.
        eraser_active: bool,
    },
    /// 2× barrel click while hovering opened the Radial Wheel.
    OpenRadialWheel {
        /// Logical window X coordinate.
        x_px: f32,
        /// Logical window Y coordinate.
        y_px: f32,
        /// Initially highlighted slice index (`0`).
        initial_slot: usize,
    },
    /// Single barrel press while the Radial Wheel is open stepped the highlight ring.
    StepRadialSlot {
        /// Newly highlighted slice index (`0..slot_count`).
        next_slot: usize,
    },
    /// `PEN_FLAG_ERASER | PEN_FLAG_INVERTED` transitioned `false -> true`.
    SwapToEraser {
        /// Tool active before auto-swapping to Eraser.
        previous_tool: SketchTool,
    },
    /// `PEN_FLAG_ERASER | PEN_FLAG_INVERTED` transitioned `true -> false`.
    RestoreTool {
        /// Previously stashed tool to restore.
        tool: SketchTool,
    },
    /// Pen left digitizer range (`WM_POINTERLEAVE` or `!INRANGE`).
    PointerLeave {
        /// Stashed tool to restore if the pen exited range mid-erase.
        restore_tool: Option<SketchTool>,
    },
}

/// Pure-Rust rising-edge barrel click & auto-eraser state machine for Windows `PT_PEN` input.
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independent rising-edge barrel, eraser, proximity, and contact-suppression flags"
)]
pub struct StylusBarrelState {
    prev_barrel: bool,
    prev_eraser: bool,
    last_barrel_press_at: Option<Instant>,
    last_barrel_step_at: Option<Instant>,
    stashed_tool: Option<SketchTool>,
    highlighted_index: i32,
    suppress_next_contact: bool,
    pen_in_range: bool,
}

impl Default for StylusBarrelState {
    fn default() -> Self {
        Self {
            prev_barrel: false,
            prev_eraser: false,
            last_barrel_press_at: None,
            last_barrel_step_at: None,
            stashed_tool: None,
            highlighted_index: -1,
            suppress_next_contact: false,
            pen_in_range: false,
        }
    }
}

impl StylusBarrelState {
    /// Returns the currently barrel-stepped Radial Wheel slice index, or `-1` when inactive.
    #[must_use]
    pub const fn highlighted_index(&self) -> i32 {
        self.highlighted_index
    }

    /// Returns `true` when the Win32 `PT_PEN` hook currently sees a stylus in range.
    #[must_use]
    pub const fn is_pen_in_range(&self) -> bool {
        self.pen_in_range
    }

    /// Clears transient Radial Wheel barrel-step state when the wheel closes.
    pub fn reset_radial(&mut self) {
        self.highlighted_index = -1;
        self.last_barrel_step_at = None;
        self.suppress_next_contact = false;
    }

    /// Consumes the one-shot contact suppression guard preventing a stray ink dot
    /// immediately after opening/confirming via barrel click.
    pub fn consume_suppressed_contact(&mut self) -> bool {
        std::mem::take(&mut self.suppress_next_contact)
    }

    /// Processes a single `PT_PEN` sample with deterministic monotonic clock `now`.
    pub fn on_pen_sample(
        &mut self,
        sample: WinPenSample,
        now: Instant,
        radial_status: RadialWheelStatus,
        current_tool: SketchTool,
        slot_count: usize,
    ) -> Vec<StylusBarrelAction> {
        let mut actions = Vec::new();

        // Out of range / WM_POINTERLEAVE clears transient click state & restores mid-erase tool.
        if sample.kind == WinPenEventKind::Leave || !sample.in_range {
            self.pen_in_range = false;
            self.prev_barrel = false;
            self.prev_eraser = false;
            self.last_barrel_press_at = None;
            self.last_barrel_step_at = None;
            self.suppress_next_contact = false;
            let restore_tool = self.stashed_tool.take();
            actions.push(StylusBarrelAction::PointerLeave { restore_tool });
            return actions;
        }

        self.pen_in_range = true;

        // Auto-eraser tail / button toggle (`PEN_FLAG_ERASER | PEN_FLAG_INVERTED`).
        if sample.eraser_or_inverted && !self.prev_eraser {
            if self.stashed_tool.is_none() && current_tool != SketchTool::Eraser {
                self.stashed_tool = Some(current_tool);
                actions.push(StylusBarrelAction::SwapToEraser {
                    previous_tool: current_tool,
                });
            }
        } else if !sample.eraser_or_inverted && self.prev_eraser {
            if let Some(tool) = self.stashed_tool.take() {
                actions.push(StylusBarrelAction::RestoreTool { tool });
            }
        }
        self.prev_eraser = sample.eraser_or_inverted;

        // Fast hover update when above glass (`INRANGE && !INCONTACT`).
        if !sample.in_contact {
            actions.push(StylusBarrelAction::Hover {
                x_px: sample.x_px,
                y_px: sample.y_px,
                eraser_active: sample.eraser_or_inverted,
            });
        }

        // Strict rising-edge barrel detection (ignores continuous hold auto-repeat).
        let barrel_rising = sample.barrel && !self.prev_barrel;
        self.prev_barrel = sample.barrel;

        if barrel_rising && !sample.in_contact {
            if radial_status == RadialWheelStatus::Open {
                let debounced = self.last_barrel_step_at.is_none_or(|prev| {
                    now.saturating_duration_since(prev)
                        >= Duration::from_millis(BARREL_STEP_DEBOUNCE_MS)
                });
                if debounced && slot_count > 0 {
                    let cur = usize::try_from(self.highlighted_index.max(0)).unwrap_or(0);
                    let next_slot = if self.highlighted_index < 0 {
                        0
                    } else {
                        (cur + 1) % slot_count
                    };
                    self.highlighted_index = i32::try_from(next_slot).unwrap_or(0);
                    self.last_barrel_step_at = Some(now);
                    actions.push(StylusBarrelAction::StepRadialSlot { next_slot });
                }
            } else if let Some(prev) = self.last_barrel_press_at {
                if now.saturating_duration_since(prev)
                    <= Duration::from_millis(BARREL_DOUBLE_CLICK_MS)
                {
                    self.last_barrel_press_at = None;
                    self.last_barrel_step_at = Some(now);
                    self.highlighted_index = 0;
                    self.suppress_next_contact = true;
                    actions.push(StylusBarrelAction::OpenRadialWheel {
                        x_px: sample.x_px,
                        y_px: sample.y_px,
                        initial_slot: 0,
                    });
                } else {
                    self.last_barrel_press_at = Some(now);
                }
            } else {
                self.last_barrel_press_at = Some(now);
            }
        }

        actions
    }
}

/// Converts a window-space `PT_PEN` coordinate into pane-local coordinates matching
/// `AppController::radial_menu_canvas_coords` (268px sidebar, 44px tab bar, 28px split headers).
#[must_use]
pub fn window_pen_to_pane_coords(win_pos: Point2D, layout: PaneTapLayout) -> (f32, f32) {
    let tab_h = if layout.zen_mode { 0.0 } else { 44.0 };
    let side_w = if layout.sidebar_open && !layout.zen_mode {
        268.0
    } else {
        0.0
    };
    let mut x = win_pos.x - side_w;
    let mut y = win_pos.y - tab_h;
    if layout.split_enabled {
        y -= 28.0;
        if layout.is_secondary {
            if layout.split_horizontal {
                x -= layout.primary_pane_wh.0 + 5.0;
            } else {
                y -= layout.primary_pane_wh.1 + 5.0 + 28.0;
            }
        }
    }
    (x.max(0.0), y.max(0.0))
}

#[derive(Debug, Clone, Copy, Default)]
struct WinPenLiveSnapshot {
    in_range: bool,
    eraser: bool,
    barrel: bool,
    pressure_01: Option<f32>,
}

thread_local! {
    static WIN_PEN_LIVE: Cell<WinPenLiveSnapshot> = const {
        Cell::new(WinPenLiveSnapshot {
            in_range: false,
            eraser: false,
            barrel: false,
            pressure_01: None,
        })
    };
}

/// Returns `true` when the Windows `PT_PEN` hook reports a stylus hovering or in contact.
#[must_use]
pub fn win_pen_in_range() -> bool {
    WIN_PEN_LIVE.with(|c| c.get().in_range)
}

/// Returns `true` when the Windows `PT_PEN` hook reports `PEN_FLAG_ERASER | PEN_FLAG_INVERTED`.
#[must_use]
pub fn win_pen_eraser_active() -> bool {
    WIN_PEN_LIVE.with(|c| c.get().eraser)
}

/// Returns `true` when the Windows `PT_PEN` hook reports `PEN_FLAG_BARREL`.
#[must_use]
pub fn win_pen_barrel_active() -> bool {
    WIN_PEN_LIVE.with(|c| c.get().barrel)
}

/// Returns the live normalized `PT_PEN` pressure when reported, else `None`.
#[must_use]
pub fn win_pen_pressure() -> Option<f32> {
    WIN_PEN_LIVE.with(|c| {
        let s = c.get();
        if s.in_range {
            s.pressure_01
        } else {
            None
        }
    })
}

/// Resolves the active [`PointerKind`] directly from [`AppController`] state (touch + dormant `PT_PEN`).
/// Returns `None` when a post-barrel contact should be suppressed to prevent a stray ink dot.
pub(crate) fn resolve_effective_pointer_kind(
    ctrl: &mut crate::AppController,
    event: &slint::language::PointerEvent,
    phase: PointerPhase,
) -> Option<PointerKind> {
    let kind = if win_pen_eraser_active() {
        PointerKind::PenEraser
    } else if win_pen_barrel_active() {
        PointerKind::PenBarrel
    } else {
        let nib = if ctrl.touch_tracker.is_stylus_nib_active() || win_pen_in_range() {
            crate::transform::HardwareNibState::Active
        } else {
            crate::transform::HardwareNibState::Inactive
        };
        crate::transform::classify_slint_pointer_kind(event, nib)
    };
    if phase == PointerPhase::Down
        && kind == PointerKind::PenNib
        && ctrl.stylus.barrel_state.consume_suppressed_contact()
    {
        return None;
    }
    Some(kind)
}

#[cfg(target_os = "windows")]
fn restore_lasso_mode(ctrl: &mut crate::AppController, tool: SketchTool) {
    ctrl.lasso_mode = if tool == SketchTool::Lasso {
        crate::LassoMode::PinSnippet
    } else {
        crate::LassoMode::None
    };
}

#[cfg(target_os = "windows")]
fn is_modal_blocked(ctrl: &crate::AppController) -> bool {
    ctrl.setup_dialog_open
        || ctrl.shortcuts_dialog_open
        || ctrl.toolkit_dialog_open
        || ctrl.print_dialog_open
        || ctrl.password_dialog_open
        || ctrl.pending_confirm.is_some()
}

#[cfg(target_os = "windows")]
fn dispatch_one_pen_action(
    ctrl: &mut crate::AppController,
    pane: crate::workspace::PaneId,
    layout: PaneTapLayout,
    action: StylusBarrelAction,
    hover_xy: &mut Option<(crate::workspace::PaneId, f32, f32)>,
    exited_pane: &mut Option<crate::workspace::PaneId>,
) -> bool {
    match action {
        StylusBarrelAction::Hover { x_px, y_px, .. } => {
            if !ctrl.stylus.radial_menu.open {
                let (px, py) = window_pen_to_pane_coords(Point2D { x: x_px, y: y_px }, layout);
                *hover_xy = Some((pane, px, py));
            }
            false
        }
        StylusBarrelAction::OpenRadialWheel { x_px, y_px, .. } => {
            if is_modal_blocked(ctrl) {
                ctrl.stylus.barrel_state.reset_radial();
                return false;
            }
            let (px, py) = window_pen_to_pane_coords(Point2D { x: x_px, y: y_px }, layout);
            ctrl.radial_pane = pane;
            ctrl.stylus.radial_menu = RadialMenuState {
                open: true,
                center_x_px: px,
                center_y_px: py,
                active_tool: ctrl.stylus.active_tool,
            };
            true
        }
        StylusBarrelAction::StepRadialSlot { next_slot } => {
            if let Some(slice) = RADIAL_SLICES.get(next_slot) {
                ctrl.stylus.radial_menu.active_tool = slice.tool;
            }
            true
        }
        StylusBarrelAction::SwapToEraser { .. } => {
            if is_modal_blocked(ctrl) {
                return false;
            }
            ctrl.stylus.close_radial_menu();
            crate::transform::cancel_active(ctrl);
            ctrl.stylus.set_active_tool(SketchTool::Eraser);
            ctrl.lasso_mode = crate::LassoMode::None;
            true
        }
        StylusBarrelAction::RestoreTool { tool } => {
            if tool != SketchTool::Eraser {
                crate::point_eraser::clear_session_and_cursor(ctrl);
            }
            ctrl.stylus.set_active_tool(tool);
            restore_lasso_mode(ctrl, tool);
            true
        }
        StylusBarrelAction::PointerLeave { restore_tool } => {
            let mut sync = false;
            if let Some(tool) = restore_tool {
                if tool != SketchTool::Eraser {
                    crate::point_eraser::clear_session_and_cursor(ctrl);
                }
                ctrl.stylus.set_active_tool(tool);
                restore_lasso_mode(ctrl, tool);
                sync = true;
            }
            *exited_pane = Some(pane);
            sync
        }
    }
}

/// Applies decoded [`StylusBarrelAction`] events onto `AppController` and `MainWindow`.
/// Strictly dormant unless a real `PT_PEN` event arrived from the OS.
#[cfg(target_os = "windows")]
pub(crate) fn apply_win_pen_sample(
    ctrl_rc: &std::rc::Rc<std::cell::RefCell<crate::AppController>>,
    weak: &slint::Weak<crate::MainWindow>,
    sample: WinPenSample,
) {
    let mut need_sync_ui = false;
    let mut hover_xy: Option<(crate::workspace::PaneId, f32, f32)> = None;
    let mut exited_pane: Option<crate::workspace::PaneId> = None;

    {
        let mut ctrl = ctrl_rc.borrow_mut();
        let radial_status = if ctrl.stylus.radial_menu.open {
            RadialWheelStatus::Open
        } else {
            RadialWheelStatus::Closed
        };
        let current_tool = ctrl.stylus.active_tool;
        let actions = ctrl.stylus.barrel_state.on_pen_sample(
            sample,
            Instant::now(),
            radial_status,
            current_tool,
            RADIAL_SLICE_COUNT,
        );
        if actions.is_empty() {
            return;
        }
        let pane = ctrl.workspace.split.active_pane;
        let layout = PaneTapLayout {
            zen_mode: ctrl.workspace.zen_mode,
            sidebar_open: ctrl.workspace.sidebar_open,
            split_enabled: ctrl.workspace.split.enabled,
            split_horizontal: ctrl.workspace.split.orientation
                == kite_core_types::SplitOrientation::Horizontal,
            is_secondary: pane == crate::workspace::PaneId::Secondary,
            primary_pane_wh: ctrl.pane_viewports[0],
        };
        for action in actions {
            need_sync_ui |= dispatch_one_pen_action(
                &mut ctrl,
                pane,
                layout,
                action,
                &mut hover_xy,
                &mut exited_pane,
            );
        }
    }

    if let Some(win) = weak.upgrade() {
        if need_sync_ui {
            let mut ctrl = ctrl_rc.borrow_mut();
            if let Some(pane) = exited_pane {
                if ctrl.transform.active.is_none() && ctrl.workspace.split.active_pane == pane {
                    ctrl.transform.last_cursor_mode =
                        crate::transform::SelectionCursorMode::Default;
                }
            }
            if ctrl.stylus.radial_menu.open {
                win.set_active_menu(-1);
            }
            ctrl.sync_ui(&win);
            return;
        }
        // Fast overlay-only hover/leave path: zero PDF tile recomposition.
        if let Some(pane) = exited_pane {
            let mut ctrl = ctrl_rc.borrow_mut();
            if ctrl.point_eraser.cursor_pane == pane {
                crate::point_eraser::clear_cursor_on_exit(&mut ctrl);
                crate::point_eraser::sync_ui_props(&ctrl, &win);
            }
            if ctrl.transform.active.is_none() && ctrl.workspace.split.active_pane == pane {
                ctrl.transform.last_cursor_mode = crate::transform::SelectionCursorMode::Default;
                crate::transform::sync_cursor_mode(&ctrl, &win);
            }
        } else if let Some((pane, px, py)) = hover_xy {
            let mut ctrl = ctrl_rc.borrow_mut();
            if crate::point_eraser::update_hover_cursor(&mut ctrl, pane, px, py) {
                crate::point_eraser::sync_ui_props(&ctrl, &win);
            } else {
                crate::transform::update_hover_cursor(&mut ctrl, Some(&win), pane, px, py);
            }
        }
    }
}

#[cfg(target_os = "windows")]
mod win_pen_ffi {
    use super::{
        apply_win_pen_sample, WinPenEventKind, WinPenLiveSnapshot, WinPenSample, WIN_PEN_LIVE,
        WIN_PT_PEN,
    };
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::rc::Rc;

    const WM_KILLFOCUS: u32 = 0x0008;
    const WM_NCDESTROY: u32 = 0x0082;
    const WM_POINTERUPDATE: u32 = 0x0245;
    const WM_POINTERDOWN: u32 = 0x0246;
    const WM_POINTERUP: u32 = 0x0247;
    const WM_POINTERENTER: u32 = 0x0249;
    const WM_POINTERLEAVE: u32 = 0x024A;
    const WM_POINTERCAPTURECHANGED: u32 = 0x024C;
    const SUBCLASS_ID: usize = 0x4B50_454E; // "KPEN"

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WinPoint {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WinPointerInfo {
        pointer_type: u32,
        pointer_id: u32,
        frame_id: u32,
        pointer_flags: u32,
        source_device: *mut c_void,
        hwnd_target: *mut c_void,
        pt_pixel_location: WinPoint,
        pt_himetric_location: WinPoint,
        pt_pixel_location_raw: WinPoint,
        pt_himetric_location_raw: WinPoint,
        dw_time: u32,
        history_count: u32,
        input_data: i32,
        dw_key_states: u32,
        performance_count: u64,
        button_change_type: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WinPointerPenInfo {
        pointer_info: WinPointerInfo,
        pen_flags: u32,
        pen_mask: u32,
        pressure: u32,
        rotation: u32,
        tilt_x: i32,
        tilt_y: i32,
    }

    // Compile-time x64 Win32 ABI layout verification.
    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(
            std::mem::size_of::<WinPointerInfo>() == 96,
            "Win32 x64 POINTER_INFO must be exactly 96 bytes"
        );
        assert!(
            std::mem::size_of::<WinPointerPenInfo>() == 120,
            "Win32 x64 POINTER_PEN_INFO must be exactly 120 bytes"
        );
    };

    type SubclassProc =
        unsafe extern "system" fn(*mut c_void, u32, usize, isize, usize, usize) -> isize;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetPointerType(pointer_id: u32, pointer_type: *mut u32) -> i32;
        fn GetPointerPenInfo(pointer_id: u32, pen_info: *mut WinPointerPenInfo) -> i32;
        fn ScreenToClient(hwnd: *mut c_void, lp_point: *mut WinPoint) -> i32;
        fn GetDpiForWindow(hwnd: *mut c_void) -> u32;
    }

    #[link(name = "comctl32")]
    unsafe extern "system" {
        fn SetWindowSubclass(
            hwnd: *mut c_void,
            pfn_subclass: SubclassProc,
            u_id_subclass: usize,
            dw_ref_data: usize,
        ) -> i32;
        fn DefSubclassProc(hwnd: *mut c_void, u_msg: u32, w_param: usize, l_param: isize) -> isize;
        fn RemoveWindowSubclass(
            hwnd: *mut c_void,
            pfn_subclass: SubclassProc,
            u_id_subclass: usize,
        ) -> i32;
    }

    struct PenHookContext {
        ctrl: Rc<RefCell<crate::AppController>>,
        weak: slint::Weak<crate::MainWindow>,
        queue: VecDeque<WinPenSample>,
        drain_scheduled: bool,
    }

    thread_local! {
        static INSTALLED: Cell<bool> = const { Cell::new(false) };
        static HOOK_CTX: RefCell<Option<PenHookContext>> = const { RefCell::new(None) };
    }

    fn decode_pt_pen(hwnd: *mut c_void, msg: u32, w_param: usize) -> Option<WinPenSample> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Win32 GET_POINTERID_WPARAM is explicitly the low 16 bits of wParam"
        )]
        let pointer_id = (w_param & 0xFFFF) as u32;
        let mut ptype: u32 = 0;
        // SAFETY: `GetPointerType` writes a plain `u32` pointer type; fails cleanly on non-pen or 0 return.
        if unsafe { GetPointerType(pointer_id, &raw mut ptype) } == 0 || ptype != WIN_PT_PEN {
            return None;
        }
        let mut pen_info = WinPointerPenInfo {
            pointer_info: WinPointerInfo {
                pointer_type: 0,
                pointer_id: 0,
                frame_id: 0,
                pointer_flags: 0,
                source_device: std::ptr::null_mut(),
                hwnd_target: std::ptr::null_mut(),
                pt_pixel_location: WinPoint { x: 0, y: 0 },
                pt_himetric_location: WinPoint { x: 0, y: 0 },
                pt_pixel_location_raw: WinPoint { x: 0, y: 0 },
                pt_himetric_location_raw: WinPoint { x: 0, y: 0 },
                dw_time: 0,
                history_count: 0,
                input_data: 0,
                dw_key_states: 0,
                performance_count: 0,
                button_change_type: 0,
            },
            pen_flags: 0,
            pen_mask: 0,
            pressure: 0,
            rotation: 0,
            tilt_x: 0,
            tilt_y: 0,
        };
        // SAFETY: `pen_info` is a valid initialized x64 `POINTER_PEN_INFO` buffer (120 bytes).
        if unsafe { GetPointerPenInfo(pointer_id, &raw mut pen_info) } == 0 {
            // Win32 drivers sometimes tear down pointer info before delivering WM_POINTERLEAVE.
            return matches!(msg, WM_POINTERLEAVE | WM_POINTERCAPTURECHANGED)
                .then(|| WinPenSample::from_raw_flags(0.0, 0.0, 0, 0, 0, WinPenEventKind::Leave));
        }
        if matches!(msg, WM_POINTERLEAVE | WM_POINTERCAPTURECHANGED) {
            return Some(WinPenSample::from_raw_flags(
                0.0,
                0.0,
                0,
                0,
                0,
                WinPenEventKind::Leave,
            ));
        }
        let mut pt = pen_info.pointer_info.pt_pixel_location;
        // SAFETY: `hwnd` is the subclassed window handle and `pt` is a valid stack `POINT`.
        if unsafe { ScreenToClient(hwnd, &raw mut pt) } == 0 {
            return None;
        }
        // SAFETY: `GetDpiForWindow` returns 0 if unavailable; fall back safely to 96 DPI (1.0x).
        let dpi = unsafe { GetDpiForWindow(hwnd) };
        #[expect(
            clippy::cast_precision_loss,
            reason = "window DPI and client pixel coordinates fit comfortably within f32"
        )]
        let (x_px, y_px) = {
            let scale = if dpi > 0 { dpi as f32 / 96.0 } else { 1.0 };
            (pt.x as f32 / scale, pt.y as f32 / scale)
        };
        Some(WinPenSample::from_raw_flags(
            x_px,
            y_px,
            pen_info.pointer_info.pointer_flags,
            pen_info.pen_flags,
            pen_info.pressure,
            if msg == WM_POINTERLEAVE {
                WinPenEventKind::Leave
            } else {
                WinPenEventKind::Active
            },
        ))
    }

    fn enqueue_pt_pen_sample(sample: WinPenSample) {
        WIN_PEN_LIVE.with(|c| {
            c.set(WinPenLiveSnapshot {
                in_range: sample.in_range,
                eraser: sample.in_range && sample.eraser_or_inverted,
                barrel: sample.in_range && sample.barrel,
                pressure_01: sample.pressure_01,
            });
        });

        let should_schedule = HOOK_CTX.with(|slot| {
            let Ok(mut guard) = slot.try_borrow_mut() else {
                return false;
            };
            let Some(ctx) = guard.as_mut() else {
                return false;
            };
            // Cap queue length to keep memory bounded under bursty digitizer reports.
            if ctx.queue.len() >= 128 {
                let _ = ctx.queue.pop_front();
            }
            ctx.queue.push_back(sample);
            if ctx.drain_scheduled {
                false
            } else {
                ctx.drain_scheduled = true;
                true
            }
        });

        if should_schedule {
            type DrainBatch = (
                Option<(
                    Rc<RefCell<crate::AppController>>,
                    slint::Weak<crate::MainWindow>,
                )>,
                Vec<WinPenSample>,
            );
            let _ = slint::invoke_from_event_loop(|| {
                let (ctrl_weak, samples): DrainBatch = HOOK_CTX.with(|slot| {
                    let Ok(mut guard) = slot.try_borrow_mut() else {
                        return (None, Vec::new());
                    };
                    let Some(ctx) = guard.as_mut() else {
                        return (None, Vec::new());
                    };
                    ctx.drain_scheduled = false;
                    let batch: Vec<WinPenSample> = ctx.queue.drain(..).collect();
                    (Some((Rc::clone(&ctx.ctrl), ctx.weak.clone())), batch)
                });
                if let Some((ctrl_rc, weak)) = ctrl_weak {
                    for s in samples {
                        apply_win_pen_sample(&ctrl_rc, &weak, s);
                    }
                }
            });
        }
    }

    unsafe extern "system" fn pen_subclass_proc(
        hwnd: *mut c_void,
        msg: u32,
        w_param: usize,
        l_param: isize,
        u_id_subclass: usize,
        _dw_ref_data: usize,
    ) -> isize {
        if matches!(
            msg,
            WM_POINTERENTER
                | WM_POINTERUPDATE
                | WM_POINTERDOWN
                | WM_POINTERUP
                | WM_POINTERLEAVE
                | WM_POINTERCAPTURECHANGED
        ) {
            if let Some(sample) = decode_pt_pen(hwnd, msg, w_param) {
                enqueue_pt_pen_sample(sample);
            }
        } else if msg == WM_KILLFOCUS {
            // Clear live snapshot on focus loss so stale flags can never hijack mouse input.
            let was_in_range = WIN_PEN_LIVE.with(|c| c.get().in_range);
            if was_in_range {
                enqueue_pt_pen_sample(WinPenSample::from_raw_flags(
                    0.0,
                    0.0,
                    0,
                    0,
                    0,
                    WinPenEventKind::Leave,
                ));
            }
        } else if msg == WM_NCDESTROY {
            WIN_PEN_LIVE.with(|c| c.set(WinPenLiveSnapshot::default()));
            HOOK_CTX.with(|slot| {
                let _ = slot.borrow_mut().take();
            });
            INSTALLED.with(|c| c.set(false));
            // SAFETY: removing this exact subclass callback on WM_NCDESTROY.
            let _ = unsafe { RemoveWindowSubclass(hwnd, pen_subclass_proc, u_id_subclass) };
        }
        // SAFETY: always forward every message unchanged so mouse/touch/winit are untouched.
        unsafe { DefSubclassProc(hwnd, msg, w_param, l_param) }
    }

    pub(super) fn ensure_installed(
        slint_win: &slint::Window,
        ctrl_rc: &Rc<RefCell<crate::AppController>>,
        weak: &slint::Weak<crate::MainWindow>,
    ) {
        use slint::winit_030::winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
        use slint::winit_030::WinitWindowAccessor;

        if INSTALLED.with(Cell::get) {
            return;
        }
        let hwnd_opt = slint_win
            .with_winit_window(|w| {
                let handle = w.window_handle().ok()?;
                match handle.as_raw() {
                    RawWindowHandle::Win32(win32) => Some(win32.hwnd.get() as *mut c_void),
                    _ => None,
                }
            })
            .flatten();
        let Some(hwnd) = hwnd_opt else {
            return;
        };
        HOOK_CTX.with(|slot| {
            *slot.borrow_mut() = Some(PenHookContext {
                ctrl: Rc::clone(ctrl_rc),
                weak: weak.clone(),
                queue: VecDeque::with_capacity(16),
                drain_scheduled: false,
            });
        });
        // SAFETY: `hwnd` is a live Win32 HWND on the UI thread; fails gracefully if return is 0.
        let ok = unsafe { SetWindowSubclass(hwnd, pen_subclass_proc, SUBCLASS_ID, 0) };
        if ok != 0 {
            INSTALLED.with(|c| c.set(true));
        } else {
            HOOK_CTX.with(|slot| {
                let _ = slot.borrow_mut().take();
            });
        }
    }
}

/// Installs the dormant, `PT_PEN`-filtered Windows dynamic stylus subclass hook once.
/// Zero-cost no-op on Linux/macOS and completely silent on non-stylus Windows devices.
pub(crate) fn ensure_win_pen_hook(
    slint_win: &slint::Window,
    ctrl_rc: &std::rc::Rc<std::cell::RefCell<crate::AppController>>,
    weak: &slint::Weak<crate::MainWindow>,
) {
    #[cfg(target_os = "windows")]
    win_pen_ffi::ensure_installed(slint_win, ctrl_rc, weak);
    #[cfg(not(target_os = "windows"))]
    let _ = (slint_win, ctrl_rc, weak);
}

#[cfg(test)]
mod dynamic_stylus_tests {
    use super::*;

    fn pen_hover(x: f32, y: f32, barrel: u32, eraser: u32) -> WinPenSample {
        WinPenSample::from_raw_flags(
            x,
            y,
            WIN_POINTER_FLAG_INRANGE,
            barrel | eraser,
            0,
            WinPenEventKind::Active,
        )
    }

    fn pen_contact(x: f32, y: f32, barrel: u32) -> WinPenSample {
        WinPenSample::from_raw_flags(
            x,
            y,
            WIN_POINTER_FLAG_INRANGE | WIN_POINTER_FLAG_INCONTACT,
            barrel,
            665,
            WinPenEventKind::Active,
        )
    }

    fn pen_leave(x: f32, y: f32) -> WinPenSample {
        WinPenSample::from_raw_flags(x, y, 0, 0, 0, WinPenEventKind::Leave)
    }

    #[test]
    fn single_barrel_press_while_closed_does_not_open_radial_wheel() {
        let mut st = StylusBarrelState::default();
        let t0 = Instant::now();
        let a1 = st.on_pen_sample(
            pen_hover(120.0, 140.0, WIN_PEN_FLAG_BARREL, 0),
            t0,
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        assert!(
            !a1.iter()
                .any(|a| matches!(a, StylusBarrelAction::OpenRadialWheel { .. })),
            "single barrel press must not pop radial wheel"
        );
    }

    #[test]
    fn double_barrel_press_within_400ms_opens_radial_at_slot_zero() {
        let mut st = StylusBarrelState::default();
        let t0 = Instant::now();
        let _ = st.on_pen_sample(
            pen_hover(200.0, 220.0, WIN_PEN_FLAG_BARREL, 0),
            t0,
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        let _ = st.on_pen_sample(
            pen_hover(200.0, 220.0, 0, 0),
            t0 + Duration::from_millis(80),
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        let a2 = st.on_pen_sample(
            pen_hover(204.0, 222.0, WIN_PEN_FLAG_BARREL, 0),
            t0 + Duration::from_millis(320),
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        assert!(a2.iter().any(|a| matches!(
            a,
            StylusBarrelAction::OpenRadialWheel {
                initial_slot: 0,
                ..
            }
        )));
        assert_eq!(st.highlighted_index(), 0);
        assert!(st.consume_suppressed_contact());
        assert!(!st.consume_suppressed_contact());
    }

    #[test]
    fn double_barrel_press_over_400ms_apart_stays_closed() {
        let mut st = StylusBarrelState::default();
        let t0 = Instant::now();
        let _ = st.on_pen_sample(
            pen_hover(100.0, 100.0, WIN_PEN_FLAG_BARREL, 0),
            t0,
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        let _ = st.on_pen_sample(
            pen_hover(100.0, 100.0, 0, 0),
            t0 + Duration::from_millis(120),
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        let a2 = st.on_pen_sample(
            pen_hover(100.0, 100.0, WIN_PEN_FLAG_BARREL, 0),
            t0 + Duration::from_millis(500),
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        assert!(
            !a2.iter()
                .any(|a| matches!(a, StylusBarrelAction::OpenRadialWheel { .. })),
            "barrel presses spaced > 400 ms must NOT open radial wheel"
        );
    }

    #[test]
    fn barrel_held_continuously_counts_only_single_rising_edge() {
        let mut st = StylusBarrelState::default();
        let t0 = Instant::now();
        for step in 0..8_u64 {
            let actions = st.on_pen_sample(
                pen_hover(150.0, 150.0, WIN_PEN_FLAG_BARREL, 0),
                t0 + Duration::from_millis(step * 40),
                RadialWheelStatus::Closed,
                SketchTool::Ink,
                RADIAL_SLICE_COUNT,
            );
            assert!(
                !actions
                    .iter()
                    .any(|a| matches!(a, StylusBarrelAction::OpenRadialWheel { .. })),
                "held barrel auto-repeat frame {step} must NOT trigger double-click"
            );
        }
    }

    #[test]
    fn radial_open_steps_with_wrap_around_and_debounces_under_120ms() {
        let mut st = StylusBarrelState::default();
        let t0 = Instant::now();
        let _ = st.on_pen_sample(
            pen_hover(200.0, 200.0, WIN_PEN_FLAG_BARREL, 0),
            t0,
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            4,
        );
        let _ = st.on_pen_sample(
            pen_hover(200.0, 200.0, 0, 0),
            t0 + Duration::from_millis(60),
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            4,
        );
        let _ = st.on_pen_sample(
            pen_hover(200.0, 200.0, WIN_PEN_FLAG_BARREL, 0),
            t0 + Duration::from_millis(200),
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            4,
        );
        assert_eq!(st.highlighted_index(), 0);

        let _ = st.on_pen_sample(
            pen_hover(200.0, 200.0, 0, 0),
            t0 + Duration::from_millis(220),
            RadialWheelStatus::Open,
            SketchTool::Ink,
            4,
        );
        let bounce = st.on_pen_sample(
            pen_hover(200.0, 200.0, WIN_PEN_FLAG_BARREL, 0),
            t0 + Duration::from_millis(250),
            RadialWheelStatus::Open,
            SketchTool::Ink,
            4,
        );
        assert!(
            !bounce
                .iter()
                .any(|a| matches!(a, StylusBarrelAction::StepRadialSlot { .. })),
            "rapid barrel bounce < 120 ms must be debounced"
        );

        let mut offset_ms = 400_u64;
        for expected in [1_usize, 2, 3, 0] {
            let _ = st.on_pen_sample(
                pen_hover(200.0, 200.0, 0, 0),
                t0 + Duration::from_millis(offset_ms - 30),
                RadialWheelStatus::Open,
                SketchTool::Ink,
                4,
            );
            let act = st.on_pen_sample(
                pen_hover(200.0, 200.0, WIN_PEN_FLAG_BARREL, 0),
                t0 + Duration::from_millis(offset_ms),
                RadialWheelStatus::Open,
                SketchTool::Ink,
                4,
            );
            assert!(
                act.iter().any(|a| matches!(
                    a,
                    StylusBarrelAction::StepRadialSlot { next_slot } if *next_slot == expected
                )),
                "expected step to slot {expected}, got {act:?}"
            );
            offset_ms += 200;
        }
    }

    #[test]
    fn barrel_press_while_in_contact_is_ignored() {
        let mut st = StylusBarrelState::default();
        let t0 = Instant::now();
        let _ = st.on_pen_sample(
            pen_contact(100.0, 100.0, WIN_PEN_FLAG_BARREL),
            t0,
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        let _ = st.on_pen_sample(
            pen_contact(110.0, 105.0, 0),
            t0 + Duration::from_millis(60),
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        let a2 = st.on_pen_sample(
            pen_contact(120.0, 110.0, WIN_PEN_FLAG_BARREL),
            t0 + Duration::from_millis(160),
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        assert!(a2.is_empty(), "mid-stroke barrel press must be ignored");
    }

    #[test]
    fn eraser_and_inverted_flags_stash_and_restore_previous_tool() {
        let mut st = StylusBarrelState::default();
        let t0 = Instant::now();
        let swap = st.on_pen_sample(
            pen_hover(80.0, 90.0, 0, WIN_PEN_FLAG_ERASER | WIN_PEN_FLAG_INVERTED),
            t0,
            RadialWheelStatus::Closed,
            SketchTool::Arrow,
            RADIAL_SLICE_COUNT,
        );
        assert!(swap.iter().any(|a| matches!(
            a,
            StylusBarrelAction::SwapToEraser {
                previous_tool: SketchTool::Arrow
            }
        )));

        let restore = st.on_pen_sample(
            pen_hover(82.0, 92.0, 0, 0),
            t0 + Duration::from_millis(200),
            RadialWheelStatus::Closed,
            SketchTool::Eraser,
            RADIAL_SLICE_COUNT,
        );
        assert!(restore.iter().any(|a| matches!(
            a,
            StylusBarrelAction::RestoreTool {
                tool: SketchTool::Arrow
            }
        )));
    }

    #[test]
    fn pointer_leave_restores_mid_erase_tool_and_resets_barrel_state() {
        let mut st = StylusBarrelState::default();
        let t0 = Instant::now();
        let _ = st.on_pen_sample(
            pen_hover(100.0, 100.0, WIN_PEN_FLAG_BARREL, WIN_PEN_FLAG_ERASER),
            t0,
            RadialWheelStatus::Closed,
            SketchTool::Box,
            RADIAL_SLICE_COUNT,
        );
        let leave = st.on_pen_sample(
            pen_leave(100.0, 100.0),
            t0 + Duration::from_millis(80),
            RadialWheelStatus::Closed,
            SketchTool::Eraser,
            RADIAL_SLICE_COUNT,
        );
        assert!(leave.iter().any(|a| matches!(
            a,
            StylusBarrelAction::PointerLeave {
                restore_tool: Some(SketchTool::Box)
            }
        )));
        assert!(!st.is_pen_in_range());

        let reenter = st.on_pen_sample(
            pen_hover(100.0, 100.0, WIN_PEN_FLAG_BARREL, 0),
            t0 + Duration::from_millis(180),
            RadialWheelStatus::Closed,
            SketchTool::Box,
            RADIAL_SLICE_COUNT,
        );
        assert!(
            !reenter
                .iter()
                .any(|a| matches!(a, StylusBarrelAction::OpenRadialWheel { .. })),
            "WM_POINTERLEAVE must reset transient barrel double-click state"
        );
    }

    #[test]
    fn window_pen_to_pane_coords_accounts_for_268px_sidebar_and_vertical_split_headers() {
        let (x, y) = window_pen_to_pane_coords(
            Point2D { x: 400.0, y: 500.0 },
            PaneTapLayout {
                zen_mode: false,
                sidebar_open: true,
                split_enabled: true,
                split_horizontal: false,
                is_secondary: true,
                primary_pane_wh: (600.0, 300.0),
            },
        );
        assert!((x - 132.0).abs() < 0.1);
        assert!((y - 95.0).abs() < 0.1); // 500 - 44 - 28 - 300 - 5 - 28 = 95
    }

    #[test]
    fn exact_400ms_and_120ms_boundaries_and_flag_combinations_work() {
        // Exact 400 ms opens, 401 ms stays closed.
        let mut st = StylusBarrelState::default();
        let t0 = Instant::now();
        let _ = st.on_pen_sample(
            pen_hover(10.0, 10.0, WIN_PEN_FLAG_BARREL, 0),
            t0,
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        let _ = st.on_pen_sample(
            pen_hover(10.0, 10.0, 0, 0),
            t0 + Duration::from_millis(50),
            RadialWheelStatus::Closed,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        assert!(st
            .on_pen_sample(
                pen_hover(10.0, 10.0, WIN_PEN_FLAG_BARREL, 0),
                t0 + Duration::from_millis(400),
                RadialWheelStatus::Closed,
                SketchTool::Ink,
                RADIAL_SLICE_COUNT,
            )
            .iter()
            .any(|a| matches!(a, StylusBarrelAction::OpenRadialWheel { .. })));

        // Exact 119 ms debounced, 120 ms steps.
        let _ = st.on_pen_sample(
            pen_hover(10.0, 10.0, 0, 0),
            t0 + Duration::from_millis(420),
            RadialWheelStatus::Open,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        assert!(!st
            .on_pen_sample(
                pen_hover(10.0, 10.0, WIN_PEN_FLAG_BARREL, 0),
                t0 + Duration::from_millis(519),
                RadialWheelStatus::Open,
                SketchTool::Ink,
                RADIAL_SLICE_COUNT,
            )
            .iter()
            .any(|a| matches!(a, StylusBarrelAction::StepRadialSlot { .. })));
        let _ = st.on_pen_sample(
            pen_hover(10.0, 10.0, 0, 0),
            t0 + Duration::from_millis(519),
            RadialWheelStatus::Open,
            SketchTool::Ink,
            RADIAL_SLICE_COUNT,
        );
        assert!(st
            .on_pen_sample(
                pen_hover(10.0, 10.0, WIN_PEN_FLAG_BARREL, 0),
                t0 + Duration::from_millis(520),
                RadialWheelStatus::Open,
                SketchTool::Ink,
                RADIAL_SLICE_COUNT,
            )
            .iter()
            .any(|a| matches!(a, StylusBarrelAction::StepRadialSlot { next_slot: 1 })));
    }

    #[test]
    fn secondbutton_and_single_eraser_or_inverted_flags_work() {
        let t0 = Instant::now();
        // SECONDBUTTON counts as barrel ONLY on contact, never on hover.
        let sec_hover = WinPenSample::from_raw_flags(
            10.0,
            10.0,
            WIN_POINTER_FLAG_INRANGE | WIN_POINTER_FLAG_SECONDBUTTON,
            0,
            0,
            WinPenEventKind::Active,
        );
        assert!(!sec_hover.barrel);
        let sec_contact = WinPenSample::from_raw_flags(
            10.0,
            10.0,
            WIN_POINTER_FLAG_INRANGE | WIN_POINTER_FLAG_INCONTACT | WIN_POINTER_FLAG_SECONDBUTTON,
            0,
            512,
            WinPenEventKind::Active,
        );
        assert!(sec_contact.barrel);
        assert!((sec_contact.pressure_01.unwrap_or(0.0) - 0.5).abs() < 0.01);

        // Single ERASER or INVERTED flag each trigger SwapToEraser; already-Eraser does not overwrite stash.
        let mut es = StylusBarrelState::default();
        assert!(es
            .on_pen_sample(
                pen_hover(5.0, 5.0, 0, WIN_PEN_FLAG_ERASER),
                t0,
                RadialWheelStatus::Closed,
                SketchTool::Eraser,
                RADIAL_SLICE_COUNT,
            )
            .iter()
            .all(|a| !matches!(a, StylusBarrelAction::SwapToEraser { .. })));
        let mut inv = StylusBarrelState::default();
        assert!(inv
            .on_pen_sample(
                pen_hover(5.0, 5.0, 0, WIN_PEN_FLAG_INVERTED),
                t0,
                RadialWheelStatus::Closed,
                SketchTool::Text,
                RADIAL_SLICE_COUNT,
            )
            .iter()
            .any(|a| matches!(
                a,
                StylusBarrelAction::SwapToEraser {
                    previous_tool: SketchTool::Text
                }
            )));
    }
}
