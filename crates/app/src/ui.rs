//! Small pieces the views share.

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::progress::Progress;
use gpui_kit::base::ResizeHandle;
use gpui_kit::component::{InteractiveElementExt as _, Sizable as _, resize_handle};
use gpui_kit::prelude::*;
use gpui_kit::{App, Axis, Div, Empty, ElementId, FontWeight, Hsla, KeyDownEvent, Orientation, Role, SharedString, div, px};

use crate::theme::palette;

/// A button that shows only an icon, named by its tooltip.
pub fn icon_button(id: impl Into<ElementId>, icon: IconName, tooltip: impl Into<SharedString>) -> Button {
    let tooltip = tooltip.into();
    Button::new(id).ghost().small().icon(icon).tooltip(tooltip.clone()).accessibility_label(tooltip)
}

pub fn divider(cx: &App) -> Div {
    div().flex_none().w(px(1.0)).h(px(20.0)).bg(palette(cx).border)
}

/// A thin bar for a job's progress, from 0 to 1.
pub fn progress_bar(id: impl Into<ElementId>, label: impl Into<SharedString>, value: f32) -> impl IntoElement {
    div().w(px(120.0)).flex_none().child(Progress::new(id).xsmall().value(value * 100.0).accessibility_label(label))
}

/// Something resized by dragging its edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resize {
    /// The lyrics list against the preview.
    Panes,
    /// The waveform or spectrogram.
    Wave,
}

/// A drag of a panel's edge.
pub struct ResizeDrag(pub Resize);

/// The bar between two panels. Drag it, step it with the arrow keys (four times as far with Shift), or
/// double-click it to go back to the default size.
pub fn splitter(
    what: Resize,
    label: impl Into<SharedString>,
    (now, min, max): (f32, f32, f32),
    on_step: impl Fn(f32, &mut App) + 'static,
    on_reset: impl Fn(&mut App) + 'static,
    cx: &App,
) -> ResizeHandle<ResizeDrag, Empty> {
    let (id, axis, orientation) = match what {
        Resize::Panes => ("panes-splitter", Axis::Horizontal, Orientation::Vertical),
        Resize::Wave => ("wave-splitter", Axis::Vertical, Orientation::Horizontal),
    };
    let accent = palette(cx).accent;
    resize_handle(id, axis)
        .on_drag(ResizeDrag(what), |_, _, _, cx| cx.new(|_| Empty))
        .on_double_click(move |_, _, cx| on_reset(cx))
        .role(Role::Splitter)
        .aria_label(label)
        .aria_orientation(orientation)
        .aria_numeric_value(now.into())
        .aria_min_numeric_value(min.into())
        .aria_max_numeric_value(max.into())
        .tab_index(0)
        .focus_visible(move |s| s.bg(accent))
        .on_key_down(move |event, _, cx| {
            if let Some(step) = arrow_step(event, axis) {
                cx.stop_propagation();
                on_step(step * 20.0, cx);
            }
        })
}

/// -1 or 1 for the arrow keys along `axis`, times 4 with Shift.
pub fn arrow_step(event: &KeyDownEvent, axis: Axis) -> Option<f32> {
    let direction = match (axis, event.keystroke.key.as_str()) {
        (Axis::Horizontal, "left") | (Axis::Vertical, "up") => -1.0,
        (Axis::Horizontal, "right") | (Axis::Vertical, "down") => 1.0,
        _ => return None,
    };
    Some(if event.keystroke.modifiers.shift { direction * 4.0 } else { direction })
}

/// A small coloured label, such as a model's fit or an agent's status.
pub fn badge(label: impl Into<SharedString>, color: Hsla, soft: Hsla) -> Div {
    div()
        .flex_none()
        .px(px(8.0))
        .py(px(2.0))
        .rounded_full()
        .bg(soft)
        .text_color(color)
        .text_size(px(10.5))
        .font_weight(FontWeight::BOLD)
        .child(label.into())
}
