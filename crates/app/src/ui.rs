//! Small pieces the views share.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::progress::Progress;
use gpui_kit::base::{ResizeHandle, ResizeHandleState, resize_handle};
use gpui_kit::component::scroll::ScrollbarHandle;
use gpui_kit::component::{InteractiveElementExt as _, Sizable as _};
use gpui_kit::prelude::*;
use gpui_kit::{App, Axis, Bounds, Div, Empty, ElementId, Font, FontFeatures, FontWeight, Hsla, KeyDownEvent, Orientation, Pixels, Point, Role, SharedString, Size, Window, div, font, point, px};

use crate::theme::{FONT, palette};

/// A button that shows only an icon, named by its tooltip.
pub fn icon_button(id: impl Into<ElementId>, icon: IconName, tooltip: impl Into<SharedString>) -> Button {
    let tooltip = tooltip.into();
    Button::new(id).ghost().icon(icon).tooltip(tooltip.clone()).accessibility_label(tooltip)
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
    on_step: impl Fn(f32, &mut Window, &mut App) + 'static,
    on_reset: impl Fn(&mut Window, &mut App) + 'static,
    cx: &App,
) -> ResizeHandle<ResizeDrag, Empty> {
    let (id, axis, orientation) = match what {
        Resize::Panes => ("panes-splitter", Axis::Horizontal, Orientation::Vertical),
        Resize::Wave => ("wave-splitter", Axis::Vertical, Orientation::Horizontal),
    };
    let (accent, border) = (palette(cx).accent, palette(cx).border);
    resize_handle(id, axis)
        .with_appearance(Rc::new(move |handle, _, _| {
            let color = if handle.state() == ResizeHandleState::Idle { border } else { accent };
            Some(div().flex_none().size_full().bg(color).into_any_element())
        }))
        .on_drag(ResizeDrag(what), |_, _, _, cx| cx.new(|_| Empty))
        .on_double_click(move |_, window, cx| on_reset(window, cx))
        .role(Role::Splitter)
        .aria_label(label)
        .aria_orientation(orientation)
        .aria_numeric_value(now.into())
        .aria_min_numeric_value(min.into())
        .aria_max_numeric_value(max.into())
        .tab_index(0)
        .focus_visible(move |s| s.bg(accent))
        .on_key_down(move |event, window, cx| {
            if let Some(step) = arrow_step(event, axis) {
                cx.stop_propagation();
                on_step(step * 20.0, window, cx);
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

/// The scroll position of something that draws itself, in the form the scrollbar wants.
#[derive(Clone, Default)]
pub struct ScrollArea(Rc<Cell<Area>>);

#[derive(Clone, Copy, Default)]
struct Area {
    viewport: Bounds<Pixels>,
    content: Size<Pixels>,
    /// How far the content is scrolled right and down.
    position: Point<Pixels>,
}

impl ScrollArea {
    /// Takes on the current sizes, keeping the position within them.
    pub fn set(&self, viewport: Bounds<Pixels>, content: Size<Pixels>) {
        let position = self.0.get().position;
        self.0.set(Area { viewport, content, position });
        self.scroll_to(position);
    }

    fn scroll_to(&self, position: Point<Pixels>) {
        let area = self.0.get();
        let max = area.content - area.viewport.size;
        let position = point(position.x.min(max.width).max(px(0.0)), position.y.min(max.height).max(px(0.0)));
        self.0.set(Area { position, ..area });
    }

    pub fn x(&self) -> f32 {
        self.0.get().position.x.into()
    }

    pub fn y(&self) -> f32 {
        self.0.get().position.y.into()
    }

    pub fn scroll_to_x(&self, x: f32) {
        self.scroll_to(point(px(x), self.0.get().position.y));
    }

    pub fn scroll_to_y(&self, y: f32) {
        self.scroll_to(point(self.0.get().position.x, px(y)));
    }
}

impl ScrollbarHandle for ScrollArea {
    fn viewport_bounds(&self) -> Bounds<Pixels> {
        self.0.get().viewport
    }

    fn offset(&self) -> Point<Pixels> {
        -self.0.get().position
    }

    fn set_offset(&self, offset: Point<Pixels>) {
        self.scroll_to(-offset);
    }

    fn content_size(&self) -> Size<Pixels> {
        self.0.get().content
    }
}

/// Digits that all take the same room, for times and counts that change in place.
pub fn even_digits() -> Font {
    Font { features: FontFeatures(Arc::new(vec![("tnum".into(), 1)])), ..font(FONT) }
}
