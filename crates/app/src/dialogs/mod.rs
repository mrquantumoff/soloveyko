//! The windows inside the window. Each is a view that lives as long as its dialog; the batch outlives it.

pub mod add_model;
pub mod batch;
pub mod import;
pub mod link;
pub mod settings;
pub mod song_info;
pub mod stems;
pub mod write;

use gpui_kit::component::v_flex;
use gpui_kit::prelude::*;
use gpui_kit::{App, Div, SharedString, div, px};

use crate::theme::palette;

/// A dialog's content: `body` above a row of buttons.
fn layout() -> Div {
    v_flex().gap(px(14.0)).text_size(px(13.0))
}

/// The buttons at the bottom of a dialog. Put `spacer()` between those on the left and those on the right.
fn buttons() -> Div {
    div().flex().items_center().gap(px(8.0)).pt(px(4.0))
}

fn spacer() -> Div {
    div().flex_1()
}

fn note(text: impl Into<SharedString>, cx: &App) -> Div {
    div().text_color(palette(cx).muted).child(text.into())
}
