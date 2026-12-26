//! The song's own tracks of its voices, for people who have them.

use std::path::PathBuf;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{Disableable as _, WindowExt as _, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::{App, Context, Entity, FontWeight, Window, div, px};
use soloveyko_core::batch::base_name;

use super::{buttons, layout, note, spacer};
use crate::files;
use crate::session::{Mix, Session};
use crate::theme::palette;
use crate::ui::icon_button;

struct EditStems {
    session: Entity<Session>,
}

pub fn open(session: Entity<Session>, window: &mut Window, cx: &mut App) {
    let view = cx.new(|cx| {
        cx.observe(&session, |_, _, cx| cx.notify()).detach();
        EditStems { session }
    });
    window.open_dialog(cx, move |dialog, _, _| dialog.title("Stems").w(px(560.0)).child(view.clone()));
}

impl EditStems {
    fn row(&self, part: Mix, name: &'static str, about: &'static str, path: Option<PathBuf>, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let p = palette(cx);
        let session = self.session.read(cx);
        let locked = session.song.is_none() || session.sync.is_some();
        let set = path.is_some();
        div()
            .flex()
            .items_center()
            .gap(px(8.0))
            .p(px(14.0))
            .rounded(px(12.0))
            .border_1()
            .border_color(p.border)
            .bg(p.card)
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .gap(px(3.0))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child(name))
                    .child(note(about, cx))
                    .children(path.map(|path| div().truncate().text_color(p.accent_text).child(base_name(&path)))),
            )
            .child(
                Button::new(name)
                    .outline()
                    .icon(IconName::FolderOpen)
                    .label(if set { "Change…" } else { "Choose…" })
                    .accessibility_label(format!("Choose the {} file", name.to_lowercase()))
                    .disabled(locked)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let session = this.session.clone();
                        cx.spawn(async move |_, cx| {
                            let Some(path) = files::pick(files::Kind::Audio).await else { return };
                            session.update(cx, |s, cx| s.set_stem(part, Some(path), cx));
                        })
                        .detach();
                    })),
            )
            .when(set, |d| {
                let label = format!("Remove the {} file", name.to_lowercase());
                d.child(icon_button(("remove-stem", part as usize), IconName::Close, label).disabled(locked).on_click(cx.listener(move |this, _, _, cx| {
                    this.session.update(cx, |s, cx| s.set_stem(part, None, cx));
                })))
            })
    }
}

impl Render for EditStems {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let session = self.session.read(cx);
        let stems = session.stems.clone();
        let hint = if session.song.is_none() {
            "Open the song first, then add its stems."
        } else {
            "Optional. If you have the song's voices on their own, Sync uses them instead of separating the vocals. Both files must start when the song does."
        };
        layout()
            .child(note(hint, cx))
            .child(self.row(Mix::Vocals, "Vocals", "The acapella, with or without adlibs.", stems.vocals, cx))
            .child(self.row(Mix::Adlibs, "Adlibs", "Only the adlibs. The (parentheses) in the lyrics are timed from it.", stems.adlibs, cx))
            .child(buttons().child(spacer()).child(Button::new("stems-done").primary().label("Done").on_click(|_, window, cx| window.close_dialog(cx))))
    }
}
