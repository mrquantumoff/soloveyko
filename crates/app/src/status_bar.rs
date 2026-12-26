//! The file, how much of it is timed, any sync in progress, the models and the audio.

use gpui_kit::component::Sizable as _;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::*;
use gpui_kit::{Context, Entity, FontWeight, Role, Window, div, px};
use soloveyko_core::batch::base_name;
use soloveyko_core::lyrics::Lane;
use soloveyko_core::lyrics::ops::{all_lines, lane_words, overlapping};

use crate::backend::stage_label;
use crate::format::clock;
use crate::models::Models;
use crate::session::Session;
use crate::theme::palette;
use crate::ui::progress_bar;

pub struct StatusBar {
    session: Entity<Session>,
    models: Entity<Models>,
}

impl StatusBar {
    pub fn new(session: Entity<Session>, models: Entity<Models>, cx: &mut Context<Self>) -> Self {
        cx.observe(&session, |_, _, cx| cx.notify()).detach();
        cx.observe(&models, |_, _, cx| cx.notify()).detach();
        StatusBar { session, models }
    }
}

fn word_stats(session: &Session) -> String {
    let lanes = all_lines(session.doc()).into_iter().flat_map(|l| Lane::ALL.map(|lane| lane_words(l, lane)));
    let (mut timed, mut total, mut out_of_order) = (0, 0, 0);
    for words in lanes {
        total += words.len();
        timed += words.iter().filter(|w| w.begin.is_some() && w.end.is_some()).count();
        out_of_order += overlapping(words).into_iter().filter(|o| *o).count();
    }
    let unsure = session.editor.low_confidence_count();
    let mut stats = format!("{timed}/{total} words timed");
    if unsure > 0 {
        stats += &format!(" · {unsure} to check");
    }
    if out_of_order > 0 {
        stats += &format!(" · {out_of_order} out of order");
    }
    stats
}

impl Render for StatusBar {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        let session = self.session.read(cx);
        let dirty = session.editor.is_dirty();
        let audio = session.song.as_ref().map_or("No audio".into(), |s| format!("{} · {}", base_name(&s.path), clock(s.duration)));
        let sync = session.sync.as_ref().map(|sync| {
            let (label, progress) = sync.stage.map_or(("Starting…", 0.0), |(stage, p)| (stage_label(stage), p));
            div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .child(div().id("sync-stage").role(Role::Status).child(label))
                .child(progress_bar("sync-progress", "Sync progress", progress))
                .child(Button::new("cancel-sync").text().xsmall().label("Cancel").on_click(cx.listener(|this, _, _, cx| this.session.read(cx).cancel_sync())))
        });
        div()
            .size_full()
            .flex()
            .items_center()
            .gap(px(14.0))
            .px(px(14.0))
            .bg(p.raised)
            .border_t_1()
            .border_color(p.border)
            .text_size(px(11.5))
            .text_color(p.muted)
            .child(
                div()
                    .id("file-name")
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .text_color(p.text)
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(session.file_name())
                    .when(dirty, |d| d.child(div().size(px(6.0)).rounded_full().bg(p.accent)))
                    .tooltip(move |window, cx| Tooltip::new(if dirty { "Unsaved changes" } else { "Saved" }).build(window, cx)),
            )
            .child(word_stats(session))
            .children(sync)
            .child(div().flex_1())
            .child(self.models.read(cx).label(session.stems.vocals.is_some(), cx))
            .child(audio)
    }
}
