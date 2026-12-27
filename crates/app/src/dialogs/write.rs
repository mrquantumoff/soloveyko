//! Lyrics written from the song itself.

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::searchable_list::{SearchableListItem, SearchableVec};
use gpui_kit::component::select::{Select, SelectEvent, SelectState};
use gpui_kit::component::{Disableable as _, IndexPath, WindowExt as _, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::{App, Context, Entity, FontWeight, Role, SharedString, WeakEntity, Window, div, px};
use soloveyko_core::transcribe::{LANGUAGES, Language};

use super::{buttons, layout, note};
use crate::format::bytes;
use crate::models::{Entry, Models};
use crate::session::Session;
use crate::theme::palette;
use crate::ui::progress_bar;
use crate::workspace::Workspace;

/// None leaves it to the model.
#[derive(Clone)]
struct Choice(Option<Language>);

impl SearchableListItem for Choice {
    type Value = Option<Language>;

    fn title(&self) -> SharedString {
        self.0.map_or("Detect the language", |l| l.name).into()
    }

    fn value(&self) -> &Option<Language> {
        &self.0
    }
}

struct WriteLyrics {
    workspace: WeakEntity<Workspace>,
    session: Entity<Session>,
    models: Entity<Models>,
    language: Entity<SelectState<SearchableVec<Choice>>>,
}

pub fn open(workspace: WeakEntity<Workspace>, session: Entity<Session>, models: Entity<Models>, window: &mut Window, cx: &mut App) {
    models.update(cx, |models, cx| models.refresh(cx));
    let view = cx.new(|cx| {
        let choices: Vec<_> = std::iter::once(None).chain(LANGUAGES.iter().copied().map(Some)).map(Choice).collect();
        let language = cx.new(|cx| SelectState::new(SearchableVec::new(choices), Some(IndexPath::new(0)), window, cx).searchable(true));
        cx.subscribe(&language, |_, _, _: &SelectEvent<SearchableVec<Choice>>, cx| cx.notify()).detach();
        cx.observe(&models, |_, _, cx| cx.notify()).detach();
        cx.observe(&session, |_, _, cx| cx.notify()).detach();
        WriteLyrics { workspace, session, models, language }
    });
    let language = view.read(cx).language.clone();
    window.open_dialog(cx, move |dialog, _, _| dialog.title("Write lyrics from the song").w(px(560.0)).on_ok(|_, _, _| false).child(view.clone()));
    language.update(cx, |language, cx| language.focus(window, cx));
}

/// Who writes, and why it isn't the chosen transcriber when that is another one.
fn who_writes(writer: &Entry, chosen: Option<&Entry>, language: Option<Language>) -> String {
    let name = writer.model.name;
    match (language, chosen.filter(|c| c.model.id != writer.model.id && c.installed)) {
        (Some(language), Some(chosen)) => format!("{name} will write the lyrics, since {} doesn't know {}.", chosen.model.name, language.name),
        (Some(_), None) => format!("{name} will write the lyrics."),
        (None, _) => format!("{name} will write the lyrics. Languages it knows: {}.", writer.model.languages),
    }
}

impl WriteLyrics {
    fn chosen_language(&self, cx: &App) -> Option<Language> {
        self.language.read(cx).selected_value().copied().flatten()
    }

    fn submit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let language = self.chosen_language(cx);
        window.close_dialog(cx);
        self.workspace.update(cx, |workspace, cx| workspace.start_writing(language, cx)).ok();
    }

    /// Offers the transcriber that is missing.
    fn download(&self, entry: &Entry, language: Option<Language>, cx: &App) -> impl IntoElement + use<> {
        let p = palette(cx);
        let model = entry.model;
        let models = self.models.clone();
        let progress = self.models.read(cx).downloads.get(model.id).map(|d| (d.downloaded, d.total));
        let why = match (&entry.incomplete, language) {
            (Some(why), _) => format!("{why}."),
            (None, Some(language)) => format!("A model that writes down {} is needed. It runs on this computer.", language.name),
            (None, None) => "A model that writes down songs is needed. It runs on this computer.".into(),
        };
        div()
            .flex()
            .items_center()
            .gap(px(12.0))
            .p(px(14.0))
            .rounded(px(12.0))
            .border_1()
            .border_color(p.border)
            .bg(p.card)
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .gap(px(4.0))
                    .child(div().font_weight(FontWeight::BOLD).child(model.name))
                    .child(note(why, cx))
                    .when_some(progress, |d, (downloaded, total)| {
                        d.child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .text_size(px(12.0))
                                .child(progress_bar("write-download-progress", format!("Downloading {}", model.name), downloaded as f32 / total.max(1) as f32))
                                .child(format!("{} / {}", bytes(downloaded), bytes(total))),
                        )
                    }),
            )
            .child(if progress.is_some() {
                Button::new("write-download-cancel")
                    .outline()
                    .label("Cancel download")
                    .on_click(move |_, _, cx| models.read(cx).cancel_download(model.id))
            } else {
                Button::new("write-download")
                    .primary()
                    .icon(IconName::Download)
                    .label(format!("Download ({})", bytes(entry.missing)))
                    .accessibility_label(format!("Download {}, {}", model.name, bytes(entry.missing)))
                    .on_click(move |_, _, cx| models.update(cx, |models, cx| models.download(model, cx)))
            })
    }
}

impl Render for WriteLyrics {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        let language = self.chosen_language(cx);
        let (session, models) = (self.session.read(cx), self.models.read(cx));
        let writer = models.writer(language, cx);
        let ready = writer.is_some_and(|e| e.installed);
        // An aligner is needed for the times, and says so itself.
        let blocker = models.blocker(session.stems.vocals.is_some(), cx).or_else(|| session.sync.is_some().then(|| "Another job is still running.".into()));
        let replaces = session.has_lyrics();
        let blocked = blocker.is_some() || !ready;
        layout()
            .child(note(
                "A model listens to the voices and writes down what is sung, line by line and with word times. Take it as a draft: read it \
                 through and correct what it misheard.",
                cx,
            ))
            .child(
                v_flex()
                    .gap(px(4.0))
                    .child(div().text_size(px(12.0)).font_weight(FontWeight::SEMIBOLD).text_color(p.muted).child("Language of the song"))
                    .child(Select::new(&self.language).accessibility_label("Language of the song").search_placeholder("Find a language")),
            )
            .children(writer.map(|entry| {
                if entry.installed {
                    div().id("writer").role(Role::Status).child(who_writes(entry, models.transcriber(cx), language)).into_any_element()
                } else {
                    self.download(entry, language, cx).into_any_element()
                }
            }))
            .when(replaces, |d| d.child(div().text_color(p.warn).child("This replaces the lyrics you have. Undo brings them back.")))
            .child(
                buttons()
                    .child(div().flex_1().min_w_0().text_color(p.muted).children(blocker))
                    .child(Button::new("write-cancel").outline().label("Cancel").on_click(|_, window, cx| window.close_dialog(cx)))
                    .child(
                        Button::new("write-ok")
                            .primary()
                            .icon(IconName::PenLine)
                            .label("Write lyrics")
                            .disabled(blocked)
                            .on_click(cx.listener(|this, _, window, cx| this.submit(window, cx))),
                    ),
            )
    }
}
