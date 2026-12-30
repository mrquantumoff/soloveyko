//! File actions, the lyrics language, and the sync button.

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::searchable_list::{SearchableListItem, SearchableVec};
use gpui_kit::component::select::{Select, SelectEvent, SelectState};
use gpui_kit::component::{Disableable as _, Selectable as _};
use gpui_kit::prelude::*;
use gpui_kit::{App, ClickEvent, Context, Entity, SharedString, Subscription, WeakEntity, Window, div, img, px};

use crate::assets::LOGO_PATH;
use crate::models::Models;
use crate::session::{Job, Session};
use crate::theme::palette;
use crate::ui::divider;
use crate::workspace::{NewDoc, Save, SaveAs, Workspace};

const LANGUAGES: [(&str, &str); 29] = [
    ("en", "English"),
    ("es", "Spanish"),
    ("pt", "Portuguese"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("nl", "Dutch"),
    ("sv", "Swedish"),
    ("no", "Norwegian"),
    ("da", "Danish"),
    ("fi", "Finnish"),
    ("pl", "Polish"),
    ("cs", "Czech"),
    ("uk", "Ukrainian"),
    ("ru", "Russian"),
    ("tr", "Turkish"),
    ("el", "Greek"),
    ("ro", "Romanian"),
    ("hu", "Hungarian"),
    ("ar", "Arabic"),
    ("he", "Hebrew"),
    ("fa", "Persian"),
    ("hi", "Hindi"),
    ("id", "Indonesian"),
    ("vi", "Vietnamese"),
    ("th", "Thai"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("zh", "Chinese"),
];

#[derive(Clone)]
struct Language {
    code: String,
    title: SharedString,
}

impl SearchableListItem for Language {
    type Value = String;

    fn title(&self) -> SharedString {
        self.title.clone()
    }

    fn value(&self) -> &String {
        &self.code
    }
}

/// The languages to pick from, with the document's own when it is another one.
fn languages(current: &str) -> SearchableVec<Language> {
    let known = LANGUAGES.map(|(code, name)| Language { code: code.into(), title: format!("{name} ({code})").into() });
    let other = (!LANGUAGES.iter().any(|(code, _)| *code == current)).then(|| Language { code: current.into(), title: current.to_string().into() });
    SearchableVec::new(other.into_iter().chain(known).collect::<Vec<_>>())
}

/// Labels a narrow window hides, the least needed first.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Need {
    Minor,
    Useful,
    Main,
}

pub struct TopBar {
    workspace: WeakEntity<Workspace>,
    session: Entity<Session>,
    models: Entity<Models>,
    language: Entity<SelectState<SearchableVec<Language>>>,
    shown_language: String,
    _subscriptions: [Subscription; 3],
}

impl TopBar {
    pub fn new(workspace: WeakEntity<Workspace>, session: Entity<Session>, models: Entity<Models>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let shown_language = session.read(cx).language();
        let language = cx.new(|cx| {
            let mut state = SelectState::new(languages(&shown_language), None, window, cx).searchable(true);
            state.set_selected_value(&shown_language, window, cx);
            state
        });
        let subscriptions = [
            cx.observe_in(&session, window, Self::show_language),
            cx.observe(&models, |_, _, cx| cx.notify()),
            cx.subscribe(&language, |this, _, event: &SelectEvent<SearchableVec<Language>>, cx| {
                if let SelectEvent::Confirm(Some(code)) = event {
                    this.shown_language = code.clone();
                    this.session.update(cx, |s, cx| s.edit(cx, |e| e.set_language(code)));
                }
            }),
        ];
        TopBar { workspace, session, models, language, shown_language, _subscriptions: subscriptions }
    }

    fn show_language(&mut self, session: Entity<Session>, window: &mut Window, cx: &mut Context<Self>) {
        let language = session.read(cx).language();
        if language != self.shown_language {
            self.language.update(cx, |state, cx| {
                state.set_items(languages(&language), window, cx);
                state.set_selected_value(&language, window, cx);
            });
            self.shown_language = language;
        }
        cx.notify();
    }

    fn act(&self, action: impl Fn(&mut Workspace, &mut Window, &mut Context<Workspace>) + 'static) -> impl Fn(&ClickEvent, &mut Window, &mut App) + 'static {
        let workspace = self.workspace.clone();
        move |_, window, cx| {
            workspace.update(cx, |w, cx| action(w, window, cx)).ok();
        }
    }
}

impl Render for TopBar {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        let width = window.viewport_size().width;
        let shown = |need: Need| match need {
            Need::Minor => width >= px(1600.0),
            Need::Useful => width >= px(1360.0),
            Need::Main => width >= px(1240.0),
        };
        let button = |id: &'static str, icon: IconName, label: &'static str, need: Need, tooltip: &'static str| {
            let button = Button::new(id).ghost().icon(icon).tooltip(tooltip).accessibility_label(label);
            if shown(need) { button.label(label) } else { button }
        };
        let session = self.session.read(cx);
        let job = session.sync.as_ref().map(|s| s.job);
        let blocker = Workspace::sync_blocker(session, self.models.read(cx), cx);
        let sync = Button::new("sync")
            .primary()
            .rounded(px(999.0))
            .px(px(14.0))
            .loading(job.is_some_and(|j| matches!(j, Job::Sync | Job::Listen)))
            .disabled(job.is_some_and(|j| matches!(j, Job::Write | Job::Check | Job::Label)))
            .icon(IconName::Sparkles)
            .label(if blocker.is_none() { "Sync" } else { "Sync…" })
            .tooltip(blocker.unwrap_or_else(|| "Align every line to the audio".into()))
            .on_click(self.act(|w, window, cx| w.sync(None, window, cx)));

        div()
            .size_full()
            .flex()
            .items_center()
            .gap(px(2.0))
            .px(px(12.0))
            .bg(p.raised)
            .border_b_1()
            .border_color(p.border)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .mr(px(8.0))
                    .font_weight(gpui_kit::FontWeight::EXTRA_BOLD)
                    .text_size(px(14.0))
                    .child(img(LOGO_PATH).size(px(22.0)))
                    .when(shown(Need::Minor), |d| d.child("Soloveyko")),
            )
            .child(button("new", IconName::File, "New", Need::Minor, "New document").on_click(|_, window, cx| window.dispatch_action(Box::new(NewDoc), cx)))
            .child(
                button("open-audio", IconName::Music, "Open audio", Need::Main, "Open audio (mp3, flac, m4a, ogg, opus, wav)")
                    .on_click(self.act(|w, window, cx| w.pick_audio(window, cx))),
            )
            .child(
                button("open-link", IconName::Download, "Open link…", Need::Main, "Download a song from a Spotify track link or any link yt-dlp reads")
                    .on_click(self.act(|w, window, cx| w.open_link(None, window, cx))),
            )
            .child(
                button("stems", IconName::MicVocal, "Stems…", Need::Main, "Add the song's own acapella or adlib track")
                    .on_click(self.act(|w, window, cx| w.edit_stems(window, cx))),
            )
            .child(
                button("import", IconName::Captions, "Import lyrics", Need::Main, "Paste or open plain lyrics, LRC or TTML")
                    .on_click(self.act(|w, window, cx| w.import_lyrics(window, cx))),
            )
            .child(
                button("write", IconName::PenLine, "Write lyrics…", Need::Useful, "Write the lyrics from the song")
                    .on_click(self.act(|w, window, cx| w.write_lyrics(window, cx))),
            )
            .child(button("open-ttml", IconName::FolderOpen, "Open TTML", Need::Minor, "Open a TTML file").on_click(self.act(|w, window, cx| w.open_ttml(window, cx))))
            .child(divider(cx).mx(px(4.0)))
            .child(button("save", IconName::Save, "Save", Need::Minor, "Save (Ctrl+S)").on_click(|_, window, cx| window.dispatch_action(Box::new(Save), cx)))
            .child(button("export", IconName::FileOutput, "Export…", Need::Minor, "Save as a new TTML file").on_click(|_, window, cx| window.dispatch_action(Box::new(SaveAs), cx)))
            .child(divider(cx).mx(px(4.0)))
            .child(
                button("song-info", IconName::Info, "Song info…", Need::Minor, "Title, artists, album, ISRC, songwriters and singer names")
                    .on_click(self.act(|w, window, cx| w.edit_song_info(window, cx))),
            )
            .child(div().flex_1())
            .child(
                div()
                    .w(px(150.0))
                    .mr(px(4.0))
                    .child(Select::new(&self.language).accessibility_label("Lyrics language").search_placeholder("Find a language").menu_width(px(210.0))),
            )
            .child(
                button("batch", IconName::ListMusic, "Batch…", Need::Main, "Sync many songs at once: pick or drop folders of audio and lyrics")
                    .on_click(self.act(|w, window, cx| w.open_batch(window, cx))),
            )
            .child(
                button("models", IconName::Cpu, "Models", Need::Main, "Choose and download models").selected(false).on_click(self.act(|w, window, cx| w.toggle_models(window, cx))),
            )
            .child(
                button("settings", IconName::Settings, "Settings", Need::Main, "Settings and AI agent (MCP) integrations")
                    .on_click(self.act(|w, window, cx| w.open_settings(window, cx))),
            )
            .child(div().w(px(6.0)))
            .child(sync)
    }
}

#[cfg(test)]
mod tests {
    use gpui_kit::component::IndexPath;
    use gpui_kit::component::searchable_list::SearchableListDelegate as _;

    use super::*;

    #[test]
    fn an_unlisted_language_joins_the_list() {
        let codes = |current| {
            let list = languages(current);
            (0..list.items_count(0)).map(|row| list.item(IndexPath::default().row(row)).unwrap().code.clone()).collect::<Vec<_>>()
        };
        assert_eq!(codes("tr").len(), 29);
        assert_eq!((codes("ka").len(), codes("ka")[0].as_str()), (30, "ka"));
    }
}
