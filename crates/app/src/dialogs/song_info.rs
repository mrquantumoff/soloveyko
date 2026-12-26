//! The song's title, artists and credits, and who sings what.

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{Input, InputState, Textarea, TextareaState};
use gpui_kit::component::searchable_list::{SearchableListItem, SearchableVec};
use gpui_kit::component::select::{Select, SelectState};
use gpui_kit::component::{IndexPath, WindowExt as _, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::{App, Context, Entity, FontWeight, SharedString, Window, div, px};
use soloveyko_core::batch::base_name;
use soloveyko_core::lyrics::{Agent, AgentType, SongInfo};

use super::{buttons, layout, note, spacer};
use crate::session::Session;
use crate::theme::palette;

#[derive(Clone)]
struct SingerKind(AgentType, &'static str);

const KINDS: [SingerKind; 3] = [SingerKind(AgentType::Person, "Person"), SingerKind(AgentType::Group, "Group"), SingerKind(AgentType::Other, "Other")];

impl SearchableListItem for SingerKind {
    type Value = AgentType;

    fn title(&self) -> SharedString {
        self.1.into()
    }

    fn value(&self) -> &AgentType {
        &self.0
    }
}

struct Singer {
    id: String,
    name: Entity<InputState>,
    kind: Entity<SelectState<SearchableVec<SingerKind>>>,
}

struct EditSongInfo {
    session: Entity<Session>,
    /// The title and artist came from the audio file's name.
    guessed: bool,
    title: Entity<InputState>,
    artists: Entity<TextareaState>,
    album: Entity<InputState>,
    isrc: Entity<InputState>,
    songwriters: Entity<TextareaState>,
    singers: Vec<Singer>,
}

pub fn open(session: Entity<Session>, window: &mut Window, cx: &mut App) {
    let view = cx.new(|cx| EditSongInfo::new(session, window, cx));
    let shown = view.clone();
    window.open_dialog(cx, move |dialog, _, _| {
        let saved = shown.clone();
        dialog
            .title("Song info")
            .w(px(560.0))
            .on_ok(move |_, _, cx| {
                saved.update(cx, |this, cx| this.save(cx));
                true
            })
            .child(shown.clone())
    });
    view.read(cx).title.clone().update(cx, |title, cx| title.focus(window, cx));
}

/// "Artist - Title.flac" gives an artist and a title, anything else just a title.
fn guess_from_file_name(name: &str) -> SongInfo {
    let stem = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
    // A track number in front.
    let unnumbered = stem.trim_start_matches(|c: char| c.is_ascii_digit());
    let stem = if unnumbered.len() < stem.len() && unnumbered.starts_with([' ', '.', '-']) { unnumbered.trim_start_matches([' ', '.', '-']) } else { stem };
    match stem.split_once(" - ") {
        Some((artist, title)) => SongInfo { title: title.trim().into(), artists: vec![artist.trim().into()], ..SongInfo::default() },
        None => SongInfo { title: stem.trim().into(), ..SongInfo::default() },
    }
}

fn lines(text: &str) -> Vec<String> {
    text.lines().map(str::trim).filter(|l| !l.is_empty()).map(Into::into).collect()
}

impl EditSongInfo {
    fn new(session: Entity<Session>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let state = session.read(cx);
        let doc = state.doc().clone();
        let blank = doc.info.title.is_empty() && doc.info.artists.is_empty();
        let guess = state.song.as_ref().filter(|_| blank).map(|s| guess_from_file_name(&base_name(&s.path)));
        let named = guess.as_ref().unwrap_or(&doc.info);
        let mut input = |value: &str, placeholder: &'static str, cx: &mut Context<Self>| {
            cx.new(|cx| InputState::new(window, cx).default_value(value.to_string()).placeholder(placeholder))
        };
        let title = input(&named.title, "", cx);
        let album = input(&doc.info.album, "", cx);
        let isrc = input(&doc.info.isrc, "e.g. USUM72400001", cx);
        let names: Vec<_> = doc.agents.iter().map(|a| input(a.name.as_deref().unwrap_or(""), "Name (optional)", cx)).collect();
        let mut list = |values: &[String], rows, cx: &mut Context<Self>| {
            cx.new(|cx| TextareaState::new(window, cx).rows(rows).default_value(values.join("\n")).placeholder("One per line"))
        };
        let artists = list(&named.artists, 2, cx);
        let songwriters = list(&doc.songwriters, 3, cx);
        let singers = doc.agents.iter().zip(names).map(|(agent, name)| {
            let row = KINDS.iter().position(|k| k.0 == agent.kind);
            let kind = cx.new(|cx| SelectState::new(SearchableVec::new(KINDS.to_vec()), row.map(IndexPath::new), window, cx));
            Singer { id: agent.id.clone(), name, kind }
        });
        let singers = singers.collect();
        EditSongInfo { session, guessed: guess.is_some(), title, artists, album, isrc, songwriters, singers }
    }

    fn save(&mut self, cx: &mut Context<Self>) {
        let text = |input: &Entity<InputState>| input.read(cx).value().trim().to_string();
        let info = SongInfo {
            title: text(&self.title),
            artists: lines(&self.artists.read(cx).value()),
            album: text(&self.album),
            isrc: text(&self.isrc).to_uppercase(),
        };
        let songwriters = lines(&self.songwriters.read(cx).value());
        let agents = self.singers.iter().map(|s| Agent {
            id: s.id.clone(),
            kind: s.kind.read(cx).selected_value().copied().unwrap_or(AgentType::Person),
            name: Some(text(&s.name)).filter(|n| !n.is_empty()),
        });
        let agents = agents.collect();
        self.session.update(cx, |s, cx| s.edit(cx, |e| e.set_song_info(info, songwriters, agents)));
    }
}

impl Render for EditSongInfo {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        let field = |label: &'static str, input: gpui_kit::AnyElement| {
            v_flex().gap(px(4.0)).child(div().text_size(px(12.0)).font_weight(FontWeight::SEMIBOLD).text_color(p.muted).child(label)).child(input)
        };
        let input = |label, state: &Entity<InputState>| field(label, Input::new(state).aria_label(label).into_any_element());
        let list = |label, state: &Entity<TextareaState>| field(label, Textarea::new(state).aria_label(label).into_any_element());
        let singers = v_flex().gap(px(6.0)).children(self.singers.iter().map(|s| {
            div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .child(div().w(px(56.0)).flex_none().text_color(p.muted).child(s.id.clone()))
                .child(div().flex_1().child(Input::new(&s.name).aria_label(format!("{} name", s.id))))
                .child(div().w(px(120.0)).flex_none().child(Select::new(&s.kind).accessibility_label(format!("{} type", s.id))))
        }));
        layout()
            .when(self.guessed, |d| d.child(note("Title and artist are suggested from the audio file name.", cx)))
            .child(input("Title", &self.title))
            .child(list("Artists", &self.artists))
            .child(input("Album", &self.album))
            .child(input("ISRC", &self.isrc))
            .child(list("Songwriters", &self.songwriters))
            .child(field("Singers", singers.into_any_element()))
            .child(note(
                "Title, artists, album and ISRC are written as AMLL metadata, which most TTML lyric players read. Songwriters and singers use \
                 Apple's own fields.",
                cx,
            ))
            .child(
                buttons()
                    .child(spacer())
                    .child(Button::new("info-cancel").outline().label("Cancel").on_click(|_, window, cx| window.close_dialog(cx)))
                    .child(Button::new("info-ok").primary().label("Save").on_click(cx.listener(|this, _, window, cx| {
                        this.save(cx);
                        window.close_dialog(cx);
                    }))),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_name_suggests_the_artist_and_title() {
        let guess = |name| {
            let info = guess_from_file_name(name);
            (info.artists.join(", "), info.title)
        };
        assert_eq!(guess("Artist - Title.flac"), ("Artist".into(), "Title".into()));
        assert_eq!(guess("03. Artist - Title - Live.mp3"), ("Artist".into(), "Title - Live".into()));
        assert_eq!(guess("Title.flac"), (String::new(), "Title".into()));
        assert_eq!(guess("99problems.flac"), (String::new(), "99problems".into()));
    }
}
