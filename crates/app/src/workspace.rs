//! The window: its panels, keyboard, and every way of opening and saving a song.

use std::path::{Path, PathBuf};

use futures::channel::oneshot;
use gpui_kit::component::button::{Button, ButtonVariant, ButtonVariants as _};
use gpui_kit::component::notification::Notification;
use gpui_kit::component::WindowExt as _;
use gpui_kit::assets::IconName;
use gpui_kit::prelude::*;
use gpui_kit::{
    App, Context, DragMoveEvent, Entity, ExternalPaths, FocusHandle, KeyBinding, KeyDownEvent, KeyUpEvent, MouseButton, MouseDownEvent, Pixels, Point,
    StyleRefinement, Subscription, Task, Window, div, px, relative,
};
use soloveyko_core::batch::{FileKind, atomic_write_text, base_name, kind_of};
use soloveyko_core::lyrics::ops::{all_lines, line_begin, new_doc};
use soloveyko_core::lyrics::ttml::{parse_ttml, serialize_ttml};
use soloveyko_core::lyrics::{LyricsDoc, parse_lyrics};
use soloveyko_core::models::Role;
use soloveyko_core::pipeline::Stems;
use soloveyko_core::remote::Track;
use soloveyko_core::transcribe::Language;
use soloveyko_core::words;

use crate::backend::{self, blocking};
use crate::dialogs::{batch, import, link, settings, song_info, stems, write};
use crate::editor::Edge;
use crate::files;
use crate::karaoke::Karaoke;
use crate::layout::{Layout, SHARE_RANGE, TimelineView, timeline_height, wave_range};
use crate::links::{is_link, match_note};
use crate::lyrics_list::LyricsList;
use crate::models::{Entry, Models, Updated};
use crate::models_panel::ModelsPanel;
use crate::prefs;
use crate::remote::{self, RemoteAudio};
use crate::session::{Notice, Mix, Session};
use crate::status_bar::StatusBar;
use crate::theme::{self, palette};
use crate::timeline::Timeline;
use crate::top_bar::TopBar;
use crate::transport::Transport;
use crate::ui::{Resize, ResizeDrag, splitter};
use crate::updates::UpdateNotice;

gpui_kit::actions!(soloveyko, [NewDoc, Save, SaveAs, Undo, Redo]);

const CONTEXT: &str = "Workspace";
const TOP_BAR: f32 = 50.0;
const TRANSPORT: f32 = 52.0;
const STATUS_BAR: f32 = 28.0;

pub fn init(cx: &mut App) {
    macro_rules! key {
        ($key:literal) => {
            if cfg!(target_os = "macos") { concat!("cmd-", $key) } else { concat!("ctrl-", $key) }
        };
    }
    cx.bind_keys([
        KeyBinding::new(key!("s"), Save, None),
        KeyBinding::new(key!("shift-s"), SaveAs, None),
        KeyBinding::new(key!("z"), Undo, Some(CONTEXT)),
        KeyBinding::new(key!("shift-z"), Redo, Some(CONTEXT)),
        KeyBinding::new(key!("y"), Redo, Some(CONTEXT)),
    ]);
}

pub struct Workspace {
    pub session: Entity<Session>,
    pub models: Entity<Models>,
    top_bar: Entity<TopBar>,
    lyrics: Entity<LyricsList>,
    karaoke: Entity<Karaoke>,
    transport: Entity<Transport>,
    timeline: Entity<Timeline>,
    status_bar: Entity<StatusBar>,
    batch: Entity<batch::Batch>,
    update: Entity<UpdateNotice>,
    focus: FocusHandle,
    /// The focused control was reached with the Tab key, so Space belongs to it. After a click, Space plays.
    keyboard_focus: bool,
    /// Where a border between panels was last pressed and the sizes at that moment, which dragging it resizes from.
    pressed: (Point<Pixels>, Layout),
    title: String,
    _tab: Subscription,
}

impl Workspace {
    pub fn new(launch_paths: Vec<PathBuf>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let session = cx.new(|cx| Session::new(prefs::get(cx).volume, cx));
        let models = cx.new(Models::new);
        let this = cx.weak_entity();
        cx.subscribe_in(&session, window, |_, _, Notice(message), window, cx| show_notice(message, window, cx)).detach();
        cx.subscribe_in(&models, window, |_, _, Notice(message), window, cx| show_notice(message, window, cx)).detach();
        cx.subscribe_in(&models, window, |_, _, Updated(message), window, cx| window.push_notification(Notification::success(message.clone()), cx)).detach();
        cx.observe_in(&session, window, |this, _, window, cx| this.show_title(window, cx)).detach();
        cx.observe_window_appearance(window, |_, window, cx| theme::apply(window.appearance(), cx)).detach();

        let workspace = this.clone();
        window.on_window_should_close(cx, move |window, cx| workspace.update(cx, |w, cx| w.may_close(window, cx)).unwrap_or(true));
        cx.defer_in(window, move |this, window, cx| {
            // The models drawer opens until an aligner has been chosen once.
            if prefs::get(cx).aligner.is_none() && launch_paths.is_empty() {
                this.toggle_models(window, cx);
            }
            if !launch_paths.is_empty() {
                this.open_launch_paths(launch_paths, window, cx);
            }
            this.register_mcp(cx);
        });

        // The Tab key binding moves focus before any key listener runs, so listen ahead of it.
        let tab = {
            let this = this.clone();
            cx.intercept_keystrokes(move |event, _, cx| {
                if event.keystroke.key == "tab" {
                    this.update(cx, |w, _| w.keyboard_focus = true).ok();
                }
            })
        };
        Workspace {
            _tab: tab,
            top_bar: cx.new(|cx| TopBar::new(this.clone(), session.clone(), models.clone(), window, cx)),
            lyrics: cx.new(|cx| LyricsList::new(this.clone(), session.clone(), models.clone(), window, cx)),
            karaoke: cx.new(|cx| Karaoke::new(session.clone(), cx)),
            transport: cx.new(|cx| Transport::new(this.clone(), session.clone(), models.clone(), window, cx)),
            timeline: cx.new(|cx| Timeline::new(this.clone(), session.clone(), window, cx)),
            status_bar: cx.new(|cx| StatusBar::new(session.clone(), models.clone(), cx)),
            update: cx.new(|cx| UpdateNotice::new(this.clone(), cx)),
            batch: cx.new(|cx| batch::Batch::new(this, session.clone(), models.clone(), cx)),
            session,
            models,
            focus: cx.focus_handle(),
            keyboard_focus: false,
            pressed: (Point::default(), Layout::default()),
            title: String::new(),
        }
    }

    fn show_title(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let session = self.session.read(cx);
        let title = format!("{}{} · Soloveyko", if session.editor.is_dirty() { "• " } else { "" }, session.file_name());
        if title != self.title {
            window.set_window_title(&title);
            self.title = title;
        }
    }

    fn notice(&self, message: impl Into<String>, cx: &mut App) {
        let message = message.into();
        self.session.update(cx, |_, cx| cx.emit(Notice(message)));
    }

    fn register_mcp(&self, cx: &mut Context<Self>) {
        if !prefs::get(cx).mcp_auto_enable {
            return;
        }
        cx.spawn(async move |this, cx| {
            let result = blocking(soloveyko_cli::integrations::auto_enable_detected).await;
            this.update(cx, |this, cx| match result {
                Ok(result) => {
                    for error in result.errors {
                        this.notice(format!("Could not auto-enable {} MCP: {}", error.client.name(), error.message), cx);
                    }
                }
                Err(e) => this.notice(format!("Could not auto-enable MCP: {e:#}"), cx),
            })
        })
        .detach();
    }

    // ---- opening and saving ----

    fn may_close(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        if !self.session.read(cx).editor.is_dirty() {
            return true;
        }
        let close = confirm("You have unsaved changes. Close without saving?", "Close", window, cx);
        cx.spawn_in(window, async move |_, cx| {
            if close.await.unwrap_or(false) {
                cx.update(|window, _| window.remove_window()).ok();
            }
        })
        .detach();
        false
    }

    /// Runs `then` once any unsaved changes are saved or given up.
    pub fn when_discardable(&mut self, window: &mut Window, cx: &mut Context<Self>, then: impl FnOnce(&mut Self, &mut Window, &mut Context<Self>) + 'static) {
        if !self.session.read(cx).editor.is_dirty() {
            return then(self, window, cx);
        }
        let discard = confirm("You have unsaved changes. Discard them?", "Discard", window, cx);
        cx.spawn_in(window, async move |this, cx| {
            if discard.await.unwrap_or(false) {
                this.update_in(cx, then).ok();
            }
        })
        .detach();
    }

    pub fn open_doc(&mut self, doc: LyricsDoc, file: Option<PathBuf>, cx: &mut Context<Self>) {
        self.session.update(cx, |s, cx| s.open_doc(doc, file, cx));
    }

    /// Opens a song's audio. Resolves to whether it worked.
    pub fn open_song(&mut self, path: PathBuf, track: Option<Track>, cx: &mut Context<Self>) -> Task<bool> {
        let song = blocking(move || backend::load_song(path));
        cx.spawn(async move |this, cx| {
            let song = song.await;
            this.update(cx, |this, cx| match song {
                Ok(song) => {
                    this.session.update(cx, |s, cx| s.open_song(song, track, cx));
                    true
                }
                Err(e) => {
                    this.notice(format!("Could not open audio: {e:#}"), cx);
                    false
                }
            })
            .unwrap_or(false)
        })
    }

    /// Opens a downloaded song, which is deleted again when that fails.
    pub fn open_remote(&mut self, song: RemoteAudio, cx: &mut Context<Self>) -> Task<()> {
        let opened = self.open_song(song.path.clone(), Some(song.track.clone()), cx);
        cx.spawn(async move |this, cx| {
            if !opened.await {
                remote::release(&song.path);
            } else if let Some(matched) = &song.matched {
                this.update(cx, |this, cx| this.notice(match_note(&song.track, matched), cx)).ok();
            }
        })
    }

    pub fn pick_audio(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        cx.spawn_in(window, async move |this, cx| {
            let Some(path) = files::pick(files::Kind::Audio).await else { return };
            this.update(cx, |this, cx| this.open_song(path, None, cx).detach()).ok();
        })
        .detach();
    }

    pub fn open_link(&mut self, link: Option<String>, window: &mut Window, cx: &mut Context<Self>) {
        link::open(cx.weak_entity(), link, window, cx);
    }

    /// Opens a song a batch synced: its lyrics, and the file or exact upload they were timed against.
    pub fn open_synced(&mut self, audio: String, stems: Stems, ttml: PathBuf, doc: LyricsDoc, window: &mut Window, cx: &mut Context<Self>) {
        self.when_discardable(window, cx, move |this, window, cx| {
            window.close_all_dialogs(cx);
            this.batch.update(cx, |batch, _| batch.open = false);
            if is_link(&audio) {
                this.open_doc(doc, Some(ttml), cx);
                return this.open_link(Some(audio), window, cx);
            }
            // The audio goes first, so the previous song's title isn't written into these lyrics.
            let opened = this.open_song(audio.into(), None, cx);
            cx.spawn(async move |this, cx| {
                let opened = opened.await;
                this.update(cx, |this, cx| {
                    if opened {
                        this.session.update(cx, |s, _| s.stems = stems);
                    }
                    this.open_doc(doc, Some(ttml), cx);
                })
                .ok();
            })
            .detach();
        });
    }

    pub fn import_lyrics(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        import::open(cx.weak_entity(), self.session.read(cx).language(), window, cx);
    }

    pub fn write_lyrics(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.read(cx).song.is_none() {
            return self.notice("Open the song's audio first", cx);
        }
        write::open(cx.weak_entity(), self.session.clone(), self.models.clone(), window, cx);
    }

    /// Writes the lyrics with the best transcriber for `language`, or without one works out the language too.
    pub fn start_writing(&mut self, language: Option<Language>, cx: &mut Context<Self>) {
        let models = self.models.read(cx);
        let Some(writer) = models.writer(language, cx).map(|e| e.model.id.to_string()) else { return };
        let aligners = models.aligners(cx);
        let separator = models.separator(cx).map(|e| e.model.id.to_string());
        self.session.update(cx, |s, cx| s.start_writing(writer, language, aligners, separator, cx));
    }

    pub fn open_ttml(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.when_discardable(window, cx, |_, window, cx| {
            cx.spawn_in(window, async move |this, cx| {
                let Some(path) = files::pick(files::Kind::Ttml).await else { return };
                let doc = read_text(path.clone()).await.and_then(|text| parse_ttml(&text));
                this.update(cx, |this, cx| match doc {
                    Ok(doc) => this.open_doc(doc, Some(path), cx),
                    Err(e) => this.notice(format!("{e:#}"), cx),
                })
                .ok();
            })
            .detach();
        });
    }

    /// Opens a lyrics file. A TTML file is also where the lyrics are saved to.
    fn open_lyrics_file(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        let language = self.session.read(cx).language();
        self.when_discardable(window, cx, |_, _, cx| {
            cx.spawn(async move |this, cx| {
                let doc = read_text(path.clone()).await.and_then(|text| Ok(parse_lyrics(&text, &language, Some(&base_name(&path)))?.0));
                this.update(cx, |this, cx| match doc {
                    Ok(doc) => this.open_doc(doc, is_ttml(&path).then_some(path), cx),
                    Err(e) => this.notice(format!("Couldn't read the file: {e:#}"), cx),
                })
                .ok();
            })
            .detach();
        });
    }

    fn open_dropped(&mut self, paths: Vec<PathBuf>, window: &mut Window, cx: &mut Context<Self>) {
        let to_batch = self.batch.read(cx).open;
        match <[PathBuf; 1]>::try_from(paths) {
            Ok([path]) if !to_batch && kind_of(&path) == Some(FileKind::Audio) => self.open_song(path, None, cx).detach(),
            Ok([path]) if !to_batch && kind_of(&path) == Some(FileKind::Lyrics) => self.open_lyrics_file(path, window, cx),
            paths => {
                let paths = paths.map_or_else(|many| many, Vec::from);
                self.open_batch(window, cx);
                self.batch.update(cx, |batch, cx| batch.add_paths(paths, cx));
            }
        }
    }

    /// `soloveyko open`: a song and its lyrics open together; anything else goes the way of dropped files.
    fn open_launch_paths(&mut self, mut paths: Vec<PathBuf>, window: &mut Window, cx: &mut Context<Self>) {
        paths.sort_by_key(|p| kind_of(p) != Some(FileKind::Audio));
        match &paths[..] {
            [audio, lyrics] if kind_of(audio) == Some(FileKind::Audio) && kind_of(lyrics) == Some(FileKind::Lyrics) => {
                self.open_song(audio.clone(), None, cx).detach();
                self.open_lyrics_file(lyrics.clone(), window, cx);
            }
            _ => self.open_dropped(paths, window, cx),
        }
    }

    fn save(&mut self, save_as: bool, window: &mut Window, cx: &mut Context<Self>) {
        let session = self.session.read(cx);
        let (doc, name) = (session.doc().clone(), session.file_name());
        let file = session.file.clone().filter(|_| !save_as);
        cx.spawn_in(window, async move |this, cx| {
            let Some(path) = (match file {
                Some(path) => Some(path),
                None => files::pick_save(&name).await,
            }) else {
                return;
            };
            let written = blocking({
                let (doc, path) = (doc.clone(), path.clone());
                move || atomic_write_text(&path, &serialize_ttml(&doc))
            })
            .await;
            this.update(cx, |this, cx| match written {
                Ok(()) => this.session.update(cx, |s, cx| {
                    s.file = Some(path);
                    s.edit(cx, |e| e.mark_saved(doc));
                }),
                Err(e) => this.notice(format!("Could not save: {e:#}"), cx),
            })
            .ok();
        })
        .detach();
    }

    // ---- dialogs and syncing ----

    pub fn edit_song_info(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        song_info::open(self.session.clone(), window, cx);
    }

    pub fn open_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        settings::open(window, cx);
    }

    pub fn open_batch(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        batch::open(self.batch.clone(), window, cx);
    }

    pub fn toggle_models(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if window.has_active_sheet(cx) {
            window.close_sheet(cx);
        } else {
            ModelsPanel::open(self.models.clone(), None, window, cx);
        }
    }

    pub fn edit_stems(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        stems::open(self.session.clone(), window, cx);
    }

    /// Plays and draws the whole song, or only its voices.
    pub fn listen(&mut self, part: Mix, window: &mut Window, cx: &mut Context<Self>) {
        let separator = self.models.read(cx).separator(cx).map(|e| (e.model, e.installed));
        if part == Mix::Vocals && self.session.read(cx).stems.vocals.is_none() {
            let blocker = match separator {
                None => Some("Choose a vocal separator first, or add the song's own vocals under Stems".to_string()),
                Some((model, false)) => Some(format!("Download {} first, or add the song's own vocals under Stems", model.name)),
                Some(_) => None,
            };
            if let Some(blocker) = blocker {
                if !window.has_active_sheet(cx) {
                    self.toggle_models(window, cx);
                }
                return self.notice(blocker, cx);
            }
        }
        self.session.update(cx, |s, cx| s.listen(part, separator.map(|(m, _)| m.id.into()), cx));
    }

    /// Why the song can't be synced yet, or None.
    pub fn sync_blocker(session: &Session, models: &Models, cx: &App) -> Option<String> {
        if session.song.is_none() {
            Some("Open the song's audio first".into())
        } else if !session.has_lyrics() {
            Some("Import the lyrics first".into())
        } else {
            models.blocker(session.stems.vocals.is_some(), cx)
        }
    }

    /// Why the lyrics can't be checked yet, or None.
    pub fn check_blocker(session: &Session, models: &Models, cx: &App) -> Option<String> {
        Self::sync_blocker(session, models, cx).or_else(|| {
            let missing = models.writer(None, cx).filter(|e| !e.installed)?;
            Some(missing.program_notice().unwrap_or_else(|| format!("Download {} or another transcriber first", missing.model.name)))
        })
    }

    pub fn check(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (session, models) = (self.session.read(cx), self.models.read(cx));
        let language = words::language_of(session.doc());
        let checkers = models.checkers(language, cx);
        if let Some(blocker) = Self::sync_blocker(session, models, cx) {
            return self.blocked(blocker, None, window, cx);
        }
        let blocker = Self::check_blocker(session, models, cx).or_else(|| {
            let missing = checkers.first().filter(|e| !e.installed)?;
            let whole = || format!("Download {} to check lyrics in {}", missing.model.name, language.map_or("this language", |l| l.name));
            Some(missing.program_notice().unwrap_or_else(whole))
        });
        if let Some(blocker) = blocker {
            return self.blocked(blocker, Some(Role::Transcriber), window, cx);
        }
        let checkers = checkers.into_iter().map(|e| e.model.id.to_string()).collect();
        let aligners = models.aligners(cx);
        let separator = models.separator(cx).map(|e| e.model.id.to_string());
        self.session.update(cx, |s, cx| s.start_check(checkers, language, aligners, separator, cx));
    }

    /// Why the singers can't be told apart yet, or None, with the kind of model that is missing.
    pub fn label_blocker(session: &Session, models: &Models, cx: &App) -> Option<(String, Option<Role>)> {
        let lacks = |entry: Option<&Entry>| entry.filter(|e| !e.installed).map(|e| (format!("Download {} first", e.model.name), Some(e.model.role)));
        if session.song.is_none() {
            Some(("Open the song's audio first".into(), None))
        } else if !session.has_lyrics() {
            Some(("Import the lyrics first".into(), None))
        } else if all_lines(session.doc()).iter().all(|l| line_begin(l).is_none()) {
            Some(("Sync the lyrics first".into(), None))
        } else if models.system.is_none() {
            Some(("Checking which models are installed…".into(), None))
        } else {
            lacks(models.voice()).or_else(|| lacks(models.isolator(cx)).filter(|_| session.stems.vocals.is_none()))
        }
    }

    /// Marks which of two singers sings each line.
    pub fn label_singers(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (session, models) = (self.session.read(cx), self.models.read(cx));
        if let Some((blocker, role)) = Self::label_blocker(session, models, cx) {
            return self.blocked(blocker, role, window, cx);
        }
        let separator = models.isolator(cx).map(|e| e.model.id.to_string());
        self.session.update(cx, |s, cx| s.start_labelling(separator, cx));
    }

    /// Says what is missing, beside the models of `role` when it is one of them.
    fn blocked(&mut self, blocker: String, role: Option<Role>, window: &mut Window, cx: &mut Context<Self>) {
        if (role.is_some() || blocker.starts_with("Download")) && !window.has_active_sheet(cx) {
            ModelsPanel::open(self.models.clone(), role, window, cx);
        }
        self.notice(blocker, cx);
    }

    pub fn sync(&mut self, lines: Option<Vec<String>>, window: &mut Window, cx: &mut Context<Self>) {
        let models = self.models.read(cx);
        if let Some(blocker) = Self::sync_blocker(self.session.read(cx), models, cx) {
            return self.blocked(blocker, None, window, cx);
        }
        let aligners = models.aligners(cx);
        let separator = models.separator(cx).map(|e| e.model.id.to_string());
        self.session.update(cx, |s, cx| s.start_sync(lines, aligners, separator, cx));
    }

    // ---- keyboard ----

    fn tapping(&self, cx: &App) -> bool {
        self.session.read(cx).editor.tap().is_some()
    }

    /// Keys that count whatever has focus: Space and J while tapping, and Space to play. A button that was
    /// clicked still has focus, and must not take Space as a second click.
    fn capture_key_down(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        if window.has_focused_input(cx) || event.keystroke.modifiers.modified() {
            return;
        }
        if !self.tapping(cx) {
            let focus_owns_space = self.keyboard_focus && !self.focus.is_focused(window);
            if event.keystroke.key == "space" && !focus_owns_space {
                if !event.is_held {
                    self.session.update(cx, |s, cx| s.toggle_play(cx));
                }
                cx.stop_propagation();
            }
            return;
        }
        match event.keystroke.key.as_str() {
            "space" | "j" => {
                if !event.is_held {
                    self.session.update(cx, |s, cx| {
                        let time = s.player.time();
                        s.edit(cx, |e| e.tap_down(time));
                    });
                }
            }
            "escape" => self.session.update(cx, |s, cx| s.toggle_tap(cx)),
            _ => return,
        }
        cx.stop_propagation();
    }

    fn tap_key_up(&mut self, event: &KeyUpEvent, window: &mut Window, cx: &mut Context<Self>) {
        if self.tapping(cx) && matches!(event.keystroke.key.as_str(), "space" | "j") && !window.has_focused_input(cx) {
            self.session.update(cx, |s, cx| {
                let time = s.player.time();
                s.edit(cx, |e| e.tap_up(time));
            });
            cx.stop_propagation();
        }
    }

    fn key_down(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let modifiers = event.keystroke.modifiers;
        if window.has_focused_input(cx) || modifiers.control || modifiers.platform {
            return;
        }
        self.session.update(cx, |s, cx| match event.keystroke.key.as_str() {
            key @ ("left" | "right") => {
                let step = if modifiers.shift { 0.1 } else { 0.01 };
                let edge = if modifiers.alt { Edge::End } else { Edge::Begin };
                s.edit(cx, |e| e.nudge(edge, if key == "left" { -step } else { step }));
            }
            "[" => s.edit(cx, |e| e.select_step(-1)),
            "]" => s.edit(cx, |e| e.select_step(1)),
            _ => {}
        });
    }

    fn no_audio(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        div()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .gap(px(12.0))
            .bg(p.tl_bg)
            .child(
                Button::new("empty-open-audio")
                    .secondary()
                    .icon(IconName::Music)
                    .label("Open the song's audio")
                    .on_click(cx.listener(|this, _, window, cx| this.pick_audio(window, cx))),
            )
            .child(
                Button::new("empty-open-link")
                    .secondary()
                    .icon(IconName::Download)
                    .label("Open a Spotify or YouTube link")
                    .on_click(cx.listener(|this, _, window, cx| this.open_link(None, window, cx))),
            )
    }
}

fn is_ttml(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ttml") || e.eq_ignore_ascii_case("xml"))
}

pub async fn read_text(path: PathBuf) -> anyhow::Result<String> {
    blocking(move || Ok(String::from_utf8_lossy(&std::fs::read(path)?).into_owned())).await
}

pub fn show_notice(message: &str, window: &mut Window, cx: &mut App) {
    window.push_notification(Notification::warning(message.to_string()).autohide(false), cx);
}

/// Asks before doing something that loses work. Closing the question counts as no.
pub fn confirm(message: impl Into<String>, action: &'static str, window: &mut Window, cx: &mut App) -> oneshot::Receiver<bool> {
    let message = message.into();
    let (sender, answer) = oneshot::channel();
    let sender = std::rc::Rc::new(std::cell::Cell::new(Some(sender)));
    window.open_alert_dialog(cx, move |alert, _, _| {
        let sender = sender.clone();
        alert
            .confirm()
            .title("Are you sure?")
            .description(message.clone())
            .ok_text(action)
            .ok_variant(ButtonVariant::Danger)
            .on_ok(move |_, _, _| {
                if let Some(sender) = sender.take() {
                    sender.send(true).ok();
                }
                true
            })
    });
    answer
}

impl Render for Workspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Keys reach the workspace only while something in it has focus.
        if window.focused(cx).is_none() && !window.has_active_dialog(cx) {
            self.focus.focus(window, cx);
        }
        let p = palette(cx);
        let viewport = window.viewport_size();
        let height = f32::from(viewport.height);
        let width = f32::from(viewport.width);
        let layout = prefs::get(cx).layout.clamped(height);
        let timeline = timeline_height(layout.wave_height, &layout.lanes);
        let full = || StyleRefinement::default().size_full();

        let press = || cx.listener(move |this, event: &MouseDownEvent, _, _| this.pressed = (event.position, layout));
        let (share_min, share_max) = SHARE_RANGE;
        let panes_splitter = splitter(
            Resize::Panes,
            "Resize the lyrics and preview panels",
            (layout.lyrics_share * 100.0, share_min * 100.0, share_max * 100.0),
            move |step, window, cx| prefs::set_layout(window, cx, |l| l.lyrics_share += step / width),
            move |window, cx| prefs::set_layout(window, cx, |l| l.lyrics_share = Layout::default().lyrics_share),
            cx,
        )
        .on_mouse_down(MouseButton::Left, press());
        let (wave_min, wave_max) = wave_range(&layout.lanes, height);
        let wave_splitter = splitter(
            Resize::Wave,
            match layout.view {
                TimelineView::Waveform => "Resize the waveform",
                TimelineView::Spectrogram => "Resize the spectrogram",
            },
            (layout.wave_height, wave_min, wave_max),
            move |step, window, cx| prefs::set_layout(window, cx, |l| l.wave_height -= step),
            move |window, cx| prefs::set_layout(window, cx, |l| l.wave_height = Layout::default().wave_height),
            cx,
        )
        .on_mouse_down(MouseButton::Left, press());
        let has_song = self.session.read(cx).song.is_some();

        div()
            .id("workspace")
            .key_context(CONTEXT)
            .track_focus(&self.focus)
            .group("workspace")
            .relative()
            .size_full()
            .flex()
            .flex_col()
            .bg(p.bg)
            .text_size(px(13.0))
            .text_color(p.text)
            .on_action(cx.listener(|this, _: &NewDoc, window, cx| {
                this.when_discardable(window, cx, |this, _, cx| {
                    let language = this.session.read(cx).language();
                    this.open_doc(new_doc(&language, Vec::new()), None, cx);
                });
            }))
            .on_action(cx.listener(|this, _: &Save, window, cx| this.save(false, window, cx)))
            .on_action(cx.listener(|this, _: &SaveAs, window, cx| this.save(true, window, cx)))
            .on_action(cx.listener(|this, _: &Undo, _, cx| this.session.update(cx, |s, cx| s.edit(cx, |e| e.undo()))))
            .on_action(cx.listener(|this, _: &Redo, _, cx| this.session.update(cx, |s, cx| s.edit(cx, |e| e.redo()))))
            .capture_any_mouse_down(cx.listener(|this, _, _, _| this.keyboard_focus = false))
            .capture_key_down(cx.listener(Self::capture_key_down))
            .capture_key_up(cx.listener(Self::tap_key_up))
            .on_key_down(cx.listener(Self::key_down))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, window, cx| this.open_dropped(paths.paths().to_vec(), window, cx)))
            .on_drag_move(cx.listener(|this, event: &DragMoveEvent<ResizeDrag>, window, cx| {
                let (from, before) = this.pressed;
                let moved = event.event.position - from;
                let what = event.drag(cx).0;
                prefs::set_layout(window, cx, |l| match what {
                    Resize::Panes => l.lyrics_share = before.lyrics_share + moved.x / event.bounds.size.width,
                    Resize::Wave => l.wave_height = before.wave_height - f32::from(moved.y),
                });
            }))
            .child(div().flex_none().h(px(TOP_BAR)).child(self.top_bar.clone().cached(full())))
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .child(div().h_full().w(relative(layout.lyrics_share)).flex_none().child(self.lyrics.clone().cached(full())))
                    .child(div().relative().h_full().flex_1().min_w_0().child(self.karaoke.clone().cached(full())).child(panes_splitter)),
            )
            .child(
                div()
                    .relative()
                    .flex_none()
                    .bg(p.raised)
                    .child(div().h(px(TRANSPORT)).child(self.transport.clone().cached(full())))
                    .child(div().h(px(timeline)).map(|d| if has_song { d.child(self.timeline.clone().cached(full())) } else { d.child(self.no_audio(cx)) }))
                    .child(wave_splitter),
            )
            .child(div().flex_none().h(px(STATUS_BAR)).child(self.status_bar.clone().cached(full())))
            .child(div().absolute().left(px(16.0)).bottom(px(STATUS_BAR + 16.0)).child(self.update.clone()))
            .child(
                div()
                    .absolute()
                    .inset_0()
                    .p(px(24.0))
                    .invisible()
                    .group_drag_over::<ExternalPaths>("workspace", |s| s.visible())
                    .child(
                        div()
                            .size_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .rounded(px(18.0))
                            .border_2()
                            .border_dashed()
                            .border_color(p.accent)
                            .bg(p.bg.opacity(0.9))
                            .text_size(px(16.0))
                            .child("Drop one audio or lyrics file to open it, or several to sync them in a batch"),
                    ),
            )
    }
}
