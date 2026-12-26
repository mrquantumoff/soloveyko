//! Syncing many songs in one go. The list outlives its dialog, so closing and reopening it keeps the results.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::input::{InputEvent, Textarea, TextareaState};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::radio::{Radio, RadioGroup};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{Disableable as _, Icon, Sizable as _, WindowExt as _, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::{App, Context, Entity, ExternalPaths, FontWeight, SharedString, UniformListScrollHandle, WeakEntity, Window, div, px, uniform_list};
use soloveyko_core::batch::{DEFAULT_MAX_DEPTH, FileKind, atomic_write_text, base_name, expand_paths, kind_of, match_files, match_stems, output_path};
use soloveyko_core::lyrics::ops::{align_lines_input, all_lines, lane_words};
use soloveyko_core::lyrics::ttml::serialize_ttml;
use soloveyko_core::lyrics::{Lane, LyricsDoc, parse_lyrics};
use soloveyko_core::pipeline::Stems;
use soloveyko_core::remote::Track;

use super::{buttons, layout, note, spacer};
use crate::backend::{self, AlignJob, Cancel, blocking, stage_label};
use crate::editor::Editor;
use crate::files;
use crate::format::plural;
use crate::links::{split_links, with_track_info};
use crate::models::Models;
use crate::remote;
use crate::session::{Notice, Session};
use crate::theme::palette;
use crate::ui::{icon_button, progress_bar};
use crate::workspace::Workspace;

enum Status {
    Waiting,
    Running { stage: &'static str, progress: f32 },
    Done(Box<Synced>),
    Skipped(String),
    Failed(String),
}

#[derive(Clone)]
struct Synced {
    output: PathBuf,
    /// What Open loads: the file, or for a link the exact upload the lyrics were timed against.
    audio: String,
    doc: LyricsDoc,
    timed: usize,
    total: usize,
}

enum Lyrics {
    /// Paired by name.
    Matched,
    Picked(Option<PathBuf>),
}

struct Song {
    /// A file path or a link.
    source: String,
    /// The song behind a link.
    track: Option<Track>,
    lyrics: Lyrics,
    /// Its own vocals and adlibs, found by name.
    stems: Stems,
    status: Status,
}

impl Song {
    fn name(&self) -> String {
        self.track.as_ref().map_or_else(|| base_name(Path::new(&self.source)), |t| t.name.clone())
    }

    /// Songs from links are paired and saved under this made-up file name.
    fn file(&self) -> PathBuf {
        self.track.as_ref().map_or_else(|| self.source.clone().into(), |t| format!("{}.link", t.name).into())
    }
}

/// The lyrics a song will be synced to, and whether that is a guess from a similar name.
type Pair = (Option<PathBuf>, bool);

fn pairs(songs: &[Song], lyrics: &[PathBuf]) -> Vec<Pair> {
    let taken: HashSet<_> = songs.iter().filter_map(|s| if let Lyrics::Picked(l) = &s.lyrics { l.as_ref() } else { None }).collect();
    let free: Vec<_> = lyrics.iter().filter(|l| !taken.contains(l)).cloned().collect();
    let audio: Vec<_> = songs.iter().filter(|s| matches!(s.lyrics, Lyrics::Matched)).map(Song::file).collect();
    let mut matched = match_files(&audio, &free).into_iter();
    let pair = |s: &Song| match &s.lyrics {
        Lyrics::Picked(l) => (l.clone(), false),
        Lyrics::Matched => matched.next().map_or((None, false), |m| (m.lyrics, m.guessed)),
    };
    songs.iter().map(pair).collect()
}

/// Takes the acapellas and adlib tracks out of the list and gives them to their songs.
fn attach_stems(songs: &mut Vec<Song>, lyrics: &[PathBuf]) {
    let files: Vec<_> = songs.iter().map(Song::file).collect();
    let matched = match_stems(&files, lyrics);
    songs.retain_mut(|song| {
        let Some((_, stems)) = matched.iter().find(|(file, _)| *file == song.file()) else { return false };
        song.stems.vocals = stems.vocals.clone().or(song.stems.vocals.take());
        song.stems.adlibs = stems.adlibs.clone().or(song.stems.adlibs.take());
        true
    });
}

struct Links {
    input: Entity<TextareaState>,
    resolving: bool,
}

pub struct Batch {
    /// Its dialog is showing.
    pub open: bool,
    workspace: WeakEntity<Workspace>,
    session: Entity<Session>,
    models: Entity<Models>,
    songs: Vec<Song>,
    lyrics: Vec<PathBuf>,
    /// The box for pasting links, while it is open.
    links: Option<Links>,
    /// Where the TTML goes; None means next to each song.
    out_dir: Option<PathBuf>,
    overwrite: bool,
    running: bool,
    cancel: Cancel,
    scroll: UniformListScrollHandle,
}

pub fn open(batch: Entity<Batch>, window: &mut Window, cx: &mut App) {
    if batch.update(cx, |b, _| std::mem::replace(&mut b.open, true)) {
        return;
    }
    window.open_dialog(cx, move |dialog, _, _| {
        let closed = batch.clone();
        dialog
            .title("Batch sync")
            .w(px(980.0))
            .on_ok(|_, _, _| false)
            .on_close(move |_, _, cx| {
                closed.update(cx, |this, _| {
                    this.cancel.cancel();
                    this.open = false;
                });
            })
            .child(batch.clone())
    });
}

struct Job {
    source: String,
    track: Option<Track>,
    file: PathBuf,
    lyrics: PathBuf,
    language: String,
    aligner: String,
    separator: Option<String>,
    stems: Stems,
    out_dir: Option<PathBuf>,
    overwrite: bool,
}

fn word_counts(doc: &LyricsDoc) -> (usize, usize) {
    let lines = all_lines(doc);
    let words = || lines.iter().flat_map(|l| Lane::ALL.into_iter().flat_map(|lane| lane_words(l, lane)));
    (words().filter(|w| w.begin.is_some() && w.end.is_some()).count(), words().count())
}

/// Syncs one song. A song from a link is downloaded first and deleted as soon as it's aligned.
fn sync_song(job: Job, cancel: &Cancel, progress: &mut dyn FnMut(&'static str, f32)) -> Result<Status> {
    let output = output_path(&job.file, job.out_dir.as_deref());
    if !job.overwrite && output.exists() {
        return Ok(Status::Skipped(format!("{} already exists", base_name(&output))));
    }
    let text = String::from_utf8_lossy(&std::fs::read(&job.lyrics)?).into_owned();
    let mut editor = Editor::new(parse_lyrics(&text, &job.language, Some(&base_name(&job.lyrics)))?.0);
    let (_, total) = word_counts(editor.doc());
    if total == 0 {
        bail!("The lyrics file has no words");
    }
    let fetched = match job.track {
        Some(_) => Some(remote::fetch(&job.source, cancel, &mut |stage, p| progress(stage.label(), p))?),
        None => None,
    };
    let audio = fetched.as_ref().map_or_else(|| PathBuf::from(&job.source), |f| f.path.clone());
    let align = AlignJob {
        audio: audio.clone(),
        aligner: job.aligner,
        separator: job.separator,
        stems: job.stems,
        lines: align_lines_input(editor.doc(), None),
        range: None,
    };
    let aligned = backend::align(align, cancel, &mut |stage, p| progress(stage_label(stage), p));
    if fetched.is_some() {
        remote::release(&audio);
    }
    editor.apply_aligned(&aligned?.lines);
    if cancel.is_cancelled() {
        return Ok(Status::Waiting);
    }
    let mut doc = LyricsDoc::clone(editor.doc());
    if let Some(info) = job.track.as_ref().and_then(|t| with_track_info(&doc.info, t)) {
        doc.info = info;
    }
    let (timed, _) = word_counts(&doc);
    if timed == 0 {
        bail!("No words could be aligned");
    }
    atomic_write_text(&output, &serialize_ttml(&doc))?;
    let audio = fetched.and_then(|f| Some(f.matched?.url)).unwrap_or(job.source);
    Ok(Status::Done(Box::new(Synced { output, audio, doc, timed, total })))
}

impl Batch {
    pub fn new(workspace: WeakEntity<Workspace>, session: Entity<Session>, models: Entity<Models>, cx: &mut Context<Self>) -> Self {
        cx.observe(&models, |_, _, cx| cx.notify()).detach();
        Batch {
            open: false,
            workspace,
            session,
            models,
            songs: Vec::new(),
            lyrics: Vec::new(),
            links: None,
            out_dir: None,
            overwrite: false,
            running: false,
            cancel: Cancel::default(),
            scroll: UniformListScrollHandle::new(),
        }
    }

    fn notice(&self, message: String, cx: &mut Context<Self>) {
        self.session.update(cx, |_, cx| cx.emit(Notice(message)));
    }

    fn sort(&mut self) {
        self.songs.sort_by_cached_key(|s| s.name().to_lowercase());
        self.lyrics.sort_by_cached_key(|l| base_name(l).to_lowercase());
        self.lyrics.dedup();
    }

    /// Adds audio and lyrics files, looking inside folders.
    pub fn add_paths(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        if paths.is_empty() {
            return;
        }
        cx.spawn(async move |this, cx| {
            let Ok(found) = blocking(move || Ok(expand_paths(&paths, DEFAULT_MAX_DEPTH))).await else { return };
            this.update(cx, |this, cx| {
                if !found.failed.is_empty() {
                    let names: Vec<_> = found.failed.iter().map(|p| base_name(p)).collect();
                    this.notice(format!("Couldn't read {}.", names.join(", ")), cx);
                }
                for path in found.files {
                    match kind_of(&path) {
                        Some(FileKind::Lyrics) => this.lyrics.push(path),
                        Some(FileKind::Audio) => this.add_song(path.to_string_lossy().into_owned(), None),
                        None => {}
                    }
                }
                this.sort();
                attach_stems(&mut this.songs, &this.lyrics);
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn add_song(&mut self, source: String, track: Option<Track>) {
        if !self.songs.iter().any(|s| s.source == source) {
            self.songs.push(Song { source, track, lyrics: Lyrics::Matched, stems: Stems::default(), status: Status::Waiting });
        }
    }

    fn paste_links(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let input = cx.new(|cx| {
            TextareaState::new(window, cx).rows(5).placeholder("https://open.spotify.com/track/…\nhttps://www.youtube.com/watch?v=…")
        });
        cx.subscribe(&input, |_, _, event, cx| {
            if matches!(event, InputEvent::Change) {
                cx.notify();
            }
        })
        .detach();
        input.update(cx, |input, cx| input.focus(window, cx));
        self.links = Some(Links { input, resolving: false });
        cx.notify();
    }

    fn add_links(&mut self, cx: &mut Context<Self>) {
        let Some(links) = &mut self.links else { return };
        links.resolving = true;
        let known: HashSet<&str> = self.songs.iter().map(|s| s.source.as_str()).collect();
        let sources: Vec<_> = split_links(&links.input.read(cx).value()).into_iter().filter(|l| !known.contains(l.as_str())).collect();
        self.cancel = Cancel::default();
        let cancel = self.cancel.clone();
        cx.notify();
        cx.spawn(async move |this, cx| {
            let mut failed = Vec::new();
            for source in sources {
                let track = blocking({
                    let (source, cancel) = (source.clone(), cancel.clone());
                    move || remote::resolve(&source, &cancel)
                })
                .await;
                if cancel.is_cancelled() {
                    break;
                }
                match track {
                    Ok(track) => this.update(cx, |this, cx| {
                        this.add_song(source, Some(track));
                        this.sort();
                        cx.notify();
                    })?,
                    Err(e) => failed.push(format!("{source}: {e:#}")),
                }
            }
            this.update(cx, |this, cx| {
                this.links = None;
                if !failed.is_empty() {
                    this.notice(format!("Couldn't add {}", failed.join("; ")), cx);
                }
                cx.notify();
            })
        })
        .detach();
    }

    fn pick(&self, folder: bool, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let paths = if folder { files::pick_folder().await.into_iter().collect() } else { files::pick_songs().await };
            this.update(cx, |this, cx| this.add_paths(paths, cx)).ok();
        })
        .detach();
    }

    fn pick_out_dir(&self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let Some(dir) = files::pick_folder().await else { return };
            this.update(cx, |this, cx| {
                this.out_dir = Some(dir);
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Whether none of these songs needs its vocals separated.
    fn own_vocals(&self, todo: &[usize]) -> bool {
        !todo.is_empty() && todo.iter().all(|&i| self.songs[i].stems.vocals.is_some())
    }

    /// Why the batch can't start, or None.
    fn blocker(&self, todo: &[usize], cx: &App) -> Option<String> {
        self.models.read(cx).blocker(self.own_vocals(todo), cx).or_else(|| {
            let no_folder = self.out_dir.is_none() && todo.iter().any(|&i| self.songs[i].track.is_some());
            no_folder.then(|| "Choose a folder for the TTML of songs from links".into())
        })
    }

    /// The songs that have lyrics and aren't synced yet.
    fn todo(&self, pairs: &[Pair]) -> Vec<usize> {
        (0..self.songs.len()).filter(|&i| pairs[i].0.is_some() && !matches!(self.songs[i].status, Status::Done(_))).collect()
    }

    fn start(&mut self, cx: &mut Context<Self>) {
        let pairs = pairs(&self.songs, &self.lyrics);
        let todo = self.todo(&pairs);
        let models = self.models.read(cx);
        let Some(aligner) = models.aligner(cx).map(|e| e.model.id.to_string()) else { return };
        let separator = models.separator(cx).map(|e| e.model.id.to_string());
        let language = self.session.read(cx).language();
        let job = |i: usize| {
            let song = &self.songs[i];
            Some(Job {
                source: song.source.clone(),
                track: song.track.clone(),
                file: song.file(),
                lyrics: pairs[i].0.clone()?,
                language: language.clone(),
                aligner: aligner.clone(),
                separator: separator.clone(),
                stems: song.stems.clone(),
                out_dir: self.out_dir.clone(),
                overwrite: self.overwrite,
            })
        };
        let jobs: Vec<Job> = todo.into_iter().filter_map(job).collect();
        for song in self.songs.iter_mut().filter(|s| !matches!(s.status, Status::Done(_))) {
            song.status = Status::Waiting;
        }
        self.running = true;
        self.cancel = Cancel::default();
        let cancel = self.cancel.clone();
        cx.notify();
        cx.spawn(async move |this, cx| {
            for job in jobs {
                if cancel.is_cancelled() {
                    break;
                }
                let source = job.source.clone();
                this.update(cx, |this, cx| this.set_status(&source, Status::Running { stage: "Starting…", progress: 0.0 }, cx))?;
                let (sender, mut progress) = backend::progress();
                let synced = blocking({
                    let cancel = cancel.clone();
                    move || {
                        sync_song(job, &cancel, &mut |stage, p| {
                            sender.unbounded_send((stage, p)).ok();
                        })
                    }
                });
                // The channel closes when the song is finished.
                let (synced, ()) = futures::join!(synced, async {
                    while let Some((stage, progress)) = progress.next().await {
                        this.update(cx, |this, cx| this.set_status(&source, Status::Running { stage, progress }, cx)).ok();
                    }
                });
                let status = match synced {
                    Ok(status) => status,
                    Err(_) if cancel.is_cancelled() => Status::Waiting,
                    Err(e) => Status::Failed(format!("{e:#}")),
                };
                this.update(cx, |this, cx| this.set_status(&source, status, cx))?;
            }
            this.update(cx, |this, cx| {
                this.running = false;
                cx.notify();
            })
        })
        .detach();
    }

    fn set_status(&mut self, source: &str, status: Status, cx: &mut Context<Self>) {
        if let Some(song) = self.songs.iter_mut().find(|s| s.source == source) {
            song.status = status;
        }
        cx.notify();
    }

    fn open_result(&self, index: usize, synced: Synced, window: &mut Window, cx: &mut Context<Self>) {
        let stems = self.songs[index].stems.clone();
        let workspace = self.workspace.clone();
        // The workspace closes this batch, which can't happen while it is being updated.
        window.defer(cx, move |window, cx| {
            workspace.update(cx, |w, cx| w.open_synced(synced.audio, stems, synced.output, synced.doc, window, cx)).ok();
        });
    }

    fn summary(&self) -> Option<String> {
        let count = |of: fn(&Status) -> bool| self.songs.iter().filter(|s| of(&s.status)).count();
        let counts = [
            (count(|s| matches!(s, Status::Done(_))), "synced"),
            (count(|s| matches!(s, Status::Skipped(_))), "skipped"),
            (count(|s| matches!(s, Status::Failed(_))), "failed"),
        ];
        let parts: Vec<_> = counts.into_iter().filter(|(n, _)| *n > 0).map(|(n, what)| format!("{n} {what}")).collect();
        (!parts.is_empty()).then(|| parts.join(" · "))
    }

    fn add_bar(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let p = palette(cx);
        let button = |id, icon, label| Button::new(id).outline().icon(icon).label(label).disabled(self.running);
        div()
            .id("batch-drop")
            .flex()
            .items_center()
            .gap(px(8.0))
            .p(px(14.0))
            .rounded(px(12.0))
            .border_1()
            .border_dashed()
            .border_color(p.border_strong)
            .text_color(p.muted)
            .drag_over::<ExternalPaths>(move |s, _, _, _| s.border_color(p.accent).bg(p.accent_soft))
            .child(div().flex_1().min_w_0().child("Drop audio, lyrics and stems here, or add song links. Files are paired by name, like Song.flac, Song.txt and Song (Acapella).wav."))
            .child(button("batch-folder", IconName::FolderOpen, "Add folder…").on_click(cx.listener(|this, _, _, cx| this.pick(true, cx))))
            .child(button("batch-files", IconName::Plus, "Add files…").on_click(cx.listener(|this, _, _, cx| this.pick(false, cx))))
            .child(
                button("batch-links", IconName::Link, "Add links…")
                    .disabled(self.running || self.links.is_some())
                    .tooltip("Spotify track links or any links yt-dlp reads")
                    .on_click(cx.listener(|this, _, window, cx| this.paste_links(window, cx))),
            )
            .when(!self.songs.is_empty() || !self.lyrics.is_empty(), |d| {
                d.child(Button::new("batch-clear").ghost().label("Clear").disabled(self.running).on_click(cx.listener(|this, _, _, cx| {
                    this.songs.clear();
                    this.lyrics.clear();
                    cx.notify();
                })))
            })
    }

    fn link_box(&self, links: &Links, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let count = split_links(&links.input.read(cx).value()).len();
        let label = if count == 0 { "Add links".into() } else { format!("Add {}", plural(count, "link")) };
        v_flex()
            .gap(px(8.0))
            .child(Textarea::new(&links.input).aria_label("Song links, one per line").readonly(links.resolving))
            .child(note(
                "One link per line. Each song is paired with lyrics by its artist and title, downloaded with yt-dlp when its turn comes, and \
                 deleted once it's synced. Spotify songs come from the YouTube upload with the same length.",
                cx,
            ))
            .child(
                buttons()
                    .child(spacer())
                    .child(Button::new("links-cancel").outline().label("Cancel").on_click(cx.listener(|this, _, _, cx| {
                        if this.links.as_ref().is_some_and(|l| l.resolving) {
                            this.cancel.cancel();
                        } else {
                            this.links = None;
                        }
                        cx.notify();
                    })))
                    .child(
                        Button::new("links-add")
                            .primary()
                            .label(label)
                            .loading(links.resolving)
                            .disabled(count == 0 || links.resolving)
                            .on_click(cx.listener(|this, _, _, cx| this.add_links(cx))),
                    ),
            )
    }

    fn row(&self, index: usize, (lyrics, guessed): &Pair, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        const GUESS: &str = "Paired by a similar name. Check it's the right song.";
        let p = palette(cx);
        let song = &self.songs[index];
        let name = song.name();
        let (this, source, options) = (cx.weak_entity(), song.source.clone(), self.lyrics.clone());
        let picked = lyrics.clone();
        let picker = Button::new(("batch-lyrics", index))
            .outline()
            .w_full()
            .justify_between()
            .dropdown_caret(true)
            .label(lyrics.as_deref().map_or("No lyrics".into(), base_name))
            .when(lyrics.is_none(), |b| b.text_color(p.faint))
            .when(*guessed, |b| b.border_color(p.warn))
            .disabled(self.running)
            .tooltip(if *guessed { GUESS.into() } else { lyrics.as_ref().map_or("No lyrics paired".into(), |l| l.display().to_string()) })
            .accessibility_label(format!("Lyrics for {name}"))
            .dropdown_menu(move |menu, _, _| {
                let item = |menu: gpui_kit::component::menu::PopupMenu, label: String, path: Option<PathBuf>| {
                    let (this, source) = (this.clone(), source.clone());
                    menu.item(PopupMenuItem::new(label).checked(path == picked).on_click(move |_, _, cx| {
                        this.update(cx, |this, cx| {
                            if let Some(song) = this.songs.iter_mut().find(|s| s.source == source) {
                                song.lyrics = Lyrics::Picked(path.clone());
                            }
                            cx.notify();
                        })
                        .ok();
                    }))
                };
                let menu = item(menu.max_h(px(320.0)).scrollable(true), "No lyrics".into(), None);
                options.iter().fold(menu, |menu, path| item(menu, base_name(path), Some(path.clone())))
            });
        let status = div().flex_1().min_w_0().flex().items_center().gap(px(8.0));
        let status = match &song.status {
            Status::Waiting => status.text_color(p.muted).child(if lyrics.is_some() { "Waiting" } else { "Pick lyrics" }),
            Status::Running { stage, progress } => status.child(*stage).child(progress_bar(("batch-progress", index), "Sync progress", *progress)),
            Status::Done(synced) => status.text_color(p.ok).child(format!("{}/{} words", synced.timed, synced.total)).child(
                Button::new(("batch-open", index))
                    .link()
                    .label("Open")
                    .accessibility_label(format!("Open {name}"))
                    .tooltip(format!("Open {} in the editor", synced.output.display()))
                    .disabled(self.running)
                    .on_click({
                        let synced = synced.clone();
                        cx.listener(move |this, _, window, cx| this.open_result(index, Synced::clone(&synced), window, cx))
                    }),
            ),
            Status::Skipped(reason) => status.text_color(p.muted).child(div().truncate().child(format!("Skipped: {reason}"))),
            Status::Failed(error) => status.text_color(p.danger_text).child(Icon::new(IconName::TriangleAlert).small()).child({
                let full = error.clone();
                div()
                    .id(("batch-error", index))
                    .truncate()
                    .child(error.clone())
                    .tooltip(move |window, cx| Tooltip::new(full.clone()).build(window, cx))
            }),
        };
        let source = song.source.clone();
        let stems = match (&song.stems.vocals, &song.stems.adlibs) {
            (None, None) => None,
            (Some(_), None) => Some("+ vocals"),
            (None, Some(_)) => Some("+ adlibs"),
            (Some(_), Some(_)) => Some("+ vocals, adlibs"),
        }
        .map(|text| div().flex_none().text_color(p.muted).child(text));
        columns(
            div().id(("batch-song", index)).flex().gap(px(8.0)).child(div().truncate().child(name.clone())).children(stems).tooltip({
                let paths = std::iter::once(source.clone()).chain(song.stems.paths().map(|p| p.display().to_string()));
                let source = SharedString::from(paths.collect::<Vec<_>>().join("\n"));
                move |window, cx| Tooltip::new(source.clone()).build(window, cx)
            }),
            picker,
            div().w_full().flex().items_center().gap(px(6.0)).child(status).when(!matches!(song.status, Status::Running { .. }), |d| {
                d.child(icon_button(("batch-remove", index), IconName::Close, "Remove from the batch").disabled(self.running).on_click(cx.listener(
                    move |this, _, _, cx| {
                        this.songs.retain(|s| s.source != source);
                        cx.notify();
                    },
                )))
            }),
        )
        .h(px(ROW))
        .border_b_1()
        .border_color(p.border)
        .hover(|s| s.bg(p.hover))
    }
}

const ROW: f32 = 40.0;
/// Rows shown before the table scrolls.
const ROWS: usize = 11;

fn columns(audio: impl IntoElement, lyrics: impl IntoElement, status: impl IntoElement) -> gpui_kit::Div {
    let cell = || div().px(px(10.0)).min_w_0();
    div()
        .w_full()
        .flex()
        .items_center()
        .child(cell().flex_1().child(audio))
        .child(cell().w(px(300.0)).flex_none().child(lyrics))
        .child(cell().w(px(290.0)).flex_none().child(status))
}

impl Render for Batch {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        let pairs = pairs(&self.songs, &self.lyrics);
        let todo = self.todo(&pairs);
        let blocker = self.blocker(&todo, cx);
        let paired: HashSet<_> = pairs.iter().filter_map(|(l, _)| l.as_ref()).collect();
        let unpaired: Vec<_> = self.lyrics.iter().filter(|l| !paired.contains(l)).map(|l| base_name(l)).collect();
        let summary = blocker.clone().or_else(|| self.summary()).unwrap_or_else(|| self.models.read(cx).label(self.own_vocals(&todo), cx));
        let count = self.songs.len();
        layout()
            .child(self.add_bar(cx))
            .children(self.links.as_ref().map(|links| self.link_box(links, cx)))
            .map(|d| match count {
                0 if self.lyrics.is_empty() => d.child(note("No songs yet.", cx)),
                0 => d.child(note(format!("{} added. Now add the songs' audio.", plural(self.lyrics.len(), "lyrics file")), cx)),
                _ => d.child(
                    v_flex()
                        .rounded(px(12.0))
                        .border_1()
                        .border_color(p.border)
                        .overflow_hidden()
                        .child(
                            columns("Audio", "Lyrics", "Status")
                                .h(px(34.0))
                                .bg(p.sunken)
                                .border_b_1()
                                .border_color(p.border)
                                .text_color(p.muted)
                                .text_size(px(12.0))
                                .font_weight(FontWeight::SEMIBOLD),
                        )
                        .child(
                            uniform_list(
                                "batch-songs",
                                count,
                                cx.processor(move |this, range: std::ops::Range<usize>, _, cx| {
                                    range.filter(|i| *i < this.songs.len()).map(|i| this.row(i, &pairs[i], cx)).collect::<Vec<_>>()
                                }),
                            )
                            .track_scroll(&self.scroll)
                            .h(px(ROW * count.min(ROWS) as f32)),
                        ),
                ),
            })
            .when(!unpaired.is_empty() && count > 0, |d| {
                d.child(note(format!("{} not paired: {}", plural(unpaired.len(), "lyrics file"), unpaired.join(", ")), cx).max_h(px(60.0)).overflow_hidden())
            })
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(16.0))
                    .child(div().text_color(p.muted).child("Save TTML"))
                    .child(
                        RadioGroup::horizontal("batch-out")
                            .selected_index(Some(usize::from(self.out_dir.is_some())))
                            .disabled(self.running)
                            .child(Radio::new("out-next").label("next to each audio file"))
                            .child(Radio::new("out-folder").label(self.out_dir.as_ref().map_or("in a folder…".into(), |d| format!("in {}", d.display()))))
                            .on_click(cx.listener(|this, choice: &usize, _, cx| {
                                if *choice == 0 {
                                    this.out_dir = None;
                                    cx.notify();
                                } else {
                                    this.pick_out_dir(cx);
                                }
                            })),
                    )
                    .when(self.out_dir.is_some(), |d| {
                        d.child(
                            Button::new("out-change")
                                .link()
                                .label("Change folder…")
                                .disabled(self.running)
                                .on_click(cx.listener(|this, _, _, cx| this.pick_out_dir(cx))),
                        )
                    })
                    .child(Checkbox::new("batch-overwrite").label("Overwrite existing TTML").checked(self.overwrite).disabled(self.running).on_click(
                        cx.listener(|this, on: &bool, _, cx| {
                            this.overwrite = *on;
                            cx.notify();
                        }),
                    )),
            )
            .child(buttons().child(div().flex_1().min_w_0().truncate().text_color(p.muted).child(summary)).child(if self.running {
                let stopping = self.cancel.is_cancelled();
                Button::new("batch-stop").outline().label(if stopping { "Stopping…" } else { "Stop" }).disabled(stopping).on_click(cx.listener(
                    |this, _, _, cx| {
                        this.cancel.cancel();
                        cx.notify();
                    },
                ))
            } else {
                Button::new("batch-sync")
                    .primary()
                    .icon(IconName::Sparkles)
                    .label(if todo.is_empty() { "Sync".into() } else { format!("Sync {}", plural(todo.len(), "song")) })
                    .disabled(blocker.is_some() || todo.is_empty())
                    .on_click(cx.listener(|this, _, _, cx| this.start(cx)))
            }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn song(source: &str, lyrics: Lyrics) -> Song {
        Song { source: source.into(), track: None, lyrics, stems: Stems::default(), status: Status::Waiting }
    }

    #[test]
    fn picked_lyrics_are_kept_from_the_songs_paired_by_name() {
        let lyrics: Vec<PathBuf> = ["/l/Alpha.lrc", "/l/Beta.lrc"].map(Into::into).into();
        let matched = [song("/a/Alpha.mp3", Lyrics::Matched), song("/a/Beta.mp3", Lyrics::Matched)];
        assert_eq!(pairs(&matched, &lyrics), [(Some(lyrics[0].clone()), false), (Some(lyrics[1].clone()), false)]);
        let picked = [song("/a/Alpha.mp3", Lyrics::Matched), song("/a/Gamma.mp3", Lyrics::Picked(Some(lyrics[0].clone())))];
        assert_ne!(pairs(&picked, &lyrics)[0].0, Some(lyrics[0].clone()));
        assert_eq!(pairs(&picked, &lyrics)[1], (Some(lyrics[0].clone()), false));
    }

    #[test]
    fn stems_added_later_join_their_song() {
        let mut songs = vec![song("/a/Alpha.mp3", Lyrics::Matched)];
        for (file, count) in [("/a/Alpha (Acapella).wav", 1), ("/a/Alpha (Adlibs).wav", 1), ("/a/Beta (Adlibs).wav", 2)] {
            songs.push(song(file, Lyrics::Matched));
            attach_stems(&mut songs, &[]);
            assert_eq!(songs.len(), count);
        }
        let stems = Stems { vocals: Some("/a/Alpha (Acapella).wav".into()), adlibs: Some("/a/Alpha (Adlibs).wav".into()) };
        assert_eq!(songs[0].stems, stems);
    }

    #[test]
    fn a_song_from_a_link_is_paired_and_saved_by_its_name() {
        let track = Track { title: "Song".into(), artists: vec!["Artist".into()], duration: None, name: "Artist - Song".into() };
        let song = Song { track: Some(track), ..song("https://youtu.be/x", Lyrics::Matched) };
        let lyrics = [PathBuf::from("/l/Artist - Song.txt")];
        assert_eq!(pairs(std::slice::from_ref(&song), &lyrics)[0].0.as_ref(), Some(&lyrics[0]));
        assert_eq!(output_path(&song.file(), Some(Path::new("/out"))), Path::new("/out/Artist - Song.ttml"));
    }
}
