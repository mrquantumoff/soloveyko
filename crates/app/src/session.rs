//! The song being worked on: its lyrics, audio, playback and any sync in progress.

use std::path::PathBuf;
use std::sync::Arc;

use futures::StreamExt as _;
use gpui_kit::{Context, EventEmitter};
use soloveyko_core::lyrics::ops::{align_lines_input, all_lines, is_empty_line, new_doc, realign_range};
use soloveyko_core::lyrics::{LyricsDoc, WordRef};
use soloveyko_core::pipeline::Stage;
use soloveyko_core::remote::Track;

use crate::backend::{self, AlignJob, Cancel, Song, blocking};
use crate::editor::Editor;
use crate::links::with_track_info;
use crate::player::{Player, PlayerEvent};
use crate::remote;

pub const DEFAULT_LANGUAGE: &str = "en";

/// Something to tell the user in passing.
pub struct Notice(pub String);

/// A sync in progress; the stage is unknown until the engine reports one.
pub struct Sync {
    pub stage: Option<(Stage, f32)>,
    cancel: Cancel,
}

pub struct Session {
    pub editor: Editor,
    pub player: Player,
    pub song: Option<Arc<Song>>,
    /// The song behind the audio when it came from a link; its title and artists fill empty song info.
    track: Option<Track>,
    /// The TTML file the lyrics are saved to.
    pub file: Option<PathBuf>,
    pub sync: Option<Sync>,
}

impl EventEmitter<Notice> for Session {}

impl Session {
    pub fn new(volume: f32, cx: &mut Context<Self>) -> Self {
        let (player, mut events) = Player::new(volume);
        cx.spawn(async move |this, cx| {
            while let Some(event) = events.next().await {
                this.update(cx, |_, cx| {
                    if let PlayerEvent::Failed(message) = event {
                        cx.emit(Notice(format!("Couldn't play the song: {message}")));
                    }
                    cx.notify();
                })?;
            }
            anyhow::Ok(())
        })
        .detach();
        Session { editor: Editor::new(new_doc(DEFAULT_LANGUAGE, Vec::new())), player, song: None, track: None, file: None, sync: None }
    }

    pub fn doc(&self) -> &Arc<LyricsDoc> {
        self.editor.doc()
    }

    pub fn language(&self) -> String {
        let language = &self.doc().language;
        if language.is_empty() { DEFAULT_LANGUAGE.into() } else { language.clone() }
    }

    pub fn has_lyrics(&self) -> bool {
        all_lines(self.doc()).iter().any(|l| !is_empty_line(l))
    }

    pub fn duration(&self) -> f64 {
        self.song.as_ref().map_or(0.0, |s| s.duration)
    }

    pub fn file_name(&self) -> String {
        self.file.as_deref().map_or("Untitled.ttml".into(), soloveyko_core::batch::base_name)
    }

    pub fn edit(&mut self, cx: &mut Context<Self>, change: impl FnOnce(&mut Editor)) {
        change(&mut self.editor);
        cx.notify();
    }

    /// Replaces the lyrics. `file` is the TTML file they came from, if any.
    pub fn open_doc(&mut self, mut doc: LyricsDoc, file: Option<PathBuf>, cx: &mut Context<Self>) {
        if doc.language.is_empty() {
            doc.language = self.language();
        }
        if let Some(info) = self.track.as_ref().and_then(|t| with_track_info(&doc.info, t)) {
            doc.info = info;
        }
        self.editor = Editor::new(doc);
        self.file = file;
        cx.notify();
    }

    /// Replaces the audio. A song downloaded from a link is deleted once another takes its place.
    pub fn open_song(&mut self, song: Song, track: Option<Track>, cx: &mut Context<Self>) {
        self.player.load(song.pcm.clone());
        let previous = self.song.replace(Arc::new(song));
        if let Some(previous) = previous.filter(|p| self.song.as_ref().is_some_and(|s| s.path != p.path)) {
            remote::release(&previous.path);
        }
        if let Some(info) = track.as_ref().and_then(|t| with_track_info(&self.doc().info, t)) {
            if !self.editor.is_dirty() && !self.has_lyrics() {
                // A blank, untouched document takes the info without becoming an unsaved change.
                self.editor = Editor::new(LyricsDoc { info, ..LyricsDoc::clone(self.doc()) });
            } else {
                let (songwriters, agents) = (self.doc().songwriters.clone(), self.doc().agents.clone());
                self.editor.set_song_info(info, songwriters, agents);
            }
        }
        self.track = track;
        cx.notify();
    }

    pub fn toggle_play(&mut self, cx: &mut Context<Self>) {
        self.player.toggle();
        cx.notify();
    }

    pub fn seek(&mut self, time: f64, cx: &mut Context<Self>) {
        self.player.seek(time);
        cx.notify();
    }

    /// Selects a word and moves playback to it.
    pub fn go_to_word(&mut self, word: WordRef, begin: Option<f64>, cx: &mut Context<Self>) {
        self.editor.select(word);
        if let Some(begin) = begin {
            self.player.seek(begin);
        }
        cx.notify();
    }

    pub fn toggle_tap(&mut self, cx: &mut Context<Self>) {
        if self.editor.tap().is_some() {
            self.editor.tap_stop(self.player.time());
        } else if self.song.is_some() {
            self.editor.tap_start(self.editor.selection.word.clone());
            self.player.play();
        }
        cx.notify();
    }

    /// Aligns the given lines, or every line, to the audio.
    pub fn start_sync(&mut self, lines: Option<Vec<String>>, aligner: String, separator: Option<String>, cx: &mut Context<Self>) {
        let Some(song) = self.song.clone().filter(|_| self.sync.is_none()) else { return };
        let doc = self.doc().clone();
        let job = AlignJob {
            audio: song.path.clone(),
            aligner,
            separator,
            range: lines.as_ref().map(|ids| realign_range(&doc, ids, song.duration)),
            lines: align_lines_input(&doc, lines.as_deref()),
        };
        let cancel = Cancel::default();
        self.sync = Some(Sync { stage: None, cancel: cancel.clone() });
        cx.notify();

        let (sender, mut progress) = backend::progress();
        cx.spawn(async move |this, cx| {
            while let Some(stage) = progress.next().await {
                this.update(cx, |this, cx| {
                    if let Some(sync) = &mut this.sync {
                        sync.stage = Some(stage);
                    }
                    cx.notify();
                })?;
            }
            anyhow::Ok(())
        })
        .detach();
        let aligned = blocking({
            let cancel = cancel.clone();
            move || {
                backend::align(job, &cancel, &mut |stage, p| {
                    sender.unbounded_send((stage, p)).ok();
                })
            }
        });
        cx.spawn(async move |this, cx| {
            let aligned = aligned.await;
            this.update(cx, |this, cx| {
                this.sync = None;
                match aligned {
                    _ if cancel.is_cancelled() => {}
                    Ok(aligned) => {
                        aligned.notices.into_iter().for_each(|n| cx.emit(Notice(n)));
                        this.editor.apply_aligned(&aligned.lines);
                    }
                    Err(e) => cx.emit(Notice(format!("Alignment failed: {e:#}"))),
                }
                cx.notify();
            })
        })
        .detach();
    }

    pub fn cancel_sync(&self) {
        if let Some(sync) = &self.sync {
            sync.cancel.cancel();
        }
    }
}
