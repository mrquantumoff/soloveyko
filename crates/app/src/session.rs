//! The song being worked on: its lyrics, audio, playback and any sync in progress.

use std::path::PathBuf;
use std::sync::Arc;

use futures::StreamExt as _;
use anyhow::Result;
use gpui_kit::{Context, EventEmitter};
use soloveyko_core::lyrics::ops::{align_lines_input, all_lines, is_empty_line, new_doc, realign_range};
use soloveyko_core::lyrics::{LyricsDoc, WordRef};
use soloveyko_core::pipeline::{Stage, Stems};
use soloveyko_core::remote::Track;

use crate::backend::{self, AlignJob, Cancel, Song, Sound, VoiceSource, blocking};
use crate::editor::Editor;
use crate::links::with_track_info;
use crate::player::{Player, PlayerEvent};
use crate::remote;

pub const DEFAULT_LANGUAGE: &str = "en";

/// Something to tell the user in passing.
pub struct Notice(pub String);

/// What is played and drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mix {
    Song,
    Vocals,
    Adlibs,
}

/// A sync, or a separation of the vocals, in progress; the stage is unknown until the engine reports one.
pub struct Sync {
    pub stage: Option<(Stage, f32)>,
    cancel: Cancel,
}

pub struct Session {
    pub editor: Editor,
    pub player: Player,
    pub song: Option<Arc<Song>>,
    /// The song's own vocal and adlib tracks, when the user has them.
    pub stems: Stems,
    pub part: Mix,
    /// The voices listened to so far.
    voices: Vec<(VoiceSource, Arc<Sound>)>,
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
        Session { editor: Editor::new(new_doc(DEFAULT_LANGUAGE, Vec::new())), player, song: None, stems: Stems::default(), part: Mix::Song, voices: Vec::new(), track: None, file: None, sync: None }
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

    /// What is played and drawn.
    pub fn sound(&self) -> Option<Arc<Sound>> {
        self.voice(self.part, None).or_else(|| self.song.as_ref().map(|s| s.sound.clone()))
    }

    /// A part that is ready to play. Vocals separated with any model will do unless `separator` names one.
    pub fn voice(&self, part: Mix, separator: Option<&str>) -> Option<Arc<Sound>> {
        let stem = match part {
            Mix::Song => return None,
            Mix::Vocals => &self.stems.vocals,
            Mix::Adlibs => &self.stems.adlibs,
        };
        let is_it = |source: &VoiceSource| match (source, stem) {
            (VoiceSource::Stem(path), Some(stem)) => path == stem,
            (VoiceSource::Separated(by), None) => part == Mix::Vocals && separator.is_none_or(|s| s == by),
            _ => false,
        };
        self.voices.iter().rev().find(|(source, _)| is_it(source)).map(|(_, sound)| sound.clone())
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
        self.player.load(song.sound.pcm.clone());
        (self.stems, self.part) = (Stems::default(), Mix::Song);
        self.voices.clear();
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

    /// Sets or removes one of the song's own tracks of its voices.
    pub fn set_stem(&mut self, part: Mix, path: Option<PathBuf>, cx: &mut Context<Self>) {
        match part {
            Mix::Song => return,
            Mix::Vocals => self.stems.vocals = path,
            Mix::Adlibs => self.stems.adlibs = path,
        }
        if self.part == part {
            self.play_part(Mix::Song);
        }
        cx.notify();
    }

    fn play_part(&mut self, part: Mix) {
        self.part = part;
        if let Some(sound) = self.sound() {
            self.player.swap(sound.pcm.clone());
        }
    }

    /// Switches playback and the waveform to a part of the song. Vocals without a track of their own are
    /// separated from the song first.
    pub fn listen(&mut self, part: Mix, separator: Option<String>, cx: &mut Context<Self>) {
        if part == Mix::Song || self.voice(part, separator.as_deref()).is_some() {
            self.play_part(part);
            return cx.notify();
        }
        let stem = if part == Mix::Vocals { self.stems.vocals.clone() } else { self.stems.adlibs.clone() };
        let source = match (stem, separator) {
            (Some(path), _) => VoiceSource::Stem(path),
            (None, Some(separator)) if part == Mix::Vocals => VoiceSource::Separated(separator),
            _ => return,
        };
        let Some(song) = self.song.clone() else { return };
        let wanted = song.clone();
        let load = {
            let source = source.clone();
            move |cancel: &Cancel, progress: &mut dyn FnMut(Stage, f32)| backend::load_voice(&song, &source, cancel, progress)
        };
        self.start_job("Couldn't open the vocals", load, cx, move |this, (sound, notices), cx| {
            notices.into_iter().for_each(|n| cx.emit(Notice(n)));
            if this.song.as_ref().is_some_and(|s| Arc::ptr_eq(s, &wanted)) {
                this.voices.retain(|(of, _)| *of != source);
                this.voices.push((source, Arc::new(sound)));
                if this.voice(part, None).is_some() {
                    this.play_part(part);
                }
            }
        });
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
        let Some(song) = self.song.clone() else { return };
        let doc = self.doc().clone();
        let job = AlignJob {
            audio: song.path.clone(),
            aligner,
            separator,
            stems: self.stems.clone(),
            range: lines.as_ref().map(|ids| realign_range(&doc, ids, song.duration)),
            lines: align_lines_input(&doc, lines.as_deref()),
        };
        let align = move |cancel: &Cancel, progress: &mut dyn FnMut(Stage, f32)| backend::align(job, cancel, progress);
        self.start_job("Alignment failed", align, cx, |this, aligned, cx| {
            aligned.notices.into_iter().for_each(|n| cx.emit(Notice(n)));
            this.editor.apply_aligned(&aligned.lines);
        });
    }

    /// Runs `work` on its own thread, showing its progress, then `done` unless it was cancelled. One job runs at a time.
    fn start_job<T: Send + 'static>(
        &mut self,
        failure: &'static str,
        work: impl FnOnce(&Cancel, &mut dyn FnMut(Stage, f32)) -> Result<T> + Send + 'static,
        cx: &mut Context<Self>,
        done: impl FnOnce(&mut Self, T, &mut Context<Self>) + 'static,
    ) {
        if self.sync.is_some() {
            return;
        }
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
        let result = blocking({
            let cancel = cancel.clone();
            move || {
                work(&cancel, &mut |stage, p| {
                    sender.unbounded_send((stage, p)).ok();
                })
            }
        });
        cx.spawn(async move |this, cx| {
            let result = result.await;
            this.update(cx, |this, cx| {
                this.sync = None;
                match result {
                    _ if cancel.is_cancelled() => {}
                    Ok(result) => done(this, result, cx),
                    Err(e) => cx.emit(Notice(format!("{failure}: {e:#}"))),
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
