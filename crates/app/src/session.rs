//! The song being worked on: its lyrics, audio, playback and any sync in progress.

use std::path::PathBuf;
use std::sync::Arc;

use futures::StreamExt as _;
use anyhow::Result;
use gpui_kit::{Context, EventEmitter};
use soloveyko_core::lyrics::ops::{SINGERS, align_lines_input, all_lines, find_line, is_empty_line, new_doc, realign_range};
use soloveyko_core::lyrics::plain::line_to_text;
use soloveyko_core::lyrics::{LyricsDoc, WordRef};
use soloveyko_core::pipeline::{Request, Stage, Stems};
use soloveyko_core::remote::Track;
use soloveyko_core::transcribe::Language;
use soloveyko_core::words::Correction;

use crate::backend::{self, AlignJob, Cancel, Song, Sound, VoiceSource, blocking};
use crate::corrections::Corrections;
use crate::editor::{Editor, word_counts};
use crate::format::plural;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Job {
    Sync,
    /// Opening the vocals, which may have to be separated first.
    Listen,
    Write,
    Check,
    /// Telling which singer sings each line.
    Label,
}

/// A job in progress; the stage is unknown until the engine reports one.
pub struct Sync {
    pub job: Job,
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
    corrections: Option<Corrections>,
    /// A line is being typed in, and what was typed isn't in the lyrics yet.
    pub typing: bool,
}

impl EventEmitter<Notice> for Session {}

/// What came of telling the singers apart. `skipped` lines were changed meanwhile.
fn labelled(labels: &[(String, usize)], skipped: usize) -> String {
    let second = labels.iter().filter(|(_, singer)| *singer == 1).count();
    let [one, two] = SINGERS;
    let mut told = match second {
        0 => "Every line sounds like the same singer.".into(),
        _ => format!("{one} sings {} and {two} {second}. Look them over: some come out wrong, mostly short ones.", plural(labels.len() - second, "line")),
    };
    if skipped > 0 {
        told += &format!(" {} changed meanwhile and kept the singer.", plural(skipped, "line"));
    }
    told
}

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
        Session { editor: Editor::new(new_doc(DEFAULT_LANGUAGE, Vec::new())), player, song: None, stems: Stems::default(), part: Mix::Song, voices: Vec::new(), track: None, file: None, sync: None, corrections: None, typing: false }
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
        self.corrections = None;
        self.file = file;
        cx.notify();
    }

    /// Replaces the audio. A song downloaded from a link is deleted once another takes its place.
    pub fn open_song(&mut self, song: Song, track: Option<Track>, cx: &mut Context<Self>) {
        self.player.load(song.sound.pcm.clone());
        (self.stems, self.part) = (Stems::default(), Mix::Song);
        self.voices.clear();
        self.corrections = None;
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
        self.start_job(Job::Listen, "Couldn't open the vocals", load, cx, move |this, (sound, notices), cx| {
            notices.into_iter().for_each(|n| cx.emit(Notice(n)));
            if this.plays(&wanted) {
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
    pub fn start_sync(&mut self, lines: Option<Vec<String>>, aligners: Vec<String>, separator: Option<String>, cx: &mut Context<Self>) {
        let Some(song) = self.song.clone() else { return };
        let doc = self.doc().clone();
        let job = AlignJob {
            audio: song.path.clone(),
            aligners,
            separator,
            stems: self.stems.clone(),
            range: lines.as_ref().map(|ids| realign_range(&doc, ids, song.duration)),
            lines: align_lines_input(&doc, lines.as_deref()),
        };
        let align = move |cancel: &Cancel, progress: &mut dyn FnMut(Stage, f32)| backend::align(job, cancel, progress);
        self.start_job(Job::Sync, "Alignment failed", align, cx, |this, aligned, cx| {
            aligned.notices.into_iter().for_each(|n| cx.emit(Notice(n)));
            this.editor.apply_aligned(&aligned.lines);
        });
    }

    /// Writes the lyrics from the song. They take the place of the ones there are, in one step to undo.
    pub fn start_writing(&mut self, transcriber: String, language: Option<Language>, aligners: Vec<String>, separator: Option<String>, cx: &mut Context<Self>) {
        let Some(song) = self.song.clone() else { return };
        let doc = self.doc().clone();
        let request = Request { audio: song.path.clone(), aligners, separator, stems: self.stems.clone() };
        let write = move |cancel: &Cancel, progress: &mut dyn FnMut(Stage, f32)| backend::write_lyrics(&request, &transcriber, language, cancel, progress);
        self.start_job(Job::Write, "Couldn't write the lyrics", write, cx, move |this, (written, notices), cx| {
            notices.into_iter().for_each(|n| cx.emit(Notice(n)));
            if !this.plays(&song) || this.typing || !this.editor.replace_lyrics(written, &doc) {
                return cx.emit(Notice("The song or its lyrics changed while new ones were written, so the new ones were dropped.".into()));
            }
            this.corrections = None;
        });
    }

    /// Looks for mistakes in the lyrics, which then wait in [`Session::corrections`]. Those of an earlier check stay
    /// until then.
    pub fn start_check(&mut self, transcribers: Vec<String>, language: Option<Language>, aligners: Vec<String>, separator: Option<String>, cx: &mut Context<Self>) {
        let Some(song) = self.song.clone() else { return };
        let checked = self.doc().clone();
        let request = Request { audio: song.path.clone(), aligners, separator, stems: self.stems.clone() };
        let check = {
            let doc = checked.clone();
            move |cancel: &Cancel, progress: &mut dyn FnMut(Stage, f32)| backend::check_lyrics(&request, &transcribers, language, &doc, cancel, progress)
        };
        self.start_job(Job::Check, "Couldn't check the lyrics", check, cx, move |this, (found, notices), cx| {
            notices.into_iter().for_each(|n| cx.emit(Notice(n)));
            if !this.plays(&song) {
                return cx.emit(Notice("The song changed during the check, so its suggestions were dropped.".into()));
            }
            if found.is_empty() {
                this.corrections = None;
                return cx.emit(Notice("The check found nothing to correct.".into()));
            }
            let Some(corrections) = Corrections::new(found, &checked, this.doc()) else {
                return cx.emit(Notice("The lyrics changed during the check, so its suggestions were dropped.".into()));
            };
            this.editor.forget_accepted();
            this.corrections = Some(corrections);
        });
    }

    /// Marks which of two singers sings each line, in one step to undo.
    pub fn start_labelling(&mut self, separator: Option<String>, cx: &mut Context<Self>) {
        let Some(song) = self.song.clone() else { return };
        let heard = self.doc().clone();
        let request = Request { audio: song.path.clone(), aligners: Vec::new(), separator, stems: self.stems.clone() };
        let label = {
            let doc = heard.clone();
            move |cancel: &Cancel, progress: &mut dyn FnMut(Stage, f32)| backend::label_singers(&request, &doc, cancel, progress)
        };
        self.start_job(Job::Label, "Couldn't tell the singers apart", label, cx, move |this, (mut labels, notices), cx| {
            notices.into_iter().for_each(|n| cx.emit(Notice(n)));
            // Other lyrics have lines by the same ids, and a singer picked meanwhile stays.
            let line = |doc: &LyricsDoc, id: &str| find_line(doc, id).map(|l| (line_to_text(l), l.agent.clone()));
            let all = labels.len();
            labels.retain(|(id, _)| line(&heard, id) == line(this.doc(), id));
            if !this.plays(&song) || labels.is_empty() {
                return cx.emit(Notice("The song or its lyrics changed meanwhile, so the singers weren't marked.".into()));
            }
            this.editor.label_singers(&labels);
            cx.emit(Notice(labelled(&labels, all - labels.len())));
        });
    }

    fn plays(&self, song: &Arc<Song>) -> bool {
        self.song.as_ref().is_some_and(|s| Arc::ptr_eq(s, song))
    }

    /// What a check found and is still to be accepted or dismissed, each with its number.
    pub fn corrections(&self) -> Vec<(usize, Correction)> {
        self.corrections.as_ref().map(|c| c.open(&self.editor)).unwrap_or_default()
    }

    pub fn accept(&mut self, which: &[usize], cx: &mut Context<Self>) {
        let Some(corrections) = &mut self.corrections else { return };
        let (was_timed, was_all) = word_counts(self.editor.doc());
        self.editor.correct(&corrections.edits(which, &self.editor));
        let (timed, all) = word_counts(self.editor.doc());
        if timed > 0 && all - timed > was_all - was_timed && !corrections.told {
            corrections.told = true;
            cx.emit(Notice("New words have no times yet. Sync again, or select their lines and re-align them.".into()));
        }
        cx.notify();
    }

    pub fn dismiss(&mut self, which: &[usize], cx: &mut Context<Self>) {
        if let Some(corrections) = &mut self.corrections {
            corrections.dismiss(which);
        }
        cx.notify();
    }

    /// Runs `work` on its own thread, showing its progress, then `done` unless it was cancelled. One job runs at a time.
    fn start_job<T: Send + 'static>(
        &mut self,
        job: Job,
        failure: &'static str,
        work: impl FnOnce(&Cancel, &mut dyn FnMut(Stage, f32)) -> Result<T> + Send + 'static,
        cx: &mut Context<Self>,
        done: impl FnOnce(&mut Self, T, &mut Context<Self>) + 'static,
    ) {
        if self.sync.is_some() {
            return;
        }
        let cancel = Cancel::default();
        self.sync = Some(Sync { job, stage: None, cancel: cancel.clone() });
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn who_sings_how_much_is_told() {
        let labels = |singers: &[usize]| singers.iter().map(|s| (String::new(), *s)).collect::<Vec<_>>();
        assert!(labelled(&labels(&[0, 1, 1]), 0).starts_with("v1 sings 1 line and v2 2."));
        assert!(labelled(&labels(&[0, 0]), 0).ends_with("same singer."));
        assert!(labelled(&labels(&[0, 1]), 2).ends_with(" 2 lines changed meanwhile and kept the singer."));
    }
}
