//! The model catalogue as the user sees it: what fits this machine, what is installed, what is chosen.

use std::collections::HashMap;
use std::time::Duration;

use anyhow::Result;
use gpui_kit::{App, Context, EventEmitter, Task};
use soloveyko_core::models::{self, Kind, Model, Role};
use soloveyko_core::system::{self, Fit, SystemInfo};
use soloveyko_core::transcribe::Language;
use soloveyko_core::{hub, llama, update};

use crate::backend::{self, Cancel, blocking};
use crate::prefs::{self, Separator};
use crate::session::Notice;

pub struct Entry {
    pub model: &'static Model,
    pub fit: Fit,
    pub fit_reason: String,
    pub installed: bool,
    /// Bytes still to download.
    pub missing: u64,
    /// Why a model that is partly here can't run yet.
    pub incomplete: Option<String>,
    /// Only the program that runs it is missing, which is small next to a model.
    pub lacks_program: bool,
    /// Something of it is on the disk.
    pub begun: bool,
}

impl Entry {
    /// What to say when only the program that runs it is missing.
    pub fn program_notice(&self) -> Option<String> {
        self.incomplete.clone().filter(|_| self.lacks_program)
    }
}

/// Keeps the app from looking for new versions of models by itself, whatever the settings say.
const NO_UPDATES_ENV: &str = "SOLOVEYKO_NO_MODEL_UPDATES";
const UPDATE_DELAY: Duration = Duration::from_secs(10);
const UPDATE_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);

/// A newer version of an installed model.
pub struct Update {
    from: &'static Model,
    pub to: &'static Model,
}

/// Said once a model was updated.
pub struct Updated(pub String);

pub struct Download {
    /// It replaces an older version, which works until then.
    pub updates: bool,
    pub downloaded: u64,
    pub total: u64,
    cancel: Cancel,
}

pub struct Models {
    /// None until the hardware has been looked up.
    pub system: Option<&'static SystemInfo>,
    pub entries: Vec<Entry>,
    pub downloads: HashMap<&'static str, Download>,
    /// Newer versions of installed models, by id.
    pub updates: HashMap<&'static str, Update>,
    /// Looking for updates right now.
    pub checking: bool,
}

impl EventEmitter<Notice> for Models {}
impl EventEmitter<Updated> for Models {}

fn entries(system: &SystemInfo) -> Vec<Entry> {
    let entry = |(model, fit, fit_reason): (&'static Model, _, _)| {
        let (why, missing) = (model.missing(), model.missing_bytes());
        Entry {
            model,
            fit,
            fit_reason,
            installed: why.is_none(),
            missing,
            lacks_program: model.role == Role::Transcriber && why.is_some() && missing == llama::missing_bytes(),
            begun: model.begun(),
            incomplete: why.filter(|_| missing < model.download_bytes()),
        }
    };
    system::fits(system).into_iter().map(entry).collect()
}

/// The chosen model of a role if the catalogue still has it, else the one that suits this machine.
fn pick<'a>(entries: &'a [Entry], role: Role, chosen: Option<&str>) -> Option<&'a Entry> {
    let of_role = || entries.iter().filter(|e| e.model.role == role);
    let chosen = chosen.and_then(|id| of_role().find(|e| e.model.id == id));
    chosen.or_else(|| of_role().find(|e| e.fit == Fit::Recommended)).or_else(|| of_role().next())
}

/// The chosen aligner if the catalogue still has it, else the one to start with on this machine.
fn aligner<'a>(entries: &'a [Entry], chosen: Option<&str>, also: &[String], system: &SystemInfo) -> Option<&'a Entry> {
    let aligners = || entries.iter().filter(|e| e.model.role == Role::Aligner);
    let mut installed: Vec<_> = aligners().filter(|e| e.installed).map(|e| e.model.id).collect();
    // One asked for a second opinion gives it to another one, as long as there is another one.
    let first = |id: &&str| !also.iter().any(|a| a == id);
    if installed.iter().any(first) {
        installed.retain(first);
    }
    let chosen = chosen.filter(|id| aligners().any(|e| e.model.id == *id));
    pick(entries, Role::Aligner, chosen.or_else(|| system.default_aligner(&installed)))
}

/// The `main` model, then the installed ones of its role among `also`.
fn asked<'a>(entries: &'a [Entry], main: &'a Entry, also: &[String]) -> Vec<&'a Entry> {
    let others = entries.iter().filter(|e| e.model.role == main.model.role && e.model.id != main.model.id && e.installed && also.iter().any(|id| id == e.model.id));
    std::iter::once(main).chain(others).collect()
}

/// Whether it can write down songs in `language`, or in any language it hears when there is none.
fn writes(entry: &Entry, language: Option<Language>) -> bool {
    matches!(entry.model.kind, Kind::Transcriber(dialect) if language.is_none_or(|l| dialect.knows(l)))
}

/// The transcriber for `language`: the chosen one if it knows it, else an installed one that does, or nearly is,
/// else the one most worth downloading.
fn writer<'a>(entries: &'a [Entry], chosen: Option<&str>, language: Option<Language>) -> Option<&'a Entry> {
    let preferred = pick(entries, Role::Transcriber, chosen).map(|e| e.model.id);
    entries.iter().filter(|e| writes(e, language)).min_by_key(|e| (!e.installed, !e.lacks_program, Some(e.model.id) != preferred, e.fit as u8))
}

/// The separator to use when none is chosen: an installed one if there is any, and the recommended one first.
fn isolator(entries: &[Entry]) -> Option<&Entry> {
    entries.iter().filter(|e| e.model.role == Role::Separator).min_by_key(|e| (!e.installed, e.fit as u8))
}

impl Models {
    pub fn new(cx: &mut Context<Self>) -> Self {
        cx.spawn(async move |this, cx| {
            let found = blocking(|| {
                update::finish();
                let system = backend::system_info();
                Ok((system, entries(system)))
            })
            .await;
            this.update(cx, |this, cx| {
                match found {
                    Ok((system, entries)) => {
                        this.system = Some(system);
                        this.entries = entries;
                    }
                    Err(e) => cx.emit(Notice(format!("Couldn't check this computer's hardware: {e:#}"))),
                }
                cx.notify();
            })?;
            if std::env::var_os(NO_UPDATES_ENV).is_some_and(|v| !v.is_empty()) {
                return anyhow::Ok(());
            }
            let mut wait = UPDATE_DELAY;
            loop {
                cx.background_executor().timer(wait).await;
                wait = UPDATE_INTERVAL;
                this.update(cx, |this, cx| {
                    if prefs::update_models(cx) {
                        this.look_for_updates(false, cx);
                    }
                })?;
            }
        })
        .detach();
        Models { system: None, entries: Vec::new(), downloads: HashMap::new(), updates: HashMap::new(), checking: false }
    }

    /// Asks where the installed models come from for newer versions. The user hears of the outcome only if they `asked`.
    pub fn look_for_updates(&mut self, asked: bool, cx: &mut Context<Self>) {
        if self.checking {
            return;
        }
        self.checking = true;
        cx.notify();
        let job = blocking(|| {
            let installed = models::all().into_iter().filter(|m| m.installed());
            Ok(installed.map(|m| (m.id, m.name, update::find(m))).collect::<Vec<_>>())
        });
        cx.spawn(async move |this, cx| {
            let found = job.await?;
            this.update(cx, |this, cx| {
                this.checking = false;
                this.updates.clear();
                // Some may have been deleted or updated meanwhile.
                this.refresh(cx);
                let mut failed = Vec::new();
                for (id, name, newest) in found {
                    match newest {
                        Ok(newest) => {
                            let held = this.entries.iter().find(|e| e.model.id == id && e.installed).map(|e| e.model);
                            this.updates.extend(held.zip(newest).map(|(from, to)| (id, Update { from, to })));
                        }
                        Err(e) => failed.push(format!("{name}: {e:#}")),
                    }
                }
                let automatic = prefs::update_models(cx);
                if !failed.is_empty() {
                    let message = format!("Couldn't look for updates. {}", failed.join(". "));
                    if asked { cx.emit(Notice(message)) } else { eprintln!("{message}") }
                } else if asked && this.updates.is_empty() {
                    cx.emit(Updated("Every model is up to date.".into()));
                }
                if automatic {
                    this.updates.values().map(|u| u.to).collect::<Vec<_>>().into_iter().for_each(|new| this.update_to(new, asked, cx));
                } else if asked && !this.updates.is_empty() {
                    let mut names: Vec<_> = this.updates.values().map(|u| u.from.name).collect();
                    names.sort();
                    cx.emit(Updated(format!("There is a newer version of {}. Its card has a button to get it.", names.join(", "))));
                }
                cx.notify();
            })
        })
        .detach();
    }

    /// Turns on or off that new versions come by themselves. Turning it on looks for some right away.
    pub fn update_automatically(&mut self, on: bool, cx: &mut Context<Self>) {
        prefs::set_update_models(on, cx);
        if on {
            self.look_for_updates(false, cx);
        }
        cx.notify();
    }

    pub fn aligner(&self, cx: &App) -> Option<&Entry> {
        let prefs = prefs::get(cx);
        aligner(&self.entries, prefs.aligner.as_deref(), &prefs.second_opinions, self.system?)
    }

    /// None when the user wants no vocal separation.
    pub fn separator(&self, cx: &App) -> Option<&Entry> {
        match &prefs::get(cx).separator {
            Separator::None => None,
            Separator::Recommended => pick(&self.entries, Role::Separator, None),
            Separator::Model(id) => pick(&self.entries, Role::Separator, Some(id)),
        }
    }

    /// The one that hears the voices alone when that can't be left out: the chosen one, else an installed one.
    pub fn isolator(&self, cx: &App) -> Option<&Entry> {
        self.separator(cx).or_else(|| isolator(&self.entries))
    }

    /// The one that tells voices apart.
    pub fn voice(&self) -> Option<&Entry> {
        pick(&self.entries, Role::Voice, None)
    }

    /// The one that writes lyrics down.
    pub fn transcriber(&self, cx: &App) -> Option<&Entry> {
        pick(&self.entries, Role::Transcriber, prefs::get(cx).transcriber.as_deref())
    }

    /// The chosen aligner and those asked for a second opinion.
    pub fn aligners(&self, cx: &App) -> Vec<String> {
        let ids = |main| asked(&self.entries, main, &prefs::get(cx).second_opinions).into_iter().map(|e| e.model.id.to_string()).collect();
        self.aligner(cx).map(ids).unwrap_or_default()
    }

    /// The one that writes down songs in `language`, which may have to be downloaded first.
    pub fn writer(&self, language: Option<Language>, cx: &App) -> Option<&Entry> {
        writer(&self.entries, prefs::get(cx).transcriber.as_deref(), language)
    }

    /// The transcribers that check lyrics in `language`. The first may have to be downloaded.
    pub fn checkers(&self, language: Option<Language>, cx: &App) -> Vec<&Entry> {
        let Some(main) = self.writer(language, cx) else { return Vec::new() };
        asked(&self.entries, main, &prefs::get(cx).second_opinions).into_iter().filter(|e| writes(e, language)).collect()
    }

    /// Whether a model gives a second opinion while another one is chosen.
    pub fn also_asked(&self, id: &str, cx: &App) -> bool {
        prefs::get(cx).second_opinions.iter().any(|other| other == id)
    }

    pub fn ask_too(&mut self, id: &str, on: bool, cx: &mut Context<Self>) {
        prefs::update(cx, |prefs| {
            prefs.second_opinions.retain(|other| other != id);
            if on {
                prefs.second_opinions.push(id.into());
            }
        });
        cx.notify();
    }

    /// `None` as the model means no vocal separation, and only makes sense for separators.
    pub fn choose(&mut self, role: Role, model: Option<&'static Model>, cx: &mut Context<Self>) {
        // Both choices are written down together, so a later catalogue doesn't change the one left alone.
        let aligner = self.aligner(cx).map(|e| e.model.id.to_string());
        let separator = self.separator(cx).map_or(Separator::None, |e| Separator::Model(e.model.id.into()));
        prefs::update(cx, |prefs| {
            (prefs.aligner, prefs.separator) = (aligner, separator);
            match (role, model) {
                (Role::Aligner, Some(m)) => prefs.aligner = Some(m.id.into()),
                (Role::Aligner, None) => {}
                (Role::Separator, Some(m)) => prefs.separator = Separator::Model(m.id.into()),
                (Role::Separator, None) => prefs.separator = Separator::None,
                (Role::Transcriber, Some(m)) => prefs.transcriber = Some(m.id.into()),
                (Role::Transcriber, None) | (Role::Voice, _) => {}
            }
        });
        cx.notify();
    }

    /// Why a sync can't start with the chosen models, or None. Songs with `own_vocals` need no separator.
    pub fn blocker(&self, own_vocals: bool, cx: &App) -> Option<String> {
        if self.system.is_none() {
            return Some("Checking which models are installed…".into());
        }
        if !self.aligner(cx).is_some_and(|e| e.installed) {
            return Some("Download an aligner model first".into());
        }
        let missing = self.separator(cx).filter(|e| !e.installed && !own_vocals)?;
        Some(format!("Download {} or choose no separation", missing.model.name))
    }

    pub fn label(&self, own_vocals: bool, cx: &App) -> String {
        let others = self.aligners(cx).len().saturating_sub(1);
        let aligner = self.aligner(cx).map_or("No aligner", |e| e.model.name);
        let aligner = if others > 0 { format!("{aligner} and {others} more") } else { aligner.to_string() };
        if own_vocals {
            return format!("{aligner} + your vocals");
        }
        self.separator(cx).map_or(aligner.clone(), |s| format!("{aligner} + {}", s.model.name))
    }

    /// Looks at the disk again, since another window or an agent may have added or removed models.
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        if let Some(system) = self.system {
            self.entries = entries(system);
            let entries = &self.entries;
            self.updates.retain(|_, update| entries.iter().any(|e| e.installed && std::ptr::eq(e.model, update.from)));
        }
        cx.notify();
    }

    /// Adds the model at `source` to the list and starts downloading it. Only cancelling the task before it
    /// is found keeps it off the list.
    pub fn add(&mut self, source: String, cx: &mut Context<Self>) -> Task<Result<&'static Model>> {
        cx.spawn(async move |this, cx| {
            let found = blocking(move || hub::inspect(&source)).await?;
            let model = found.save()?;
            this.update(cx, |this, cx| {
                this.refresh(cx);
                this.download(model, cx);
            })?;
            Ok(model)
        })
    }

    pub fn download(&mut self, model: &'static Model, cx: &mut Context<Self>) {
        self.fetch(model, false, true, cx);
    }

    /// Downloads a version from [`Self::updates`] and puts it in place of the installed one. Nobody is bothered with
    /// the failure of an update they didn't ask for, since the old version goes on working.
    pub fn update_to(&mut self, new: &'static Model, asked: bool, cx: &mut Context<Self>) {
        self.fetch(new, true, asked, cx);
    }

    fn fetch(&mut self, model: &'static Model, updates: bool, asked: bool, cx: &mut Context<Self>) {
        if self.downloads.contains_key(model.id) {
            return;
        }
        let cancel = Cancel::default();
        self.downloads.insert(model.id, Download { updates, downloaded: 0, total: if updates { update::bytes(model) } else { model.missing_bytes() }, cancel: cancel.clone() });
        cx.notify();
        let (sender, mut progress) = backend::progress();
        let job = blocking({
            let cancel = cancel.clone();
            move || {
                let mut report = |downloaded, total| {
                    sender.unbounded_send((downloaded, total)).ok();
                };
                if updates { update::install(model, cancel.flag(), &mut report) } else { update::latest(model).download(cancel.flag(), &mut report) }
            }
        });
        cx.spawn(async move |this, cx| {
            while let Some((downloaded, total)) = progress.next().await {
                this.update(cx, |this, cx| {
                    if let Some(download) = this.downloads.get_mut(model.id) {
                        (download.downloaded, download.total) = (downloaded, total);
                    }
                    cx.notify();
                })?;
                // Chunks arrive far faster than anyone can read the numbers.
                cx.background_executor().timer(Duration::from_millis(150)).await;
            }
            anyhow::Ok(())
        })
        .detach();
        cx.spawn(async move |this, cx| {
            let result = job.await;
            this.update(cx, |this, cx| {
                this.downloads.remove(model.id);
                match result {
                    Ok(()) if updates => {
                        this.updates.remove(model.id);
                        cx.emit(Updated(format!("{} is up to date now. New syncs use it.", model.name)));
                    }
                    Err(e) if !asked => eprintln!("couldn't update {}: {e:#}", model.name),
                    Err(e) if !cancel.is_cancelled() => cx.emit(Notice(format!("{} failed: {e:#}", if updates { "Update" } else { "Download" }))),
                    _ => {}
                }
                this.refresh(cx);
            })
        })
        .detach();
    }

    pub fn cancel_download(&self, id: &str) {
        if let Some(download) = self.downloads.get(id) {
            download.cancel.cancel();
        }
    }

    pub fn delete(&mut self, model: &'static Model, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let result = blocking(move || model.delete()).await;
            this.update(cx, |this, cx| {
                this.updates.remove(model.id);
                if let Err(e) = result {
                    cx.emit(Notice(format!("Could not delete: {e:#}")));
                }
                this.refresh(cx);
            })
        })
        .detach();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &str, fit: Fit, installed: bool) -> Entry {
        Entry { model: models::get(id).unwrap(), fit, fit_reason: String::new(), installed, missing: 0, incomplete: None, lacks_program: false, begun: installed }
    }

    #[test]
    fn second_opinions_come_once_from_installed_models_of_the_same_role() {
        let entries = [
            entry("omni-300m", Fit::Good, true),
            entry("omni-1b", Fit::Recommended, true),
            entry("omni-3b", Fit::Good, false),
            entry("music-lyrics", Fit::Good, true),
            entry("qwen3-asr", Fit::Good, true),
        ];
        let also = ["music-lyrics", "omni-3b", "qwen3-asr", "gone", "omni-1b", "omni-300m"].map(String::from);
        let ids = |main: usize, also: &[String]| asked(&entries, &entries[main], also).iter().map(|e| e.model.id).collect::<Vec<_>>();
        assert_eq!(ids(1, &also), ["omni-1b", "omni-300m", "music-lyrics"]);
        assert_eq!(ids(3, &also), ["music-lyrics", "omni-300m", "omni-1b"]);
        assert_eq!(ids(1, &[]), ["omni-1b"]);
    }

    #[test]
    fn voices_are_heard_alone_with_what_is_there() {
        let id = |recommended, other| {
            let entries = [entry("omni-1b", Fit::Recommended, true), entry("bs-roformer", Fit::Good, other), entry("mdx-voc-ft", Fit::Recommended, recommended)];
            isolator(&entries).map(|e| (e.model.id, e.installed)).unwrap()
        };
        assert_eq!(id(true, true), ("mdx-voc-ft", true));
        assert_eq!(id(false, true), ("bs-roformer", true));
        assert_eq!(id(false, false), ("mdx-voc-ft", false));
    }

    #[test]
    fn lyrics_are_written_by_a_model_that_knows_the_language() {
        let id = |cohere, qwen, chosen, language: &str| {
            let entries = [entry("omni-1b", Fit::Recommended, true), entry("cohere-transcribe", Fit::Recommended, cohere), entry("qwen3-asr", Fit::Good, qwen)];
            writer(&entries, chosen, Language::find(language)).map(|e| (e.model.id, e.installed)).unwrap()
        };
        assert_eq!(id(true, true, None, "en"), ("cohere-transcribe", true));
        assert_eq!(id(true, true, Some("qwen3-asr"), "en"), ("qwen3-asr", true));
        assert_eq!(id(true, true, Some("qwen3-asr"), "not chosen"), ("qwen3-asr", true));
        assert_eq!(id(true, true, Some("cohere-transcribe"), "tr"), ("qwen3-asr", true), "the chosen one doesn't know it");
        assert_eq!(id(false, true, Some("cohere-transcribe"), "en"), ("qwen3-asr", true), "the chosen one isn't downloaded");
        assert_eq!(id(false, false, None, "en"), ("cohere-transcribe", false));
        assert_eq!(id(true, false, None, "tr"), ("qwen3-asr", false));
    }

    #[test]
    fn a_transcriber_that_only_lacks_its_program_comes_before_a_whole_download() {
        let id = |cohere, chosen| {
            let nearly = Entry { lacks_program: true, ..entry("qwen3-asr", Fit::Good, false) };
            writer(&[entry("cohere-transcribe", Fit::Recommended, cohere), nearly], chosen, Language::find("en")).map(|e| e.model.id)
        };
        assert_eq!(id(false, None), Some("qwen3-asr"));
        assert_eq!(id(false, Some("cohere-transcribe")), Some("qwen3-asr"));
        assert_eq!(id(true, None), Some("cohere-transcribe"));
    }

    #[test]
    fn a_chosen_model_wins_and_a_missing_one_falls_back_to_the_recommended() {
        let aligners: Vec<_> = models::CATALOG.iter().filter(|m| m.role == Role::Aligner).map(|m| m.id).collect();
        let entries = [entry(aligners[0], Fit::Good, false), entry(aligners[1], Fit::Recommended, false)];
        let id = |chosen| pick(&entries, Role::Aligner, chosen).map(|e| e.model.id);
        assert_eq!(id(Some(aligners[0])), Some(aligners[0]));
        assert_eq!(id(Some("gone")), Some(aligners[1]));
        assert_eq!(id(None), Some(aligners[1]));
        assert_eq!(pick(&entries, Role::Separator, None).map(|e| e.model.id), None);
    }

    #[test]
    fn without_a_choice_a_downloaded_aligner_is_used_until_the_recommended_one_is_there() {
        let system = SystemInfo { cpu_threads: 32, ram_mb: 64_000, ..system::detect() };
        let with = |solovey, omni, chosen, also: &[String]| {
            let entries = [entry("omni-300m", Fit::Good, omni), entry("omni-1b", Fit::Good, omni), entry("solovey", Fit::Recommended, solovey), entry("solovey-1", Fit::Good, false)];
            aligner(&entries, chosen, also, &system).map(|e| e.model.id).unwrap()
        };
        let id = |solovey, omni, chosen| with(solovey, omni, chosen, &[]);
        assert_eq!(id(false, false, None), "solovey");
        assert_eq!(id(false, true, None), "omni-1b", "what worked before an update of the app still does");
        assert_eq!(id(true, true, None), "solovey");
        assert_eq!(id(true, true, Some("solovey-1")), "solovey-1");
        assert_eq!(id(true, true, Some("gone")), "solovey");
        let also = ["solovey".to_string()];
        assert_eq!([with(true, true, None, &also), with(true, false, None, &also)], ["omni-1b", "solovey"], "it keeps giving a second opinion");
    }
}
