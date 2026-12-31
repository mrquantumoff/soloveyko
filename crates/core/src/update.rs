//! Newer versions of installed models. One is downloaded beside the old version, checked, and takes its place
//! between two runs, so the model works all the while.

use std::fs::{self, File, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};

use crate::aligner::Ctc;
use crate::custom::{self, Manifest};
use crate::hub;
use crate::models::{CATALOG, Kind, Model, models_dir};

/// Built-in models that get new versions without a new app, and the pages they come from. The other built-in ones
/// stay at the version that was tested with the app.
const FOLLOWED: [(&str, &str); 1] = [("solovey", "qqqnnnttt/Solovey")];

/// The newest version of an installed model, if it is another one than the installed. Asks the page it comes from.
pub fn find(model: &'static Model) -> Result<Option<&'static Model>> {
    if model.lacks_files() {
        return Ok(None);
    }
    let offered = match (CATALOG.iter().find(|m| m.id == model.id), model.source) {
        (Some(built_in), _) => match FOLLOWED.iter().find(|(id, _)| *id == model.id) {
            Some((_, page)) => hub::newest(model.id, page)?.map(|newest| follow(built_in, newest)).transpose()?,
            None => Some(built_in.into()),
        },
        (None, Some(page)) => hub::newest(model.id, page)?,
        (None, None) => None,
    };
    offered.map_or(Ok(None), |offered| newer(model, offered))
}

fn newer(model: &'static Model, offered: Manifest) -> Result<Option<&'static Model>> {
    Ok((!custom::identify(model)?.same_files(&offered)).then(|| custom::intern(offered)))
}

/// A version of a built-in model from its page. What the page doesn't say, the app knows.
fn follow(built_in: &Model, newest: Manifest) -> Result<Manifest> {
    let kind = match (built_in.kind, newest.kind) {
        (Kind::Aligner(known), Kind::Aligner(new)) if known.input == new.input => Kind::Aligner(Ctc { blank: new.blank, late: new.late, ..known }),
        _ => bail!("the newest {} needs a newer Soloveyko", built_in.name),
    };
    Ok(Manifest { name: newest.name, kind, files: newest.files, entry: newest.entry, ..built_in.into() })
}

/// What [`install`] has to download for `new`.
pub fn bytes(new: &Model) -> u64 {
    let held = Manifest::read(&new.dir()).map(|m| m.files).unwrap_or_default();
    Manifest::from(new).files.iter().filter(|f| !held.iter().any(|h| h.sha256.is_some() && h.same(f))).map(|f| f.size).sum()
}

/// Downloads `new`, a version from [`find`], and puts it in place of the installed one as soon as no model is
/// running. An interrupted download goes on where it stopped. `progress` gets the bytes done and [`bytes`].
pub fn install(new: &'static Model, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, u64)) -> Result<()> {
    let _turn = loop {
        ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        match Turn::take()? {
            Some(turn) => break turn,
            None => thread::sleep(Duration::from_millis(200)),
        }
    };
    let offered = Manifest::from(new);
    let held = Manifest::read(&new.dir());
    // Another window may have had the same idea.
    if held.as_ref().is_ok_and(|h| h.same_files(&offered)) && !new.lacks_files() {
        return Ok(());
    }
    let waiting = waiting(new.id);
    offered.save_in(&waiting)?;
    for file in held.iter().flat_map(|h| &h.files) {
        let (from, to) = (new.dir().join(&file.name), waiting.join(&file.name));
        if file.sha256.is_some() && offered.files.iter().any(|f| f.same(file)) && !to.exists() {
            fs::hard_link(&from, &to).or_else(|_| fs::copy(&from, &to).map(drop)).with_context(|| format!("copying {}", file.name))?;
        }
    }
    let missing: Vec<_> = new.missing_from(waiting.clone()).collect();
    let total = missing.iter().map(|f| f.size).sum();
    new.fetch(&missing, &waiting, &|| new.dir().exists(), cancel, &mut |n| progress(n, total))?;
    progress(total, total);
    while !put_in_place(new.id).with_context(|| format!("{} will be updated the next time Soloveyko starts", new.name))? {
        ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        thread::sleep(Duration::from_millis(200));
    }
    Ok(())
}

/// Puts finished updates in place that couldn't be before the app closed.
pub fn finish() {
    let Ok(dirs) = fs::read_dir(models_dir().join(FOLDER)) else { return };
    for id in dirs.flatten().filter(|d| d.path().is_dir()).filter_map(|d| d.file_name().into_string().ok()) {
        let id = id.strip_suffix(OLD).unwrap_or(&id);
        if let Err(e) = put_in_place(id) {
            eprintln!("couldn't update {id}: {e:#}");
        }
    }
}

/// Forgets an update of a model that is being deleted.
pub(crate) fn drop_waiting(id: &str) -> Result<()> {
    for dir in [waiting(id), old(id)] {
        if dir.exists() {
            fs::remove_dir_all(dir)?;
        }
    }
    Ok(())
}

const FOLDER: &str = ".updates";
/// No model's id has a dot.
const OLD: &str = ".old";

fn waiting(id: &str) -> PathBuf {
    models_dir().join(FOLDER).join(id)
}

/// Where the replaced version is while the new one moves in.
fn old(id: &str) -> PathBuf {
    models_dir().join(FOLDER).join(format!("{id}{OLD}"))
}

/// Swaps in the waiting version if all of it is there. False if some model is running, which would find its files
/// exchanged halfway.
fn put_in_place(id: &str) -> Result<bool> {
    let running = running();
    if *running > 0 {
        return Ok(false);
    }
    let file = lock_file(RUNS)?;
    if matches!(file.try_lock(), Err(TryLockError::WouldBlock)) {
        return Ok(false);
    }
    let (home, waiting, old) = (models_dir().join(id), waiting(id), old(id));
    if !home.exists() && old.exists() {
        // Stopped between the two moves.
        fs::rename(&old, &home)?;
    }
    if !home.exists() {
        drop_waiting(id)?;
        bail!("it was removed");
    }
    if old.exists() {
        fs::remove_dir_all(&old)?;
    }
    if complete(&waiting) {
        fs::rename(&home, &old)?;
        if let Err(e) = fs::rename(&waiting, &home) {
            fs::rename(&old, &home)?;
            return Err(e.into());
        }
        // Whatever is left of it goes the next time.
        fs::remove_dir_all(&old).ok();
    }
    Ok(true)
}

fn complete(dir: &Path) -> bool {
    Manifest::read(dir).is_ok_and(|m| m.files.iter().all(|f| fs::metadata(dir.join(&f.name)).is_ok_and(|d| d.len() == f.size)))
}

const RUNS: &str = "runs.lock";
const TURNS: &str = "turns.lock";

fn lock_file(name: &str) -> Result<File> {
    let dir = models_dir().join(FOLDER);
    fs::create_dir_all(&dir)?;
    Ok(File::create(dir.join(name))?)
}

fn running() -> MutexGuard<'static, usize> {
    static RUNNING: Mutex<usize> = Mutex::new(0);
    RUNNING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Held while models run: no update takes the place of one in any window meanwhile.
pub(crate) struct Run(Option<File>);

impl Run {
    pub fn start() -> Run {
        *running() += 1;
        // Not every network drive has locks, and a run needs none to work.
        Run(lock_file(RUNS).ok().filter(|f| f.lock_shared().is_ok()))
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        self.0.take();
        *running() -= 1;
    }
}

/// Held while downloading an update, so windows don't write into the same files.
struct Turn(#[allow(dead_code)] File, #[allow(dead_code)] MutexGuard<'static, ()>);

impl Turn {
    fn take() -> Result<Option<Turn>> {
        static HERE: Mutex<()> = Mutex::new(());
        let here = match HERE.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Ok(None),
        };
        let file = lock_file(TURNS)?;
        Ok((!matches!(file.try_lock(), Err(TryLockError::WouldBlock))).then_some(Turn(file, here)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aligner::Input;
    use crate::models::{self, TEST_DIR};

    /// A models folder of this test's own, beside a folder that plays the server.
    struct Place(PathBuf);

    impl Place {
        fn new(name: &str) -> Place {
            let dir = std::env::temp_dir().join(format!("soloveyko-update-{name}-{}", std::process::id()));
            fs::remove_dir_all(&dir).ok();
            fs::create_dir_all(dir.join("server")).unwrap();
            TEST_DIR.set(Some(dir.join("models")));
            Place(dir)
        }

        /// A version of the model "m" made of these files.
        fn version(&self, name: &str, files: &[(&str, &str)]) -> Manifest {
            let file = |&(file, text): &(&str, &str)| {
                let path = self.0.join("server").join(format!("{name}-{file}"));
                fs::write(&path, text).unwrap();
                custom::File { name: file.into(), url: format!("{}{}", hub::DISK, path.display()), size: text.len() as u64, sha256: Some(models::checksum(&path).unwrap()) }
            };
            Manifest { id: "m".into(), name: name.into(), source: "page".into(), entry: files[0].0.into(), files: files.iter().map(file).collect(), kind: ctc(0), ..models::get("solovey").unwrap().into() }
        }
    }

    impl Drop for Place {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).ok();
        }
    }

    fn ctc(late: usize) -> Kind {
        Kind::Aligner(Ctc { input: Input::Fbank, blank: 0, holds: false, late, knows_music: false })
    }

    fn fetch(model: &Model) {
        model.download(&AtomicBool::new(false), &mut |_, _| {}).unwrap();
    }

    fn text(file: &str) -> String {
        fs::read_to_string(models_dir().join("m").join(file)).unwrap()
    }

    #[test]
    fn an_update_replaces_what_changed_and_leaves_nothing_behind() {
        let place = Place::new("replaces");
        let v1 = place.version("M 1", &[("weights", "aaa"), ("vocab", "v")]).save().unwrap();
        fetch(v1);
        fs::write(v1.dir().join("generated.onnx"), "of the old weights").unwrap();
        let offered = place.version("M 2", &[("weights", "bbb"), ("vocab", "v")]);
        // Not needed, so it isn't asked for.
        fs::remove_file(place.0.join("server/M 2-vocab")).unwrap();

        let new = newer(v1, offered.clone()).unwrap().expect("the same size doesn't hide a new version");
        assert_eq!(bytes(new), 3);
        let mut last = (0, 0);
        install(new, &AtomicBool::new(false), &mut |done, total| last = (done, total)).unwrap();

        assert_eq!(last, (3, 3));
        assert_eq!((text("weights"), text("vocab")), ("bbb".into(), "v".into()));
        assert_eq!(models::get("m").unwrap().name, "M 2");
        assert!(!new.dir().join("generated.onnx").exists() && !waiting("m").exists() && !old("m").exists());
        assert!(newer(new, offered).unwrap().is_none());
    }

    /// Other tests of this process may be running models.
    fn finish_between_runs() {
        while *running() > 0 {
            thread::sleep(Duration::from_millis(10));
        }
        finish();
    }

    #[test]
    fn a_running_model_keeps_its_files_until_it_is_done() {
        let place = Place::new("running");
        let old = place.version("M 1", &[("weights", "aaa")]).save().unwrap();
        fetch(old);
        let new = custom::intern(place.version("M 2", &[("weights", "bbb")]));
        let cancel = AtomicBool::new(false);
        let run = Run::start();
        // Closing the app while the update waits is the same as cancelling it once all of it is there.
        let result = install(new, &cancel, &mut |_, _| cancel.store(waiting("m").join("weights").exists(), Ordering::Relaxed));
        assert!(result.is_err());
        assert_eq!(text("weights"), "aaa");
        drop(run);
        finish_between_runs();
        assert_eq!(text("weights"), "bbb");
    }

    #[test]
    fn stopping_between_the_two_moves_loses_nothing() {
        let place = Place::new("moves");
        let v1 = place.version("M 1", &[("weights", "aaa")]).save().unwrap();
        fetch(v1);
        fs::create_dir_all(models_dir().join(FOLDER)).unwrap();
        fs::rename(v1.dir(), old("m")).unwrap();
        finish_between_runs();
        assert_eq!(text("weights"), "aaa");
    }

    #[test]
    fn a_deleted_model_doesnt_come_back() {
        let place = Place::new("deleted");
        let v1 = place.version("M 1", &[("weights", "aaa")]).save().unwrap();
        fetch(v1);
        place.version("M 2", &[("weights", "bbb")]).save_in(&waiting("m")).unwrap();
        fs::write(waiting("m").join("weights"), "bbb").unwrap();
        v1.delete().unwrap();
        finish_between_runs();
        assert!(models::get("m").is_none() && !v1.dir().exists());
    }

    #[test]
    fn a_folder_that_doesnt_say_its_version_is_told_by_its_checksums() {
        let place = Place::new("legacy");
        let model = custom::intern(place.version("M 2", &[("weights", "bbb")]));
        fs::create_dir_all(model.dir()).unwrap();
        fs::write(model.dir().join("weights"), "aaa").unwrap();
        assert!(newer(model, model.into()).unwrap().is_some());
        // Downloading it from the start doesn't take the old weights for its own either.
        fs::remove_file(model.dir().join(custom::MANIFEST)).unwrap();
        Manifest::from(model).save_in(&model.dir()).unwrap();
        assert!(!model.dir().join("weights").exists());
    }

    #[test]
    fn an_older_built_in_version_works_until_the_apps_own_is_there() {
        let _place = Place::new("built-in");
        let built_in = CATALOG.iter().find(|m| m.id == "redimnet-m").unwrap();
        let mut old = Manifest::from(built_in);
        for f in &mut old.files {
            (f.size, f.sha256) = (1, Some("old".into()));
        }
        old.save_in(&built_in.dir()).unwrap();
        assert!(!models::get(built_in.id).unwrap().installed(), "its files aren't there yet");
        for f in &old.files {
            fs::write(built_in.dir().join(&f.name), "x").unwrap();
        }
        let held = models::get(built_in.id).unwrap();
        assert!(held.installed() && held.source.is_none());
        let new = find(held).unwrap().expect("the app came with another version");
        assert_eq!(bytes(new), built_in.download_bytes());
    }

    #[test]
    fn a_followed_model_takes_only_what_its_page_knows_better() {
        let solovey = CATALOG.iter().find(|m| m.id == "solovey").unwrap();
        let page = Manifest { name: "Solovey 9".into(), kind: ctc(2), description: "Added from".into(), vram_mb: 1, ..solovey.into() };
        let new = follow(solovey, page.clone()).unwrap();
        let Kind::Aligner(ctc) = new.kind else { panic!() };
        assert_eq!((new.name.as_str(), ctc.late, ctc.knows_music, new.vram_mb), ("Solovey 9", 2, true, solovey.vram_mb));
        assert_eq!(new.description, solovey.description);
        assert!(follow(solovey, Manifest { kind: Kind::Voice, ..page }).is_err());
    }
}
