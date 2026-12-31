//! Newer versions of installed models. One is downloaded beside the old version, checked, and takes its place
//! between two runs, so the model works all the while.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};

use crate::aligner::Ctc;
use crate::custom::{self, Manifest};
use crate::hub;
use crate::models::{self, CATALOG, Kind, Model, models_dir};

/// Built-in models that get new versions without a new app, and the pages they come from. The other built-in ones
/// stay at the version that was tested with the app.
const FOLLOWED: [(&str, &str); 1] = [("solovey", "qqqnnnttt/Solovey")];

/// The newest version of an installed model, if it is another one than the installed. Asks the page it comes from.
pub fn find(model: &'static Model) -> Result<Option<&'static Model>> {
    // Whoever keeps a model on another drive through a link decides what goes there.
    if model.lacks_files() || model.dir().is_symlink() {
        return Ok(None);
    }
    let newest = match (CATALOG.iter().find(|m| m.id == model.id), model.source) {
        (Some(built_in), _) => match page(built_in.id) {
            Some(page) => Some((Origin::Page, on_page(built_in, page)?)),
            None => Some((Origin::App, built_in.into())),
        },
        (None, Some(page)) if !page.is_empty() => {
            let entry = model.files.iter().find(|f| f.name == model.entry).map(|f| f.url);
            hub::newest(model.id, page, entry)?.map(|m| (Origin::Page, m))
        }
        _ => None,
    };
    newest.map_or(Ok(None), |(origin, offered)| newer(model, origin, offered))
}

/// The version to download of a model that isn't installed yet: the newest of those that follow a page, if it can be asked.
pub fn latest(model: &'static Model) -> &'static Model {
    let followed = CATALOG.iter().find(|m| m.id == model.id && model.lacks_files()).zip(page(model.id));
    let Some((built_in, page)) = followed else { return model };
    let newest = on_page(built_in, page).or_else(|e| {
        eprintln!("can't ask for the newest {}: {e:#}", built_in.name);
        // One that has begun to arrive is better finished than thrown away for this app's own.
        begun(&built_in.dir()).context("nothing of it is here")
    });
    newest.map_or(model, custom::intern)
}

/// The version whose download into `dir` was interrupted, unless this app came with a later one.
fn begun(dir: &Path) -> Option<Manifest> {
    let app = |m: &Manifest| release(m.app.as_deref());
    Manifest::read(dir).ok().filter(|m| app(m) >= release(Some(env!("CARGO_PKG_VERSION"))))
}

/// Who says what the newest version is.
#[derive(Clone, Copy, PartialEq)]
enum Origin {
    Page,
    App,
}

fn newer(model: &'static Model, origin: Origin, offered: Manifest) -> Result<Option<&'static Model>> {
    let held = custom::identify(model)?;
    let better = match origin {
        // How to run it can change without its files.
        Origin::Page => !held.same_files(&offered) || held.kind != offered.kind,
        // A newer app on this computer may have brought a newer one.
        Origin::App => !held.same_files(&offered) && release(held.app.as_deref()) <= release(offered.app.as_deref()),
    };
    Ok(better.then(|| custom::intern(offered)))
}

/// The numbers of an app version, for telling the later one.
fn release(app: Option<&str>) -> Vec<u32> {
    app.unwrap_or_default().split(['.', '-']).map_while(|n| n.parse().ok()).collect()
}

fn page(id: &str) -> Option<&'static str> {
    FOLLOWED.iter().find(|(followed, _)| *followed == id).map(|(_, page)| *page)
}

fn on_page(built_in: &Model, page: &str) -> Result<Manifest> {
    follow(built_in, hub::newest(built_in.id, page, None)?.context("its page has no versions")?)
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

/// Downloads `new`, a version from [`find`], or the newest if there is a newer one by now, and puts it in place of the
/// installed one as soon as no model is running. An interrupted download goes on where it stopped. `progress` gets the
/// bytes done and [`bytes`].
pub fn install(new: &'static Model, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, u64)) -> Result<()> {
    let _turn = loop {
        ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        match Turn::take()? {
            Some(turn) => break turn,
            None => thread::sleep(Duration::from_millis(200)),
        }
    };
    // Another window may have had the same idea, or `new` was found long ago.
    let held = models::get(new.id).with_context(|| format!("{} was removed", new.name))?;
    find(held)?.map_or(Ok(()), |new| replace(new, cancel, progress))
}

fn replace(new: &'static Model, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, u64)) -> Result<()> {
    let offered = Manifest::from(new);
    let held = Manifest::read(&new.dir());
    let waiting = waiting(new.id);
    offered.save_in(&waiting)?;
    for file in held.iter().flat_map(|h| &h.files) {
        let (from, to) = (new.dir().join(&file.name), waiting.join(&file.name));
        if file.sha256.is_some() && offered.files.iter().any(|f| f.same(file)) && !to.exists() {
            let copy = || {
                // An interrupted copy must not pass for the whole file.
                let part = waiting.join(format!("{}.copy", file.name));
                fs::copy(&from, &part)?;
                models::flush(&part)?;
                fs::rename(&part, &to)
            };
            fs::hard_link(&from, &to).or_else(|_| copy()).with_context(|| format!("copying {}", file.name))?;
        }
    }
    let missing: Vec<_> = new.missing_from(waiting.clone()).collect();
    let total = missing.iter().map(|f| f.size).sum();
    let needed = missing.iter().map(|f| f.size.saturating_sub(taken(&waiting.join(format!("{}.part", f.name))))).sum::<u64>() + SPARE;
    if !missing.is_empty()
        && let Some(free) = fs4::available_space(&waiting).ok().filter(|free| *free < needed)
    {
        fs::remove_dir_all(&waiting)?;
        bail!("the new {} needs {:.1} GB of free space, and there are {:.1} GB", new.name, needed as f64 / 1e9, free as f64 / 1e9);
    }
    if let Err(e) = new.fetch(&missing, &waiting, &|| new.dir().exists(), cancel, &mut |n| progress(n, total)) {
        if models::disk_full(&e) {
            fs::remove_dir_all(&waiting).ok();
        }
        return Err(e);
    }
    progress(total, total);
    while !put_in_place(new.id).with_context(|| format!("{} will be updated the next time Soloveyko starts", new.name))? {
        if cancel.load(Ordering::Relaxed) {
            // Without it [`finish`] leaves the files alone, and the next try finds them still there.
            fs::remove_file(waiting.join(custom::MANIFEST))?;
            bail!("cancelled");
        }
        thread::sleep(Duration::from_millis(200));
    }
    Ok(())
}

/// What an update leaves free on the drive.
const SPARE: u64 = 1 << 30;

/// What a file takes up on the drive. One that is still arriving has its final length, but on Unix only the space of
/// what is there.
fn taken(file: &Path) -> u64 {
    let Ok(meta) = fs::metadata(file) else { return 0 };
    #[cfg(unix)]
    return std::os::unix::fs::MetadataExt::blocks(&meta) * 512;
    #[cfg(not(unix))]
    meta.len()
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
        rename(&old, &home)?;
    }
    if !home.exists() {
        drop_waiting(id)?;
        bail!("it was removed");
    }
    if old.exists() {
        fs::remove_dir_all(&old)?;
    }
    if let Some(new) = Manifest::read(&waiting).ok().filter(|m| m.complete(&waiting)) {
        flush(&new, &waiting)?;
        rename(&home, &old)?;
        if let Err(e) = rename(&waiting, &home) {
            rename(&old, &home)?;
            return Err(e.into());
        }
        flush_folders([models_dir(), models_dir().join(FOLDER)]);
        // Whatever is left of it goes the next time.
        fs::remove_dir_all(&old).ok();
    }
    Ok(true)
}

/// Makes sure the new version is on the disk and not only on its way there, since the old one goes next.
fn flush(new: &Manifest, dir: &Path) -> Result<()> {
    for name in new.files.iter().map(|f| f.name.as_str()).chain([custom::MANIFEST]) {
        models::flush(&dir.join(name)).with_context(|| format!("writing {name}"))?;
    }
    flush_folders([dir.to_path_buf()]);
    Ok(())
}

/// Only Unix lets a folder be flushed, and not on every drive.
fn flush_folders<const N: usize>(dirs: [PathBuf; N]) {
    if cfg!(unix) {
        for dir in dirs {
            File::open(dir).and_then(|d| d.sync_all()).ok();
        }
    }
}

/// Windows can't move a folder while a virus scanner reads the new files in it.
fn rename(from: &Path, to: &Path) -> std::io::Result<()> {
    let started = Instant::now();
    loop {
        match fs::rename(from, to) {
            Err(e) if e.kind() == ErrorKind::PermissionDenied && started.elapsed() < Duration::from_secs(5) => thread::sleep(Duration::from_millis(100)),
            result => return result,
        }
    }
}

const RUNS: &str = "runs.lock";
const TURNS: &str = "turns.lock";

fn lock_file(name: &str) -> Result<File> {
    let dir = models_dir().join(FOLDER);
    fs::create_dir_all(&dir)?;
    // Readable too, since network drives share a lock only among readers.
    Ok(OpenOptions::new().read(true).write(true).create(true).truncate(false).open(dir.join(name))?)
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
    use crate::models::{BEFORE, TEST_DIR};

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

        let new = newer(v1, Origin::Page, offered.clone()).unwrap().expect("the same size doesn't hide a new version");
        assert_eq!(bytes(new), 3);
        let mut last = (0, 0);
        replace(new, &AtomicBool::new(false), &mut |done, total| last = (done, total)).unwrap();

        assert_eq!(last, (3, 3));
        assert_eq!((text("weights"), text("vocab")), ("bbb".into(), "v".into()));
        assert_eq!(models::get("m").unwrap().name, "M 2");
        assert!(!new.dir().join("generated.onnx").exists() && !waiting("m").exists() && !old("m").exists());
        assert!(newer(new, Origin::Page, offered).unwrap().is_none());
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
        let v1 = place.version("M 1", &[("weights", "aaa")]).save().unwrap();
        fetch(v1);
        // What closing the app leaves when an update waits for a run in another one.
        place.version("M 2", &[("weights", "bbb")]).save_in(&waiting("m")).unwrap();
        fs::write(waiting("m").join("weights"), "bbb").unwrap();
        let run = Run::start();
        finish();
        assert_eq!(text("weights"), "aaa");
        drop(run);
        finish_between_runs();
        assert_eq!(text("weights"), "bbb");
    }

    #[test]
    fn a_cancelled_update_stays_away_but_keeps_what_it_downloaded() {
        let place = Place::new("cancelled");
        fetch(place.version("M 1", &[("weights", "aaa")]).save().unwrap());
        let new = custom::intern(place.version("M 2", &[("weights", "bbb")]));
        let cancel = AtomicBool::new(false);
        let run = Run::start();
        assert!(replace(new, &cancel, &mut |_, _| cancel.store(waiting("m").join("weights").exists(), Ordering::Relaxed)).is_err());
        drop(run);
        finish_between_runs();
        assert_eq!(text("weights"), "aaa");
        fs::remove_file(place.0.join("server/M 2-weights")).unwrap();
        replace(new, &AtomicBool::new(false), &mut |_, _| {}).unwrap();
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
        assert!(newer(model, Origin::Page, model.into()).unwrap().is_some());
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
        // One that a newer app brought is left alone.
        let from = |app: &str| {
            fs::write(built_in.dir().join(custom::MANIFEST), serde_json::to_string(&Manifest { app: Some(app.into()), ..old.clone() }).unwrap()).unwrap();
            find(models::get(built_in.id).unwrap()).unwrap().is_some()
        };
        assert_eq!([from("999.0.0"), from("0.1.0")], [false, true]);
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

    #[test]
    fn an_unfinished_download_is_finished_unless_the_app_knows_better() {
        let place = Place::new("begun");
        let dir = models_dir().join("m");
        let of = |app: &str| {
            Manifest { app: Some(app.into()), ..place.version("M 2", &[("weights", "bbb")]) }.save_in(&dir).unwrap();
            begun(&dir).is_some()
        };
        assert_eq!([of(env!("CARGO_PKG_VERSION")), of("999.0.0"), of("0.1.0")], [true, true, false]);
    }

    #[test]
    fn half_a_file_of_an_older_version_isnt_completed_with_a_newer_one() {
        let _place = Place::new("half");
        let built_in = CATALOG.iter().find(|m| m.id == "solovey").unwrap();
        fs::create_dir_all(built_in.dir()).unwrap();
        let kept = |name: &str, sha256: &str| {
            let part = built_in.dir().join(format!("{name}.part"));
            fs::write(&part, "half").unwrap();
            fs::remove_file(built_in.dir().join(custom::MANIFEST)).ok();
            let mut new = Manifest::from(built_in);
            new.files.iter_mut().filter(|f| f.name == name).for_each(|f| f.sha256 = Some(sha256.into()));
            new.save_in(&built_in.dir()).unwrap();
            part.exists()
        };
        assert!(!kept("vocab.json", "another"));
        // Every version so far has had the same one.
        let before = BEFORE.iter().find(|(id, ..)| *id == "solovey").unwrap().2;
        assert!(kept("vocab.json", before.iter().find(|f| f.name == "vocab.json").unwrap().sha256.unwrap()));
        // It may be half of 1.0's as well as of 1.1's.
        assert!(!kept("model.safetensors", built_in.files[0].sha256.unwrap()));
    }

    #[test]
    fn versions_from_before_folders_named_theirs_are_still_known() {
        let _place = Place::new("before");
        for (id, name, files) in BEFORE {
            let built_in = CATALOG.iter().find(|m| m.id == *id).unwrap();
            fs::create_dir_all(built_in.dir()).unwrap();
            for f in *files {
                File::create(built_in.dir().join(f.name)).unwrap().set_len(f.size).unwrap();
            }
            let held = models::get(id).unwrap();
            assert!(held.installed(), "{id} stopped working");
            assert!(held.name == *name || std::ptr::eq(held, built_in));
        }
    }
}
