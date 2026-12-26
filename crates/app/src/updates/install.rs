//! Putting a verified release in place of the running app and starting it. The caller quits afterwards.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context as _, Result, ensure};

/// The package's name for dpkg and rpm.
const PACKAGE: &str = "soloveyko";

/// The kind of installer the running copy came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bundle {
    Nsis,
    App,
    AppImage,
    Deb,
    Rpm,
}

impl Bundle {
    /// How the running copy was installed. None for builds without an installer, which can't update themselves.
    pub fn detect() -> Option<Bundle> {
        let exe = env::current_exe().ok()?;
        if cfg!(windows) {
            return exe.with_file_name("uninstall.exe").exists().then_some(Bundle::Nsis);
        }
        if cfg!(target_os = "macos") {
            return app_bundle(&exe).map(|_| Bundle::App);
        }
        if env::var_os("APPIMAGE").is_some() {
            return Some(Bundle::AppImage);
        }
        if exe.parent() != Some(Path::new("/usr/bin")) {
            return None;
        }
        if Path::new(&format!("/var/lib/dpkg/info/{PACKAGE}.list")).exists() {
            return Some(Bundle::Deb);
        }
        let rpm = Command::new("rpm").args(["-q", "--quiet", PACKAGE]).stdout(Stdio::null()).stderr(Stdio::null()).status();
        rpm.is_ok_and(|s| s.success()).then_some(Bundle::Rpm)
    }

    /// Its name in the updates API.
    pub fn name(self) -> &'static str {
        match self {
            Bundle::Nsis => "nsis",
            Bundle::App => "app",
            Bundle::AppImage => "appimage",
            Bundle::Deb => "deb",
            Bundle::Rpm => "rpm",
        }
    }

    pub fn install(self, bytes: &[u8]) -> Result<()> {
        // Looked up first, because installing can unlink the running file.
        let exe = env::current_exe()?;
        match self {
            Bundle::Nsis => run_setup(bytes),
            Bundle::App => {
                let app = app_bundle(&exe).context("the app isn't in an .app folder")?;
                replace_app(&app, bytes)?;
                run(Command::new("open").arg("-n").arg(&app))
            }
            Bundle::AppImage => {
                let image = PathBuf::from(env::var_os("APPIMAGE").context("APPIMAGE isn't set")?);
                replace_appimage(&image, bytes)?;
                start(&image)
            }
            Bundle::Deb => {
                install_package(bytes, "deb", &["dpkg", "-i"])?;
                start(&exe)
            }
            Bundle::Rpm => {
                install_package(bytes, "rpm", &["rpm", "-U"])?;
                start(&exe)
            }
        }
    }
}

fn run(command: &mut Command) -> Result<()> {
    let program = command.get_program().to_string_lossy().into_owned();
    let status = command.status().with_context(|| format!("couldn't run {program}"))?;
    ensure!(status.success(), "{program} failed ({status})");
    Ok(())
}

fn start(program: &Path) -> Result<()> {
    Command::new(program).spawn().with_context(|| format!("couldn't start {}", program.display()))?;
    Ok(())
}

/// A new folder only this user can write to, so nobody swaps an installer between writing and running it.
fn private_dir() -> Result<PathBuf> {
    let dir = env::temp_dir().join(format!("soloveyko-update-{}", std::process::id()));
    fs::remove_dir_all(&dir).ok();
    #[cfg(unix)]
    let created = std::os::unix::fs::DirBuilderExt::mode(&mut fs::DirBuilder::new(), 0o700).create(&dir);
    #[cfg(not(unix))]
    let created = fs::create_dir(&dir);
    created.with_context(|| format!("couldn't create {}", dir.display()))?;
    Ok(dir)
}

/// Runs the setup with only a progress bar (`/P`). It closes this app if it is still running, keeps the
/// user's shortcuts as they are (`/UPDATE`) and starts the new version (`/R`).
fn run_setup(bytes: &[u8]) -> Result<()> {
    let setup = private_dir()?.join("setup.exe");
    fs::write(&setup, bytes)?;
    Command::new(&setup).args(["/P", "/R", "/UPDATE"]).spawn().context("couldn't start the setup")?;
    Ok(())
}

/// Upgrades the system package, asking for the password through polkit.
fn install_package(bytes: &[u8], extension: &str, install: &[&str]) -> Result<()> {
    let dir = private_dir()?;
    let package = dir.join(format!("soloveyko.{extension}"));
    let installed = fs::write(&package, bytes).map_err(Into::into).and_then(|()| run(Command::new("pkexec").args(install).arg(&package)));
    fs::remove_dir_all(&dir).ok();
    installed
}

/// Swaps the file in one step, so the running one keeps its own copy.
fn replace_appimage(image: &Path, bytes: &[u8]) -> Result<()> {
    let staged = image.with_extension("update");
    fs::write(&staged, bytes).with_context(|| format!("couldn't write {}", staged.display()))?;
    #[cfg(unix)]
    fs::set_permissions(&staged, std::os::unix::fs::PermissionsExt::from_mode(0o755))?;
    fs::rename(&staged, image).with_context(|| format!("couldn't replace {}", image.display()))
}

/// Unpacks an `.app.tar.gz` beside `app` and swaps the two, putting the old one back if that fails.
fn replace_app(app: &Path, bytes: &[u8]) -> Result<()> {
    let staging = app.with_file_name(format!(".soloveyko-update-{}", std::process::id()));
    fs::remove_dir_all(&staging).ok();
    let swap = || -> Result<()> {
        fs::create_dir_all(&staging)?;
        let archive = staging.join("update.tar.gz");
        fs::write(&archive, bytes)?;
        run(Command::new("tar").arg("-xzf").arg(&archive).arg("-C").arg(&staging))?;
        let entries = fs::read_dir(&staging)?.filter_map(|e| Some(e.ok()?.path()));
        let new = entries.into_iter().find(|p| p.extension().is_some_and(|e| e == "app")).context("the update has no .app inside")?;
        let old = staging.join("previous");
        fs::rename(app, &old)?;
        fs::rename(&new, app).inspect_err(|_| drop(fs::rename(&old, app)))?;
        Ok(())
    };
    let swapped = swap();
    fs::remove_dir_all(&staging).ok();
    swapped
}

/// The `.app` folder an executable is in, as in `Foo.app/Contents/MacOS/foo`.
fn app_bundle(exe: &Path) -> Option<PathBuf> {
    exe.ancestors().find(|p| p.extension().is_some_and(|e| e == "app")).map(Path::to_path_buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_build_without_an_installer_does_not_update() {
        assert_eq!(Bundle::detect(), None);
    }

    #[test]
    fn an_app_folder_is_found_from_its_executable() {
        assert_eq!(app_bundle(Path::new("/Applications/Soloveyko.app/Contents/MacOS/soloveyko")), Some("/Applications/Soloveyko.app".into()));
        assert_eq!(app_bundle(Path::new("/usr/bin/soloveyko")), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_replaced_appimage_can_be_run() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = private_dir().unwrap();
        let image = dir.join("Soloveyko.AppImage");
        fs::write(&image, "old").unwrap();
        replace_appimage(&image, b"new").unwrap();
        assert_eq!(fs::read(&image).unwrap(), b"new");
        assert_eq!(fs::metadata(&image).unwrap().permissions().mode() & 0o777, 0o755);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        fs::remove_dir_all(dir).unwrap();
    }
}
