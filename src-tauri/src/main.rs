#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    #[cfg(target_os = "linux")]
    appimage_env();
    soloveyko_lib::run()
}

/// Fixes up the environment the AppImage launcher leaves us in.
///
/// The launcher starts `soloveyko` by bare name from `$APPDIR/usr`, and ONNX Runtime resolves that name
/// against the working directory to find the CUDA provider libraries beside the executable, so it looks
/// in `usr` instead of `usr/bin`. Re-executing under the full path makes that lookup land in `usr/bin`.
///
/// linuxdeploy's GStreamer hook guesses the Debian path for the plugin scanner, which is wrong when the
/// AppImage is built elsewhere; without a scanner every launch loads all plugins in process. The
/// registry gets its own file so the host's GStreamer and ours don't keep rewriting each other's cache.
#[cfg(target_os = "linux")]
fn appimage_env() {
    use std::{env, path::PathBuf};

    let Some(appdir) = env::var_os("APPDIR").map(PathBuf::from) else { return };
    if env::var_os("APPIMAGE").is_none() {
        return;
    }
    // The working directory has to stay: the bundled WebKit finds its helper processes relative to it.
    if env::args_os().next().is_some_and(|arg0| !PathBuf::from(arg0).is_absolute())
        && let Ok(exe) = env::current_exe()
    {
        use std::os::unix::process::CommandExt;
        let error = std::process::Command::new(&exe).arg0(&exe).args(env::args_os().skip(1)).exec();
        eprintln!("could not restart as {}: {error}", exe.display());
    }
    let scanner_set = env::var_os("GST_PLUGIN_SCANNER_1_0").is_some_and(|p| PathBuf::from(p).is_file());
    let scanner = ["usr/lib/gstreamer1.0/gstreamer-1.0", "usr/lib/gstreamer-1.0", "usr/lib/x86_64-linux-gnu/gstreamer1.0/gstreamer-1.0"]
        .iter()
        .map(|dir| appdir.join(dir).join("gst-plugin-scanner"))
        .find(|p| p.is_file());
    let registry = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .map(|cache| cache.join("dev.soloveyko.app").join("gstreamer-registry.bin"));
    // SAFETY: called first thing in main, before any other thread exists.
    unsafe {
        if let (false, Some(scanner)) = (scanner_set, scanner) {
            env::set_var("GST_PLUGIN_SCANNER_1_0", scanner);
        }
        if let (None, Some(registry)) = (env::var_os("GST_REGISTRY_1_0"), registry) {
            env::set_var("GST_REGISTRY_1_0", registry);
        }
    }
}
