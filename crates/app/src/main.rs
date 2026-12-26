#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

extern crate gpui_kit as gpui;

mod assets;
mod backend;
mod dialogs;
mod editor;
mod files;
mod format;
mod karaoke;
mod layout;
mod links;
mod lyrics_list;
mod models;
mod models_panel;
mod player;
mod prefs;
mod remote;
mod session;
mod status_bar;
mod theme;
mod timeline;
mod top_bar;
mod transport;
mod ui;
mod updates;
mod workspace;

use std::ffi::OsString;
use std::path::PathBuf;

use gpui_kit::prelude::*;
use gpui_kit::{App, Bounds, TitlebarOptions, WindowBounds, WindowOptions, px, size};

use crate::workspace::Workspace;

/// Names the app's settings and cache folders and its packages.
const IDENTIFIER: &str = "dev.soloveyko.app";

fn main() {
    #[cfg(target_os = "linux")]
    restart_with_full_path();

    let args: Vec<OsString> = std::env::args_os().skip(1).filter(|a| !a.to_string_lossy().starts_with("-psn_")).collect();
    let asks_for_help = args.get(1).is_some_and(|a| a == "--help" || a == "-h");
    match args.split_first() {
        None => run_gui(Vec::new()),
        Some((command, paths)) if (command == "open" || command == "gui") && !asks_for_help => {
            run_gui(paths.iter().map(|p| std::path::absolute(p).unwrap_or_else(|_| p.into())).collect());
        }
        Some(_) => {
            #[cfg(windows)]
            attach_console();
            std::process::exit(soloveyko_cli::run_from_args(std::env::args_os()));
        }
    }
}

/// A windowed program has no console of its own; the commands print to the one they were typed in.
#[cfg(windows)]
fn attach_console() {
    unsafe extern "system" {
        fn AttachConsole(dwProcessId: u32) -> i32;
    }
    unsafe {
        AttachConsole(u32::MAX);
    }
}

/// The AppImage launcher starts `soloveyko` by its bare name, and ONNX Runtime resolves that name against
/// the working directory to find the CUDA libraries beside the program. A full path makes it look in the right place.
#[cfg(target_os = "linux")]
fn restart_with_full_path() {
    use std::os::unix::process::CommandExt as _;

    let in_appimage = ["APPDIR", "APPIMAGE"].iter().all(|v| std::env::var_os(v).is_some());
    let mut args = std::env::args_os();
    if in_appimage
        && args.next().is_some_and(|name| !PathBuf::from(name).is_absolute())
        && let Ok(program) = std::env::current_exe()
    {
        let error = std::process::Command::new(&program).arg0(&program).args(args).exec();
        eprintln!("could not restart as {}: {error}", program.display());
    }
}

fn run_gui(paths: Vec<PathBuf>) {
    gpui_kit::application().with_assets(assets::AppAssets).run(move |cx: &mut App| {
        gpui_kit::init(cx);
        prefs::init(cx);
        theme::init(cx);
        workspace::init(cx);
        std::thread::spawn(|| {
            if let Err(e) = remote::open_downloads() {
                eprintln!("couldn't prepare the downloads folder: {e:#}");
            }
            if let Some(cache) = backend::cache_dir() {
                backend::remove_playback_copies(&cache);
            }
        });
        cx.on_app_quit(|_| async { remote::clear_downloads() }).detach();
        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(Bounds::centered(None, size(px(1400.0), px(900.0)), cx))),
            window_min_size: Some(size(px(960.0), px(600.0))),
            titlebar: Some(TitlebarOptions { title: Some("Soloveyko".into()), ..Default::default() }),
            // The name of the package's desktop file, which gives the window its icon.
            app_id: Some("soloveyko".into()),
            ..Default::default()
        };
        gpui_kit::open_window(options, cx, |window, cx| cx.new(|cx| Workspace::new(paths, window, cx))).detach_and_log_err(cx);
        cx.activate(true);
    });
}
