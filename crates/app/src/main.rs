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

use std::path::PathBuf;

use gpui_kit::prelude::*;
use gpui_kit::{App, Bounds, TitlebarOptions, WindowBounds, WindowOptions, px, size};

use crate::workspace::Workspace;

/// Names the app's settings and cache folders, its window and its packages.
const IDENTIFIER: &str = "dev.soloveyko.app";

fn main() {
    run_gui(std::env::args_os().skip(1).map(PathBuf::from).collect());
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
            app_id: Some(IDENTIFIER.into()),
            ..Default::default()
        };
        gpui_kit::open_window(options, cx, |window, cx| cx.new(|cx| Workspace::new(paths, window, cx))).detach_and_log_err(cx);
        cx.activate(true);
    });
}
