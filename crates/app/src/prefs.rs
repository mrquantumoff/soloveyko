//! Choices kept between sessions, in `settings.json` under the user's config folder.

use std::path::PathBuf;
use std::time::Duration;

use gpui_kit::{App, BorrowAppContext as _, Global, Window};
use serde::{Deserialize, Serialize};

use crate::layout::Layout;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Prefs {
    pub layout: Layout,
    pub volume: f32,
    /// The chosen aligner's id; none until the user picks one.
    pub aligner: Option<String>,
    pub separator: Separator,
    /// The chosen transcriber's id; none until the user picks one.
    pub transcriber: Option<String>,
    /// Aligners and transcribers asked besides the chosen ones, by id.
    pub second_opinions: Vec<String>,
    /// Download new versions of installed models as they come out.
    pub update_models: bool,
    /// Register the MCP server with every detected agent at startup.
    pub mcp_auto_enable: bool,
}

/// The vocal separator the user chose.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Separator {
    /// Whatever suits this machine.
    #[default]
    Recommended,
    None,
    Model(String),
}

impl Default for Prefs {
    fn default() -> Self {
        Prefs { layout: Layout::default(), volume: 1.0, aligner: None, separator: Separator::default(), transcriber: None, second_opinions: Vec::new(), update_models: true, mcp_auto_enable: false }
    }
}

struct Store {
    prefs: Prefs,
    /// Bumped on every change, so only the last of a run of changes is written.
    changes: usize,
    saved: usize,
}

impl Global for Store {}

fn path() -> Option<PathBuf> {
    Some(dirs::config_dir()?.join(crate::IDENTIFIER).join("settings.json"))
}

pub fn init(cx: &mut App) {
    let stored = path().and_then(|p| std::fs::read(p).ok()).and_then(|json| match serde_json::from_slice(&json) {
        Ok(prefs) => Some(prefs),
        Err(e) => {
            eprintln!("ignoring the settings file: {e}");
            None
        }
    });
    cx.set_global(Store { prefs: stored.unwrap_or_default(), changes: 0, saved: 0 });
    cx.on_app_quit(|cx| {
        write(cx);
        async {}
    })
    .detach();
}

pub fn get(cx: &App) -> &Prefs {
    &cx.global::<Store>().prefs
}

/// Changes the settings and writes them once they stop changing.
pub fn update(cx: &mut App, change: impl FnOnce(&mut Prefs)) {
    let version = cx.update_global::<Store, _>(|store, _| {
        change(&mut store.prefs);
        store.changes += 1;
        store.changes
    });
    cx.spawn(async move |cx| {
        cx.background_executor().timer(Duration::from_millis(400)).await;
        cx.update(|cx| {
            if cx.global::<Store>().changes == version {
                write(cx);
            }
        });
    })
    .detach();
}

fn write(cx: &mut App) {
    let store = cx.global_mut::<Store>();
    if store.saved == store.changes {
        return;
    }
    store.saved = store.changes;
    let json = serde_json::to_string_pretty(&store.prefs).expect("settings always serialize");
    let Some(path) = path() else { return };
    let result = path.parent().map_or(Ok(()), std::fs::create_dir_all).map_err(anyhow::Error::from);
    if let Err(e) = result.and_then(|()| soloveyko_core::batch::atomic_write_text(&path, &json)) {
        eprintln!("couldn't save the settings: {e:#}");
    }
}

/// Changes the panel sizes, kept within what the window allows.
pub fn set_layout(window: &Window, cx: &mut App, change: impl FnOnce(&mut Layout)) {
    let height = window.viewport_size().height.into();
    update(cx, |prefs| {
        change(&mut prefs.layout);
        prefs.layout = prefs.layout.clamped(height);
    });
    cx.refresh_windows();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_settings_file_missing_fields_keeps_the_rest() {
        let prefs: Prefs = serde_json::from_str(r#"{"volume": 0.4, "separator": {"model": "x"}, "layout": {"wave_height": 90}}"#).unwrap();
        assert_eq!(prefs.volume, 0.4);
        assert_eq!(prefs.separator, Separator::Model("x".into()));
        assert!(prefs.second_opinions.is_empty() && prefs.update_models);
        assert_eq!(prefs.layout, Layout { wave_height: 90.0, ..Layout::default() });
        let json = serde_json::to_string(&prefs).unwrap();
        assert_eq!(serde_json::from_str::<Prefs>(&json).unwrap(), prefs);
    }
}
