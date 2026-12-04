//! Self-updates from the Quadrant release API, the same service Relman publishes releases through.
//!
//! CI submits each release's `latest.json` to `add_updates`, a release manager makes it public with
//! Relman, and only then does this check offer it.

use std::sync::Mutex;

use serde::Serialize;
use tauri::{AppHandle, Emitter, State, Url};
use tauri_plugin_updater::{Update, UpdaterExt};

const UPDATES_API: &str = "https://api.usequadrant.dev/api/any/soloveyko/updates";
/// Prefix of the release variant this build installs, so a CUDA build keeps updating to CUDA builds.
const FLAVOR: &str = if cfg!(feature = "cuda") { "cuda" } else { "" };
/// Package managers that own updates (Flatpak, AUR) set this to turn the check off.
const DISABLE_ENV: &str = "SOLOVEYKO_NO_UPDATER";
/// Points the check at another server with the same API, for testing.
const API_ENV: &str = "SOLOVEYKO_UPDATES_API";

#[derive(Default)]
pub struct PendingUpdate(Mutex<Option<Update>>);

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateInfo {
    version: String,
    current_version: String,
    notes: Option<String>,
}

#[derive(Clone, Serialize)]
struct UpdateProgress {
    downloaded: u64,
    total: Option<u64>,
}

/// `stable` unless the version names a prerelease channel, as in `0.2.0-preview.1`.
fn channel(version: &str) -> &str {
    version
        .split_once('-')
        .and_then(|(_, pre)| pre.split('.').next())
        .filter(|c| !c.is_empty())
        .unwrap_or("stable")
}

/// The updater fills in the `{{...}}` variables; `bundle_type` is `appimage`, `deb`, `rpm`, `nsis`, `msi` or `app`.
fn endpoint(base: &str, version: &str) -> Url {
    let url = format!(
        "{base}/{}/{{{{target}}}}/{{{{arch}}}}/{{{{current_version}}}}?variant={FLAVOR}{{{{bundle_type}}}}",
        channel(version)
    );
    Url::parse(&url).expect("valid update endpoint")
}

/// Unbundled builds (`tauri dev`, `cargo run`) have no installer to update.
fn enabled() -> bool {
    std::env::var_os(DISABLE_ENV).is_none() && tauri::utils::platform::bundle_type().is_some()
}

#[tauri::command]
pub async fn check_update(app: AppHandle, pending: State<'_, PendingUpdate>) -> Result<Option<UpdateInfo>, String> {
    if !enabled() {
        return Ok(None);
    }
    let version = app.package_info().version.to_string();
    let base = std::env::var(API_ENV).unwrap_or_else(|_| UPDATES_API.to_string());
    let updater = app.updater_builder().endpoints(vec![endpoint(&base, &version)]).map_err(|e| e.to_string())?.build().map_err(|e| e.to_string())?;
    // The API answers 404 until a release for this channel and variant is public.
    let update = match updater.check().await {
        Err(tauri_plugin_updater::Error::ReleaseNotFound) => None,
        result => result.map_err(|e| e.to_string())?,
    };
    let info = update.as_ref().map(|u| UpdateInfo { version: u.version.clone(), current_version: u.current_version.clone(), notes: u.body.clone() });
    *pending.0.lock().unwrap() = update;
    Ok(info)
}

/// Downloads, verifies and installs the update found by [`check_update`], then restarts into it.
#[tauri::command]
pub async fn install_update(app: AppHandle, pending: State<'_, PendingUpdate>) -> Result<(), String> {
    let update = pending.0.lock().unwrap().take().ok_or("No update to install")?;
    let mut downloaded = 0u64;
    update
        .download_and_install(
            |chunk, total| {
                downloaded += chunk as u64;
                app.emit("update-progress", UpdateProgress { downloaded, total }).ok();
            },
            || {},
        )
        .await
        .map_err(|e| e.to_string())?;
    app.restart()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_comes_from_the_prerelease() {
        assert_eq!(channel("0.1.0"), "stable");
        assert_eq!(channel("0.2.0-preview.1"), "preview");
        assert_eq!(channel("26.11.0-alpha"), "alpha");
    }

    #[test]
    fn endpoint_keeps_the_updater_variables() {
        let url = endpoint(UPDATES_API, "0.1.0").to_string().replace("%7B", "{").replace("%7D", "}");
        assert_eq!(
            url,
            format!("https://api.usequadrant.dev/api/any/soloveyko/updates/stable/{{{{target}}}}/{{{{arch}}}}/{{{{current_version}}}}?variant={FLAVOR}{{{{bundle_type}}}}")
        );
    }
}
