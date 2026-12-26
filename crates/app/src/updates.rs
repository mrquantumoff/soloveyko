//! Self-updates from the Quadrant release API, the same service Relman publishes releases through.
//!
//! CI submits each release's `latest.json` to `add_updates`, a release manager makes it public with
//! Relman, and only then does this check offer it.

mod install;

use std::io::Read as _;
use std::time::Duration;

use anyhow::{Context as _, Result, ensure};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use futures::StreamExt as _;
use futures::channel::mpsc;
use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{Icon, Sizable as _};
use gpui_kit::prelude::*;
use gpui_kit::{Context, Role, WeakEntity, Window, div, px};
use minisign_verify::{PublicKey, Signature};
use serde::Deserialize;

use self::install::Bundle;
use crate::backend::blocking;
use crate::theme::palette;
use crate::ui::icon_button;
use crate::workspace::{Workspace, show_notice};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const UPDATES_API: &str = "https://api.usequadrant.dev/api/any/soloveyko/updates";
/// Prefix of the release variant this build installs, so a CUDA build keeps updating to CUDA builds.
const FLAVOR: &str = if cfg!(feature = "cuda") { "cuda" } else { "" };
/// Package managers that own updates (Flatpak, AUR) set this to turn the check off.
const DISABLE_ENV: &str = "SOLOVEYKO_NO_UPDATER";
/// Points the check at another server with the same API, for testing.
const API_ENV: &str = "SOLOVEYKO_UPDATES_API";
/// What releases are signed with: base64 of a minisign public key file.
const PUBLIC_KEY: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IDU3OTE2NzNCNjg4Q0U2MzYKUldRMjVveG9PMmVSVjRIUkdodXJreTgrQ09YRFEybnNER25HNzZPOEw3STIzNHRJWC94bjFIR1AK";
const CHECK_DELAY: Duration = Duration::from_secs(4);
/// More than any installer, so a broken server can't fill the memory.
const MAX_DOWNLOAD: u64 = 1 << 30;

/// A public release for this platform, as the API describes it.
#[derive(Debug, Clone, Deserialize)]
struct Release {
    version: String,
    url: String,
    /// Base64 of the installer's minisign `.sig` file.
    signature: String,
}

/// `stable` unless the version names a prerelease channel, as in `0.2.0-preview.1`.
fn channel(version: &str) -> &str {
    version.split_once('-').and_then(|(_, pre)| pre.split('.').next()).filter(|c| !c.is_empty()).unwrap_or("stable")
}

fn endpoint(base: &str, version: &str, bundle: Bundle) -> String {
    let os = if cfg!(target_os = "macos") { "darwin" } else { std::env::consts::OS };
    format!("{base}/{}/{os}/{}/{version}?variant={FLAVOR}{}", channel(version), std::env::consts::ARCH, bundle.name())
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .http_status_as_error(false)
        .user_agent(concat!("Soloveyko/", env!("CARGO_PKG_VERSION")))
        .build()
        .into()
}

/// The release to offer, if it is newer than this one.
fn check(url: &str, current: &str) -> Result<Option<Release>> {
    let mut answer = agent().get(url).call()?;
    // The API answers 404 until a release for this channel and variant is public.
    if matches!(answer.status().as_u16(), 204 | 404) {
        return Ok(None);
    }
    ensure!(answer.status().is_success(), "the update server answered {}", answer.status());
    let mut release: Release = serde_json::from_str(&answer.body_mut().read_to_string()?).context("the update server's answer isn't a release")?;
    release.version = release.version.trim_start_matches('v').to_string();
    let newer = semver::Version::parse(&release.version)? > semver::Version::parse(current)?;
    Ok(newer.then_some(release))
}

fn verify(bytes: &[u8], signature: &str, public_key: &str) -> Result<()> {
    let decode = |text: &str| Ok::<_, anyhow::Error>(String::from_utf8(STANDARD.decode(text.trim())?)?);
    let key = PublicKey::decode(&decode(public_key)?).context("the app's update key is broken")?;
    let signature = Signature::decode(&decode(signature)?).context("the update's signature is broken")?;
    key.verify(bytes, &signature, true).context("the update's signature doesn't match")
}

/// Downloads a release's installer, reporting how much of it has arrived from 0 to 1, and checks its signature.
fn download(release: &Release, public_key: &str, mut progress: impl FnMut(f32)) -> Result<Vec<u8>> {
    let mut answer = agent().get(&release.url).call()?;
    ensure!(answer.status().is_success(), "the download server answered {}", answer.status());
    let total = answer.body().content_length();
    let mut body = answer.body_mut().with_config().limit(MAX_DOWNLOAD).reader();
    let (mut bytes, mut chunk) = (Vec::new(), vec![0; 256 * 1024]);
    loop {
        let n = body.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        bytes.extend_from_slice(&chunk[..n]);
        if let Some(total) = total {
            progress(bytes.len() as f32 / total.max(1) as f32);
        }
    }
    verify(&bytes, &release.signature, public_key)?;
    Ok(bytes)
}

enum State {
    /// Nothing to offer.
    Quiet,
    Offered(Release),
    /// How much has arrived, from 0 to 1, once the size is known.
    Installing(Option<f32>),
}

/// Offers a newer public release once per launch and installs it on request.
pub struct UpdateNotice {
    workspace: WeakEntity<Workspace>,
    state: State,
}

impl UpdateNotice {
    pub fn new(workspace: WeakEntity<Workspace>, cx: &mut Context<Self>) -> Self {
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(CHECK_DELAY).await;
            let found = blocking(|| {
                let bundle = Bundle::detect().filter(|_| std::env::var_os(DISABLE_ENV).is_none());
                let Some(bundle) = bundle else { return Ok(None) };
                let base = std::env::var(API_ENV).unwrap_or_else(|_| UPDATES_API.into());
                check(&endpoint(&base, VERSION, bundle), VERSION)
            });
            match found.await {
                Ok(Some(release)) => {
                    this.update(cx, |this, cx| {
                        this.state = State::Offered(release);
                        cx.notify();
                    })
                    .ok();
                }
                Ok(None) => {}
                Err(e) => eprintln!("update check failed: {e:#}"),
            }
        })
        .detach();
        UpdateNotice { workspace, state: State::Quiet }
    }

    fn install(&mut self, release: Release, window: &mut Window, cx: &mut Context<Self>) {
        self.state = State::Installing(None);
        cx.notify();
        let (sender, mut arrived) = mpsc::unbounded();
        let installed = blocking(move || {
            let bytes = download(&release, PUBLIC_KEY, |p| drop(sender.unbounded_send(p)))?;
            Bundle::detect().context("this copy has no installer")?.install(&bytes)
        });
        cx.spawn(async move |this, cx| {
            while let Some(progress) = arrived.next().await {
                this.update(cx, |this, cx| {
                    this.state = State::Installing(Some(progress));
                    cx.notify();
                })?;
            }
            anyhow::Ok(())
        })
        .detach();
        cx.spawn_in(window, async move |this, cx| {
            let result = installed.await;
            this.update_in(cx, |this, window, cx| match result {
                Ok(()) => cx.quit(),
                Err(e) => {
                    this.state = State::Quiet;
                    cx.notify();
                    show_notice(&format!("Couldn't install the update: {e:#}"), window, cx);
                }
            })
            .ok();
        })
        .detach();
    }
}

impl Render for UpdateNotice {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        let text = match &self.state {
            State::Quiet => return div().into_any_element(),
            State::Offered(release) => format!("Soloveyko {} is available (you have {VERSION}).", release.version),
            State::Installing(None) => "Downloading the update…".into(),
            State::Installing(Some(done)) => format!("Downloading the update… {:.0}%", done * 100.0),
        };
        div()
            .id("update-notice")
            .role(Role::Status)
            .aria_label(text.clone())
            .occlude()
            .flex()
            .items_center()
            .gap(px(10.0))
            .max_w(px(520.0))
            .py(px(10.0))
            .pl(px(14.0))
            .pr(px(10.0))
            .rounded(px(10.0))
            .border_1()
            .border_color(p.border_strong)
            .bg(p.raised)
            .shadow_lg()
            .child(Icon::new(IconName::Download).text_color(p.accent_text))
            .child(text)
            .when_some(if let State::Offered(release) = &self.state { Some(release.clone()) } else { None }, |d, release| {
                let install = cx.listener(move |this, _, window, cx| {
                    let (release, notice, workspace) = (release.clone(), cx.weak_entity(), this.workspace.clone());
                    // The app restarts, so unsaved lyrics come first. Deferred, because this view is busy with the click.
                    window.defer(cx, move |window, cx| {
                        let install = move |_: &mut Workspace, window: &mut Window, cx: &mut Context<Workspace>| {
                            notice.update(cx, |this, cx| this.install(release, window, cx)).ok();
                        };
                        workspace.update(cx, |w, cx| w.when_discardable(window, cx, install)).ok();
                    });
                });
                d.child(Button::new("install-update").primary().small().label("Install and restart").on_click(install)).child(
                    icon_button("skip-update", IconName::Close, "Not now").on_click(cx.listener(|this, _, _, cx| {
                        this.state = State::Quiet;
                        cx.notify();
                    })),
                )
            })
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead as _, BufReader, Write as _};
    use std::net::TcpListener;

    use super::*;

    /// A key made for these tests, and its signature of the bytes "installer".
    const TEST_KEY: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IEJDQTRGN0Q3MTU4MjI2NDMKUldSREpvSVYxL2VrdkVxVUpmbEtKWlRUUXFrVkFwT3VWTE9zbjdDN0F4d3dlMFRKK2kyMWhNTWQK";
    const TEST_SIGNATURE: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IHNpZ25hdHVyZSBmcm9tIGNhcmdvLXBhY2thZ2VyIHNlY3JldCBrZXkKUlVSREpvSVYxL2VrdkhaVnkvNmVLN3VZRGhiK3FwVGpBQlFXT1l1U3ZFOTVvcWVMV2IwR2JaR291d2xDMTBjVnhoT2txejBpK3l6UkdHdER3UnYyWlNhVjFHNjk4SDdhVFFVPQp0cnVzdGVkIGNvbW1lbnQ6IHRpbWVzdGFtcDoxNzk4MjY2MTc3CWZpbGU6Zml4dHVyZQpURDVVNVBRajYvbDdCOVoyTU51MElrN3N4QThrUkhJcG5uVURYdXNJQWhRbE5PWFFmdDMwRzZJWGdNYmNzbzRqVjRQTHo5TkI2Mlk5eHJXY3lzN1JBZz09Cg==";

    /// Answers one request and gives its address.
    fn serve(status: &'static str, body: impl Into<Vec<u8>>) -> String {
        let body = body.into();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            for line in BufReader::new(stream.try_clone().unwrap()).lines() {
                if line.unwrap().is_empty() {
                    break;
                }
            }
            write!(stream, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
            stream.write_all(&body).unwrap();
        });
        url
    }

    fn offered(version: &str) -> Option<String> {
        let body = format!(r#"{{"version": "{version}", "url": "https://example.com/setup", "signature": "", "notes": null}}"#);
        check(&serve("200 OK", body), "0.5.0").unwrap().map(|r| r.version)
    }

    #[test]
    fn channel_comes_from_the_prerelease() {
        assert_eq!(["0.1.0", "0.2.0-preview.1", "26.11.0-alpha"].map(channel), ["stable", "preview", "alpha"]);
    }

    #[test]
    fn the_check_names_the_platform_and_the_installer() {
        let url = endpoint(UPDATES_API, "0.1.0", Bundle::Deb);
        assert!(url.starts_with("https://api.usequadrant.dev/api/any/soloveyko/updates/stable/"));
        assert!(url.ends_with(&format!("/{}/0.1.0?variant={FLAVOR}deb", std::env::consts::ARCH)));
    }

    #[test]
    fn only_newer_public_releases_are_offered() {
        assert_eq!([offered("v0.5.1"), offered("0.5.0"), offered("0.4.9")], [Some("0.5.1".into()), None, None]);
        assert!(check(&serve("404 Not Found", ""), "0.5.0").unwrap().is_none());
        assert!(check(&serve("500 Oops", ""), "0.5.0").is_err());
    }

    #[test]
    fn a_download_must_be_signed_with_the_release_key() {
        let get = |body: &str, key| {
            let release = Release { version: "1.0.0".into(), url: serve("200 OK", body), signature: TEST_SIGNATURE.into() };
            let mut last = 0.0;
            download(&release, key, |p| last = p).map(|bytes| (bytes, last))
        };
        assert_eq!(get("installer", TEST_KEY).unwrap(), (b"installer".to_vec(), 1.0));
        assert!(get("tampered!", TEST_KEY).is_err());
        assert!(get("installer", PUBLIC_KEY).is_err());
    }
}
