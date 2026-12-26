//! A song from a Spotify or YouTube link, or from a YouTube search.

use std::collections::HashMap;
use std::sync::Arc;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{Disableable as _, WindowExt as _, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::{App, Context, Entity, FontWeight, Image, ImageFormat, ObjectFit, Role, SharedString, WeakEntity, Window, div, img, px};
use soloveyko_core::remote::Video;

use super::{buttons, layout, note, spacer};
use crate::backend::{self, Cancel, blocking};
use crate::format::{minutes, plural};
use crate::links::is_link;
use crate::remote::{self, FetchStage};
use crate::theme::palette;
use crate::ui::progress_bar;
use crate::workspace::{Workspace, show_notice};

enum Busy {
    Searching,
    Fetching { source: String, progress: Option<(FetchStage, f32)> },
}

struct OpenLink {
    workspace: WeakEntity<Workspace>,
    input: Entity<InputState>,
    results: Option<Vec<Video>>,
    /// By video address.
    thumbnails: HashMap<String, Arc<Image>>,
    busy: Option<Busy>,
    /// Stops the current search or download.
    cancel: Cancel,
}

/// `link` is fetched straight away, such as a song a batch synced from a link.
pub fn open(workspace: WeakEntity<Workspace>, link: Option<String>, window: &mut Window, cx: &mut App) {
    let view = cx.new(|cx| {
        let input = cx.new(|cx| {
            InputState::new(window, cx).placeholder("Spotify or YouTube link, or artist and title").default_value(link.clone().unwrap_or_default())
        });
        cx.subscribe_in(&input, window, |this: &mut OpenLink, _, event, window, cx| match event {
            InputEvent::PressEnter { .. } => this.submit(window, cx),
            InputEvent::Change => cx.notify(),
            _ => {}
        })
        .detach();
        OpenLink { workspace, input, results: None, thumbnails: HashMap::new(), busy: None, cancel: Cancel::default() }
    });
    let shown = view.clone();
    window.open_dialog(cx, move |dialog, _, _| {
        let closed = shown.clone();
        dialog
            .title("Open a song from a link")
            .w(px(640.0))
            .on_ok(|_, _, _| false)
            .on_close(move |_, _, cx| closed.read(cx).cancel.cancel())
            .child(shown.clone())
    });
    view.update(cx, |this, cx| {
        this.input.update(cx, |input, cx| input.focus(window, cx));
        if let Some(link) = link {
            this.fetch(link, window, cx);
        }
    });
}

impl OpenLink {
    fn query(&self, cx: &App) -> String {
        self.input.read(cx).value().trim().to_string()
    }

    fn submit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let query = self.query(cx);
        if query.is_empty() || self.busy.is_some() {
        } else if is_link(&query) {
            self.fetch(query, window, cx);
        } else {
            self.search(query, window, cx);
        }
    }

    fn fetch(&mut self, source: String, window: &mut Window, cx: &mut Context<Self>) {
        if self.busy.is_some() {
            return;
        }
        self.busy = Some(Busy::Fetching { source: source.clone(), progress: None });
        cx.notify();
        let cancel = self.cancel.clone();
        let (sender, mut progress) = backend::progress();
        cx.spawn(async move |this, cx| {
            while let Some(now) = progress.next().await {
                this.update(cx, |this, cx| {
                    if let Some(Busy::Fetching { progress, .. }) = &mut this.busy {
                        *progress = Some(now);
                    }
                    cx.notify();
                })?;
            }
            anyhow::Ok(())
        })
        .detach();
        let fetched = blocking({
            let cancel = cancel.clone();
            move || {
                remote::fetch(&source, &cancel, &mut |stage, p| {
                    sender.unbounded_send((stage, p)).ok();
                })
            }
        });
        let workspace = self.workspace.clone();
        cx.spawn_in(window, async move |this, cx| {
            let fetched = fetched.await;
            if cancel.is_cancelled() {
                if let Ok(song) = fetched {
                    remote::release(&song.path);
                }
                return;
            }
            match fetched {
                Ok(song) => {
                    if let Ok(opened) = workspace.update(cx, |workspace, cx| workspace.open_remote(song, cx)) {
                        opened.await;
                    }
                    if !cancel.is_cancelled() {
                        cx.update(|window, cx| window.close_dialog(cx)).ok();
                    }
                }
                Err(e) => {
                    this.update_in(cx, |this, window, cx| this.failed(&e, window, cx)).ok();
                }
            }
        })
        .detach();
    }

    fn search(&mut self, query: String, window: &mut Window, cx: &mut Context<Self>) {
        self.busy = Some(Busy::Searching);
        cx.notify();
        let cancel = self.cancel.clone();
        cx.spawn_in(window, async move |this, cx| {
            let found = blocking({
                let cancel = cancel.clone();
                move || soloveyko_core::remote::search(&query, cancel.flag())
            })
            .await;
            this.update_in(cx, |this, window, cx| match found {
                _ if cancel.is_cancelled() => {}
                Ok(results) => {
                    this.busy = None;
                    this.load_thumbnails(&results, cx);
                    this.results = Some(results);
                    cx.notify();
                }
                Err(e) => this.failed(&e, window, cx),
            })
            .ok();
        })
        .detach();
    }

    fn failed(&mut self, error: &anyhow::Error, window: &mut Window, cx: &mut Context<Self>) {
        self.busy = None;
        show_notice(&format!("{error:#}"), window, cx);
        cx.notify();
    }

    fn load_thumbnails(&mut self, videos: &[Video], cx: &mut Context<Self>) {
        self.thumbnails.clear();
        for (video, address) in videos.iter().filter_map(|v| Some((v.url.clone(), v.thumbnail.clone()?))) {
            cx.spawn(async move |this, cx| {
                // A missing picture is no reason to bother anyone.
                let Ok(picture) = blocking(move || thumbnail(&address)).await else { return };
                this.update(cx, |this, cx| {
                    this.thumbnails.insert(video, Arc::new(picture));
                    cx.notify();
                })
                .ok();
            })
            .detach();
        }
    }

    fn result(&self, video: &Video, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let p = palette(cx);
        let chosen = matches!(&self.busy, Some(Busy::Fetching { source, .. }) if *source == video.url);
        let picture = div().flex_none().w(px(96.0)).h(px(54.0)).rounded(px(6.0)).overflow_hidden().bg(p.active);
        let url = video.url.clone();
        let channel = if video.channel.is_empty() { "YouTube" } else { &video.channel };
        let channel = format!("{channel} · {}", minutes(video.duration));
        Button::new(SharedString::from(video.url.clone()))
            .ghost()
            .w_full()
            .h(px(70.0))
            .justify_start()
            .when(chosen, |b| b.bg(p.accent_soft))
            .accessibility_label(format!("{}, {channel}", video.title))
            .tooltip(video.url.clone())
            .on_click(cx.listener(move |this, _, window, cx| this.fetch(url.clone(), window, cx)))
            .child(
                div()
                    .w_full()
                    .flex()
                    .items_center()
                    .gap(px(12.0))
                    .child(match self.thumbnails.get(&video.url) {
                        Some(image) => picture.child(img(image.clone()).size_full().object_fit(ObjectFit::Cover)),
                        None => picture,
                    })
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .items_start()
                            .gap(px(2.0))
                            .child(div().max_w_full().truncate().font_weight(FontWeight::SEMIBOLD).child(video.title.clone()))
                            .child(div().max_w_full().truncate().text_color(p.muted).child(channel)),
                    ),
            )
    }

    fn announcement(&self) -> String {
        match (&self.busy, &self.results) {
            (Some(Busy::Searching), _) => "Searching YouTube…".into(),
            (Some(Busy::Fetching { progress, .. }), _) => progress.map_or("Starting…", |(stage, _)| stage.label()).into(),
            (None, Some(results)) if !results.is_empty() => plural(results.len(), "YouTube result"),
            _ => String::new(),
        }
    }
}

/// YouTube's pictures are small; anything bigger isn't one.
fn thumbnail(address: &str) -> anyhow::Result<Image> {
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(15))).build().into();
    let bytes = agent.get(address).call()?.body_mut().with_config().limit(2 << 20).read_to_vec()?;
    let format = match &bytes[..] {
        [0xff, 0xd8, ..] => ImageFormat::Jpeg,
        [0x89, b'P', b'N', b'G', ..] => ImageFormat::Png,
        [b'R', b'I', b'F', b'F', ..] => ImageFormat::Webp,
        _ => anyhow::bail!("not a picture"),
    };
    Ok(Image::from_bytes(format, bytes))
}

impl Render for OpenLink {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let query = self.query(cx);
        let busy = self.busy.is_some();
        let opens = query.is_empty() || is_link(&query);
        let results: Option<Vec<_>> = self.results.as_ref().map(|r| r.iter().map(|v| self.result(v, cx)).collect());
        layout()
            .child(note(
                "Paste a Spotify track link or any link yt-dlp can download, or type a song to search YouTube. For Spotify, the app finds the \
                 YouTube upload with the same length. The download is deleted when you open other audio or close the app.",
                cx,
            ))
            .child(Input::new(&self.input).aria_label("Song link or search").readonly(busy))
            .when_some(results, |d, results| {
                if results.is_empty() {
                    d.child(note("YouTube found nothing for that.", cx))
                } else {
                    d.child(
                        div()
                            .id("youtube-results")
                            .role(Role::List)
                            .aria_label("YouTube results")
                            .max_h(px(380.0))
                            .overflow_y_scrollbar()
                            .child(v_flex().gap(px(4.0)).children(results)),
                    )
                }
            })
            .child(
                buttons()
                    .child(div().id("link-status").role(Role::Status).text_color(palette(cx).muted).child(self.announcement()))
                    .when_some(self.busy.as_ref(), |d, busy| match busy {
                        Busy::Fetching { progress, .. } => d.child(progress_bar("download-progress", "Download progress", progress.map_or(0.0, |(_, p)| p))),
                        Busy::Searching => d,
                    })
                    .child(spacer())
                    .child(Button::new("link-cancel").outline().label("Cancel").on_click(|_, window, cx| window.close_dialog(cx)))
                    .child(
                        Button::new("link-ok")
                            .primary()
                            .icon(if opens { IconName::Download } else { IconName::Search })
                            .label(if opens { "Open" } else { "Search" })
                            .disabled(query.is_empty() || busy)
                            .on_click(cx.listener(|this, _, window, cx| this.submit(window, cx))),
                    ),
            )
    }
}
