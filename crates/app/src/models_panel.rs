//! The drawer for downloading and choosing models.

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::radio::Radio;
use gpui_kit::component::scroll::Scrollbar;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{Disableable as _, WindowExt as _, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::{App, Context, Entity, FontWeight, ScrollHandle, SharedString, Window, div, px};
use soloveyko_core::models::{Model, Role};
use soloveyko_core::system::{Fit, SystemInfo};
use soloveyko_core::update;

use crate::dialogs::add_model;
use crate::format::{bytes, megabytes};
use crate::models::{Entry, Models};
use crate::prefs;
use crate::theme::palette;
use crate::ui::{badge, progress_bar};
use crate::workspace::confirm;

const SECTIONS: [(&str, Role); 4] =
    [("Aligners", Role::Aligner), ("Vocal separators", Role::Separator), ("Transcribers", Role::Transcriber), ("Telling singers apart", Role::Voice)];

pub struct ModelsPanel {
    models: Entity<Models>,
    scroll: ScrollHandle,
}

impl ModelsPanel {
    /// Opens at the models of `role`, or at the top.
    pub fn open(models: Entity<Models>, role: Option<Role>, window: &mut Window, cx: &mut App) {
        models.update(cx, |models, cx| models.refresh(cx));
        let panel = cx.new(|cx| {
            cx.observe(&models, |_, _, cx| cx.notify()).detach();
            let scroll = ScrollHandle::new();
            if let Some(section) = SECTIONS.iter().position(|(_, r)| Some(*r) == role) {
                // After the hardware and the button that adds a model.
                scroll.scroll_to_top_of_item(2 + section);
            }
            ModelsPanel { models, scroll }
        });
        window.open_sheet(cx, move |sheet, _, _| sheet.title("Models").size(px(470.0)).child(panel.clone()));
    }

    fn choose(&mut self, role: Role, model: Option<&'static Model>, window: &mut Window, cx: &mut Context<Self>) {
        let models = self.models.clone();
        let too_big = models.read(cx).entries.iter().find(|e| e.fit == Fit::TooBig && model.is_some_and(|m| m.id == e.model.id));
        let Some(entry) = too_big else {
            return models.update(cx, |m, cx| m.choose(role, model, cx));
        };
        let question = format!("{} probably won't fit on this machine. {}. Use it anyway?", entry.model.name, entry.fit_reason);
        let answer = confirm(question, "Use anyway", window, cx);
        cx.spawn(async move |_, cx| {
            if answer.await.unwrap_or(false) {
                models.update(cx, |m, cx| m.choose(role, model, cx));
            }
        })
        .detach();
    }

    fn section(&self, title: &'static str, role: Role, cx: &Context<Self>) -> impl IntoElement {
        let models = self.models.read(cx);
        let chosen = match role {
            Role::Aligner => models.aligner(cx),
            Role::Separator => models.separator(cx),
            Role::Transcriber => models.transcriber(cx),
            Role::Voice => models.voice(),
        };
        let chosen = chosen.map(|e| e.model.id);
        let mut entries: Vec<_> = models.entries.iter().filter(|e| e.model.role == role).collect();
        // The user's own come first, where a new one is seen.
        entries.sort_by_key(|e| e.model.source.is_none());
        let cards: Vec<_> = entries.into_iter().map(|e| self.card(e, chosen == Some(e.model.id), cx)).collect();
        v_flex()
            .gap(px(8.0))
            .child(div().text_size(px(13.0)).font_weight(FontWeight::BOLD).child(title))
            .children(asking_several(role).map(|text| div().text_color(palette(cx).muted).child(text)))
            .when(role == Role::Separator && models.system.is_some(), |d| {
                d.child(
                    card("no-separation", chosen.is_none(), cx)
                        .on_click(cx.listener(|this, _, window, cx| this.choose(Role::Separator, None, window, cx)))
                        .child(self.radio("no-separation-radio", "None", role, None, chosen.is_none(), cx))
                        .child(
                            v_flex()
                                .flex_1()
                                .min_w_0()
                                .gap(px(2.0))
                                .child(div().font_weight(FontWeight::BOLD).child("None"))
                                .child(
                                    div()
                                        .text_color(palette(cx).muted)
                                        .child("Align against the full mix. Fastest; less accurate on dense arrangements."),
                                ),
                        ),
                )
            })
            .children(cards)
    }

    fn radio(&self, id: impl Into<SharedString>, name: &'static str, role: Role, model: Option<&'static Model>, on: bool, cx: &Context<Self>) -> impl IntoElement {
        Radio::new(id.into()).checked(on).accessibility_label(name).on_click(cx.listener(move |this, _, window, cx| {
            cx.stop_propagation();
            this.choose(role, model, window, cx);
        }))
    }

    fn card(&self, entry: &Entry, chosen: bool, cx: &Context<Self>) -> impl IntoElement + use<> {
        let p = palette(cx);
        let m = entry.model;
        let (fit, color, soft) = match entry.fit {
            Fit::Recommended => ("Recommended", p.accent_text, p.accent_soft),
            Fit::Good => ("Good fit", p.ok, p.ok_soft),
            Fit::Slow => ("Slow", p.info, p.info_soft),
            Fit::TooBig => ("Too big", p.danger_text, p.danger_soft),
        };
        let reason = entry.fit_reason.clone();
        let models = self.models.read(cx);
        let download = models.downloads.get(m.id);
        let specs = [
            ("Size", bytes(m.download_bytes())),
            ("VRAM", if m.vram_mb == 0 { "none".into() } else { format!("~{}", megabytes(m.vram_mb.into())) }),
            ("RAM (CPU)", format!("~{}", megabytes(m.ram_mb.into()))),
            ("License", m.license.to_string()),
            ("Languages", m.languages.to_string()),
        ];
        let id = |what: &str| SharedString::from(format!("{what}-{}", m.id));
        let models = self.models.clone();
        let (cancelling, deleting) = (models.clone(), models.clone());
        let update = self.models.read(cx).updates.get(m.id).map(|u| u.to);
        let main = if let Some(download) = download {
            let label = format!("Cancel {} {}", if download.updates { "updating" } else { "downloading" }, m.name);
            Some(Button::new(id("cancel")).outline().label("Cancel").accessibility_label(label).on_click(move |_, _, cx| {
                cx.stop_propagation();
                cancelling.read(cx).cancel_download(m.id);
            }))
        } else if let Some(new) = update {
            let label = format!("Update {}", bytes(update::bytes(new)));
            Some(Button::new(id("update")).primary().icon(IconName::Download).label(label).accessibility_label(format!("Update to {}", new.name)).on_click(move |_, _, cx| {
                cx.stop_propagation();
                models.update(cx, |models, cx| models.update_to(new, true, cx));
            }))
        } else {
            let label = if entry.incomplete.is_some() { format!("Download {}", bytes(entry.missing)) } else { "Download".into() };
            let button = Button::new(id("download")).primary().icon(IconName::Download).label(label);
            (!entry.installed).then(|| {
                button.accessibility_label(format!("Download {}", m.name)).on_click(move |_, _, cx| {
                    cx.stop_propagation();
                    models.update(cx, |models, cx| models.download(m, cx));
                })
            })
        };
        // A model the user added leaves the list with its files, so it can go before it is downloaded too.
        let added = m.source.is_some();
        let delete = (download.is_none() && (entry.begun || added)).then(|| {
            Button::new(id("delete"))
                .ghost()
                .icon(IconName::Trash)
                .label(if added { "Remove" } else { "Delete" })
                .accessibility_label(format!("{} {}", if added { "Remove" } else { "Delete" }, m.name))
                .tooltip(if added { "Delete from disk and from this list" } else { "Delete from disk" })
                .on_click(move |_, _, cx| {
                    cx.stop_propagation();
                    deleting.update(cx, |models, cx| models.delete(m, cx));
                })
        });
        let also = (entry.installed && !chosen && asking_several(m.role).is_some()).then(|| {
            let models = self.models.clone();
            Checkbox::new(id("also"))
                .label("Also ask")
                .accessibility_label(format!("Also ask {}", m.name))
                .checked(self.models.read(cx).also_asked(m.id, cx))
                .on_click(move |on, _, cx| {
                    cx.stop_propagation();
                    models.update(cx, |models, cx| models.ask_too(m.id, *on, cx));
                })
        });
        card(id("model"), chosen, cx)
            .on_click(cx.listener(move |this, _, window, cx| this.choose(m.role, Some(m), window, cx)))
            .child(self.radio(id("radio"), m.name, m.role, Some(m), chosen, cx))
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .gap(px(6.0))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(px(8.0))
                            .child(div().font_weight(FontWeight::BOLD).child(m.name))
                            .child(
                                badge(fit, color, soft)
                                    .id(id("fit"))
                                    .tooltip(move |window, cx| Tooltip::new(reason.clone()).build(window, cx)),
                            )
                            .when(entry.installed, |d| d.child(badge("Installed", p.muted, p.active))),
                    )
                    .child(div().text_color(p.muted).child(m.description))
                    .children(entry.incomplete.as_ref().map(|why| div().text_color(p.warn).child(format!("{why}."))))
                    .child(div().flex().flex_wrap().gap_x(px(16.0)).gap_y(px(4.0)).text_size(px(12.0)).children(
                        specs.map(|(name, value)| div().max_w_full().flex().gap(px(4.0)).child(div().flex_none().text_color(p.faint).child(name)).child(div().min_w_0().child(value))),
                    ))
                    .when_some(download, |d, download| {
                        d.child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .text_size(px(12.0))
                                .child(progress_bar(id("progress"), format!("{} {}", if download.updates { "Updating" } else { "Downloading" }, m.name), download.downloaded as f32 / download.total.max(1) as f32))
                                .child(match download.updates {
                                    // Models that are at work are updated after it.
                                    true if download.downloaded == download.total => "Update ready, waiting for the sync to finish".into(),
                                    true => format!("Updating, {} / {}", bytes(download.downloaded), bytes(download.total)),
                                    false => format!("{} / {}", bytes(download.downloaded), bytes(download.total)),
                                }),
                        )
                    })
                    .children(also),
            )
            .child(v_flex().flex_none().gap(px(6.0)).children(main).children(delete))
    }
}

/// What a second opinion from another model of the role is good for, if they can be asked together.
fn asking_several(role: Role) -> Option<&'static str> {
    match role {
        Role::Aligner => Some(
            "Asking three timed words better than the best one alone in version 0.10.0. We haven't scored it since Solovey became the \
             default. Two hardly time words better, but words they disagree on are flagged.",
        ),
        Role::Transcriber => Some(
            "With two, checking lyrics only suggests what both heard, which gives a third fewer needless suggestions but finds slightly \
             fewer mistakes; writing lyrics always uses one.",
        ),
        Role::Separator | Role::Voice => None,
    }
}

fn card(id: impl Into<SharedString>, chosen: bool, cx: &App) -> gpui_kit::Stateful<gpui_kit::Div> {
    let p = palette(cx);
    div()
        .id(id.into())
        .flex()
        .items_start()
        .gap(px(10.0))
        .p(px(14.0))
        .rounded(px(12.0))
        .border_1()
        .border_color(if chosen { p.accent_strong } else { p.border })
        .bg(if chosen { p.accent_soft } else { p.card })
        .cursor_pointer()
        .when(!chosen, |d| d.hover(|s| s.border_color(p.border_strong)))
}

fn hardware(system: &SystemInfo, cx: &App) -> impl IntoElement {
    let p = palette(cx);
    let stat = |name: String, value: Option<String>| {
        div()
            .flex()
            .gap(px(6.0))
            .px(px(10.0))
            .py(px(4.0))
            .rounded_full()
            .bg(p.hover)
            .child(name)
            .children(value.map(|v| div().font_weight(FontWeight::BOLD).child(v)))
    };
    v_flex()
        .gap(px(8.0))
        .child(
            div()
                .flex()
                .flex_wrap()
                .gap(px(6.0))
                .text_size(px(12.0))
                .children(system.gpus.iter().map(|g| stat(g.name.clone(), g.vram_mb.map(megabytes))))
                .when(system.gpus.is_empty(), |d| d.child(stat("No GPU detected".into(), None)))
                .child(stat("RAM".into(), Some(megabytes(system.ram_mb))))
                .child(stat("Backend".into(), Some(system.gpu_backend.to_string()))),
        )
        .child(div().text_color(p.muted).child(system.recommendation.clone()))
}

impl Render for ModelsPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (system, checking) = (self.models.read(cx).system, self.models.read(cx).checking);
        // The sheet scrolls by itself, but can't be told where to.
        let content = v_flex()
            .id("models")
            .size_full()
            .overflow_y_scroll()
            .track_scroll(&self.scroll)
            .gap(px(20.0))
            .px(px(16.0))
            .pb(px(16.0))
            .text_size(px(13.0))
            .map(|d| match system {
                Some(system) => d.child(hardware(system, cx)),
                None => d.child(div().text_color(palette(cx).muted).child("Checking this computer's hardware…")),
            })
            .child(
                div().flex().flex_wrap().items_center().gap(px(10.0)).child(
                    Button::new("add-model")
                        .outline()
                        .icon(IconName::Plus)
                        .label("Add a model…")
                        .tooltip("From Hugging Face, ModelScope, a link or this computer")
                        .on_click(cx.listener(|this, _, window, cx| add_model::open(this.models.clone(), window, cx))),
                )
                .child(
                    Button::new("check-models")
                        .outline()
                        .icon(IconName::RefreshCw)
                        .label("Check for updates")
                        .loading(checking)
                        .disabled(checking || system.is_none())
                        .on_click(cx.listener(|this, _, _, cx| this.models.update(cx, |models, cx| models.look_for_updates(true, cx)))),
                )
                .child(
                    Checkbox::new("update-models")
                        .label("Update models automatically")
                        .checked(prefs::get(cx).update_models)
                        .on_click(cx.listener(|this, on: &bool, _, cx| this.models.update(cx, |models, cx| models.update_automatically(*on, cx)))),
                ),
            )
            .children(SECTIONS.map(|(title, role)| self.section(title, role, cx)));
        div().absolute().inset_0().child(content).child(Scrollbar::vertical(&self.scroll))
    }
}
