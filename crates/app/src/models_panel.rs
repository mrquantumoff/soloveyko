//! The drawer for downloading and choosing models.

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::radio::Radio;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{Sizable as _, WindowExt as _, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::{App, Context, Entity, FontWeight, SharedString, Window, div, px};
use soloveyko_core::models::{Model, Role};
use soloveyko_core::system::{Fit, SystemInfo};

use crate::format::{bytes, megabytes};
use crate::models::{Entry, Models};
use crate::theme::palette;
use crate::ui::{badge, progress_bar};
use crate::workspace::confirm;

pub struct ModelsPanel {
    models: Entity<Models>,
}

impl ModelsPanel {
    pub fn open(models: Entity<Models>, window: &mut Window, cx: &mut App) {
        let panel = cx.new(|cx| {
            cx.observe(&models, |_, _, cx| cx.notify()).detach();
            ModelsPanel { models }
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
        };
        let chosen = chosen.map(|e| e.model.id);
        let cards: Vec<_> = models.entries.iter().filter(|e| e.model.role == role).map(|e| self.card(e, chosen == Some(e.model.id), cx)).collect();
        v_flex()
            .gap(px(8.0))
            .child(div().text_size(px(13.0)).font_weight(FontWeight::BOLD).child(title))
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
            ("VRAM", format!("~{}", megabytes(m.vram_mb.into()))),
            ("RAM (CPU)", format!("~{}", megabytes(m.ram_mb.into()))),
            ("License", m.license.to_string()),
            ("Languages", m.languages.to_string()),
        ];
        let id = |what: &str| SharedString::from(format!("{what}-{}", m.id));
        let models = self.models.clone();
        let action = if download.is_some() {
            Button::new(id("cancel")).outline().small().label("Cancel").accessibility_label(format!("Cancel downloading {}", m.name)).on_click(
                move |_, _, cx| {
                    cx.stop_propagation();
                    models.read(cx).cancel_download(m.id);
                },
            )
        } else if entry.installed {
            Button::new(id("delete"))
                .ghost()
                .small()
                .icon(IconName::Trash)
                .label("Delete")
                .accessibility_label(format!("Delete {}", m.name))
                .tooltip("Delete from disk")
                .on_click(move |_, _, cx| {
                    cx.stop_propagation();
                    models.update(cx, |models, cx| models.delete(m, cx));
                })
        } else {
            Button::new(id("download"))
                .primary()
                .small()
                .icon(IconName::Download)
                .label("Download")
                .accessibility_label(format!("Download {}", m.name))
                .on_click(move |_, _, cx| {
                    cx.stop_propagation();
                    models.update(cx, |models, cx| models.download(m, cx));
                })
        };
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
                    .child(div().flex().flex_wrap().gap_x(px(16.0)).gap_y(px(4.0)).text_size(px(12.0)).children(
                        specs.map(|(name, value)| div().flex().gap(px(4.0)).child(div().text_color(p.faint).child(name)).child(value)),
                    ))
                    .when_some(download, |d, download| {
                        d.child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .text_size(px(12.0))
                                .child(progress_bar(id("progress"), format!("Downloading {}", m.name), download.downloaded as f32 / download.total.max(1) as f32))
                                .child(format!("{} / {}", bytes(download.downloaded), bytes(download.total))),
                        )
                    }),
            )
            .child(action)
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
        let system = self.models.read(cx).system;
        v_flex()
            .gap(px(20.0))
            .pb(px(16.0))
            .text_size(px(13.0))
            .map(|d| match system {
                Some(system) => d.child(hardware(system, cx)),
                None => d.child(div().text_color(palette(cx).muted).child("Checking this computer's hardware…")),
            })
            .child(self.section("Aligners", Role::Aligner, cx))
            .child(self.section("Vocal separators", Role::Separator, cx))
    }
}
