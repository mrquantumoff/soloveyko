//! Settings: which AI agents may use Soloveyko's MCP server.

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::clipboard::Clipboard;
use gpui_kit::component::collapsible::Collapsible;
use gpui_kit::component::{ActiveTheme as _, Disableable as _, Sizable as _, WindowExt as _, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::{App, Context, FontWeight, Role, SharedString, Window, div, px};
use soloveyko_cli::integrations::{self, McpClientStatus, McpIntegrationsStatus};

use super::{buttons, layout, note, spacer};
use crate::backend::blocking;
use crate::prefs;
use crate::theme::palette;
use crate::ui::badge;
use crate::workspace::show_notice;

struct Settings {
    status: Option<McpIntegrationsStatus>,
    busy: bool,
    announcement: String,
    manual_open: bool,
}

pub fn open(window: &mut Window, cx: &mut App) {
    let view = cx.new(|cx| {
        cx.spawn_in(window, async move |this, cx| {
            let status = blocking(integrations::status).await;
            this.update_in(cx, |this: &mut Settings, window, cx| {
                match status {
                    Ok(status) => this.status = Some(status),
                    Err(e) => show_notice(&format!("Couldn't read MCP settings: {e:#}"), window, cx),
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
        Settings { status: None, busy: false, announcement: String::new(), manual_open: false }
    });
    window.open_dialog(cx, move |dialog, _, _| dialog.title("Settings").w(px(600.0)).child(view.clone()));
}

fn manual_config(status: &McpIntegrationsStatus) -> String {
    let config = serde_json::json!({ "mcpServers": { "soloveyko": { "command": status.command, "args": status.args } } });
    serde_json::to_string_pretty(&config).unwrap_or_default()
}

impl Settings {
    fn toggle_auto(&mut self, on: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        prefs::update(cx, |p| p.mcp_auto_enable = on);
        cx.notify();
        if !on {
            return;
        }
        self.busy = true;
        cx.spawn_in(window, async move |this, cx| {
            let result = blocking(integrations::auto_enable_detected).await;
            this.update_in(cx, |this, window, cx| {
                this.busy = false;
                match result {
                    Ok(result) => {
                        let names: Vec<_> = result.updated.iter().map(|c| c.name()).collect();
                        this.announcement = if names.is_empty() { "No agents needed changes".into() } else { format!("Enabled for {}", names.join(", ")) };
                        this.status = Some(result.status);
                        for error in result.errors {
                            show_notice(&format!("Could not configure {}: {}", error.client.name(), error.message), window, cx);
                        }
                    }
                    Err(e) => show_notice(&format!("Could not auto-enable MCP: {e:#}"), window, cx),
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn set_enabled(&mut self, client: &McpClientStatus, on: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        if !on && client.detected {
            // Otherwise the next start would turn it back on.
            prefs::update(cx, |p| p.mcp_auto_enable = false);
        }
        self.busy = true;
        cx.notify();
        let id = client.id;
        cx.spawn_in(window, async move |this, cx| {
            let result = blocking(move || integrations::set_enabled(id, on)).await;
            this.update_in(cx, |this, window, cx| {
                this.busy = false;
                match result {
                    Ok(status) => {
                        this.status = Some(status);
                        this.announcement = format!("{} {}", id.name(), if on { "enabled" } else { "disabled" });
                    }
                    Err(e) => show_notice(&format!("Could not update {}: {e:#}", id.name()), window, cx),
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn client(&self, client: &McpClientStatus, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let p = palette(cx);
        let (label, color, soft) = match client {
            c if c.error.is_some() => ("Config error", p.danger_text, p.danger_soft),
            c if c.outdated => ("Outdated path", p.warn, p.warn_soft),
            c if c.enabled => ("Enabled", p.ok, p.ok_soft),
            c if c.detected => ("Detected", p.info, p.info_soft),
            _ => ("Not detected", p.muted, p.active),
        };
        let button = |action: &'static str, on: bool, cx: &mut Context<Self>| {
            let client = client.clone();
            Button::new(SharedString::from(format!("{action}-{}", client.name)))
                .small()
                .label(action)
                .accessibility_label(format!("{action} {}", client.name))
                .disabled(self.busy)
                .on_click(cx.listener(move |this, _, window, cx| this.set_enabled(&client, on, window, cx)))
        };
        let outdated = client.outdated.then(|| button("Update", true, cx).primary());
        let toggle = match client {
            c if c.enabled => button("Disable", false, cx).ghost(),
            c if c.detected => button("Enable", true, cx).primary(),
            _ => button("Enable", true, cx).outline(),
        };
        div()
            .id(SharedString::from(client.name))
            .role(Role::Group)
            .aria_label(client.name)
            .flex()
            .items_start()
            .gap(px(12.0))
            .p(px(14.0))
            .rounded(px(12.0))
            .border_1()
            .border_color(if client.enabled { p.accent_strong } else { p.border })
            .bg(p.card)
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .gap(px(4.0))
                    .child(div().flex().items_center().gap(px(8.0)).child(div().font_weight(FontWeight::BOLD).child(client.name)).child(badge(label, color, soft)))
                    .child(div().text_color(p.muted).child(client.description))
                    .when(!client.config_path.is_empty(), |d| {
                        d.child(
                            div()
                                .truncate()
                                .font_family(cx.theme().mono_font_family.clone())
                                .text_size(px(11.0))
                                .text_color(p.faint)
                                .child(client.config_path.clone()),
                        )
                    })
                    .when_some(client.error.clone(), |d, error| d.child(div().text_color(p.danger_text).child(error))),
            )
            .children(outdated)
            .child(toggle)
    }
}

impl Render for Settings {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        let auto = prefs::get(cx).mcp_auto_enable;
        let clients: Option<Vec<_>> = self.status.as_ref().map(|s| s.clients.iter().map(|c| self.client(c, cx)).collect());
        layout()
            .child(div().font_weight(FontWeight::BOLD).child("AI agents (MCP)"))
            .child(
                v_flex()
                    .gap(px(4.0))
                    .child(
                        Checkbox::new("mcp-auto")
                            .label("Auto-enable MCP for Claude & Codex")
                            .checked(auto)
                            .disabled(self.busy)
                            .on_click(cx.listener(|this, on: &bool, window, cx| this.toggle_auto(*on, window, cx))),
                    )
                    .child(
                        note(
                            "Automatically registers Soloveyko's MCP server in detected Claude Code, Claude Desktop, and Codex configs and \
                             refreshes the path on startup.",
                            cx,
                        )
                        .pl(px(24.0)),
                    ),
            )
            .map(|d| match clients {
                Some(clients) => d.child(v_flex().gap(px(8.0)).children(clients)),
                None => d.child(note("Checking installed agents…", cx)),
            })
            .when_some(self.status.as_ref().map(manual_config), |d, config| {
                d.child(
                    Collapsible::new()
                        .open(self.manual_open)
                        .child(
                            Button::new("mcp-manual")
                                .text()
                                .small()
                                .label("Manual config (other MCP clients)")
                                .dropdown_caret(true)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.manual_open = !this.manual_open;
                                    cx.notify();
                                })),
                        )
                        .content(
                            div()
                                .relative()
                                .mt(px(8.0))
                                .p(px(12.0))
                                .rounded(px(8.0))
                                .bg(p.sunken)
                                .font_family(cx.theme().mono_font_family.clone())
                                .text_size(px(11.5))
                                .child(config.clone())
                                .child(
                                    div().absolute().top(px(6.0)).right(px(6.0)).child(
                                        Clipboard::new("copy-mcp-config").accessibility_label("Copy").tooltip("Copy").value(config).on_copied({
                                            let this = cx.weak_entity();
                                            move |_, _, cx| {
                                                this.update(cx, |this, cx| {
                                                    this.announcement = "Config copied".into();
                                                    cx.notify();
                                                })
                                                .ok();
                                            }
                                        }),
                                    ),
                                ),
                        ),
                )
            })
            .child(
                buttons()
                    .child(
                        div()
                            .id("mcp-status")
                            .role(Role::Status)
                            .text_color(p.muted)
                            .child(if self.busy { "Updating…".into() } else { self.announcement.clone() }),
                    )
                    .child(spacer())
                    .child(Button::new("settings-done").primary().label("Done").on_click(|_, window, cx| window.close_dialog(cx))),
            )
    }
}
