//! Lyrics from pasted text or a file.

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{InputEvent, Textarea, TextareaState};
use gpui_kit::component::{Disableable as _, WindowExt as _};
use gpui_kit::prelude::*;
use gpui_kit::{App, Context, Entity, WeakEntity, Window, px};
use soloveyko_core::batch::base_name;
use soloveyko_core::lyrics::parse_lyrics;

use super::{buttons, layout, note, spacer};
use crate::files;
use crate::workspace::{Workspace, read_text, show_notice};

struct ImportLyrics {
    workspace: WeakEntity<Workspace>,
    language: String,
    text: Entity<TextareaState>,
}

pub fn open(workspace: WeakEntity<Workspace>, language: String, window: &mut Window, cx: &mut App) {
    let view = cx.new(|cx| {
        let text = cx.new(|cx| {
            TextareaState::new(window, cx).placeholder("[Verse]\nFirst line of the song\nSecond line (ooh)\n\n[Chorus]\n…")
        });
        cx.subscribe(&text, |_, _, event, cx| {
            if matches!(event, InputEvent::Change) {
                cx.notify();
            }
        })
        .detach();
        ImportLyrics { workspace, language, text }
    });
    let text = view.read(cx).text.clone();
    window.open_dialog(cx, move |dialog, _, _| dialog.title("Import lyrics").w(px(640.0)).on_ok(|_, _, _| false).child(view.clone()));
    text.update(cx, |text, cx| text.focus(window, cx));
}

impl ImportLyrics {
    fn submit(&mut self, text: &str, file_name: Option<&str>, window: &mut Window, cx: &mut Context<Self>) {
        match parse_lyrics(text, &self.language, file_name) {
            Ok((doc, _)) => {
                self.workspace
                    .update(cx, |workspace, cx| {
                        workspace.when_discardable(window, cx, |workspace, window, cx| {
                            window.close_all_dialogs(cx);
                            workspace.open_doc(doc, None, cx);
                        });
                    })
                    .ok();
            }
            Err(e) => show_notice(&format!("{e:#}"), window, cx),
        }
    }

    fn open_file(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        cx.spawn_in(window, async move |this, cx| {
            let Some(path) = files::pick(files::Kind::Lyrics).await else { return };
            let text = read_text(path.clone()).await;
            this.update_in(cx, |this, window, cx| match text {
                Ok(text) => this.submit(&text, Some(&base_name(&path)), window, cx),
                Err(e) => show_notice(&format!("Couldn't read the file: {e:#}"), window, cx),
            })
            .ok();
        })
        .detach();
    }
}

impl Render for ImportLyrics {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let empty = self.text.read(cx).value().trim().is_empty();
        layout()
            .child(note(
                "Paste plain lyrics, one line per row. Blank lines separate sections, [Chorus] headers name them, and (parentheses) mark backing \
                 vocals. LRC and TTML are detected automatically.",
                cx,
            ))
            .child(Textarea::new(&self.text).h(px(320.0)).aria_label("Lyrics"))
            .child(
                buttons()
                    .child(
                        Button::new("import-file")
                            .outline()
                            .icon(IconName::File)
                            .label("Open .txt / .lrc / .ttml…")
                            .on_click(cx.listener(|this, _, window, cx| this.open_file(window, cx))),
                    )
                    .child(spacer())
                    .child(Button::new("import-cancel").outline().label("Cancel").on_click(|_, window, cx| window.close_dialog(cx)))
                    .child(Button::new("import-ok").primary().label("Import").disabled(empty).on_click(cx.listener(|this, _, window, cx| {
                        let text = this.text.read(cx).value();
                        this.submit(&text, None, window, cx);
                    }))),
            )
    }
}
