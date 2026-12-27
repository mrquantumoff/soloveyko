//! Adding a model that isn't in the catalogue, by link or from this computer.

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::notification::Notification;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::{Disableable as _, WindowExt as _};
use gpui_kit::prelude::*;
use gpui_kit::{App, Context, Entity, Role, Task, Window, div, px};

use super::{buttons, layout, note, spacer};
use crate::files;
use crate::models::Models;
use crate::theme::palette;

enum State {
    Waiting,
    /// Dropping the task, as closing the dialog does, leaves the list as it was.
    Checking { _task: Task<()> },
    Failed(String),
}

struct AddModel {
    models: Entity<Models>,
    input: Entity<InputState>,
    state: State,
}

pub fn open(models: Entity<Models>, window: &mut Window, cx: &mut App) {
    let view = cx.new(|cx| {
        let input = cx.new(|cx| InputState::new(window, cx).placeholder("owner/name, a link, or a file or folder"));
        cx.subscribe_in(&input, window, |this: &mut AddModel, _, event, window, cx| match event {
            InputEvent::PressEnter { .. } => this.submit(window, cx),
            InputEvent::Change => {
                if matches!(this.state, State::Failed(_)) {
                    this.state = State::Waiting;
                }
                cx.notify();
            }
            _ => {}
        })
        .detach();
        AddModel { models, input, state: State::Waiting }
    });
    let shown = view.clone();
    window.open_dialog(cx, move |dialog, _, _| dialog.title("Add a model").w(px(560.0)).on_ok(|_, _, _| false).child(shown.clone()));
    view.update(cx, |this, cx| this.input.update(cx, |input, cx| input.focus(window, cx)));
}

impl AddModel {
    fn source(&self, cx: &App) -> String {
        self.input.read(cx).value().trim().to_string()
    }

    fn submit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let source = self.source(cx);
        if source.is_empty() || matches!(self.state, State::Checking { .. }) {
            return;
        }
        let added = self.models.update(cx, |models, cx| models.add(source, cx));
        let task = cx.spawn_in(window, async move |this, cx| {
            let result = added.await;
            this.update_in(cx, |this, window, cx| match result {
                Ok(model) => {
                    window.close_dialog(cx);
                    window.push_notification(Notification::info(format!("Downloading {}. Once it's done, choose it in the Models panel.", model.name)), cx);
                }
                Err(e) => {
                    this.state = State::Failed(format!("{e:#}"));
                    cx.notify();
                }
            })
            .ok();
        });
        self.state = State::Checking { _task: task };
        cx.notify();
    }

    fn browse(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let input = self.input.clone();
        cx.spawn_in(window, async move |_, cx| {
            let Some(path) = files::pick(files::Kind::Model).await else { return };
            input.update_in(cx, |input, window, cx| input.set_value(path.display().to_string(), window, cx)).ok();
        })
        .detach();
    }
}

impl Render for AddModel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        let checking = matches!(self.state, State::Checking { .. });
        let (status, color) = match &self.state {
            State::Waiting => (String::new(), p.muted),
            State::Checking { .. } => ("Checking the model…".into(), p.muted),
            State::Failed(why) => (format!("This model can't be added: {why}."), p.danger_text),
        };
        layout()
            .child(note(
                "Paste a Hugging Face or ModelScope link, a direct link to an .onnx or .gguf file, or choose a file on this computer. The app works out \
                 what the model does and tells you if it can't run it.",
                cx,
            ))
            .child(note(
                "Aligners must be CTC speech models that write single characters (wav2vec 2.0, HuBERT, w2v-BERT, or an ONNX export). Vocal \
                 separators must be ONNX exports of MDX-Net or RoFormer models. Transcribers must be GGUF models that take sound, with their \
                 mmproj file.",
                cx,
            ))
            .child(
                div()
                    .flex()
                    .gap(px(8.0))
                    .child(div().flex_1().min_w_0().child(Input::new(&self.input).aria_label("Link or path to the model").readonly(checking)))
                    .child(
                        Button::new("add-model-browse")
                            .outline()
                            .icon(IconName::FolderOpen)
                            .label("Browse…")
                            .disabled(checking)
                            .on_click(cx.listener(|this, _, window, cx| this.browse(window, cx))),
                    ),
            )
            .child(div().id("add-model-status").role(Role::Status).aria_label(status.clone()).min_h(px(18.0)).text_color(color).child(status))
            .child(
                buttons()
                    .child(spacer())
                    .child(Button::new("add-model-cancel").outline().label("Cancel").on_click(|_, window, cx| window.close_dialog(cx)))
                    .child(
                        Button::new("add-model-ok")
                            .primary()
                            .icon(IconName::Download)
                            .label("Add and download")
                            .disabled(self.source(cx).is_empty() || checking)
                            .on_click(cx.listener(|this, _, window, cx| this.submit(window, cx))),
                    ),
            )
    }
}
