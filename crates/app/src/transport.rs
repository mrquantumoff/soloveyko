//! Playback, tap sync, the selected word's times, and the tools that shift timings.

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{InputEvent, InputState, NumberInput};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::slider::{Slider, SliderEvent, SliderState};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{Disableable as _, Selectable as _};
use gpui_kit::prelude::*;
use gpui_kit::{Context, Entity, Focusable as _, FontWeight, WeakEntity, Window, div, px};
use soloveyko_core::lyrics::WordRef;
use soloveyko_core::lyrics::ops::{SINGERS, all_lines};

use crate::editor::{Edge, word_at};
use crate::format::{clock, plural};
use crate::models::Models;
use crate::player::RATES;
use crate::prefs;
use crate::session::{Job, Notice, Session};
use crate::theme::palette;
use crate::ui::{divider, even_digits, icon_button};
use crate::workspace::{Redo, Undo, Workspace};

/// A number the user can type.
#[derive(Clone, Copy, PartialEq)]
enum Field {
    Begin,
    End,
    Offset,
    Gap,
}

impl Field {
    const ALL: [Field; 4] = [Field::Begin, Field::End, Field::Offset, Field::Gap];

    fn label(self) -> &'static str {
        match self {
            Field::Begin => "Begin",
            Field::End => "End",
            Field::Offset => "Offset in milliseconds",
            Field::Gap => "Largest gap to fill in milliseconds",
        }
    }

    /// Reads what was typed, or says what the field takes.
    fn parse(self, text: &str) -> Result<f64, &'static str> {
        let number = text.trim().replace(',', ".").parse::<f64>().ok().filter(|n| n.is_finite());
        let (floor, problem) = match self {
            Field::Begin => (0.0, "Begin must be a time in seconds, 0 or more."),
            Field::End => (0.0, "End must be a time in seconds, 0 or more."),
            Field::Offset => (f64::MIN, "The offset must be a number of milliseconds."),
            Field::Gap => (0.0, "The gap must be a number of milliseconds, 0 or more."),
        };
        number.filter(|n| *n >= floor).ok_or(problem)
    }
}

pub struct Transport {
    workspace: WeakEntity<Workspace>,
    session: Entity<Session>,
    models: Entity<Models>,
    inputs: [Entity<InputState>; 4],
    offset_ms: f64,
    gap_ms: f64,
    volume: Entity<SliderState>,
    /// The word whose times the fields show, which stays the target of an edit while it is typed.
    word: Option<WordRef>,
}

impl Transport {
    pub fn new(workspace: WeakEntity<Workspace>, session: Entity<Session>, models: Entity<Models>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let inputs = Field::ALL.map(|field| {
            let input = cx.new(|cx| InputState::new(window, cx));
            cx.subscribe_in(&input, window, move |this, _, event, window, cx| match event {
                InputEvent::PressEnter { .. } | InputEvent::Blur => this.commit(field, window, cx),
                _ => {}
            })
            .detach();
            input
        });
        let volume = cx.new(|cx| SliderState::new().min(0.0).max(1.0).step(0.01).default_value(session.read(cx).player.volume()));
        cx.subscribe(&volume, |this, _, event: &SliderEvent, cx| {
            if let SliderEvent::Change(value) = event {
                let volume = value.end();
                this.session.read(cx).player.set_volume(volume);
                prefs::update(cx, |p| p.volume = volume);
                cx.notify();
            }
        })
        .detach();
        cx.observe_in(&session, window, |this, _, window, cx| {
            this.show_values(window, cx);
            cx.notify();
        })
        .detach();
        cx.observe(&models, |_, _, cx| cx.notify()).detach();
        let mut transport = Transport { workspace, session, models, inputs, offset_ms: 0.0, gap_ms: 300.0, volume, word: None };
        transport.show_values(window, cx);
        transport
    }

    fn value(&self, field: Field, cx: &Context<Self>) -> Option<f64> {
        let word = self.word.as_ref().and_then(|w| word_at(self.session.read(cx).doc(), w));
        match field {
            Field::Begin => word?.begin,
            Field::End => word?.end,
            Field::Offset => Some(self.offset_ms),
            Field::Gap => Some(self.gap_ms),
        }
    }

    /// Shows the current values, leaving alone a field being typed in.
    fn show_values(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let selected = self.session.read(cx).editor.selection.word.clone();
        let same_word = selected == self.word;
        self.word = selected;
        for field in Field::ALL {
            let typing = self.inputs[field as usize].read(cx).focus_handle(cx).is_focused(window);
            if !typing || (!same_word && matches!(field, Field::Begin | Field::End)) {
                self.show_value(field, window, cx);
            }
        }
    }

    fn show_value(&self, field: Field, window: &mut Window, cx: &mut Context<Self>) {
        let text = self.value(field, cx).map(|v| v.to_string()).unwrap_or_default();
        self.inputs[field as usize].update(cx, |input, cx| {
            if input.value() != text {
                input.set_value(text, window, cx);
            }
        });
    }

    fn commit(&mut self, field: Field, window: &mut Window, cx: &mut Context<Self>) {
        let Some(current) = self.value(field, cx) else { return };
        let text = self.inputs[field as usize].read(cx).value();
        match field.parse(&text) {
            Ok(n) if n == current => {}
            Ok(n) => match (field, self.word.clone()) {
                (Field::Offset, _) => self.offset_ms = n,
                (Field::Gap, _) => self.gap_ms = n,
                (Field::Begin, Some(word)) => self.session.update(cx, |s, cx| s.edit(cx, |e| e.set_time(&word, Edge::Begin, n, None))),
                (Field::End, Some(word)) => self.session.update(cx, |s, cx| s.edit(cx, |e| e.set_time(&word, Edge::End, n, None))),
                (_, None) => {}
            },
            Err(problem) => self.session.update(cx, |_, cx| cx.emit(Notice(problem.into()))),
        }
        self.show_value(field, window, cx);
        cx.notify();
    }

    fn number(&self, field: Field, cx: &Context<Self>) -> impl IntoElement {
        div().w(px(58.0)).child(
            NumberInput::new(&self.inputs[field as usize]).stepper(false).accessibility_label(field.label()).disabled(self.value(field, cx).is_none()),
        )
    }

    fn offset(&mut self, lines: Option<Vec<String>>, cx: &mut Context<Self>) {
        let delta = self.offset_ms / 1000.0;
        self.session.update(cx, |s, cx| s.edit(cx, |e| e.offset(delta, lines.as_deref(), None)));
    }
}

impl Render for Transport {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        let session = self.session.read(cx);
        let player = &session.player;
        let playing = player.playing();
        if playing {
            window.request_animation_frame();
        }
        let has_audio = session.song.is_some();
        let tapping = session.editor.tap().is_some();
        let lines = session.editor.selection.lines.clone();
        let word = self.word.as_ref().and_then(|w| word_at(session.doc(), w)).map(|w| w.text.clone());
        let volume = (player.volume() * 100.0).round();
        let rate = player.rate();
        let (can_undo, can_redo, syncing) = (session.editor.can_undo(), session.editor.can_redo(), session.sync.is_some());
        let checking = session.sync.as_ref().is_some_and(|s| s.job == Job::Check);
        let check_blocker = Workspace::check_blocker(session, self.models.read(cx), cx);
        let labelling = session.sync.as_ref().is_some_and(|s| s.job == Job::Label);
        let label_blocker = Workspace::label_blocker(session, self.models.read(cx), cx).map(|(why, _)| why);
        let two_singers = all_lines(session.doc()).iter().any(|l| l.agent == SINGERS[1]);
        let clock_text = div()
            .font(even_digits())
            .text_size(px(12.5))
            .min_w(px(108.0))
            .flex()
            .gap(px(5.0))
            .whitespace_nowrap()
            .child(clock(player.time()))
            .child(div().text_color(p.muted).child(format!("/ {}", clock(session.duration()))));

        let speed = {
            let session = self.session.clone();
            Button::new("speed")
                .ghost()
                .label(format!("{rate}×"))
                .dropdown_caret(true)
                .tooltip("Playback speed; pitch stays the same")
                .accessibility_label("Playback speed")
                .dropdown_menu(move |menu, _, _| {
                    RATES.into_iter().fold(menu.min_w(px(90.0)), |menu, option| {
                        let session = session.clone();
                        menu.item(PopupMenuItem::new(format!("{option}×")).checked(option == rate).on_click(move |_, _, cx| {
                            session.update(cx, |s, cx| {
                                s.player.set_rate(option);
                                cx.notify();
                            });
                        }))
                    })
                })
        };
        let volume = div()
            .id("volume")
            .flex()
            .items_center()
            .gap(px(8.0))
            .text_size(px(11.0))
            .text_color(p.muted)
            .child("Vol")
            .child(div().w(px(56.0)).child(Slider::new(&self.volume).accessibility_label("Volume")))
            .tooltip(move |window, cx| Tooltip::new(format!("Volume {volume}%")).build(window, cx));
        let label = |text: &'static str| div().text_size(px(11.0)).text_color(p.muted).font_weight(FontWeight::MEDIUM).child(text);
        let tool = || div().flex().flex_none().items_center().gap(px(5.0));
        let small = |id: &'static str, text: String, tooltip: &'static str| Button::new(id).secondary().px(px(7.0)).label(text).tooltip(tooltip);
        let no_offset = self.offset_ms == 0.0;

        // On a narrow window these scroll sideways; undo and redo stay in view.
        let tools = div()
            .id("transport")
            .flex_1()
            .min_w_0()
            .h_full()
            .flex()
            .items_center()
            .gap(px(5.0))
            .overflow_x_scroll()
            .child(
                Button::new("play")
                    .primary()
                    .size(px(36.0))
                    .rounded(px(999.0))
                    .icon(if playing { IconName::Pause } else { IconName::Play })
                    .accessibility_label(if playing { "Pause" } else { "Play" })
                    .tooltip("Play/pause (Space)")
                    .disabled(!has_audio)
                    .on_click(cx.listener(|this, _, _, cx| this.session.update(cx, |s, cx| s.toggle_play(cx)))),
            )
            .child(clock_text)
            .child(speed)
            .child(volume)
            .child(divider(cx))
            .child(
                Button::new("tap")
                    .secondary()
                    .px(px(7.0))
                    .icon(IconName::Pointer)
                    .label(if tapping { "Stop tapping" } else { "Tap sync" })
                    .selected(tapping)
                    .disabled(!has_audio && !tapping)
                    .tooltip("Tap sync: press Space or J on each word; hold for sustained words. Esc stops.")
                    .on_click(cx.listener(|this, _, _, cx| this.session.update(cx, |s, cx| s.toggle_tap(cx)))),
            )
            .child(
                small("realign", if lines.len() > 1 { format!("Re-align {}", plural(lines.len(), "line")) } else { "Re-align".into() }, "Re-run alignment on the selected lines only")
                    .icon(IconName::RefreshCw)
                    .disabled(lines.is_empty() || syncing)
                    .on_click(cx.listener(|this, _, window, cx| {
                        let lines = this.session.read(cx).editor.selection.lines.clone();
                        this.workspace.update(cx, |w, cx| w.sync(Some(lines), window, cx)).ok();
                    })),
            )
            .child(
                Button::new("check")
                    .secondary()
                    .px(px(7.0))
                    .icon(IconName::SpellCheck)
                    .label("Check lyrics")
                    .tooltip(check_blocker.unwrap_or_else(|| "Look for wrong, missing and extra words by listening to the song".into()))
                    .loading(checking)
                    .disabled(syncing && !checking)
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.workspace.update(cx, |w, cx| w.check(window, cx)).ok();
                    })),
            )
            .child(
                Button::new("label-singers")
                    .secondary()
                    .px(px(7.0))
                    .icon(IconName::UsersRound)
                    .label("Label singers")
                    .tooltip(label_blocker.unwrap_or_else(|| "Mark which of two singers sings each line, by the sound of their voices. Only for songs with two".into()))
                    .loading(labelling)
                    .disabled(syncing && !labelling)
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.workspace.update(cx, |w, cx| w.label_singers(window, cx)).ok();
                    })),
            )
            .when(two_singers, |tools| {
                tools.child(
                    icon_button("swap-singers", IconName::ArrowLeftRight, "Swap singers v1 and v2")
                        .on_click(cx.listener(|this, _, _, cx| this.session.update(cx, |s, cx| s.edit(cx, |e| e.swap_singers())))),
                )
            })
            .child(divider(cx))
            .child(
                div()
                    .min_w(px(100.0))
                    .max_w(px(160.0))
                    .truncate()
                    .font_weight(if word.is_some() { FontWeight::BOLD } else { FontWeight::MEDIUM })
                    .text_color(if word.is_some() { p.text } else { p.faint })
                    .child(word.unwrap_or_else(|| "No word selected".into())),
            )
            .child(tool().child(label("Begin")).child(self.number(Field::Begin, cx)))
            .child(tool().child(label("End")).child(self.number(Field::End, cx)))
            .child(div().flex_1())
            .child(
                tool()
                    .child(self.number(Field::Offset, cx))
                    .child(label("ms"))
                    .child(small("offset-all", "Offset all".into(), "Shift every timing in the song").disabled(no_offset).on_click(cx.listener(|this, _, _, cx| this.offset(None, cx))))
                    .when(!lines.is_empty(), |tool| {
                        tool.child(
                            small("offset-lines", "Selected".into(), "Shift only the selected lines")
                                .disabled(no_offset)
                                .on_click(cx.listener(move |this, _, _, cx| this.offset(Some(lines.clone()), cx))),
                        )
                    }),
            )
            .child(
                tool().child(self.number(Field::Gap, cx)).child(label("ms")).child(
                    small("fill-gaps", "Fill gaps".into(), "Extend each word to the next word's start when the gap is shorter than this").on_click(cx.listener(|this, _, _, cx| {
                        let gap = this.gap_ms / 1000.0;
                        this.session.update(cx, |s, cx| s.edit(cx, |e| e.fill_gaps(gap)));
                    })),
                ),
            );

        div()
            .size_full()
            .flex()
            .items_center()
            .gap(px(6.0))
            .px(px(12.0))
            .border_b_1()
            .border_color(p.border)
            .child(tools)
            .child(icon_button("undo", IconName::Undo2, "Undo (Ctrl+Z)").disabled(!can_undo).on_click(|_, window, cx| window.dispatch_action(Box::new(Undo), cx)))
            .child(icon_button("redo", IconName::Redo2, "Redo (Ctrl+Shift+Z)").disabled(!can_redo).on_click(|_, window, cx| window.dispatch_action(Box::new(Redo), cx)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_numbers_are_checked() {
        assert_eq!(Field::Begin.parse(" 1,25 "), Ok(1.25));
        assert_eq!(Field::Offset.parse("-40"), Ok(-40.0));
        assert_eq!(Field::Gap.parse("-1"), Err("The gap must be a number of milliseconds, 0 or more."));
        assert_eq!(Field::End.parse("soon"), Err("End must be a time in seconds, 0 or more."));
        assert_eq!(Field::Offset.parse("inf"), Err("The offset must be a number of milliseconds."));
    }
}
