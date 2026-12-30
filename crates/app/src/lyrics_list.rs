//! The lyrics as rows of word chips, grouped into sections.

use std::sync::Arc;

use gpui_kit::assets::IconName;
use gpui_kit::base::Button as PlainButton;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{Escape, Input, InputEvent, InputState};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::scroll::Scrollbar;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{Disableable as _, Icon, Sizable as _, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::{
    AnyElement, ClickEvent, Context, Entity, FocusHandle, Focusable as _, FontWeight, HighlightStyle, ListAlignment, ListOffset, ListState, Modifiers,
    MouseButton, MouseMoveEvent, Pixels, Point, Role, SharedString, StrikethroughStyle, StyledText, Subscription, Toggled, WeakEntity, Window, div, list,
    px, relative,
};
use soloveyko_core::aligner::chance;
use soloveyko_core::lyrics::ops::{EditOp, SINGERS, all_lines, find_line, is_empty_line, lane_words, overlapping};
use soloveyko_core::lyrics::plain::line_to_text;
use soloveyko_core::lyrics::{Agent, LOW_CONFIDENCE, Lane, Line, LyricsDoc, Section, WordRef};
use soloveyko_core::words::Correction;

use crate::corrections::{Mark, anchor, describe, difference};
use crate::editor::{Editor, line_words};
use crate::format::plural;
use crate::models::Models;
use crate::session::{Job, Session};
use crate::theme::{Palette, palette};
use crate::ui::{even_digits, icon_button};
use crate::workspace::Workspace;

const SONG_PARTS: [&str; 7] = ["Intro", "Verse", "PreChorus", "Chorus", "Bridge", "Hook", "Outro"];
const HEADER_HEIGHT: f32 = 40.0;
const TOP_SECTION: &str = "top-section";
const ACTION_SIZE: f32 = 26.0;
const ACTIONS: usize = 6;

/// One row of the list.
#[derive(Debug, Clone, PartialEq)]
enum Item {
    /// A section's header, by its index.
    Section(usize),
    Line {
        id: String,
        section: usize,
        /// Counted from 1 through the whole song.
        number: usize,
    },
    /// Something a check found, by its number, beside the line it is about.
    Correction { index: usize, section: usize },
}

/// Where a correction stands to its line.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Before,
    At,
    After,
    /// Below the lines that take its place. Added while it is still there, they stay in its section.
    Last,
}

impl Place {
    const BELOW: [Self; 3] = [Place::At, Place::After, Place::Last];

    fn of(edit: &EditOp) -> Self {
        match edit {
            EditOp::InsertLine { after: Some(_), .. } => Place::After,
            EditOp::InsertLine { .. } => Place::Before,
            EditOp::DeleteLine { .. } => Place::Last,
            _ => Place::At,
        }
    }
}

fn items(doc: &LyricsDoc, corrections: &[(usize, Correction)]) -> Vec<Item> {
    let mut items = Vec::new();
    // Changes to a line stand below it, lines that are missing where they would go.
    let beside = |line: &str, section: usize, place: Place| {
        let of_line = corrections.iter().filter(|(_, c)| anchor(&c.edit) == Some(line) && Place::of(&c.edit) == place);
        of_line.map(|&(index, ..)| Item::Correction { index, section }).collect::<Vec<_>>()
    };
    let mut number = 0;
    for (section, Section { lines, .. }) in doc.sections.iter().enumerate() {
        items.push(Item::Section(section));
        for line in lines {
            number += 1;
            items.extend(beside(&line.id, section, Place::Before));
            items.push(Item::Line { id: line.id.clone(), section, number });
            items.extend(Place::BELOW.into_iter().flat_map(|place| beside(&line.id, section, place)));
        }
    }
    items
}

/// The lines a click on a line's number selects: Ctrl toggles it, Shift extends from the first selected one.
pub fn click_selection(doc: &LyricsDoc, selected: &[String], line: &str, modifiers: Modifiers) -> Vec<String> {
    if let (true, Some(first)) = (modifiers.shift, selected.first()) {
        let ids: Vec<&String> = all_lines(doc).into_iter().map(|l| &l.id).collect();
        let at = |id: &str| ids.iter().position(|i| *i == id).unwrap_or(0);
        let (a, b) = (at(first), at(line));
        return ids[a.min(b)..=a.max(b)].iter().map(|id| id.to_string()).collect();
    }
    if !(modifiers.control || modifiers.platform) {
        return vec![line.to_string()];
    }
    let mut lines = selected.to_vec();
    match lines.iter().position(|l| l == line) {
        Some(at) => {
            lines.remove(at);
        }
        None => lines.push(line.to_string()),
    }
    lines
}

/// The line to go on from when no correction follows the one that was in `row`: the one it stood beside, or what took its place.
fn line_beside(items: &[Item], row: usize) -> Option<(usize, &str)> {
    let mut lines = items.iter().enumerate().filter_map(|(row, item)| match item {
        Item::Line { id, .. } => Some((row, id.as_str())),
        _ => None,
    });
    lines.clone().find(|(at, _)| at + 1 >= row).or_else(|| lines.next_back())
}

struct Editing {
    line: String,
    /// The line's text before.
    text: String,
    input: Entity<InputState>,
    _subscription: Subscription,
}

pub struct LyricsList {
    workspace: WeakEntity<Workspace>,
    session: Entity<Session>,
    models: Entity<Models>,
    /// The document `items` was built from.
    doc: Arc<LyricsDoc>,
    /// What a check found, by number.
    corrections: Vec<(usize, Correction)>,
    items: Vec<Item>,
    list: ListState,
    editing: Option<Editing>,
    /// The line under the pointer.
    hovered: Option<String>,
    /// The word last scrolled to, so scrolling away from it sticks.
    revealed: Option<WordRef>,
    /// Where a suggestion was clicked away, until the pointer moves. The row that took its place is under it now.
    settled_at: Option<Point<Pixels>>,
    /// The line whose number the keyboard goes on from when no suggestion follows.
    resume: Option<(String, FocusHandle)>,
}

impl LyricsList {
    pub fn new(workspace: WeakEntity<Workspace>, session: Entity<Session>, models: Entity<Models>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.observe_in(&session, window, Self::refresh).detach();
        cx.observe(&models, |_, _, cx| cx.notify()).detach();
        let doc = session.read(cx).doc().clone();
        let items = items(&doc, &[]);
        let list = ListState::new(items.len(), ListAlignment::Top, px(100.0));
        LyricsList {
            workspace,
            session,
            models,
            doc,
            corrections: Vec::new(),
            items,
            list,
            editing: None,
            hovered: None,
            revealed: None,
            settled_at: None,
            resume: None,
        }
    }

    fn refresh(&mut self, session: Entity<Session>, window: &mut Window, cx: &mut Context<Self>) {
        let editor = &session.read(cx).editor;
        let corrections = session.read(cx).corrections();
        if !Arc::ptr_eq(&self.doc, editor.doc()) || corrections != self.corrections {
            // Of a new check, unlike one that was undone while others are left.
            let new = !corrections.iter().any(|c| self.corrections.contains(c));
            self.doc = editor.doc().clone();
            self.corrections = corrections;
            let items = items(&self.doc, &self.corrections);
            // Only the rows that changed place are measured again, so the list keeps its scroll position.
            let same = |(a, b): &(&Item, &Item)| a == b;
            let head = self.items.iter().zip(&items).take_while(same).count();
            let room = self.items.len().min(items.len()) - head;
            let tail = self.items.iter().rev().zip(items.iter().rev()).take(room).take_while(same).count();
            if head + tail < self.items.len().max(items.len()) {
                self.list.splice(head..self.items.len() - tail, items.len() - tail - head);
            }
            let known = |item: &Item| matches!(item, Item::Line { id, .. } if find_line(&self.doc, id).is_some());
            if !self.items.iter().any(known) {
                // These are other lyrics, which are read from the start.
                self.list.scroll_to(ListOffset::default());
            }
            self.items = items;
            if let (true, Some(first)) = (new, self.correction_rows().next()) {
                self.reveal_in_context(first);
            }
        }
        let target = editor.tap().and_then(|t| t.next.clone()).or_else(|| editor.selection.word.clone());
        if target != self.revealed {
            if let Some(word) = &target {
                self.reveal(&word.line_id);
            }
            self.revealed = target;
        }
        // Other lyrics may have taken the place of these.
        if self.editing.as_ref().is_some_and(|e| find_line(&self.doc, &e.line).is_none_or(|l| line_to_text(l) != e.text)) {
            self.editing = None;
            session.update(cx, |s, _| s.typing = false);
            window.blur(cx);
        }
        cx.notify();
    }

    fn reveal(&self, line: &str) {
        if let Some(index) = self.items.iter().position(|i| matches!(i, Item::Line { id, .. } if id == line)) {
            self.reveal_row(index);
        }
    }

    /// The rows of the corrections.
    fn correction_rows(&self) -> impl Iterator<Item = usize> {
        self.items.iter().enumerate().filter(|(_, i)| matches!(i, Item::Correction { .. })).map(|(row, _)| row)
    }

    fn reveal_row(&self, index: usize) {
        self.list.scroll_to_reveal_item(index);
        // Keep the row clear of the section header that stays on top.
        let covered = self.list.bounds_for_item(index).map(|b| self.list.viewport_bounds().top() + px(HEADER_HEIGHT) - b.top());
        if let Some(covered) = covered.filter(|c| *c > px(0.0)) {
            self.list.scroll_by(-covered);
        }
    }

    fn reveal_in_context(&self, row: usize) {
        if self.list.bounds_for_item(row).is_some() {
            return self.reveal_row(row);
        }
        // How far down a row is, is known only once it was drawn. The rows before this one show what it is about.
        self.list.scroll_to(ListOffset { item_ix: row.saturating_sub(2), offset_in_item: px(0.0) });
    }

    fn edit(&self, cx: &mut Context<Self>, change: impl FnOnce(&mut Editor)) {
        self.session.update(cx, |s, cx| s.edit(cx, change));
    }

    fn start_editing(&mut self, line_id: &str, window: &mut Window, cx: &mut Context<Self>) {
        // The line that was open keeps what was typed.
        self.finish_editing(true, window, cx);
        let Some(text) = find_line(self.session.read(cx).doc(), line_id).map(line_to_text) else { return };
        let input = cx.new(|cx| InputState::new(window, cx).placeholder("Type lyrics; (parentheses) become backing vocals").default_value(text.clone()));
        input.update(cx, |input, cx| input.focus(window, cx));
        let subscription = cx.subscribe_in(&input, window, |this, input, event, window, cx| match event {
            InputEvent::PressEnter { .. } | InputEvent::Blur => this.finish_editing(true, window, cx),
            InputEvent::Change => {
                let typing = this.editing.as_ref().is_some_and(|e| input.read(cx).value() != e.text);
                this.session.update(cx, |s, _| s.typing = typing);
            }
            _ => {}
        });
        self.editing = Some(Editing { line: line_id.to_string(), text, input, _subscription: subscription });
        cx.notify();
    }

    fn finish_editing(&mut self, keep: bool, window: &mut Window, cx: &mut Context<Self>) {
        let Some(editing) = self.editing.take() else { return };
        self.session.update(cx, |s, _| s.typing = false);
        if editing.input.read(cx).focus_handle(cx).is_focused(window) {
            window.blur(cx);
        }
        if keep {
            let text = editing.input.read(cx).value().trim().to_string();
            self.edit(cx, |e| e.edit_line(&editing.line, &text));
        }
        cx.notify();
    }

    fn add_line(&mut self, after: Option<&str>, window: &mut Window, cx: &mut Context<Self>) {
        let mut id = String::new();
        self.edit(cx, |e| id = e.insert_line(after));
        // The list hears about the new line only after this update, and has to show it now.
        self.refresh(self.session.clone(), window, cx);
        self.start_editing(&id, window, cx);
        self.reveal(&id);
    }

    fn row(&mut self, index: usize, _: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        match self.items.get(index).cloned() {
            Some(Item::Section(section)) => self.section_header(section, "section", cx),
            Some(Item::Line { id, section, number }) => self.line_row(&id, section, number, cx),
            Some(Item::Correction { index: which, .. }) => self.correction_row(index, which, cx),
            None => div().into_any_element(),
        }
    }

    /// The section whose rows are at the top of the list.
    fn top_section(&self) -> Option<usize> {
        match self.items.get(self.list.logical_scroll_top().item_ix)? {
            Item::Section(section) | Item::Line { section, .. } | Item::Correction { section, .. } => Some(*section),
        }
    }

    fn agent_menu(&self, id: SharedString, label: SharedString, shown: SharedString, lines: Vec<String>, current: Option<String>) -> impl IntoElement {
        let options = agent_options(&self.doc.agents);
        let session = self.session.clone();
        Button::new(id).ghost().xsmall().h(px(22.0)).label(shown).dropdown_caret(true).accessibility_label(label).dropdown_menu(move |menu, _, _| {
            options.iter().fold(menu.min_w(px(80.0)), |menu, agent| {
                let (session, lines, agent) = (session.clone(), lines.clone(), agent.clone());
                let item = PopupMenuItem::new(agent.clone()).checked(current.as_ref() == Some(&agent));
                menu.item(item.on_click(move |_, _, cx| session.update(cx, |s, cx| s.edit(cx, |e| e.set_agent(&lines, &agent)))))
            })
        })
    }

    fn section_header(&self, index: usize, id: &'static str, cx: &mut Context<Self>) -> AnyElement {
        let p = palette(cx);
        let Some(section) = self.doc.sections.get(index) else { return div().into_any_element() };
        let part = section.song_part.clone();
        let agent = section.lines.first().map(|l| l.agent.clone()).filter(|a| section.lines.iter().all(|l| l.agent == *a));
        let session = self.session.clone();
        let current = part.clone();
        let custom = part.clone().filter(|p| !SONG_PARTS.contains(&p.as_str()));
        let part_menu = Button::new((id, index))
            .ghost()
            .xsmall()
            .h(px(22.0))
            .label(part.as_deref().unwrap_or("Section").to_uppercase())
            .font_weight(FontWeight::EXTRA_BOLD)
            .text_color(p.muted)
            .dropdown_caret(true)
            .accessibility_label("Song part")
            .dropdown_menu(move |menu, _, _| {
                let options = std::iter::once(None).chain(custom.clone().map(Some)).chain(SONG_PARTS.map(|p| Some(p.to_string())));
                options.fold(menu.min_w(px(120.0)), |menu, option| {
                    let session = session.clone();
                    let item = PopupMenuItem::new(option.clone().unwrap_or_else(|| "Section".into())).checked(option == current);
                    menu.item(item.on_click(move |_, _, cx| session.update(cx, |s, cx| s.edit(cx, |e| e.set_song_part(index, option.clone())))))
                })
            });
        let shown = agent.clone().unwrap_or_else(|| "mixed".into());
        let lines = section.lines.iter().map(|l| l.id.clone()).collect();
        div()
            .w_full()
            .h(px(HEADER_HEIGHT))
            .flex()
            .items_center()
            .gap(px(6.0))
            .px(px(12.0))
            .bg(p.bg)
            .border_b_1()
            .border_color(p.border)
            .child(part_menu)
            .child(self.agent_menu(format!("{id}-singer-{index}").into(), "Singer of every line in this section".into(), shown.into(), lines, agent))
            // Only the header that stays on top has them, because they are about the whole song.
            .when(id == TOP_SECTION, |header| header.child(div().flex_1()).child(self.singer_tools(cx)))
            .into_any_element()
    }

    /// Tells the singers of the whole song apart, and swaps them.
    fn singer_tools(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let session = self.session.read(cx);
        let job = session.sync.as_ref().map(|s| s.job);
        let blocker = Workspace::label_blocker(session, self.models.read(cx), cx).map(|(why, _)| why);
        let two = all_lines(&self.doc).iter().any(|l| l.agent == SINGERS[1]);
        div()
            .flex()
            .items_center()
            .gap(px(4.0))
            .when(two, |tools| {
                tools.child(icon_button("swap-singers", IconName::ArrowLeftRight, "Swap singers v1 and v2").small().on_click(cx.listener(|this, _, _, cx| this.edit(cx, Editor::swap_singers))))
            })
            .child(
                Button::new("label-singers")
                    .ghost()
                    .small()
                    .icon(IconName::UsersRound)
                    .label("Label singers")
                    .tooltip(blocker.unwrap_or_else(|| "Mark which of two singers sings each line, by the sound of their voices. Only for songs with two".into()))
                    .loading(job == Some(Job::Label))
                    .disabled(job.is_some_and(|j| j != Job::Label))
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.workspace.update(cx, |w, cx| w.label_singers(window, cx)).ok();
                    })),
            )
    }

    fn line_row(&self, id: &str, section: usize, number: usize, cx: &mut Context<Self>) -> AnyElement {
        let p = palette(cx);
        let Some(line) = find_line(&self.doc, id) else { return div().into_any_element() };
        let editor = &self.session.read(cx).editor;
        let selected = editor.selection.lines.contains(&line.id);
        let split_at = editor.selection.word.as_ref().filter(|w| w.line_id == line.id && w.lane == Lane::Main).map_or(0, |w| w.index);
        let editing = self.editing.as_ref().filter(|e| e.line == line.id);

        let content = if let Some(editing) = editing {
            div()
                .flex_1()
                .on_action(cx.listener(|this, _: &Escape, window, cx| this.finish_editing(false, window, cx)))
                .child(Input::new(&editing.input).small().aria_label(format!("Text of line {number}")))
                .into_any_element()
        } else if is_empty_line(line) {
            let id = line.id.clone();
            let hint = Button::new(SharedString::from(format!("type-{id}"))).text().small().text_color(p.faint);
            let hint = hint.label("Type lyrics; (parentheses) become backing vocals");
            div().flex_1().child(hint.on_click(cx.listener(move |this, _, window, cx| this.start_editing(&id, window, cx)))).into_any_element()
        } else {
            self.words(line, cx).into_any_element()
        };

        let number_button = {
            let id = line.id.clone();
            PlainButton::new(SharedString::from(format!("number-{id}")))
                .h(px(22.0))
                .w(px(30.0))
                .line_height(relative(1.25))
                .font(even_digits())
                .text_xs()
                .text_color(if selected { p.accent_text } else { p.faint })
                .cursor_pointer()
                .hover(|s| s.text_color(p.text))
                .focus_visible(|s| s.border_1().border_color(p.accent))
                .child(number.to_string())
                .aria_toggled(if selected { Toggled::True } else { Toggled::False })
                .accessibility_label(format!("Line {number}"))
                .tooltip(|window, cx| Tooltip::new("Select line (Shift/Ctrl to extend)").build(window, cx))
                .when_some(self.resume.as_ref().filter(|(line, _)| *line == id), |b, (_, focus)| b.track_focus(focus))
                .on_mouse_down(MouseButton::Left, |_, window, _| window.prevent_default())
                .on_click(cx.listener(move |this, event: &ClickEvent, _, cx| {
                    let selection = &this.session.read(cx).editor.selection;
                    let lines = click_selection(&this.doc, &selection.lines, &id, event.modifiers());
                    this.edit(cx, |e| e.select_lines(lines));
                }))
        };
        // A row's buttons take longer to draw than its words, so only the rows that show them have them.
        let actions = if selected || editing.is_some() || self.hovered.as_deref() == Some(id) {
            self.actions(line, section, number, split_at, cx).into_any_element()
        } else {
            div().size_full().into_any_element()
        };

        div()
            .w_full()
            .px(px(8.0))
            .py(px(1.0))
            .child(
                div()
                    .id(SharedString::from(format!("row-{id}")))
                    .on_hover(cx.listener({
                        let id = line.id.clone();
                        move |this, over: &bool, _, cx| {
                            if *over {
                                this.hovered = Some(id.clone());
                            } else if this.hovered.as_ref() == Some(&id) {
                                this.hovered = None;
                            }
                            cx.notify();
                        }
                    }))
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .py(px(4.0))
                    .pl(px(2.0))
                    .pr(px(8.0))
                    .rounded(px(10.0))
                    .map(|row| if selected { row.bg(p.accent_soft) } else { row.hover(|s| s.bg(p.hover)) })
                    .child(
                        div().flex().flex_none().items_center().w(px(78.0)).child(number_button).child(self.agent_menu(
                            format!("singer-{id}").into(),
                            format!("Line {number} singer").into(),
                            line.agent.clone().into(),
                            vec![line.id.clone()],
                            Some(line.agent.clone()),
                        )),
                    )
                    .child(content)
                    .child(div().flex_none().w(px(ACTION_SIZE * ACTIONS as f32)).h(px(ACTION_SIZE)).child(actions)),
            )
            .into_any_element()
    }

    fn correction_row(&self, row: usize, which: usize, cx: &mut Context<Self>) -> AnyElement {
        let p = palette(cx);
        let Some((_, correction)) = self.corrections.iter().find(|(i, _)| *i == which) else { return div().into_any_element() };
        // Counted anew as they go, so the focus moves on to the next one when a button's row disappears.
        let nth = self.correction_rows().take_while(|r| *r < row).count();
        let id = |what: &str| SharedString::from(format!("{what}-correction-{nth}"));
        let (icon, name) = match &correction.edit {
            EditOp::InsertLine { .. } => (IconName::Plus, "Add"),
            EditOp::DeleteLine { .. } => (IconName::Minus, "Remove"),
            _ => (IconName::Pencil, "Change"),
        };
        let what = describe(correction);
        let (text, marks) = difference(correction);
        let marks = marks.into_iter().map(|(range, mark)| {
            let style = match mark {
                Mark::Removed => HighlightStyle {
                    color: Some(p.danger_text),
                    background_color: Some(p.danger_soft),
                    strikethrough: Some(StrikethroughStyle { thickness: px(1.0), color: None }),
                    ..Default::default()
                },
                Mark::Added => HighlightStyle { color: Some(p.ok), background_color: Some(p.ok_soft), font_weight: Some(FontWeight::SEMIBOLD), ..Default::default() },
            };
            (range, style)
        });
        let words = StyledText::new(text).with_highlights(marks);
        let at = correction.at;
        let word = correction.now.as_ref().and_then(|_| line_words(find_line(&self.doc, anchor(&correction.edit)?)?).next());
        let settle = |id: SharedString, label: &'static str, change: Settle| {
            Button::new(id)
                .xsmall()
                .h(px(24.0))
                .label(label)
                .accessibility_label(format!("{label}: {what}"))
                .on_click(cx.listener(move |this, event, window, cx| this.settle(&[which], change, event, window, cx)))
        };
        div()
            .w_full()
            .px(px(8.0))
            .py(px(2.0))
            .child(
                div()
                    .id(id("row"))
                    .role(Role::Group)
                    .aria_label(format!("Suggestion: {what}"))
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .py(px(3.0))
                    .pl(px(9.0))
                    .pr(px(7.0))
                    .rounded(px(10.0))
                    .bg(p.card)
                    .border_1()
                    .border_color(p.info.opacity(0.45))
                    .child(
                        div()
                            .flex()
                            .flex_none()
                            .items_center()
                            .gap(px(5.0))
                            .w(px(70.0))
                            .text_size(px(11.0))
                            .text_color(p.muted)
                            .child(Icon::new(icon).xsmall())
                            .child(name),
                    )
                    .child(
                        PlainButton::new(id("play"))
                            .flex_1()
                            .min_w_0()
                            .min_h(px(26.0))
                            .justify_start()
                            .line_height(relative(1.5))
                            .rounded(px(6.0))
                            .border_1()
                            .border_color(p.card.opacity(0.0))
                            .focus_visible(|s| s.border_color(p.info))
                            .cursor_pointer()
                            .accessibility_label(format!("Go to: {what}"))
                            .child(div().w_full().min_w_0().child(words))
                            .on_mouse_down(MouseButton::Left, |_, window, _| window.prevent_default())
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.session.update(cx, |s, cx| match (&word, at) {
                                    (Some(word), _) => s.go_to_word(word.clone(), at, cx),
                                    (None, Some(at)) => s.seek(at, cx),
                                    (None, None) => {}
                                });
                            })),
                    )
                    .child(settle(id("accept"), "Accept", Session::accept).secondary())
                    .child(settle(id("dismiss"), "Dismiss", Session::dismiss).ghost()),
            )
            .into_any_element()
    }

    fn settle(&mut self, which: &[usize], change: Settle, event: &ClickEvent, window: &mut Window, cx: &mut Context<Self>) {
        let row = self.items.iter().position(|i| matches!(i, Item::Correction { index, .. } if which.contains(index)));
        let nth = row.map(|row| self.correction_rows().take_while(|r| *r < row).count());
        self.session.update(cx, |s, cx| change(s, which, cx));
        self.settled_at = (!event.is_keyboard()).then_some(event.position());
        self.refresh(self.session.clone(), window, cx);
        let (Some(row), Some(nth), true) = (row, nth, event.is_keyboard()) else { return };
        if let Some(next) = self.correction_rows().nth(nth) {
            // It has the focus now, and may be out of view.
            self.reveal_in_context(next);
        } else if let Some((row, id)) = line_beside(&self.items, row) {
            // The button is gone, and the keyboard must not start over from the top bar.
            let focus = cx.focus_handle();
            self.resume = Some((id.to_string(), focus.clone()));
            self.reveal_in_context(row);
            focus.focus(window, cx);
        }
    }

    /// What is left of a check, above the list.
    fn correction_bar(&self, count: usize, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let p = palette(cx);
        let all = |id: &'static str, label: &'static str, change: Settle| {
            Button::new(id).small().label(label).accessibility_label(format!("{label} suggestions")).on_click(cx.listener(move |this, event, window, cx| {
                let open: Vec<usize> = this.corrections.iter().map(|(i, _)| *i).collect();
                this.settle(&open, change, event, window, cx);
            }))
        };
        div()
            .flex()
            .flex_none()
            .items_center()
            .gap(px(8.0))
            .h(px(HEADER_HEIGHT))
            .px(px(16.0))
            .bg(p.raised)
            .border_b_1()
            .border_color(p.border)
            .child(div().id("corrections-count").role(Role::Status).flex_1().min_w_0().truncate().font_weight(FontWeight::SEMIBOLD).child(plural(count, "suggestion")))
            .child(all("accept-all", "Accept all", Session::accept).secondary())
            .child(all("dismiss-all", "Dismiss all", Session::dismiss).ghost())
    }

    /// The buttons at the end of a line's row.
    fn actions(&self, line: &Line, section: usize, number: usize, split_at: usize, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let first_in_section = self.doc.sections[section].lines[0].id == line.id;
        let last = all_lines(&self.doc).last().is_some_and(|l| l.id == line.id);
        let actions: [_; ACTIONS] = [
            (IconName::Pencil, "Edit text (double-click)", true, LineAction::Edit),
            (IconName::Split, "Split before the selected word", split_at > 0, LineAction::Split(split_at)),
            (IconName::Merge, "Merge with next line", !last, LineAction::Merge),
            (
                IconName::SeparatorHorizontal,
                if first_in_section { "Join with previous section" } else { "Start a new section here" },
                number > 1,
                LineAction::ToggleSection,
            ),
            (IconName::Plus, "Insert line below", true, LineAction::Insert),
            (IconName::Trash, "Delete line", true, LineAction::Delete),
        ];
        div().flex().children(actions.into_iter().enumerate().map(|(i, (icon, label, enabled, action))| {
            let id = line.id.clone();
            icon_button(SharedString::from(format!("action-{i}-{id}")), icon, label)
                .xsmall()
                .size(px(ACTION_SIZE))
                .disabled(!enabled)
                .on_click(cx.listener(move |this, event: &ClickEvent, window, cx| {
                    if event.is_keyboard() || !this.settled_at.is_some_and(|at| same_place(at, event.position())) {
                        this.act(action, &id, window, cx);
                    }
                }))
        }))
    }

    fn act(&mut self, action: LineAction, line: &str, window: &mut Window, cx: &mut Context<Self>) {
        match action {
            LineAction::Edit => self.start_editing(line, window, cx),
            LineAction::Split(at) => self.edit(cx, |e| e.split_line(line, at)),
            LineAction::Merge => self.edit(cx, |e| e.merge_next(line)),
            LineAction::ToggleSection => self.edit(cx, |e| e.toggle_section_break(line)),
            LineAction::Insert => self.add_line(Some(line), window, cx),
            LineAction::Delete => self.edit(cx, |e| e.delete_line(line)),
        }
    }

    fn words(&self, line: &Line, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        let id = line.id.clone();
        let background = (!line.background.is_empty()).then(|| {
            div().flex().flex_wrap().gap(px(4.0)).ml(px(6.0)).pl(px(8.0)).border_l_2().border_color(p.border_strong).children(self.chips(line, Lane::Bg, cx))
        });
        div()
            .id(SharedString::from(format!("words-{id}")))
            .flex_1()
            .min_w_0()
            .min_h(px(28.0))
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(4.0))
            .children(self.chips(line, Lane::Main, cx))
            .children(background)
            .on_click(cx.listener(move |this, event: &ClickEvent, window, cx| {
                if event.click_count() == 2 {
                    this.start_editing(&id, window, cx);
                }
            }))
    }

    fn chips(&self, line: &Line, lane: Lane, cx: &mut Context<Self>) -> Vec<PlainButton> {
        let p = palette(cx);
        let words = lane_words(line, lane);
        let overlaps = overlapping(words);
        let editor = &self.session.read(cx).editor;
        let chip = |(index, word): (usize, &soloveyko_core::lyrics::Word)| {
            let at = WordRef { line_id: line.id.clone(), lane, index };
            let state = ChipState {
                selected: editor.selection.word.as_ref() == Some(&at) || editor.selection.words.contains(&at),
                next_tap: editor.tap().is_some_and(|t| t.next.as_ref() == Some(&at)),
                untimed: word.begin.is_none(),
                confidence: editor.confidence(&at),
                overlaps: overlaps[index],
                backing: lane == Lane::Bg,
            };
            let time = |t: Option<f64>| t.map_or("–".into(), |t| format!("{t:.3}"));
            let begin = word.begin;
            let tooltip: SharedString = state.tooltip(&time(word.begin), &time(word.end)).into();
            state
                .style(PlainButton::new(SharedString::from(format!("chip-{}-{lane:?}-{index}", line.id))), p)
                .child(SharedString::from(word.text.clone()))
                .aria_toggled(if state.selected { Toggled::True } else { Toggled::False })
                .accessibility_label(state.describe(&word.text))
                .tooltip(move |window, cx| Tooltip::new(tooltip.clone()).build(window, cx))
                // Taking focus from a click would make the next Space press the word instead of playing.
                .on_mouse_down(MouseButton::Left, |_, window, _| window.prevent_default())
                .on_click(cx.listener(move |this, event: &ClickEvent, window, cx| {
                    if event.click_count() == 2 {
                        this.start_editing(&at.line_id, window, cx);
                    } else {
                        this.session.update(cx, |s, cx| s.go_to_word(at.clone(), begin, cx));
                    }
                }))
        };
        words.iter().enumerate().map(chip).collect()
    }
}

/// A hand isn't quite still between two clicks.
fn same_place(a: Point<Pixels>, b: Point<Pixels>) -> bool {
    (a - b).magnitude() <= 4.0
}

/// Accepts or dismisses suggestions.
type Settle = fn(&mut Session, &[usize], &mut Context<Session>);

#[derive(Clone, Copy)]
enum LineAction {
    Edit,
    Split(usize),
    Merge,
    ToggleSection,
    Insert,
    Delete,
}

fn agent_options(agents: &[Agent]) -> Vec<String> {
    agents.iter().map(|a| a.id.clone()).chain([format!("v{}", agents.len() + 1)]).collect()
}

struct ChipState {
    selected: bool,
    next_tap: bool,
    untimed: bool,
    confidence: Option<f32>,
    overlaps: bool,
    backing: bool,
}

/// How likely it is that a word starts where the aligner put it, in words.
fn sureness(confidence: f32) -> String {
    match (chance(confidence) * 100.0).floor() {
        sure if sure >= 99.0 => "over 99% sure".to_string(),
        sure => format!("{sure}% sure"),
    }
}

const OVERLAP_NOTE: &str = "starts before the word ahead of it ends";

impl ChipState {
    fn low(&self) -> bool {
        self.confidence.is_some_and(|c| c < LOW_CONFIDENCE)
    }

    fn describe(&self, text: &str) -> String {
        let notes = [
            (self.backing, "backing vocal"),
            (self.next_tap, "next to tap"),
            (self.untimed, "untimed"),
            (self.low(), "low confidence"),
            (self.overlaps, OVERLAP_NOTE),
        ];
        notes.into_iter().filter(|(on, _)| *on).fold(text.to_string(), |label, (_, note)| format!("{label}, {note}"))
    }

    fn tooltip(&self, begin: &str, end: &str) -> String {
        let confidence = self.confidence.map(|c| format!(" · {}", sureness(c))).unwrap_or_default();
        let overlap = if self.overlaps { format!(" · {OVERLAP_NOTE}") } else { String::new() };
        format!("{begin} → {end}{confidence}{overlap}")
    }

    /// There can be hundreds of words in view, too many for the Kit's full button to keep up with the screen while they scroll.
    fn style(&self, button: PlainButton, p: Palette) -> PlainButton {
        let clear = p.card.opacity(0.0);
        let (fill, text, border) = match self {
            _ if self.selected => (p.accent, p.accent_contrast, p.accent),
            _ if self.overlaps => (p.danger_soft, p.text, p.danger),
            _ if self.low() => (p.warn_soft, p.text, p.warn),
            _ if self.untimed => (clear, p.muted, p.faint),
            _ => (p.card, p.text, if p.card == p.raised { p.border_strong } else { clear }),
        };
        button
            .flex_none()
            .whitespace_nowrap()
            .line_height(relative(1.25))
            .bg(fill)
            .text_color(text)
            // Not the accent colour, which fills a selected word.
            .focus_visible(|s| s.border_color(p.info))
            .h(px(if self.backing { 24.0 } else { 26.0 }))
            .px(px(9.0))
            .rounded(px(8.0))
            .border_1()
            .border_color(border)
            .when(self.untimed && !self.selected, |b| b.border_dashed())
            .text_sm()
            .font_weight(FontWeight::MEDIUM)
            .when(self.backing, |b| b.italic())
            .when(self.next_tap, |b| b.border_2().border_color(p.info))
    }
}

impl Render for LyricsList {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        if self.items.is_empty() {
            let has_song = self.session.read(cx).song.is_some();
            let writing = self.session.read(cx).sync.is_some();
            return div()
                .size_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(12.0))
                .text_color(p.muted)
                .child("No lyrics yet.")
                .when(has_song, |d| {
                    d.child(
                        Button::new("empty-write")
                            .primary()
                            .icon(IconName::PenLine)
                            .label("Write lyrics from the song")
                            .disabled(writing)
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.workspace.update(cx, |w, cx| w.write_lyrics(window, cx)).ok();
                            })),
                    )
                })
                .child(Button::new("add-line").secondary().icon(IconName::Plus).label("Add a line").on_click(cx.listener(|this, _, window, cx| this.add_line(None, window, cx))))
                .into_any_element();
        }
        let header = self.top_section().map(|s| div().absolute().top_0().left_0().right_0().occlude().child(self.section_header(s, TOP_SECTION, cx)));
        let count = self.corrections.len();
        let rows = div()
            .relative()
            .flex_1()
            .min_h_0()
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, _| {
                this.settled_at.take_if(|at| !same_place(*at, event.position));
            }))
            .child(list(self.list.clone(), cx.processor(Self::row)).size_full().pb(px(40.0)))
            .children(header)
            .child(Scrollbar::vertical(&self.list));
        v_flex().size_full().when(count > 0, |d| d.child(self.correction_bar(count, cx))).child(rows).into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use soloveyko_core::lyrics::plain::{parse_plain_lyrics, to_plain_text};

    use super::*;
    use crate::corrections::Corrections;

    fn doc() -> LyricsDoc {
        parse_plain_lyrics("[Verse]\none\ntwo\n\n[Chorus]\nthree\nfour", "en")
    }

    #[test]
    fn lines_are_numbered_through_the_song() {
        let rows: Vec<_> = items(&doc(), &[]).into_iter().map(|i| if let Item::Line { section, number, .. } = i { (section, number) } else { (9, 0) }).collect();
        assert_eq!(rows, [(9, 0), (0, 1), (0, 2), (9, 0), (1, 3), (1, 4)]);
    }

    #[test]
    fn corrections_stand_beside_their_lines() {
        let insert = |after: Option<&str>, before: Option<&str>| EditOp::InsertLine { after: after.map(Into::into), before: before.map(Into::into), text: "new".into() };
        let edits = [
            insert(Some("L2"), None),
            EditOp::DeleteLine { line_id: "L2".into() },
            insert(None, Some("L1")),
            EditOp::EditLine { line_id: "L4".into(), text: "for".into() },
        ];
        let corrections: Vec<_> = edits.map(|edit| Correction { edit, now: None, at: None, gain: 5.0 }).into_iter().enumerate().collect();
        let row = |i| match i {
            Item::Section(_) => "section".into(),
            Item::Line { id, .. } => id,
            Item::Correction { index, section } => format!("{index} in {section}"),
        };
        let rows: Vec<String> = items(&doc(), &corrections).into_iter().map(row).collect();
        assert_eq!(rows, ["section", "2 in 0", "L1", "L2", "0 in 0", "1 in 0", "section", "L3", "L4", "3 in 1"]);
    }

    #[test]
    fn accepting_from_top_to_bottom_keeps_a_section_whose_only_line_is_replaced() {
        let checked = parse_plain_lyrics("[Verse]\none\n\n[Chorus]\ntwo\n\n[Outro]\nthree", "en");
        for (after, before) in [(Some("L2"), None), (None, Some("L2"))] {
            let add = EditOp::InsertLine { after: after.map(Into::into), before: before.map(Into::into), text: "too".into() };
            let all = [EditOp::DeleteLine { line_id: "L2".into() }, add].map(|edit| Correction {
                now: matches!(edit, EditOp::DeleteLine { .. }).then(|| "two".into()),
                edit,
                at: None,
                gain: 5.0,
            });
            let mut editor = Editor::new(checked.clone());
            let corrections = Corrections::new(all.to_vec(), &checked, &checked).unwrap();
            while let Some(Item::Correction { index, .. }) = items(editor.doc(), &corrections.open(&editor)).into_iter().find(|i| matches!(i, Item::Correction { .. })) {
                editor.correct(&corrections.edits(&[index], &editor));
            }
            assert_eq!(to_plain_text(editor.doc()).trim(), "[Verse]\none\n\n[Chorus]\ntoo\n\n[Outro]\nthree");
        }
    }

    #[test]
    fn the_keyboard_goes_on_from_the_line_beside_the_last_suggestion() {
        // [Verse] one two [Chorus] three four
        let items = items(&doc(), &[]);
        let beside = |row| line_beside(&items, row).map(|(_, id)| id);
        assert_eq!([1, 2, 3, 6, 9].map(beside), [Some("L1"), Some("L1"), Some("L2"), Some("L4"), Some("L4")]);
        assert_eq!(line_beside(&[], 1), None);
    }

    #[test]
    fn clicking_line_numbers_selects_toggles_and_extends() {
        let doc = doc();
        let ids: Vec<String> = all_lines(&doc).iter().map(|l| l.id.clone()).collect();
        let click = |selected: &[usize], line: usize, modifiers| {
            let selected: Vec<String> = selected.iter().map(|&i| ids[i].clone()).collect();
            let lines = click_selection(&doc, &selected, &ids[line], modifiers);
            lines.iter().map(|l| ids.iter().position(|i| i == l).unwrap()).collect::<Vec<_>>()
        };
        assert_eq!(click(&[0, 1], 2, Modifiers::default()), [2]);
        assert_eq!(click(&[3], 1, Modifiers::shift()), [1, 2, 3]);
        assert_eq!(click(&[0, 1], 1, if cfg!(target_os = "macos") { Modifiers::command() } else { Modifiers::control() }), [0]);
        assert_eq!(click(&[0], 2, if cfg!(target_os = "macos") { Modifiers::command() } else { Modifiers::control() }), [0, 2]);
    }
}
