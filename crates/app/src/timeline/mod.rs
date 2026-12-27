//! The timeline: the song's waveform or spectrogram with every word and line on it, to drag, stretch and select.

mod map;
mod paint;

use std::cell::Cell;
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::scroll::Scrollbar;
use gpui_kit::component::{Disableable as _, Selectable as _};
use gpui_kit::prelude::*;
use gpui_kit::{
    Axis, Bounds, Context, CursorStyle, Entity, HitboxBehavior, KeyDownEvent, Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, Orientation,
    Pixels, Point, Role, ScrollEvent, WeakEntity, Window, canvas, div, px, size,
};
use soloveyko_core::lyrics::ops::{all_lines, find_line, lane_words};
use soloveyko_core::lyrics::{LyricsDoc, Seconds, WordRef};

use self::map::{Area, Part, Shapes, View, boxed, line_span, snap_time};
use self::paint::Scene;
use crate::backend::{Sound, SpectrogramImage, blocking, load_spectrogram};
use crate::editor::{Edge, word_at};
use crate::format::minutes;
use crate::layout::{LaneEdge, Lanes, RULER, TimelineView, lane_handle_at, lane_handles, lane_rows, timeline_height};
use crate::lyrics_list::click_selection;
use crate::prefs;
use crate::session::{Mix, Session};
use crate::theme::palette;
use crate::ui::{ScrollArea, arrow_step, icon_button};
use crate::workspace::Workspace;

/// The shortest a word can be stretched or squeezed to by dragging an end.
const MIN_WORD: Seconds = 0.02;
/// A press that travels less than this is a click, and never retimes what it selects.
const CLICK_PX: f32 = 3.0;
const SNAP_PX: f64 = 8.0;
const MAX_SCALE: f64 = 800.0;
const DEFAULT_SCALE: f64 = 90.0;

/// Where a word or line drag took hold.
struct Grab {
    /// Names the drag, so its steps make one undo step.
    id: u64,
    /// The lyrics when the drag started. Neighbours that give way come back from here, and so do snap targets.
    doc: Arc<LyricsDoc>,
    x: f32,
    moved: bool,
    /// Set once the pointer is a snap distance from where it started; see `Timeline::targets`.
    unstuck: bool,
}

enum Several {
    Words(Vec<WordRef>),
    Lines(Vec<String>),
}

enum Drag {
    /// Moving the playhead along the ruler.
    Scrub,
    /// A lane handle: the lane under it grows or shrinks so the handle follows the pointer. `from` is a height
    /// in the window, because the timeline's own top moves as the lane changes.
    Resize { edge: LaneEdge, from: Pixels, size: f32 },
    /// A selection box: times across, pixels down.
    Box { from: Seconds, to: Seconds, top: f32, bottom: f32, additive: bool, moved: bool },
    Word { word: WordRef, part: Part, begin: Seconds, end: Seconds, grab: Grab },
    /// Words or lines moving together. `anchor` is the start of the one under the pointer, `first` of the earliest.
    Several { what: Several, anchor: Seconds, first: Seconds, grab: Grab },
}

enum Spectrogram {
    None,
    Computing(Arc<Sound>),
    Ready(Arc<Sound>, Arc<SpectrogramImage>),
}

pub struct Timeline {
    workspace: WeakEntity<Workspace>,
    session: Entity<Session>,
    /// Pixels per second the user asked for; the whole song always fills the width at least.
    zoom: f64,
    area: ScrollArea,
    bounds: Rc<Cell<Bounds<Pixels>>>,
    /// What was last drawn, which is what the pointer points at.
    shapes: Rc<Shapes>,
    drag: Option<Drag>,
    drags: u64,
    hover: (Option<LaneEdge>, CursorStyle),
    spectrogram: Spectrogram,
    selected: Option<WordRef>,
}

fn toggles(modifiers: &Modifiers) -> bool {
    modifiers.control || modifiers.platform || modifiers.shift
}

impl Timeline {
    pub fn new(workspace: WeakEntity<Workspace>, session: Entity<Session>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.observe_in(&session, window, |this, _, window, cx| {
            this.reveal_selection(cx);
            this.drop_old_spectrogram(window, cx);
            cx.notify();
        })
        .detach();
        Timeline {
            workspace,
            session,
            zoom: DEFAULT_SCALE,
            area: ScrollArea::default(),
            bounds: Rc::default(),
            shapes: Rc::default(),
            drag: None,
            drags: 0,
            hover: (None, CursorStyle::Arrow),
            spectrogram: Spectrogram::None,
            selected: None,
        }
    }

    fn width(&self) -> f32 {
        self.bounds.get().size.width.into()
    }

    /// The scale that fits the whole song.
    fn min_scale(&self, cx: &Context<Self>) -> f64 {
        let (width, duration) = (f64::from(self.width()), self.session.read(cx).duration());
        if width > 0.0 && duration > 0.0 { width / duration } else { 1.0 }
    }

    fn view(&self, cx: &Context<Self>) -> View {
        let scale = self.zoom.max(self.min_scale(cx));
        View { from: f64::from(self.area.x()) / scale, scale, width: self.width() }
    }

    /// Scrolls so that `t` is a `share` of the width from the left.
    fn show(&self, t: Seconds, share: f32, scale: f64) {
        self.area.scroll_to_x((t * scale) as f32 - self.width() * share);
    }

    /// Zooms, keeping the time at `x` (the middle if None) in place.
    fn zoom_to(&mut self, scale: f64, x: Option<f32>, cx: &mut Context<Self>) {
        let x = x.unwrap_or(self.width() / 2.0);
        let t = self.view(cx).time(x);
        self.zoom = scale.min(MAX_SCALE).max(self.min_scale(cx));
        self.fit_area(cx);
        self.area.scroll_to_x((t * self.zoom) as f32 - x);
        cx.notify();
    }

    fn fit_area(&self, cx: &Context<Self>) {
        let bounds = self.bounds.get();
        let scale = self.zoom.max(self.min_scale(cx));
        let content = (self.session.read(cx).duration() * scale) as f32;
        self.area.set(bounds, size(px(content).max(bounds.size.width), bounds.size.height));
    }

    fn reveal_selection(&mut self, cx: &mut Context<Self>) {
        let editor = &self.session.read(cx).editor;
        if editor.selection.word == self.selected {
            return;
        }
        self.selected = editor.selection.word.clone();
        let begin = self.selected.as_ref().and_then(|w| word_at(editor.doc(), w)?.begin);
        let view = self.view(cx);
        if let Some(begin) = begin.filter(|t| !(0.0..=view.width - 40.0).contains(&view.x(*t))) {
            self.show(begin, 0.3, view.scale);
        }
    }

    // ---- spectrogram ----

    fn drop_old_spectrogram(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let sound = self.session.read(cx).sound();
        let same = |of: &Arc<Sound>| sound.as_ref().is_some_and(|s| Arc::ptr_eq(s, of));
        match &self.spectrogram {
            Spectrogram::Ready(of, image) if !same(of) => {
                for tile in &image.tiles {
                    cx.drop_image(tile.clone(), Some(window));
                }
                self.spectrogram = Spectrogram::None;
            }
            Spectrogram::Computing(of) if !same(of) => self.spectrogram = Spectrogram::None,
            _ => {}
        }
    }

    fn compute_spectrogram(&mut self, sound: &Arc<Sound>, cx: &mut Context<Self>) {
        self.spectrogram = Spectrogram::Computing(sound.clone());
        let sound = sound.clone();
        cx.spawn(async move |this, cx| {
            let pcm = sound.pcm.clone();
            let image = blocking(move || Ok(load_spectrogram(&pcm))).await;
            this.update(cx, |this, cx| {
                if matches!(&this.spectrogram, Spectrogram::Computing(of) if Arc::ptr_eq(of, &sound))
                    && let Ok(image) = image
                {
                    this.spectrogram = Spectrogram::Ready(sound, Arc::new(image));
                    cx.notify();
                }
            })
        })
        .detach();
    }

    // ---- pointer ----

    fn local(&self, position: Point<Pixels>) -> (f32, f32) {
        let at = position - self.bounds.get().origin;
        (at.x.into(), at.y.into())
    }

    fn lanes(cx: &gpui_kit::App) -> Lanes {
        prefs::get(cx).layout.lanes
    }

    fn handle_at(&self, y: f32, cx: &Context<Self>) -> Option<LaneEdge> {
        lane_handle_at(y, self.bounds.get().size.height.into(), &Self::lanes(cx))
    }

    fn grab(&mut self, x: f32, cx: &Context<Self>) -> Grab {
        self.drags += 1;
        Grab { id: self.drags, doc: self.session.read(cx).doc().clone(), x, moved: false, unstuck: false }
    }

    fn mouse_down(&mut self, event: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let (x, y) = self.local(event.position);
        let time = self.view(cx).time(x);
        if y < RULER {
            self.drag = Some(Drag::Scrub);
            return self.session.update(cx, |s, cx| s.seek(time, cx));
        }
        if let Some(edge) = self.handle_at(y, cx) {
            if event.click_count == 2 {
                prefs::set_layout(window, cx, |l| l.lanes = l.lanes.with(edge, Lanes::default().get(edge)));
            } else {
                self.drag = Some(Drag::Resize { edge, from: event.position.y, size: Self::lanes(cx).get(edge) });
            }
            return;
        }
        let shapes = self.shapes.clone();
        if let Some((word, part)) = shapes.word_at(x, y) {
            self.word_down(word.clone(), part, x, &event.modifiers, cx);
        } else if let Some(line) = shapes.line_at(x, y) {
            self.line_down(line, x, &event.modifiers, cx);
        } else {
            self.drag = Some(Drag::Box { from: time, to: time, top: y, bottom: y, additive: toggles(&event.modifiers), moved: false });
        }
        cx.notify();
    }

    fn word_down(&mut self, word: WordRef, part: Part, x: f32, modifiers: &Modifiers, cx: &mut Context<Self>) {
        let grab = self.grab(x, cx);
        let Some((begin, end)) = word_at(&grab.doc, &word).and_then(|w| w.begin.zip(w.end)) else { return };
        let selection = self.session.read(cx).editor.selection.clone();
        if toggles(modifiers) {
            let mut words = selection.words;
            match words.iter().position(|w| *w == word) {
                Some(at) => drop(words.remove(at)),
                None => words.push(word),
            }
            let mut lines: Vec<String> = Vec::new();
            for word in &words {
                if !lines.contains(&word.line_id) {
                    lines.push(word.line_id.clone());
                }
            }
            return self.session.update(cx, |s, cx| s.edit(cx, |e| e.select_words(words, lines)));
        }
        let with_words = selection.words.len() > 1 && selection.words.contains(&word);
        let with_lines = selection.lines.len() > 1 && selection.lines.contains(&word.line_id);
        if part != Part::Body || !(with_words || with_lines || modifiers.alt) {
            self.drag = Some(Drag::Word { word: word.clone(), part, begin, end, grab });
            self.selected = Some(word.clone());
            return self.session.update(cx, |s, cx| s.edit(cx, |e| e.select(word)));
        }
        let what = if with_words {
            Several::Words(selection.words)
        } else {
            Several::Lines(if with_lines { selection.lines } else { vec![word.line_id.clone()] })
        };
        self.start_several(what, begin, grab);
        self.selected = Some(word.clone());
        self.session.update(cx, |s, cx| s.edit(cx, |e| if with_words || with_lines { e.grab(word) } else { e.select(word) }));
    }

    fn line_down(&mut self, line: &str, x: f32, modifiers: &Modifiers, cx: &mut Context<Self>) {
        let grab = self.grab(x, cx);
        let selected = self.session.read(cx).editor.selection.lines.clone();
        if toggles(modifiers) {
            let lines = click_selection(&grab.doc, &selected, line, *modifiers);
            return self.session.update(cx, |s, cx| s.edit(cx, |e| e.select_lines(lines)));
        }
        let Some((anchor, _)) = find_line(&grab.doc, line).and_then(line_span) else { return };
        let together = selected.len() > 1 && selected.iter().any(|l| l == line);
        let lines = if together { selected } else { vec![line.to_string()] };
        if !together {
            let lines = lines.clone();
            self.session.update(cx, |s, cx| s.edit(cx, |e| e.select_words(Vec::new(), lines)));
        }
        self.start_several(Several::Lines(lines), anchor, grab);
    }

    fn start_several(&mut self, what: Several, anchor: Seconds, grab: Grab) {
        let begins: Vec<Seconds> = match &what {
            Several::Words(words) => words.iter().filter_map(|w| word_at(&grab.doc, w)?.begin).collect(),
            Several::Lines(lines) => all_lines(&grab.doc).into_iter().filter(|l| lines.contains(&l.id)).filter_map(|l| Some(line_span(l)?.0)).collect(),
        };
        let first = begins.into_iter().fold(anchor, f64::min);
        self.drag = Some(Drag::Several { what, anchor, first, grab });
    }

    fn mouse_move(&mut self, event: &MouseMoveEvent, over: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.drag.is_some() && event.pressed_button != Some(MouseButton::Left) {
            // The button was let go where the window couldn't see it.
            return self.finish(cx);
        }
        let (x, y) = self.local(event.position);
        let Some(mut drag) = self.drag.take() else {
            let hover = if over && !cx.has_active_drag() { self.hover_at(x, y, cx) } else { (None, CursorStyle::Arrow) };
            if hover != self.hover {
                self.hover = hover;
                cx.notify();
            }
            return;
        };
        self.drag_to(&mut drag, event, window, cx);
        self.drag = Some(drag);
        cx.notify();
    }

    /// Which lane handle to light, and the pointer for what a press here would grab.
    fn hover_at(&self, x: f32, y: f32, cx: &Context<Self>) -> (Option<LaneEdge>, CursorStyle) {
        if y < RULER {
            return (None, CursorStyle::PointingHand);
        }
        let edge = self.handle_at(y, cx);
        let cursor = match (edge, self.shapes.word_at(x, y)) {
            (Some(_), _) => CursorStyle::ResizeUpDown,
            (_, Some((_, Part::Body))) => CursorStyle::OpenHand,
            (_, Some(_)) => CursorStyle::ResizeLeftRight,
            _ if self.shapes.line_at(x, y).is_some() => CursorStyle::OpenHand,
            _ => CursorStyle::Crosshair,
        };
        (edge, cursor)
    }

    /// Snap targets for a drag. Targets the dragged ends rest on, such as a touching neighbour, stay off
    /// until the pointer has moved a snap distance away, so a drag starts moving at once.
    fn targets(grab: &mut Grab, mut targets: Vec<Seconds>, resting: &[Seconds], delta: Seconds, tolerance: Seconds) -> Vec<Seconds> {
        grab.unstuck |= delta.abs() >= tolerance;
        if !grab.unstuck {
            targets.retain(|c| !resting.iter().any(|r| (r - c).abs() < 1e-6));
        }
        targets
    }

    fn drag_to(&mut self, drag: &mut Drag, event: &MouseMoveEvent, window: &mut Window, cx: &mut Context<Self>) {
        let (x, y) = self.local(event.position);
        let no_snap = event.modifiers.shift;
        let view = self.view(cx);
        let tolerance = SNAP_PX / view.scale;
        let now = self.session.read(cx).player.time();
        if let Drag::Word { grab, .. } | Drag::Several { grab, .. } = drag {
            grab.moved |= (x - grab.x).abs() > CLICK_PX;
            if !grab.moved {
                return;
            }
        }
        match drag {
            Drag::Scrub => self.session.update(cx, |s, cx| s.seek(view.time(x), cx)),
            Drag::Resize { edge, from, size } => {
                let size = *size - f32::from(event.position.y - *from);
                prefs::set_layout(window, cx, |l| l.lanes = l.lanes.with(*edge, size));
            }
            Drag::Box { from, to, top, bottom, moved, .. } => {
                (*to, *bottom) = (view.time(x), y);
                *moved |= ((*to - *from).abs() * view.scale) as f32 > CLICK_PX || (*bottom - *top).abs() > CLICK_PX;
            }
            Drag::Several { what, anchor, first, grab } => {
                let mut delta = (f64::from(x - grab.x) / view.scale).max(-*first);
                let targets = if no_snap { Vec::new() } else { Self::targets(grab, vec![now], &[*anchor], delta, tolerance) };
                if let Some(snapped) = snap_time(*anchor + delta, &targets, tolerance) {
                    delta = (snapped - *anchor).max(-*first);
                }
                let id = Some(grab.id);
                self.session.update(cx, |s, cx| {
                    s.edit(cx, |e| match what {
                        Several::Words(words) => e.move_words(words, delta, id),
                        Several::Lines(lines) => e.offset(delta, Some(lines), id),
                    });
                });
            }
            Drag::Word { word, part, begin, end, grab } => {
                let delta = f64::from(x - grab.x) / view.scale;
                let resting = match part {
                    Part::Begin => vec![*begin],
                    Part::End => vec![*end],
                    Part::Body => vec![*begin, *end],
                };
                let targets = if no_snap { Vec::new() } else { neighbour_times(&grab.doc, word).chain([now]).collect() };
                let targets = Self::targets(grab, targets, &resting, delta, tolerance);
                let snap = |t: Seconds| snap_time(t, &targets, tolerance);
                let id = Some(grab.id);
                self.session.update(cx, |s, cx| {
                    s.edit(cx, |e| match part {
                        Part::Body => {
                            // Whichever end is closer to a target takes it.
                            let ends = [*begin, *end].into_iter().filter_map(|t| Some(snap(t + delta)? - t));
                            let delta = ends.min_by(|a, b| (a - delta).abs().total_cmp(&(b - delta).abs())).unwrap_or(delta);
                            e.move_words(std::slice::from_ref(word), delta, id);
                        }
                        Part::Begin => {
                            let time = snap(*begin + delta).unwrap_or(*begin + delta);
                            e.set_time(word, Edge::Begin, time.min(begin.max(*end - MIN_WORD)), id);
                        }
                        Part::End => {
                            let time = snap(*end + delta).unwrap_or(*end + delta);
                            e.set_time(word, Edge::End, time.max(end.min(*begin + MIN_WORD)), id);
                        }
                    });
                });
            }
        }
    }

    fn finish(&mut self, cx: &mut Context<Self>) {
        let drag = self.drag.take();
        cx.notify();
        let Some(Drag::Box { from, to, top, bottom, additive, moved }) = drag else { return };
        if !moved {
            return self.session.update(cx, |s, cx| {
                s.seek(from, cx);
                if !additive {
                    s.edit(cx, |e| e.clear_selection());
                }
            });
        }
        let rows = lane_rows(self.bounds.get().size.height.into(), &prefs::get(cx).layout.lanes);
        let doc = self.session.read(cx).doc().clone();
        let (mut words, mut lines) = boxed(&doc, &rows, (from.min(to), from.max(to)), (top.min(bottom), top.max(bottom)));
        if additive {
            let selection = self.session.read(cx).editor.selection.clone();
            words.retain(|w| !selection.words.contains(w));
            lines.retain(|l| !selection.lines.contains(l));
            words = [selection.words, words].concat();
            lines = [selection.lines, lines].concat();
        }
        self.selected = words.first().cloned();
        self.session.update(cx, |s, cx| s.edit(cx, |e| e.select_words(words, lines)));
    }

    fn wheel(&mut self, event: &ScrollEvent, window: &mut Window, cx: &mut Context<Self>) {
        let delta = event.delta.pixel_delta(window.line_height());
        let (dx, dy) = (f32::from(delta.x), f32::from(delta.y));
        if event.modifiers.control || event.modifiers.platform {
            let (x, _) = self.local(event.position);
            let scale = self.view(cx).scale;
            self.zoom_to(scale * f64::from(dy * 0.002).exp(), Some(x), cx);
        } else {
            self.area.scroll_to_x(self.area.x() - if dx.abs() > dy.abs() { dx } else { dy });
        }
        cx.notify();
    }

    // ---- keyboard ----

    fn seek_key(&mut self, event: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let step = if event.keystroke.modifiers.shift { 5.0 } else { 1.0 };
        let session = self.session.read(cx);
        let (t, duration) = (session.player.time(), session.duration());
        let to = match event.keystroke.key.as_str() {
            "left" | "down" => t - step,
            "right" | "up" => t + step,
            "pagedown" => t - 10.0,
            "pageup" => t + 10.0,
            "home" => 0.0,
            "end" => duration,
            _ => return,
        };
        cx.stop_propagation();
        self.session.update(cx, |s, cx| s.seek(to.clamp(0.0, duration), cx));
    }

    /// The ruler as a slider, so the playhead can be moved without a pointer.
    fn playhead(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let session = self.session.read(cx);
        let (t, duration) = (session.player.time(), session.duration());
        let accent = palette(cx).accent;
        div()
            .id("playhead")
            .absolute()
            .top_0()
            .left_0()
            .w_full()
            .h(px(RULER))
            .role(Role::Slider)
            .aria_label(format!("Playhead, {} of {}", minutes(t.floor()), minutes(duration.floor())))
            .aria_numeric_value(t.round())
            .aria_min_numeric_value(0.0)
            .aria_max_numeric_value(duration.round())
            .tab_index(0)
            .focus_visible(move |s| s.border_2().border_color(accent))
            .on_mouse_down(MouseButton::Left, |_, window, _| window.prevent_default())
            .on_key_down(cx.listener(Self::seek_key))
    }

    /// The lane handles for the keyboard; the pointer's are part of the drawing.
    fn lane_edges(&self, height: f32, lanes: &Lanes, cx: &Context<Self>) -> impl Iterator<Item = impl IntoElement + use<>> + use<> {
        let accent = palette(cx).accent;
        let lanes = *lanes;
        lane_handles(height, &lanes).into_iter().map(move |(edge, y)| {
            let (min, max) = edge.range();
            div()
                .id(edge.label())
                .absolute()
                .left_0()
                .top(px(y - 1.0))
                .w_full()
                .h(px(2.0))
                .role(Role::Splitter)
                .aria_label(edge.label())
                .aria_orientation(Orientation::Horizontal)
                .aria_numeric_value(lanes.get(edge).into())
                .aria_min_numeric_value(min.into())
                .aria_max_numeric_value(max.into())
                .tab_index(0)
                .focus_visible(move |s| s.bg(accent))
                .on_mouse_down(MouseButton::Left, |_, window, _| window.prevent_default())
                .on_key_down(move |event, window, cx| {
                    if let Some(step) = arrow_step(event, Axis::Vertical) {
                        cx.stop_propagation();
                        prefs::set_layout(window, cx, |l| l.lanes = l.lanes.with(edge, l.lanes.get(edge) - step * 2.0));
                    }
                })
        })
    }

    /// Switches between the whole song and one part of it.
    fn part_toggle(&self, part: Mix, label: &'static str, tooltip: &'static str, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let session = self.session.read(cx);
        let on = session.part == part;
        let waits = session.sync.is_some() && !on && session.voice(part, None).is_none();
        toggle(label, label, on).tooltip(tooltip).disabled(waits).on_click(cx.listener(move |this, _, window, cx| {
            let part = if on { Mix::Song } else { part };
            this.workspace.update(cx, |w, cx| w.listen(part, window, cx)).ok();
        }))
    }

    fn tools(&self, view: TimelineView, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let p = palette(cx);
        let spectrogram = view == TimelineView::Spectrogram;
        let has_adlibs = self.session.read(cx).stems.adlibs.is_some();
        div()
            .absolute()
            .top(px(RULER + 6.0))
            .right(px(10.0))
            .occlude()
            .flex()
            .items_center()
            .gap(px(2.0))
            .p(px(3.0))
            .rounded_full()
            .bg(p.card)
            .border_1()
            .border_color(p.border)
            .child(icon_button("zoom-out", IconName::ZoomOut, "Zoom out (Ctrl+wheel)").rounded_full().on_click(cx.listener(|this, _, _, cx| {
                this.zoom_to(this.view(cx).scale / 1.5, None, cx);
            })))
            .child(icon_button("zoom-in", IconName::ZoomIn, "Zoom in (Ctrl+wheel)").rounded_full().on_click(cx.listener(|this, _, _, cx| {
                this.zoom_to(this.view(cx).scale * 1.5, None, cx);
            })))
            .child(
                Button::new("zoom-fit")
                    .ghost()
                    .rounded_full()
                    .label("Fit")
                    .tooltip("Fit whole song")
                    .on_click(cx.listener(|this, _, _, cx| this.zoom_to(0.0, None, cx))),
            )
            .child(crate::ui::divider(cx))
            .child(self.part_toggle(Mix::Vocals, "Vocals", "Hear and see only the vocals", cx))
            .when(has_adlibs, |d| d.child(self.part_toggle(Mix::Adlibs, "Adlibs", "Hear and see only the adlibs", cx)))
            .child(crate::ui::divider(cx))
            .child(
                toggle("spectrogram", "Spectrogram", spectrogram)
                    .tooltip("Show the spectrogram instead of the waveform")
                    .on_click(move |_, window, cx| {
                        prefs::set_layout(window, cx, |l| l.view = if spectrogram { TimelineView::Waveform } else { TimelineView::Spectrogram });
                    }),
            )
    }
}

fn toggle(id: &'static str, label: &'static str, on: bool) -> Button {
    let button = Button::new(id).rounded_full().label(label).selected(on).toggled(on);
    if on { button.primary() } else { button.ghost() }
}

/// The times of the words on both sides of one, in its own lane.
fn neighbour_times(doc: &LyricsDoc, word: &WordRef) -> impl Iterator<Item = Seconds> {
    let lane = find_line(doc, &word.line_id).map_or(&[][..], |l| lane_words(l, word.lane));
    let sides = [word.index.checked_sub(1), Some(word.index + 1)];
    sides.into_iter().filter_map(move |i| lane.get(i?)).flat_map(|w| [w.begin, w.end]).flatten()
}

impl Render for Timeline {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let layout = prefs::get(cx).layout.clamped(window.viewport_size().height.into());
        let Some(sound) = self.session.read(cx).sound() else { return div() };
        if layout.view == TimelineView::Spectrogram && matches!(self.spectrogram, Spectrogram::None) {
            self.compute_spectrogram(&sound, cx);
        }
        self.fit_area(cx);
        let session = self.session.read(cx);
        let (playing, now) = (session.player.playing(), session.player.time());
        let mut view = self.view(cx);
        if playing {
            window.request_animation_frame();
            if self.drag.is_none() && !(0.0..=view.width * 0.85).contains(&view.x(now)) {
                self.show(now, 0.2, view.scale);
                view = self.view(cx);
            }
        }
        // Not the measured height: that is the last frame's, and would shake the rows during a resize.
        let height = timeline_height(layout.wave_height, &layout.lanes);
        let rows = lane_rows(height, &layout.lanes);
        let editor = &self.session.read(cx).editor;
        let doc = editor.doc().clone();
        let selection = &editor.selection;
        self.shapes = Rc::new(Shapes::new(&doc, &rows, &view));
        let edge = if let Some(Drag::Resize { edge, .. }) = &self.drag { Some(*edge) } else { self.hover.0 };
        let scene = Scene {
            unsure: self.shapes.words.iter().map(|s| &s.word).filter(|w| editor.is_low_confidence(w)).cloned().collect(),
            selected_lines: selection.lines.iter().cloned().collect(),
            selected_words: selection.words.iter().chain(&selection.word).cloned().collect::<HashSet<_>>(),
            selection_box: match &self.drag {
                Some(Drag::Box { from, to, top, bottom, moved: true, .. }) => {
                    let (a, b) = (view.x(from.min(*to)), view.x(from.max(*to)));
                    Some(Area { x: a, y: top.min(*bottom), w: b - a, h: (bottom - top).abs() })
                }
                _ => None,
            },
            handle: edge.and_then(|e| lane_handles(height, &layout.lanes).into_iter().find(|(of, _)| *of == e)).map(|(_, y)| y),
            spectrogram: match &self.spectrogram {
                Spectrogram::Ready(_, image) if layout.view == TimelineView::Spectrogram => Some(image.clone()),
                _ => None,
            },
            shapes: self.shapes.clone(),
            palette: palette(cx),
            doc,
            sound,
            rows,
            view,
            now,
        };
        let cursor = match &self.drag {
            Some(Drag::Word { part: Part::Body, .. } | Drag::Several { .. }) => CursorStyle::ClosedHand,
            _ => self.hover.1,
        };
        let dragging = self.drag.is_some();

        let (this, measured) = (cx.weak_entity(), self.bounds.clone());
        let drawing = canvas(
            {
                let this = this.clone();
                move |bounds, window, cx| {
                    if measured.replace(bounds).size != bounds.size {
                        cx.defer(move |cx| {
                            this.update(cx, |_, cx| cx.notify()).ok();
                        });
                    }
                    window.insert_hitbox(bounds, HitboxBehavior::Normal)
                }
            },
            move |bounds, hitbox, window, cx| {
                if view.width > 0.0 {
                    scene.paint(bounds, window, cx);
                }
                if dragging {
                    window.set_window_cursor_style(cursor);
                } else {
                    window.set_cursor_style(cursor, &hitbox);
                }
                window.on_mouse_event({
                    let (this, hitbox) = (this.clone(), hitbox.clone());
                    move |event: &MouseDownEvent, phase, window, cx| {
                        if phase.bubble() && event.button == MouseButton::Left && hitbox.is_hovered(window) {
                            this.update(cx, |this, cx| this.mouse_down(event, window, cx)).ok();
                        }
                    }
                });
                window.on_mouse_event({
                    let this = this.clone();
                    move |event: &MouseMoveEvent, phase, window, cx| {
                        if phase.bubble() {
                            let over = hitbox.is_hovered(window);
                            this.update(cx, |this, cx| this.mouse_move(event, over, window, cx)).ok();
                        }
                    }
                });
                window.on_mouse_event(move |event: &MouseUpEvent, phase, _, cx| {
                    if phase.bubble() && event.button == MouseButton::Left {
                        this.update(cx, |this, cx| if this.drag.is_some() { this.finish(cx) }).ok();
                    }
                });
            },
        );
        let computing = layout.view == TimelineView::Spectrogram && matches!(self.spectrogram, Spectrogram::Computing(_));
        let p = palette(cx);
        div()
            .relative()
            .size_full()
            .overflow_hidden()
            .bg(p.tl_bg)
            .child(div().id("timeline").absolute().inset_0().on_scroll(cx.listener(Self::wheel)).child(drawing.size_full()))
            .child(self.playhead(cx))
            .children(self.lane_edges(height, &layout.lanes, cx))
            .child(Scrollbar::horizontal(&self.area))
            .child(self.tools(layout.view, cx))
            .when(computing, |d| {
                d.child(
                    div()
                        .id("spectrogram-note")
                        .role(Role::Status)
                        .absolute()
                        .top(px(RULER + 10.0))
                        .left(px(12.0))
                        .px(px(10.0))
                        .py(px(3.0))
                        .rounded_full()
                        .bg(p.card)
                        .text_color(p.muted)
                        .text_size(px(12.0))
                        .child("Computing spectrogram…"),
                )
            })
    }
}
