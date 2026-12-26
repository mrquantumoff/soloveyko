use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpui_kit::component::ActiveTheme as _;
use gpui_kit::component::scroll::Scrollbar;
use gpui_kit::prelude::*;
use gpui_kit::{AnyElement, Bounds, Context, Entity, MouseButton, Role, ScrollEvent, Window, canvas, div, fill, point, px, size};
use soloveyko_core::lyrics::ops::all_lines;
use soloveyko_core::lyrics::{LyricsDoc, Seconds};

use super::motion::{progress, smooth};
use super::rows::{Row, RowKind, RowState, Side, build_rows, row_state, scroll_target};
use super::words::{Colors, Layout, text};
use crate::session::Session;
use crate::theme::palette;
use crate::ui::ScrollArea;

/// Lyrics are drawn slightly ahead of the audio so a word lights as it is heard, not after.
const LEAD: Seconds = 0.1;
/// The last interlude dot is full this long before the words.
const DOTS_TAIL: Seconds = 0.55;
/// The dots start leaving this long before the words.
const INTERLUDE_CLOSE: Seconds = 0.5;
/// How long the preview leaves the scroll position alone after the user moves it.
const USER_SCROLL_PAUSE: Duration = Duration::from_millis(750);
/// A larger step in time than this is a seek, and the preview jumps there.
const SEEK_JUMP: Seconds = 1.0;
/// The sung row sits this far above the middle.
const NUDGE: f32 = 30.0;
const SCROLL_TIME: f32 = 0.45;
const FADE_TIME: f32 = 0.2;
const INTERLUDE_TIME: f32 = 0.3;

const SIDE_PADDING: f32 = 32.0;
const ROW_PADDING: f32 = 10.0;
/// The share of the width a duet keeps free on the other singer's side.
const DUET_SHARE: f32 = 0.15;
const BG_SIZE: f32 = 0.75;
const DOT: f32 = 0.36;
const DOT_GAP: f32 = 0.22;
const INTERLUDE_HEIGHT: f32 = 1.4;

struct Shown {
    row: Rc<Row>,
    /// None for an interlude.
    words: Option<Rc<Layout>>,
    opacity: f32,
    /// How far an interlude has opened, from 0 to 1.
    open: f32,
}

impl Shown {
    /// Its full height, and where in it the words start.
    fn height(&self, font: f32) -> (f32, f32) {
        match (&self.words, &self.row.kind) {
            (Some(words), RowKind::Bg(_)) => (words.height + ROW_PADDING, 0.0),
            (Some(words), _) => (words.height + ROW_PADDING * 2.0, ROW_PADDING),
            (None, _) => (INTERLUDE_HEIGHT * font * smooth(self.open), 0.0),
        }
    }
}

/// A scroll in progress towards a row, which may itself still be moving.
struct Glide {
    row: usize,
    from: f32,
    started: Instant,
}

pub struct Karaoke {
    session: Entity<Session>,
    /// What the rows were made from.
    doc: Option<Arc<LyricsDoc>>,
    width: f32,
    font: f32,
    rows: Vec<Shown>,
    area: ScrollArea,
    /// The pane's size as last drawn, which the next frame lays out for.
    bounds: Rc<Cell<Bounds<gpui_kit::Pixels>>>,
    glide: Option<Glide>,
    /// The row last scrolled to.
    target: Option<usize>,
    last_time: Seconds,
    hands_off_until: Option<Instant>,
    hovered: Option<usize>,
    last_frame: Instant,
}

/// Moves `value` towards `goal`, covering the whole way from 0 to 1 in `seconds`.
fn approach(value: &mut f32, goal: f32, dt: f32, seconds: f32) -> bool {
    let step = dt / seconds;
    *value += (goal - *value).clamp(-step, step);
    *value != goal
}

impl Karaoke {
    pub fn new(session: Entity<Session>, cx: &mut Context<Self>) -> Self {
        cx.observe(&session, |_, _, cx| cx.notify()).detach();
        Karaoke {
            session,
            doc: None,
            width: 0.0,
            font: 0.0,
            rows: Vec::new(),
            area: ScrollArea::default(),
            bounds: Rc::default(),
            glide: None,
            target: None,
            last_time: f64::NEG_INFINITY,
            hands_off_until: None,
            hovered: None,
            last_frame: Instant::now(),
        }
    }

    /// Lays the rows out again when the lyrics or the width changed.
    fn lay_out(&mut self, doc: &Arc<LyricsDoc>, width: f32, window: &Window) {
        if self.width == width && self.doc.as_ref().is_some_and(|d| Arc::ptr_eq(d, doc)) {
            return;
        }
        let inner = width - SIDE_PADDING * 2.0;
        let font = (inner * 0.07).clamp(29.6, 56.0);
        // Most edits touch one line; the others keep their layout.
        let same_shape = self.width == width;
        let rows = build_rows(&all_lines(doc));
        let duet = rows.iter().any(|r| r.side == Side::Right);
        let had_duet = self.rows.iter().any(|r| r.row.side == Side::Right);
        let line_width = if duet { inner * (1.0 - DUET_SHARE) } else { inner };
        let mut old: std::collections::HashMap<_, _> =
            self.rows.drain(..).map(|s| ((s.row.line_id.clone(), std::mem::discriminant(&s.row.kind)), s)).collect();
        for row in rows {
            let old = old.remove(&(row.line_id.clone(), std::mem::discriminant(&row.kind)));
            let kept = old.as_ref().filter(|o| same_shape && duet == had_duet && *o.row == row).and_then(|o| o.words.clone());
            let words = match &row.kind {
                RowKind::Interlude => None,
                RowKind::Main(words) | RowKind::Bg(words) => Some(kept.unwrap_or_else(|| {
                    let size = if matches!(row.kind, RowKind::Bg(_)) { font * BG_SIZE } else { font };
                    Rc::new(Layout::new(words, size, line_width, row.side == Side::Right, window))
                })),
            };
            let (opacity, open) = old.map_or((0.5, 0.0), |o| (o.opacity, o.open));
            self.rows.push(Shown { row: Rc::new(row), words, opacity, open });
        }
        (self.doc, self.width, self.font) = (Some(doc.clone()), width, font);
        // The rows moved; find the place again without gliding there.
        self.target = None;
        self.last_time = f64::NEG_INFINITY;
        self.hovered = None;
    }

    /// Follows the song unless the user is scrolling. Returns whether the view is still moving.
    fn scroll(&mut self, target: Option<usize>, tops: &[f32], height: f32, t: Seconds, now: Instant) -> bool {
        let jumped = (t - self.last_time).abs() > SEEK_JUMP;
        self.last_time = t;
        let middle = |i: usize| (tops[i] + tops[i + 1]) / 2.0 - height / 2.0 + NUDGE;
        let paused = self.hands_off_until.is_some_and(|until| now < until);
        if let Some(row) = target.filter(|t| Some(*t) != self.target && !paused) {
            self.target = Some(row);
            self.glide = None;
            if jumped {
                self.area.scroll_to_y(middle(row));
            } else {
                self.glide = Some(Glide { row, from: self.area.y(), started: now });
            }
        }
        let Some(glide) = &self.glide else { return false };
        let p = (now - glide.started).as_secs_f32() / SCROLL_TIME;
        self.area.scroll_to_y(glide.from + (middle(glide.row) - glide.from) * smooth(p.min(1.0)));
        if p >= 1.0 {
            self.glide = None;
        }
        p < 1.0
    }

    fn words(&self, index: usize, state: RowState, t: Seconds, cx: &mut Context<Self>) -> AnyElement {
        let p = palette(cx);
        let shown = &self.rows[index];
        let (row, Some(layout)) = (shown.row.clone(), shown.words.clone()) else { return div().into_any_element() };
        let (RowKind::Main(words) | RowKind::Bg(words)) = &row.kind else { return div().into_any_element() };
        let backing = matches!(row.kind, RowKind::Bg(_));
        let colors = Colors {
            sung: if backing { p.k_bg_sung } else { p.k_sung },
            unsung: p.k_unsung,
            glow: cx.theme().is_dark().then_some(p.k_sung),
        };
        let t = match state {
            RowState::Active => t,
            RowState::Past => f64::INFINITY,
            RowState::Future => f64::NEG_INFINITY,
        };
        let begin = row.begin;
        let (_, top) = shown.height(self.font);
        let inset = if row.side == Side::Right { (self.width - SIDE_PADDING * 2.0) * DUET_SHARE } else { 0.0 };
        let line = div()
            .id("words")
            .size_full()
            .opacity(shown.opacity)
            .on_hover(cx.listener(move |this, over: &bool, _, cx| {
                if *over {
                    this.hovered = Some(index);
                } else if this.hovered == Some(index) {
                    this.hovered = None;
                }
                cx.notify();
            }))
            .when_some(begin, |d, begin| {
                d.role(Role::Button)
                    .aria_label(text(words))
                    .tab_index(0)
                    .cursor_pointer()
                    .rounded(px(8.0))
                    .focus_visible(|s| s.border_2().border_color(p.accent))
                    // Taking focus from a click would make the next Space seek here instead of playing.
                    .on_mouse_down(MouseButton::Left, |_, window, _| window.prevent_default())
                    .on_click(cx.listener(move |this, _, _, cx| this.session.update(cx, |s, cx| s.seek(begin, cx))))
            });
        let row = row.clone();
        line.child(
            canvas(|_, _, _| (), move |bounds, (), window, _| {
                if let RowKind::Main(words) | RowKind::Bg(words) = &row.kind {
                    layout.paint(bounds.origin + point(px(inset), px(top)), words, row.begin, t, &colors, window);
                }
            })
            .size_full(),
        )
        .into_any_element()
    }

    /// Three dots that fill up through a long pause.
    fn interlude(&self, index: usize, t: Seconds, cx: &Context<Self>) -> AnyElement {
        let shown = &self.rows[index];
        let (color, font) = (palette(cx).k_sung, self.font);
        let (begin, end) = (shown.row.begin.unwrap_or(0.0), shown.row.end.unwrap_or(0.0));
        let third = (end - begin - DOTS_TAIL) / 3.0;
        let right = shown.row.side == Side::Right;
        canvas(|_, _, _| (), move |bounds, (), window, _| {
            let (dot, step) = (DOT * font, (DOT + DOT_GAP) * font);
            let left = if right { bounds.right() - px(step * 2.0 + dot) } else { bounds.left() };
            for i in 0..3 {
                let from = begin + third * f64::from(i);
                let q = smooth(progress(t, from, from + third));
                let diameter = px(dot * (0.75 + 0.3 * q));
                let center = point(left + px(step * i as f32 + dot / 2.0), bounds.center().y);
                let circle = Bounds::centered_at(center, size(diameter, diameter));
                window.paint_quad(fill(circle, color.opacity(0.35 + 0.65 * q)).corner_radii(diameter / 2.0));
            }
        })
        .size_full()
        .opacity(shown.open)
        .into_any_element()
    }
}

impl Render for Karaoke {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        let session = self.session.read(cx);
        let playing = session.player.playing();
        let t = session.player.time() + if playing { LEAD } else { 0.0 };
        let doc = session.doc().clone();

        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;

        let pane = self.bounds.get();
        let (width, height) = (f32::from(pane.size.width), f32::from(pane.size.height));
        let mut moving = false;
        let mut visible = Vec::new();
        if width > 0.0 {
            self.lay_out(&doc, width, window);
            let states: Vec<_> = self.rows.iter().map(|s| row_state(&s.row, t)).collect();
            for (i, (shown, state)) in self.rows.iter_mut().zip(&states).enumerate() {
                let active = *state == RowState::Active;
                let backing = matches!(shown.row.kind, RowKind::Bg(_));
                let opacity = if self.hovered == Some(i) || (active && !backing) { 1.0 } else if active { 0.95 } else { 0.5 };
                moving |= approach(&mut shown.opacity, opacity, dt, FADE_TIME);
                if shown.words.is_none() {
                    let open = active && shown.row.end.is_some_and(|end| t < end - INTERLUDE_CLOSE);
                    moving |= approach(&mut shown.open, f32::from(u8::from(open)), dt, INTERLUDE_TIME);
                }
            }
            // Half a pane of space on both ends lets the first and last rows reach the middle.
            let mut tops = vec![height / 2.0];
            tops.extend(self.rows.iter().scan(height / 2.0, |y, shown| {
                *y += shown.height(self.font).0;
                Some(*y)
            }));
            let content = tops[self.rows.len()] + height / 2.0;
            self.area.set(pane, size(px(width), px(content)));
            moving |= self.scroll(scroll_target(&states), &tops, height, t, now);
            let top = self.area.y();
            let inner = width - SIDE_PADDING * 2.0;
            for (i, state) in states.into_iter().enumerate() {
                let (from, to) = (tops[i] - top, tops[i + 1] - top);
                if to < -height * 0.25 || from > height * 1.25 || to <= from {
                    continue;
                }
                let content = if self.rows[i].words.is_some() { self.words(i, state, t, cx) } else { self.interlude(i, t, cx) };
                visible.push(div().id(("row", i)).absolute().left(px(SIDE_PADDING)).top(px(from)).w(px(inner)).h(px(to - from)).child(content));
            }
        }
        if playing || moving {
            window.request_animation_frame();
        }

        let (bounds, this) = (self.bounds.clone(), cx.weak_entity());
        let measure = canvas(
            move |now, _, cx| {
                if bounds.replace(now) != now {
                    cx.defer(move |cx| {
                        this.update(cx, |_, cx| cx.notify()).ok();
                    });
                }
            },
            |_, (), _, _| {},
        );
        let empty = self.rows.is_empty();
        div()
            .id("karaoke")
            .role(Role::Region)
            .aria_label("Karaoke preview")
            .relative()
            .size_full()
            .overflow_hidden()
            .bg(p.bg)
            .child(measure.absolute().inset_0().size_full())
            .on_scroll(cx.listener(|this, event: &ScrollEvent, window, cx| {
                this.glide = None;
                this.hands_off_until = Some(Instant::now() + USER_SCROLL_PAUSE);
                this.area.scroll_to_y(this.area.y() - f32::from(event.delta.pixel_delta(window.line_height()).y));
                cx.notify();
            }))
            .when(empty, |d| {
                let note = "The karaoke preview appears here once there are lyrics.";
                d.child(div().size_full().flex().items_center().justify_center().text_size(px(14.0)).text_color(p.muted).child(note))
            })
            .children(visible)
            .when(!empty, |d| d.child(Scrollbar::vertical(&self.area)))
    }
}
