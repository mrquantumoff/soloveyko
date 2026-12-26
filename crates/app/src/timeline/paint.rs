//! Drawing the timeline.

use std::collections::HashSet;
use std::sync::Arc;

use gpui_kit::{
    App, Bounds, ContentMask, Corners, Font, FontWeight, Hsla, PathBuilder, Pixels, Point, TextAlign, TextRun, Window, fill, font, outline, point, px, quad,
    size,
};
use soloveyko_core::lyrics::ops::{all_lines, lane_words, overlapping};
use soloveyko_core::lyrics::{Lane, LyricsDoc, Seconds, WordRef};

use super::map::{Area, Shapes, View, line_span, tick_label, tick_step};
use crate::backend::{PEAKS_PER_SECOND, Sound, SpectrogramImage};
use crate::layout::{LANE_GAP, LaneRows, RULER, WAVE_TOP};
use crate::theme::{FONT, Palette};
use crate::ui::even_digits;

/// Everything one frame shows.
pub struct Scene {
    pub doc: Arc<LyricsDoc>,
    pub sound: Arc<Sound>,
    /// Drawn in place of the waveform.
    pub spectrogram: Option<Arc<SpectrogramImage>>,
    pub shapes: std::rc::Rc<Shapes>,
    pub rows: LaneRows,
    pub view: View,
    pub now: Seconds,
    pub selected_lines: HashSet<String>,
    pub selected_words: HashSet<WordRef>,
    /// Words the aligner was unsure of.
    pub unsure: HashSet<WordRef>,
    pub selection_box: Option<Area>,
    /// The height of the lane handle under the pointer.
    pub handle: Option<f32>,
    pub palette: Palette,
}

struct Painter<'a> {
    origin: Point<Pixels>,
    window: &'a mut Window,
    cx: &'a mut App,
}

impl Painter<'_> {
    fn bounds(&self, a: Area) -> Bounds<Pixels> {
        Bounds::new(self.origin + point(px(a.x), px(a.y)), size(px(a.w), px(a.h)))
    }

    fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: Hsla) {
        let bounds = self.bounds(Area { x, y, w, h });
        self.window.paint_quad(fill(bounds, color));
    }

    /// Text centred on `y`, cut off at `right`.
    fn text(&mut self, text: String, font: Font, font_size: f32, (x, y): (f32, f32), right: f32, color: Hsla) {
        let run = TextRun { len: text.len(), font, color, background_color: None, underline: None, strikethrough: None };
        let line = self.window.text_system().shape_line(text.into(), px(font_size), &[run], None);
        let height = font_size * 1.3;
        let bounds = self.bounds(Area { x, y: y - height / 2.0, w: right - x, h: height });
        let cx = &mut *self.cx;
        self.window.with_content_mask(Some(ContentMask { bounds }), |window| {
            // Text that can't be drawn is left out; the shapes still show where the words are.
            line.paint(bounds.origin, px(height), TextAlign::Left, None, window, cx).ok();
        });
    }
}

impl Scene {
    pub fn paint(&self, bounds: Bounds<Pixels>, window: &mut Window, cx: &mut App) {
        window.with_content_mask(Some(ContentMask { bounds }), |window| {
            let height = f32::from(bounds.size.height);
            let mut painter = Painter { origin: bounds.origin, window, cx };
            painter.rect(0.0, 0.0, self.view.width, height, self.palette.tl_bg);
            self.wave(height, &mut painter);
            self.ruler(&mut painter);
            self.lines(&mut painter);
            self.words(&mut painter);
            let label = Font { weight: FontWeight::SEMIBOLD, ..font(FONT) };
            painter.text("BG".into(), label, 10.0, (4.0, self.rows.bg.top + self.rows.bg.height / 2.0), 40.0, self.palette.muted);
            if let Some(area) = self.selection_box {
                painter.rect(area.x, area.y, area.w, area.h, self.palette.tl_select_band);
                let bounds = painter.bounds(area);
                painter.window.paint_quad(outline(bounds, self.palette.accent, Default::default()));
            }
            if let Some(y) = self.handle {
                painter.rect(0.0, y.round() - 1.0, self.view.width, 2.0, self.palette.accent);
            }
            self.playhead(height, &mut painter);
        });
    }

    fn wave(&self, height: f32, painter: &mut Painter) {
        let (view, p) = (&self.view, &self.palette);
        let (top, bottom) = (WAVE_TOP, (self.rows.line.top - LANE_GAP).max(WAVE_TOP));
        if let Some(image) = &self.spectrogram {
            let area = painter.bounds(Area { x: 0.0, y: top, w: view.width, h: bottom - top });
            for (i, tile) in image.tiles.iter().enumerate() {
                let start = i * SpectrogramImage::TILE;
                let end = (start + SpectrogramImage::TILE).min(image.frames);
                let time = |frame: usize| frame as f64 / SpectrogramImage::FRAMES_PER_SECOND;
                let (from, to) = (view.x(time(start)), view.x(time(end)));
                if to < 0.0 || from > view.width {
                    continue;
                }
                let whole = painter.bounds(Area { x: from, y: top, w: to - from, h: bottom - top });
                painter.window.with_content_mask(Some(ContentMask { bounds: area }), |window| {
                    window.paint_image(whole, whole, Corners::default(), tile.clone(), 0, false).ok();
                });
            }
        }
        for (from, to) in all_lines(&self.doc).into_iter().filter(|l| self.selected_lines.contains(&l.id)).filter_map(line_span) {
            painter.rect(view.x(from), RULER, ((to - from) * view.scale) as f32, height - RULER, p.tl_select_band);
        }
        if self.spectrogram.is_some() {
            return;
        }
        let (middle, reach) = ((top + bottom) / 2.0, (bottom - top) / 2.0);
        let peaks = &self.sound.peaks;
        let per_second = f64::from(PEAKS_PER_SECOND);
        for x in 0..view.width as usize {
            let t = view.time(x as f32);
            let from = (t * per_second) as usize;
            let to = (((t + 1.0 / view.scale) * per_second) as usize).max(from + 1).min(peaks.len());
            let peak = peaks.get(from..to).into_iter().flatten().copied().fold(0.0, f32::max);
            if peak > 0.0 {
                let color = if t < self.now { p.tl_wave_played } else { p.tl_wave };
                painter.rect(x as f32, middle - peak * reach, 1.0, (peak * reach * 2.0).max(1.0), color);
            }
        }
    }

    fn ruler(&self, painter: &mut Painter) {
        let (view, p) = (&self.view, &self.palette);
        painter.rect(0.0, 0.0, view.width, RULER, p.tl_ruler);
        let step = tick_step(view.scale);
        for i in (view.from / step) as u64..=(view.to() / step) as u64 {
            let t = i as f64 * step;
            let x = view.x(t);
            painter.rect(x.round(), RULER - 6.0, 1.0, 6.0, p.tl_tick);
            painter.text(tick_label(t, step), even_digits(), 10.0, (x + 4.0, RULER / 2.0), x + 70.0, p.muted);
        }
    }

    fn lines(&self, painter: &mut Painter) {
        let p = &self.palette;
        let lines = all_lines(&self.doc);
        for shape in &self.shapes.lines {
            let area = shape.area;
            let color = if self.selected_lines.contains(&shape.id) { p.tl_line_selected } else { p.tl_line };
            let bounds = painter.bounds(area);
            painter.window.paint_quad(fill(bounds, color).corner_radii(px(3.0)));
            // Long lines keep their words in view while the timeline scrolls through them.
            let (left, right) = (area.x.max(0.0) + 5.0, area.x + area.w - 4.0);
            if right - left > 10.0 {
                let words: Vec<_> = lines[shape.index].words.iter().map(|w| w.text.as_str()).collect();
                let font_size = if shape.half { 8.0 } else { 10.5 };
                painter.text(format!("{}  {}", shape.index + 1, words.join(" ")), font(FONT), font_size, (left, area.y + area.h / 2.0), right, p.muted);
            }
        }
    }

    fn words(&self, painter: &mut Painter) {
        let p = &self.palette;
        let lines = all_lines(&self.doc);
        let mut lane: Option<(&str, Lane, Vec<bool>)> = None;
        let mut line = None;
        for shape in &self.shapes.words {
            let (word, area) = (&shape.word, shape.area);
            if lane.as_ref().is_none_or(|(id, of, _)| *id != word.line_id || *of != word.lane) {
                line = lines.iter().find(|l| l.id == word.line_id);
                lane = line.map(|l| (word.line_id.as_str(), word.lane, overlapping(lane_words(l, word.lane))));
            }
            let (Some(line), Some((_, _, out_of_order))) = (line, &lane) else { continue };
            let selected = self.selected_words.contains(word);
            let color = match word {
                _ if selected => p.accent,
                w if out_of_order[w.index] => p.tl_word_bad,
                w if self.unsure.contains(w) => p.tl_word_low,
                w if self.selected_lines.contains(&w.line_id) => p.tl_word_active,
                _ => p.tl_word,
            };
            let bounds = painter.bounds(area);
            let edge = if selected { p.accent } else { p.tl_word_edge };
            painter.window.paint_quad(quad(bounds, px(3.0), color, px(1.0), edge, Default::default()));
            let handle = if selected { p.tl_word_handle_selected } else { p.tl_word_handle };
            for x in [area.x, area.x + area.w - 2.0] {
                painter.rect(x, area.y + 3.0, 2.0, area.h - 6.0, handle);
            }
            if area.w > 14.0 {
                let font_size = match area.h {
                    h if h >= 32.0 => 13.0,
                    h if h >= 20.0 => 11.0,
                    _ => 9.0,
                };
                let color = if selected { p.accent_contrast } else { p.text };
                let text = lane_words(line, word.lane)[word.index].text.clone();
                painter.text(text, font(FONT), font_size, (area.x + 5.0, area.y + area.h / 2.0), area.x + area.w - 4.0, color);
            }
        }
    }

    fn playhead(&self, height: f32, painter: &mut Painter) {
        let x = self.view.x(self.now);
        if !(0.0..=self.view.width).contains(&x) {
            return;
        }
        let color = self.palette.playhead;
        painter.rect(x.round(), 0.0, 1.5, height, color);
        let at = |dx: f32, y: f32| painter.origin + point(px(x.round() + 0.75 + dx), px(y));
        let mut triangle = PathBuilder::fill();
        triangle.move_to(at(-5.5, 0.0));
        triangle.line_to(at(5.5, 0.0));
        triangle.line_to(at(0.0, 7.0));
        triangle.close();
        if let Ok(path) = triangle.build() {
            painter.window.paint_path(path, color);
        }
    }
}
