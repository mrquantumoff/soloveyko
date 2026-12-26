//! A row's words as shapes on the page: where each breaks onto a new line, and how it is drawn while sung.

use std::ops::Range;

use gpui_kit::{Bounds, ContentMask, Font, FontId, FontWeight, GlyphId, Hsla, Pixels, Point, SharedString, TextRun, Window, font, point, px};
use soloveyko_core::lyrics::{Seconds, Word};
use unicode_segmentation::UnicodeSegmentation as _;

use super::motion::{Pose, letter_pose, word_pose, word_progress};
use crate::theme::FONT;

/// A word held this long is sung letter by letter.
const HELD: Seconds = 1.0;
const LINE_HEIGHT: f32 = 1.18;
const LETTER_SPACING: f32 = -0.025;
/// Words grow from here, as a share of the line's height.
const ORIGIN: f32 = 0.6;
/// How much of a word is between lit and unlit at once.
const FEATHER: f32 = 0.2;

struct Glyph {
    font: FontId,
    id: GlyphId,
    /// From the unit's left edge.
    x: f32,
    is_emoji: bool,
}

/// Glyphs that light together from left to right.
struct Unit {
    word: usize,
    /// Which letter of how many, in a word sung letter by letter.
    letter: Option<(usize, usize)>,
    x: f32,
    width: f32,
    glyphs: Vec<Glyph>,
}

/// Syllables joined without a space. They stay on one line and move together.
struct Group {
    words: Range<usize>,
    x: f32,
    line: usize,
    width: f32,
    units: Vec<Unit>,
}

pub struct Layout {
    groups: Vec<Group>,
    size: f32,
    /// From the top of a line to its letters' feet.
    baseline: f32,
    pub height: f32,
}

pub struct Colors {
    pub sung: Hsla,
    pub unsung: Hsla,
    /// None when a glow wouldn't show against the background.
    pub glow: Option<Hsla>,
}

pub fn text(words: &[Word]) -> SharedString {
    words.iter().map(|w| if w.space_after { format!("{} ", w.text) } else { w.text.clone() }).collect::<String>().trim_end().to_string().into()
}

fn held(word: &Word) -> Option<(Seconds, Seconds)> {
    word.begin.zip(word.end).filter(|(begin, end)| end - begin >= HELD)
}

fn lyrics_font() -> Font {
    Font { weight: FontWeight::BOLD, ..font(FONT) }
}

/// Scripts whose letters join up must not be pulled apart or together.
fn joins(text: &str) -> bool {
    text.chars().any(|c| matches!(c, '\u{0590}'..='\u{109f}' | '\u{1780}'..='\u{18af}' | '\u{fb1d}'..='\u{fefc}'))
}

impl Layout {
    pub fn new(words: &[Word], size: f32, max_width: f32, right: bool, window: &Window) -> Layout {
        let mut baseline = 0.0;
        let mut shape = |text: &str| {
            let run = TextRun { len: text.len(), font: lyrics_font(), color: Hsla::default(), background_color: None, underline: None, strikethrough: None };
            let line = window.text_system().shape_line(text.replace('\n', " ").into(), px(size), &[run], None);
            // The font's own height, centred in the line.
            baseline = (size * LINE_HEIGHT - f32::from(line.ascent + line.descent)) / 2.0 + f32::from(line.ascent);
            let spacing = if joins(text) { 0.0 } else { size * LETTER_SPACING };
            let glyphs = line.runs.iter().flat_map(|run| run.glyphs.iter().map(move |g| (run.font_id, g)));
            let glyphs: Vec<_> = glyphs
                .map(|(font, g)| {
                    let before = text.get(..g.index).map_or(0, |t| t.chars().count());
                    Glyph { font, id: g.id, x: f32::from(g.position.x) + spacing * before as f32, is_emoji: g.is_emoji }
                })
                .collect();
            (glyphs, f32::from(line.width) + spacing * text.chars().count() as f32)
        };
        let space = shape(" ").1;

        let mut groups: Vec<Group> = Vec::new();
        let mut start = 0;
        for end in (1..=words.len()).filter(|&i| i == words.len() || words[i - 1].space_after) {
            let (mut units, mut width) = (Vec::new(), 0.0);
            for (word, syllable) in words.iter().enumerate().take(end).skip(start) {
                let letters: Vec<&str> = if held(syllable).is_some() && !joins(&syllable.text) { syllable.text.graphemes(true).collect() } else { Vec::new() };
                let count = letters.len();
                let parts = if letters.is_empty() { vec![(None, syllable.text.as_str())] } else { letters.into_iter().enumerate().map(|(i, l)| (Some((i, count)), l)).collect() };
                for (letter, part) in parts {
                    let (glyphs, part_width) = shape(part);
                    units.push(Unit { word, letter, x: width, width: part_width, glyphs });
                    width += part_width;
                }
            }
            groups.push(Group { words: start..end, x: 0.0, line: 0, width, units });
            start = end;
        }

        let (mut x, mut line, mut first) = (0.0, 0, 0);
        for i in 0..=groups.len() {
            if i == groups.len() || (x > 0.0 && x + groups[i].width > max_width) {
                if right {
                    let shift = max_width - (x - space);
                    groups[first..i].iter_mut().for_each(|g| g.x += shift);
                }
                if i == groups.len() {
                    break;
                }
                (x, first) = (0.0, i);
                line += 1;
            }
            (groups[i].x, groups[i].line) = (x, line);
            x += groups[i].width + space;
        }
        let lines = if groups.is_empty() { 0 } else { line + 1 };
        Layout { groups, size, baseline, height: lines as f32 * size * LINE_HEIGHT }
    }

    /// Draws the words as they look at `t`, with the first line's top left corner at `origin`.
    pub fn paint(&self, origin: Point<Pixels>, words: &[Word], row_begin: Option<Seconds>, t: Seconds, colors: &Colors, window: &mut Window) {
        let line_height = self.size * LINE_HEIGHT;
        for group in &self.groups {
            let corner = origin + point(px(group.x), px(group.line as f32 * line_height));
            let own_motion = group.units.iter().any(|u| u.letter.is_some());
            let sung = &words[group.words.clone()];
            let begin = sung.iter().find_map(|w| w.begin);
            let end = sung.iter().rev().find_map(|w| w.end);
            let together = word_pose(word_progress(begin, end, row_begin, t));
            for unit in &group.units {
                let word = &words[unit.word];
                let (p, pose) = match (unit.letter, held(word)) {
                    (Some((i, count)), Some(span)) => letter_pose(i, count, span, t),
                    _ => {
                        let p = word_progress(word.begin, word.end, row_begin, t);
                        (p, if own_motion { word_pose(p) } else { together })
                    }
                };
                // What stays in place while the word grows around it.
                let center = if own_motion { unit.x + unit.width / 2.0 } else { group.width / 2.0 };
                self.paint_unit(unit, corner, center, p, pose, colors, window);
            }
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn paint_unit(&self, unit: &Unit, corner: Point<Pixels>, center: f32, p: f32, pose: Pose, colors: &Colors, window: &mut Window) {
        let line_height = self.size * LINE_HEIGHT;
        let place = |x: f32| corner.x + px(center + (x - center) * pose.scale);
        let origin_y = line_height * ORIGIN;
        let foot = corner.y + px(origin_y + (self.baseline - origin_y) * pose.scale + pose.lift * self.size);
        // Glyphs are kept for reuse per size, so sizes go in steps too small to notice.
        let size = px((self.size * pose.scale * 2.0).round() / 2.0);
        let draw = |shift: Point<Pixels>, color: Hsla, window: &mut Window| {
            for glyph in &unit.glyphs {
                let at = point(place(unit.x + glyph.x), foot) + shift;
                let painted =
                    if glyph.is_emoji { window.paint_emoji(at, glyph.font, glyph.id, size) } else { window.paint_glyph(at, glyph.font, glyph.id, size, color) };
                // A glyph that can't be drawn is left out; the rest of the line is still worth showing.
                painted.ok();
            }
        };
        if let Some(glow) = colors.glow.filter(|_| pose.glow.alpha > 0.01) {
            // Faint copies in two rings stand in for a blur.
            for (radius, copies, share) in [(0.5, 6, 0.1), (1.1, 10, 0.045)] {
                for i in 0..copies {
                    let angle = i as f32 / copies as f32 * std::f32::consts::TAU;
                    let radius = radius * pose.glow.blur * self.size;
                    draw(point(px(angle.cos() * radius), px(angle.sin() * radius)), glow.opacity(pose.glow.alpha * share * 2.0), window);
                }
            }
        }
        if p <= 0.0 || p >= 1.0 {
            return draw(Point::default(), if p >= 1.0 { colors.sung } else { colors.unsung }, window);
        }
        // The light crosses the word from left to right with a soft edge.
        const STEPS: usize = 6;
        let scale = window.scale_factor();
        let (left, width) = (place(unit.x), px(unit.width * pose.scale));
        let edge = |share: f32| px((f32::from(left + width * share) * scale).round() / scale);
        let front = p * (1.0 + FEATHER) - FEATHER;
        let margin = px(self.size);
        let mut from = left - margin;
        for step in 0..=STEPS + 1 {
            let to = if step > STEPS { left + width + margin } else { edge(front + FEATHER * step as f32 / STEPS as f32) };
            let lit = 1.0 - (step as f32 - 0.5).clamp(0.0, STEPS as f32) / STEPS as f32;
            if to > from {
                let color = Hsla { a: colors.unsung.a + (colors.sung.a - colors.unsung.a) * if step > STEPS { 0.0 } else { lit }, ..colors.sung };
                let bounds = Bounds::new(point(from, corner.y - margin), gpui_kit::size(to - from, px(line_height) + margin * 2.0));
                window.with_content_mask(Some(ContentMask { bounds }), |window| draw(Point::default(), color, window));
                from = to;
            }
        }
    }
}

