//! How a word moves and lights while it is sung.

use soloveyko_core::lyrics::Seconds;

/// Held letters finish lighting this long before the word ends.
const HELD_TAIL: Seconds = 0.25;

/// A word's size, height above its line and glow at one moment. Lift and blur are in ems of the word.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    pub scale: f32,
    pub lift: f32,
    pub glow: Glow,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glow {
    pub blur: f32,
    pub alpha: f32,
}

pub fn smooth(x: f32) -> f32 {
    x * x * (3.0 - 2.0 * x)
}

/// How much of a span has passed, from 0 to 1.
pub fn progress(t: Seconds, begin: Seconds, end: Seconds) -> f32 {
    if end > begin { ((t - begin) / (end - begin)).clamp(0.0, 1.0) as f32 } else { f32::from(u8::from(t >= begin)) }
}

/// Untimed words light with their row; a word with no end lights at its start.
pub fn word_progress(begin: Option<Seconds>, end: Option<Seconds>, row_begin: Option<Seconds>, t: Seconds) -> f32 {
    match (begin, end) {
        (Some(begin), Some(end)) => progress(t, begin, end),
        _ => f32::from(u8::from(begin.or(row_begin).is_some_and(|at| t >= at))),
    }
}

/// Eased keyframes: each segment eases in and out, so the motion never jumps at a key.
fn curve(keys: &[(f32, f32)], p: f32) -> f32 {
    match keys.iter().position(|(x, _)| *x >= p) {
        Some(0) => keys[0].1,
        Some(i) => {
            let ((x0, y0), (x1, y1)) = (keys[i - 1], keys[i]);
            y0 + (y1 - y0) * smooth((p - x0) / (x1 - x0))
        }
        None => keys[keys.len() - 1].1,
    }
}

/// `p` is how much of the word has been sung.
pub fn word_pose(p: f32) -> Pose {
    let glow = curve(&[(0.0, 0.0), (0.15, 1.0), (0.6, 1.0), (1.0, 0.0)], p);
    Pose {
        scale: curve(&[(0.0, 0.95), (0.7, 1.05), (1.0, 1.0)], p),
        lift: curve(&[(0.0, 0.01), (0.9, -1.0 / 60.0), (1.0, 0.0)], p),
        glow: Glow { blur: 5.0 / 56.0 * glow, alpha: 0.35 * glow },
    }
}

/// One letter of a word held for a while. Each lights in its own slice of the word; the one being sung
/// swells, and its neighbours swell less the further away they are. Returns the letter's own progress too.
pub fn letter_pose(index: usize, count: usize, (begin, end): (Seconds, Seconds), t: Seconds) -> (f32, Pose) {
    let slice = (end - begin - HELD_TAIL) / count as f64;
    let cursor = ((t - begin) / slice).clamp(-1e6, 1e6) as f32;
    let fade = |x: Seconds| smooth(x.clamp(0.0, 1.0) as f32);
    let strength = fade((t - begin) / 0.15) * (1.0 - fade((t - end + HELD_TAIL) / HELD_TAIL));
    let p = (cursor - index as f32).clamp(0.0, 1.0);
    let distance = (cursor - (index as f32 + 0.5)).abs();
    let swell = strength / (1.0 + distance.powf(2.8));
    let glow = strength / (1.0 + 0.9 * distance);
    let pose = Pose {
        scale: 0.95 + 0.05 * smooth(p) + 0.2 * swell,
        lift: 0.01 * (1.0 - smooth(p)) - 2.0 / 56.0 * swell,
        glow: Glow { blur: 10.0 / 56.0 * glow, alpha: 0.6 * glow },
    };
    (p, pose)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untimed_words_light_with_their_row() {
        assert_eq!(word_progress(None, None, Some(2.0), 1.9), 0.0);
        assert_eq!(word_progress(None, None, Some(2.0), 2.0), 1.0);
        assert_eq!(word_progress(None, None, None, 9.0), 0.0);
        assert_eq!(word_progress(Some(3.0), None, Some(2.0), 2.5), 0.0);
        assert_eq!(word_progress(Some(3.0), None, Some(2.0), 3.0), 1.0);
        assert_eq!(word_progress(Some(1.0), Some(3.0), None, 2.0), 0.5);
    }

    #[test]
    fn a_sung_word_rests_at_its_own_size() {
        assert_eq!(word_pose(1.0), Pose { scale: 1.0, lift: 0.0, glow: Glow { blur: 0.0, alpha: 0.0 } });
        assert_eq!(word_pose(0.0).scale, 0.95);
        assert_eq!(word_pose(0.7).scale, 1.05);
    }

    #[test]
    fn the_letter_being_sung_swells_most_and_all_are_lit_before_the_end() {
        let at = |t| std::array::from_fn::<_, 4, _>(|i| letter_pose(i, 4, (0.0, 2.25), t));
        let middle = at(0.75);
        assert!(middle[1].1.scale > middle[0].1.scale && middle[1].1.scale > middle[2].1.scale && middle[2].1.scale > middle[3].1.scale);
        assert!(at(2.0).iter().all(|(p, _)| *p == 1.0));
        assert!(at(f64::INFINITY).iter().all(|(p, pose)| *p == 1.0 && pose.scale == 1.0));
        assert!(at(f64::NEG_INFINITY).iter().all(|(p, pose)| *p == 0.0 && pose.scale == 0.95));
    }
}
