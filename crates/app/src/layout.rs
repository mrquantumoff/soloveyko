//! Panel and timeline sizes the user set, and where the timeline's rows sit.

use serde::{Deserialize, Serialize};

/// Heights of the timeline's word lanes and the gap between them, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Lanes {
    pub main: f32,
    pub bg: f32,
    pub gap: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TimelineView {
    #[default]
    Waveform,
    Spectrogram,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Layout {
    /// Share of the workspace width taken by the lyrics list.
    pub lyrics_share: f32,
    /// Height of the waveform or spectrogram; the timeline grows around it.
    pub wave_height: f32,
    pub lanes: Lanes,
    pub view: TimelineView,
}

/// A size the user drags in the timeline. Its handle sits on the top edge of the lane it sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneEdge {
    Main,
    Gap,
    Bg,
}

impl LaneEdge {
    pub const ALL: [LaneEdge; 3] = [LaneEdge::Main, LaneEdge::Gap, LaneEdge::Bg];

    pub fn range(self) -> (f32, f32) {
        match self {
            LaneEdge::Main => (20.0, 80.0),
            LaneEdge::Bg => (14.0, 60.0),
            LaneEdge::Gap => (0.0, 48.0),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            LaneEdge::Main => "Resize the main words lane",
            LaneEdge::Gap => "Resize the gap between word lanes",
            LaneEdge::Bg => "Resize the backing vocals lane",
        }
    }
}

impl Default for Lanes {
    fn default() -> Self {
        Lanes { main: 36.0, bg: 26.0, gap: 10.0 }
    }
}

impl Default for Layout {
    fn default() -> Self {
        Layout { lyrics_share: 0.55, wave_height: 160.0, lanes: Lanes::default(), view: TimelineView::default() }
    }
}

impl Lanes {
    pub fn get(&self, edge: LaneEdge) -> f32 {
        match edge {
            LaneEdge::Main => self.main,
            LaneEdge::Gap => self.gap,
            LaneEdge::Bg => self.bg,
        }
    }

    /// These lanes with one size changed, kept in its range.
    pub fn with(mut self, edge: LaneEdge, size: f32) -> Lanes {
        let (lo, hi) = edge.range();
        let slot = match edge {
            LaneEdge::Main => &mut self.main,
            LaneEdge::Gap => &mut self.gap,
            LaneEdge::Bg => &mut self.bg,
        };
        *slot = size.clamp(lo, hi).round();
        self
    }
}

pub const SHARE_RANGE: (f32, f32) = (0.2, 0.8);
const MIN_WAVE: f32 = 40.0;
/// Room kept for the top bar, transport, status bar and a usable lyrics pane.
const RESERVED_HEIGHT: f32 = 320.0;

// The timeline, top down: ruler, waveform, line spans, main words, the gap, adlibs, then room for the scrollbar.
pub const RULER: f32 = 18.0;
pub const WAVE_TOP: f32 = RULER + 4.0;
pub const LANE_GAP: f32 = 4.0;
pub const LINE_ROW: f32 = 18.0;
pub const BOTTOM_PAD: f32 = 16.0;

/// Height of the timeline holding a `wave`-tall waveform above `lanes`.
pub fn timeline_height(wave: f32, lanes: &Lanes) -> f32 {
    WAVE_TOP + wave + LANE_GAP + LINE_ROW + LANE_GAP + lanes.main + lanes.gap + lanes.bg + BOTTOM_PAD
}

/// Waveform heights that leave the rest of the window usable.
pub fn wave_range(lanes: &Lanes, window_height: f32) -> (f32, f32) {
    (MIN_WAVE, (window_height - RESERVED_HEIGHT - timeline_height(0.0, lanes)).max(MIN_WAVE))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Row {
    pub top: f32,
    pub height: f32,
}

impl Row {
    pub fn bottom(&self) -> f32 {
        self.top + self.height
    }
}

/// Where each row under the waveform sits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaneRows {
    pub line: Row,
    pub main: Row,
    pub bg: Row,
}

/// The rows of a `height`-tall timeline, built up from the bottom.
pub fn lane_rows(height: f32, lanes: &Lanes) -> LaneRows {
    let bg = height - BOTTOM_PAD - lanes.bg;
    let main = bg - lanes.gap - lanes.main;
    let line = main - LANE_GAP - LINE_ROW;
    LaneRows {
        line: Row { top: line, height: LINE_ROW },
        main: Row { top: main, height: lanes.main },
        bg: Row { top: bg, height: lanes.bg },
    }
}

/// How close to a lane handle the pointer must be to grab it.
pub const HANDLE_PX: f32 = 4.0;

/// The timeline is anchored to the bottom of the window, so a lane grows upwards and its top edge,
/// the handle, moves with the pointer.
pub fn lane_handles(height: f32, lanes: &Lanes) -> [(LaneEdge, f32); 3] {
    let rows = lane_rows(height, lanes);
    [
        (LaneEdge::Main, rows.line.top - LANE_GAP / 2.0),
        (LaneEdge::Gap, rows.main.bottom()),
        (LaneEdge::Bg, rows.bg.top),
    ]
}

pub fn lane_handle_at(y: f32, height: f32, lanes: &Lanes) -> Option<LaneEdge> {
    // With little or no gap the gap and adlib handles meet: the gap's takes the side above, the adlib's the side below.
    let split = if lanes.gap < 2.0 * HANDLE_PX { HANDLE_PX / 2.0 } else { 0.0 };
    let mut best = None;
    let mut distance = HANDLE_PX;
    for (edge, handle) in lane_handles(height, lanes) {
        let nudge = match edge {
            LaneEdge::Main => 0.0,
            LaneEdge::Gap => -split,
            LaneEdge::Bg => split,
        };
        let d = (y - handle - nudge).abs();
        if d <= distance {
            (best, distance) = (Some(edge), d);
        }
    }
    best
}

impl Layout {
    pub fn clamped(mut self, window_height: f32) -> Layout {
        for edge in LaneEdge::ALL {
            self.lanes = self.lanes.with(edge, self.lanes.get(edge));
        }
        let (lo, hi) = wave_range(&self.lanes, window_height);
        self.wave_height = self.wave_height.clamp(lo, hi).round();
        self.lyrics_share = self.lyrics_share.clamp(SHARE_RANGE.0, SHARE_RANGE.1);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taller_lanes_grow_the_timeline_instead_of_shrinking_the_waveform() {
        let tall = Layout { wave_height: 200.0, lanes: Lanes { main: 60.0, bg: 40.0, gap: 30.0 }, ..Layout::default() }.clamped(1200.0);
        assert_eq!(tall.wave_height, 200.0);
        let grown = timeline_height(tall.wave_height, &tall.lanes) - timeline_height(200.0, &Lanes::default());
        assert_eq!(grown, 24.0 + 14.0 + 20.0);
    }

    #[test]
    fn the_waveform_leaves_the_lyrics_pane_usable() {
        let layout = Layout { wave_height: 5000.0, ..Layout::default() }.clamped(900.0);
        assert!(timeline_height(layout.wave_height, &layout.lanes) <= 900.0 - 320.0);
        assert_eq!(Layout { wave_height: 0.0, ..Layout::default() }.clamped(900.0).wave_height, 40.0);
    }

    #[test]
    fn a_handle_moves_with_the_pointer_and_leaves_the_ones_below_it() {
        // The timeline hangs from the bottom of the window, so screen positions are measured up from there.
        let from_bottom = |lanes: &Lanes| {
            let height = timeline_height(160.0, lanes);
            lane_handles(height, lanes).map(|(_, y)| height - y)
        };
        for (i, edge) in LaneEdge::ALL.into_iter().enumerate() {
            for dy in [-12.0, 7.0] {
                let lanes = Lanes::default();
                let before = from_bottom(&lanes);
                let after = from_bottom(&lanes.with(edge, lanes.get(edge) - dy));
                assert_eq!(after[i], before[i] - dy);
                assert_eq!(after[i + 1..], before[i + 1..]);
            }
        }
    }

    #[test]
    fn a_lane_stops_at_its_size_limits() {
        assert_eq!(Lanes::default().with(LaneEdge::Gap, -500.0).gap, 0.0);
        assert_eq!(Lanes::default().with(LaneEdge::Main, 500.0).main, 80.0);
    }

    #[test]
    fn the_handle_under_the_pointer_is_found_even_where_two_meet() {
        let lanes = Lanes { gap: 0.0, ..Lanes::default() };
        let height = timeline_height(160.0, &lanes);
        let [_, (_, gap), (_, bg)] = lane_handles(height, &lanes);
        assert_eq!(gap, bg);
        assert_eq!(lane_handle_at(gap - 1.0, height, &lanes), Some(LaneEdge::Gap));
        assert_eq!(lane_handle_at(bg + 1.0, height, &lanes), Some(LaneEdge::Bg));
        assert_eq!(lane_handle_at(bg + 20.0, height, &lanes), None);
    }
}
