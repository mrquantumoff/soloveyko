//! Prints how fast the app draws, once a second. Only in builds with the `profiler` feature.

use std::collections::BTreeMap;
use std::time::Duration;

use gpui_kit::App;
use gpui_kit::profiler::journal::{ForegroundEvent, ForegroundJournalEntry};
use gpui_kit::profiler::{FrameEvent, FrameTimingCollector, set_trace_enabled};

pub fn init(cx: &mut App) {
    set_trace_enabled(true);
    let mut journal = cx.foreground_journal().collector();
    cx.spawn(async move |cx| {
        let mut frames = FrameTimingCollector::new();
        loop {
            cx.background_executor().timer(Duration::from_secs(1)).await;
            report(&frames.collect_unseen());
            report_views(&journal.collect_unseen().entries);
        }
    })
    .detach();
}

fn report(events: &[FrameEvent]) {
    let (mut draws, mut presents, mut gaps) = (Vec::new(), Vec::new(), Vec::new());
    let mut phases = [Duration::ZERO; 3];
    for event in events {
        match event {
            FrameEvent::Draw(draw) => {
                draws.push(draw.draw_duration());
                for (sum, phase) in phases.iter_mut().zip([draw.phases.request_layout, draw.phases.prepaint, draw.phases.paint]) {
                    *sum += phase;
                }
            }
            FrameEvent::Present(present) => {
                presents.push(present.present_duration());
                gaps.extend(present.animation_interval);
            }
        }
    }
    if draws.is_empty() {
        return;
    }
    let [layout, prepaint, paint] = phases.map(|sum| ms(sum / draws.len() as u32));
    let count = draws.len();
    let (draws, presents, gaps) = (spread(draws), spread(presents), spread(gaps));
    eprintln!("frames {count:3} | draw {draws} | layout {layout:.2} prepaint {prepaint:.2} paint {paint:.2} | present {presents} | gap {gaps}");
}

/// The time each view took this second beyond its children's. Only a phase that takes half a millisecond is recorded.
fn report_views(entries: &[ForegroundJournalEntry]) {
    let mut views = BTreeMap::<_, (u32, Duration)>::new();
    for entry in entries {
        if let ForegroundJournalEntry::Event(ForegroundEvent::View(view)) = entry {
            let (count, sum) = views.entry((view.name, view.phase.as_str())).or_default();
            *count += 1;
            *sum += view.self_duration;
        }
    }
    for ((name, phase), (count, sum)) in views {
        eprintln!("  {name} {phase}: {count} times, {:.2} on average", ms(sum / count));
    }
}

fn ms(time: Duration) -> f64 {
    time.as_secs_f64() * 1000.0
}

/// The middle, the 99th percentile and the longest, in milliseconds.
fn spread(mut times: Vec<Duration>) -> String {
    times.sort();
    let at = |share: f64| times.get(((times.len() as f64 * share) as usize).min(times.len().saturating_sub(1))).map_or(0.0, |t| ms(*t));
    format!("{:.2}/{:.2}/{:.2}", at(0.5), at(0.99), at(1.0))
}
