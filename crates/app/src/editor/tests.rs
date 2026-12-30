use std::collections::HashSet;

use soloveyko_core::lyrics::AgentType;
use soloveyko_core::lyrics::plain::parse_plain_lyrics;
use soloveyko_core::lyrics::ttml::serialize_ttml;

use super::*;

type Times = Vec<(Option<f64>, Option<f64>)>;

fn main(line: &str, index: usize) -> WordRef {
    WordRef { line_id: line.into(), lane: Lane::Main, index }
}

fn bg(line: &str, index: usize) -> WordRef {
    WordRef { lane: Lane::Bg, ..main(line, index) }
}

fn plain(text: &str) -> LyricsDoc {
    parse_plain_lyrics(text, "en")
}

/// Each line's words get consecutive one-second slots starting at the given time.
fn timed(text: &str, starts: &[f64]) -> LyricsDoc {
    let mut doc = plain(text);
    for (line, start) in all_lines_mut(&mut doc).into_iter().zip(starts) {
        for (i, word) in line.words.iter_mut().chain(&mut line.background).enumerate() {
            word.begin = Some(start + i as f64);
            word.end = Some(start + i as f64 + 1.0);
        }
    }
    doc
}

fn lane_times(editor: &Editor, line: &str, lane: Lane) -> Times {
    lane_words(find_line(editor.doc(), line).unwrap(), lane).iter().map(|w| (w.begin, w.end)).collect()
}

fn times(editor: &Editor, line: &str) -> Times {
    lane_times(editor, line, Lane::Main)
}

fn spans(spans: &[(f64, f64)]) -> Times {
    spans.iter().map(|&(b, e)| (Some(b), Some(e))).collect()
}

fn texts(editor: &Editor) -> Vec<String> {
    let line = |l: &Line| l.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
    all_lines(editor.doc()).into_iter().map(line).collect()
}

fn ids(editor: &Editor) -> Vec<String> {
    all_lines(editor.doc()).into_iter().map(|l| l.id.clone()).collect()
}

fn at(start: f64, end: f64, confidence: f32) -> Option<WordTime> {
    Some(WordTime { start, end, confidence })
}

fn aligned(id: &str, words: Vec<Option<WordTime>>, background: Vec<Option<WordTime>>) -> (String, LineTimes) {
    (id.into(), LineTimes { words, background })
}

fn confidences(editor: &Editor, words: &[WordRef]) -> Vec<Option<f32>> {
    words.iter().map(|w| editor.now.confidence.get(w).copied()).collect()
}

mod tap_sync {
    use super::*;

    fn start(from: Option<WordRef>) -> Editor {
        let mut e = Editor::new(plain("one two\nthree"));
        e.tap_start(from);
        e
    }

    fn press(e: &mut Editor, down: f64, up: f64) {
        e.tap_down(down);
        e.tap_up(up);
    }

    #[test]
    fn stamps_each_press_as_the_next_words_begin_and_the_previous_words_end() {
        let mut e = start(None);
        press(&mut e, 1.0, 1.05);
        press(&mut e, 1.6, 1.65);
        assert_eq!(times(&e, "L1"), [(Some(1.0), Some(1.6)), (Some(1.6), None)]);
        assert_eq!(e.selection.word, Some(main("L1", 1)));
    }

    #[test]
    fn sets_the_end_on_release_when_the_key_was_held_and_keeps_it_on_the_next_press() {
        let mut e = start(None);
        press(&mut e, 1.0, 2.5);
        e.tap_down(4.0);
        assert_eq!(times(&e, "L1"), [(Some(1.0), Some(2.5)), (Some(4.0), None)]);
    }

    #[test]
    fn caps_the_previous_words_end_when_the_next_press_comes_much_later() {
        let mut e = start(None);
        press(&mut e, 1.0, 1.1);
        e.tap_down(20.0);
        assert_eq!(times(&e, "L1")[0], (Some(1.0), Some(4.0)));
    }

    #[test]
    fn continues_across_lines_and_finishes_the_last_word_on_stop() {
        let mut e = start(Some(main("L1", 1)));
        press(&mut e, 2.0, 2.1);
        press(&mut e, 3.0, 3.1);
        e.tap_stop(3.8);
        assert_eq!(times(&e, "L1")[1], (Some(2.0), Some(3.0)));
        assert_eq!(times(&e, "L2"), spans(&[(3.0, 3.8)]));
        assert_eq!(e.tap(), None);
    }

    #[test]
    fn undoes_one_press_at_a_time() {
        let mut e = start(None);
        press(&mut e, 1.0, 1.1);
        press(&mut e, 2.0, 2.1);
        e.undo();
        assert_eq!(times(&e, "L1"), [(Some(1.0), None), (None, None)]);
    }
}

mod timing_edits {
    use super::*;

    fn abc() -> Editor {
        Editor::new(timed("a b c", &[10.0]))
    }

    #[test]
    fn nudges_the_selected_words_begin_or_end() {
        let mut e = abc();
        e.select(main("L1", 1));
        e.nudge(Edge::Begin, 0.01);
        e.nudge(Edge::End, -0.1);
        assert_eq!(times(&e, "L1")[1], (Some(11.01), Some(11.9)));
    }

    #[test]
    fn clamps_dragged_edges_so_begin_never_passes_end_and_nothing_goes_negative() {
        let mut e = abc();
        e.set_time(&main("L1", 0), Edge::Begin, 10.5, None);
        e.set_time(&main("L1", 1), Edge::Begin, 99.0, None);
        e.set_time(&main("L1", 2), Edge::End, 1.0, None);
        assert_eq!(times(&e, "L1"), spans(&[(10.5, 11.0), (12.0, 12.0), (12.0, 12.0)]));
        let mut e = abc();
        e.set_time(&main("L1", 0), Edge::Begin, -5.0, None);
        assert_eq!(times(&e, "L1")[0], (Some(0.0), Some(11.0)));
        e.move_words(&[main("L1", 2)], -15.0, None);
        assert_eq!(times(&e, "L1"), spans(&[(0.0, 0.05), (0.05, 0.1), (0.1, 1.1)]));
    }

    #[test]
    fn folds_one_drag_into_a_single_undo_step() {
        let mut e = abc();
        for time in [10.6, 10.7, 10.8] {
            e.set_time(&main("L1", 0), Edge::End, time, Some(1));
        }
        assert_eq!(times(&e, "L1")[0], (Some(10.0), Some(10.8)));
        e.undo();
        assert_eq!(times(&e, "L1")[0], (Some(10.0), Some(11.0)));
        assert!(!e.can_undo());
    }

    #[test]
    fn drags_selected_lines_together_as_one_undo_step_keeping_the_selection() {
        let mut e = Editor::new(timed("a b\nc d\ne f", &[10.0, 20.0, 30.0]));
        let picked = vec!["L1".to_string(), "L2".to_string()];
        e.select_lines(picked.clone());
        e.grab(main("L2", 0));
        assert_eq!(e.selection.lines, picked);
        e.offset(0.5, Some(&picked), Some(2));
        e.offset(0.75, Some(&picked), Some(2));
        assert_eq!(times(&e, "L1")[0], (Some(10.75), Some(11.75)));
        assert_eq!(times(&e, "L2")[0], (Some(20.75), Some(21.75)));
        assert_eq!(times(&e, "L3")[0], (Some(30.0), Some(31.0)));
        e.undo();
        assert_eq!(times(&e, "L2")[0], (Some(20.0), Some(21.0)));
        assert!(!e.can_undo());
    }

    #[test]
    fn fills_gaps_shorter_than_the_threshold_only() {
        let mut doc = timed("a b c", &[0.0]);
        for (word, (begin, end)) in doc.sections[0].lines[0].words.iter_mut().zip([(0.0, 0.8), (1.0, 1.2), (3.0, 4.0)]) {
            (word.begin, word.end) = (Some(begin), Some(end));
        }
        let mut e = Editor::new(doc);
        e.fill_gaps(0.5);
        assert_eq!(times(&e, "L1"), spans(&[(0.0, 1.0), (1.0, 1.2), (3.0, 4.0)]));
    }

    #[test]
    fn offsets_given_lines_or_the_whole_song_never_below_zero() {
        let mut e = Editor::new(timed("a\nb", &[1.0, 5.0]));
        e.offset(-2.0, Some(&["L2".into()]), None);
        assert_eq!((times(&e, "L1"), times(&e, "L2")), (spans(&[(1.0, 2.0)]), spans(&[(3.0, 4.0)])));
        e.offset(-2.0, None, None);
        assert_eq!(times(&e, "L1"), spans(&[(0.0, 0.0)]));
    }
}

mod alignment {
    use super::*;

    #[test]
    fn writes_word_times_and_confidence_and_leaves_missing_words_untimed() {
        let mut e = Editor::new(plain("hello big world (ooh)"));
        e.apply_aligned(&[aligned("L1", vec![at(1.0, 1.5, -0.5), None, at(2.0, 2.4, -4.2)], vec![at(2.4, 3.0, -1.0)])]);
        assert_eq!(times(&e, "L1"), [(Some(1.0), Some(1.5)), (None, None), (Some(2.0), Some(2.4))]);
        assert_eq!(lane_times(&e, "L1", Lane::Bg), spans(&[(2.4, 3.0)]));
        let words = [main("L1", 0), main("L1", 1), main("L1", 2), bg("L1", 0)];
        assert_eq!(confidences(&e, &words), [Some(-0.5), None, Some(-4.2), Some(-1.0)]);
        assert!(e.is_low_confidence(&main("L1", 2)) && !e.is_low_confidence(&main("L1", 0)));
        assert!(!serialize_ttml(e.doc()).contains("confidence"));
    }

    #[test]
    fn skips_lines_whose_word_count_no_longer_matches_the_request() {
        let mut e = Editor::new(plain("a b\nc"));
        e.apply_aligned(&[aligned("L1", vec![at(1.0, 2.0, 0.0)], vec![]), aligned("L2", vec![at(3.0, 4.0, 0.0)], vec![])]);
        assert_eq!(times(&e, "L1"), [(None, None), (None, None)]);
        assert_eq!(times(&e, "L2"), spans(&[(3.0, 4.0)]));
    }

    #[test]
    fn timing_a_word_by_hand_clears_its_low_confidence_flag() {
        let aligned_doc = || {
            let mut e = Editor::new(plain("a b"));
            e.apply_aligned(&[aligned("L1", vec![at(0.0, 1.0, -5.0), at(1.0, 2.0, -6.0)], vec![])]);
            e
        };
        let words = [main("L1", 0), main("L1", 1)];
        let mut e = aligned_doc();
        e.set_time(&main("L1", 0), Edge::End, 0.9, None);
        assert_eq!(confidences(&e, &words), [None, Some(-6.0)]);
        let mut e = aligned_doc();
        e.tap_start(Some(main("L1", 1)));
        e.tap_down(1.2);
        assert_eq!(confidences(&e, &words), [Some(-5.0), None]);
    }

    #[test]
    fn overlapping_words_snap_together_on_load_and_after_alignment_lanes_apart() {
        let mut doc = timed("a b", &[0.0]);
        doc.sections[0].lines[0].words[0].end = Some(1.5);
        assert_eq!(times(&Editor::new(doc), "L1"), spans(&[(0.0, 1.5), (1.5, 2.0)]));
        let mut e = Editor::new(timed("a b (c d)", &[0.0]));
        e.apply_aligned(&[aligned("L1", vec![at(0.0, 0.6, 0.0), at(0.5, 1.0, 0.0)], vec![at(0.2, 0.9, 0.0), at(0.8, 1.2, 0.0)])]);
        assert_eq!(times(&e, "L1"), spans(&[(0.0, 0.6), (0.6, 1.0)]));
        assert_eq!(lane_times(&e, "L1", Lane::Bg), spans(&[(0.2, 0.9), (0.9, 1.2)]));
    }
}

mod line_editing {
    use super::*;

    #[test]
    fn retokenizes_a_line_and_keeps_times_of_unchanged_and_corrected_words() {
        let mut e = Editor::new(timed("the quick brwn fox", &[0.0]));
        e.edit_line("L1", "the very quick brown fox (yeah)");
        assert_eq!(texts(&e), ["the very quick brown fox"]);
        let mut expected = spans(&[(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]);
        expected.insert(1, (None, None));
        assert_eq!(times(&e, "L1"), expected);
        assert_eq!(all_lines(e.doc())[0].background[0].text, "(yeah)");
    }

    #[test]
    fn moves_confidence_with_retokenized_words() {
        let mut e = Editor::new(plain("a b"));
        e.apply_aligned(&[aligned("L1", vec![at(0.0, 1.0, -1.0), at(1.0, 2.0, -5.0)], vec![])]);
        let words = [main("L1", 0), main("L1", 1), main("L1", 2)];
        e.edit_line("L1", "new a b");
        assert_eq!(confidences(&e, &words), [None, Some(-1.0), Some(-5.0)]);
        e.undo();
        assert_eq!(confidences(&e, &words), [Some(-1.0), Some(-5.0), None]);
    }

    #[test]
    fn splits_a_line_at_a_word_taking_later_backing_vocals_along() {
        let mut e = Editor::new(timed("a b c (x y)", &[0.0]));
        e.split_line("L1", 2);
        assert_eq!(texts(&e), ["a b", "c"]);
        let lines = all_lines(e.doc());
        assert_ne!(lines[0].id, lines[1].id);
        assert!(lines[0].background.is_empty());
        assert_eq!(lines[1].background.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), ["(x", "y)"]);
        assert_eq!(lines[1].words[0].begin, Some(2.0));
    }

    #[test]
    fn merges_a_line_with_the_next_one_across_sections() {
        let mut e = Editor::new(timed("a b\n\nc", &[0.0, 5.0]));
        e.merge_next("L1");
        assert_eq!(texts(&e), ["a b c"]);
        assert_eq!(e.doc().sections.len(), 1);
        assert_eq!(times(&e, "L1")[2], (Some(5.0), Some(6.0)));
        assert!(all_lines(e.doc())[0].words[1].space_after);
    }

    #[test]
    fn section_breaks_split_and_rejoin() {
        let mut e = Editor::new(plain("a\nb\nc"));
        e.toggle_section_break("L2");
        assert_eq!(e.doc().sections.iter().map(|s| s.lines.len()).collect::<Vec<_>>(), [1, 2]);
        e.toggle_section_break("L2");
        assert_eq!(e.doc().sections.len(), 1);
        assert_eq!(texts(&e), ["a", "b", "c"]);
    }

    #[test]
    fn inserted_and_split_lines_get_ids_no_other_line_has() {
        let mut doc = plain("a b\nc\nd");
        doc.sections[0].lines[0].id = "L4".into();
        let mut e = Editor::new(doc);
        e.insert_line(Some("L4"));
        e.split_line("L4", 1);
        let before = ids(&e);
        assert_eq!(before.iter().collect::<HashSet<_>>().len(), before.len());
        e.delete_line(&before[1]);
        assert_eq!(ids(&e).len(), 4);
    }

    #[test]
    fn inserting_into_an_empty_document_starts_a_section_and_selects_the_line() {
        let mut e = Editor::new(plain(""));
        let id = e.insert_line(None);
        assert_eq!(ids(&e), [id.clone()]);
        assert_eq!(e.selection.lines, [id]);
    }

    #[test]
    fn duplicate_line_ids_from_a_loaded_file_become_unique() {
        let mut doc = plain("a\nb");
        for line in all_lines_mut(&mut doc) {
            line.id = "dup".into();
        }
        let after = ids(&Editor::new(doc));
        assert_ne!(after[0], after[1]);
    }
}

mod history {
    use super::*;

    #[test]
    fn undoes_and_redoes_and_an_edit_after_undo_drops_the_redo_branch() {
        let mut e = Editor::new(timed("a", &[1.0]));
        e.offset(1.0, None, None);
        e.offset(1.0, None, None);
        e.undo();
        assert_eq!(times(&e, "L1"), spans(&[(2.0, 3.0)]));
        e.redo();
        assert_eq!(times(&e, "L1"), spans(&[(3.0, 4.0)]));
        e.undo();
        e.offset(5.0, None, None);
        assert!(!e.can_redo());
    }

    #[test]
    fn is_dirty_after_an_edit_and_clean_after_undoing_back_to_the_saved_doc() {
        let mut e = Editor::new(timed("a", &[1.0]));
        assert!(!e.is_dirty());
        e.offset(1.0, None, None);
        assert!(e.is_dirty());
        e.undo();
        assert!(!e.is_dirty());
        e.select(main("L1", 0));
        e.nudge(Edge::Begin, 0.01);
        e.mark_saved(e.doc().clone());
        assert!(!e.is_dirty());
        e.nudge(Edge::Begin, 0.01);
        assert!(e.is_dirty());
        e.undo();
        assert!(!e.is_dirty());
    }

    #[test]
    fn stays_dirty_when_edited_while_the_save_was_running() {
        let mut e = Editor::new(timed("a", &[1.0]));
        e.offset(1.0, None, None);
        let written = e.doc().clone();
        e.offset(1.0, None, None);
        e.mark_saved(written);
        assert!(e.is_dirty());
    }

    #[test]
    fn caps_the_undo_stack() {
        let mut e = Editor::new(timed("a", &[0.0]));
        for _ in 0..HISTORY_LIMIT + 20 {
            e.offset(1.0, None, None);
        }
        assert_eq!(e.past.len(), HISTORY_LIMIT);
    }
}

mod selection {
    use super::*;

    #[test]
    fn moves_only_the_selected_words_in_one_undo_step_never_before_zero() {
        let words = [main("L1", 1), main("L2", 0)];
        let mut e = Editor::new(timed("a b c\nd e", &[1.0, 5.0]));
        e.select_words(words.to_vec(), vec!["L1".into(), "L2".into()]);
        assert_eq!(e.selection.word, Some(words[0].clone()));
        e.move_words(&words, 0.5, Some(1));
        e.move_words(&words, 0.75, Some(1));
        assert_eq!(times(&e, "L1"), spans(&[(1.0, 2.0), (2.75, 3.75), (3.75, 4.0)]));
        assert_eq!(times(&e, "L2"), spans(&[(5.75, 6.75), (6.75, 7.0)]));
        let line = find_line(e.doc(), "L2").unwrap();
        assert_eq!((line.begin, line.end), (Some(5.75), Some(7.0)));
        e.undo();
        assert_eq!(times(&e, "L2")[0], (Some(5.0), Some(6.0)));
        e.move_words(&words, -100.0, None);
        assert_eq!(times(&e, "L1")[..2], spans(&[(0.0, 0.05), (0.05, 1.05)]));
    }

    #[test]
    fn grabbing_a_selected_word_keeps_the_word_selection() {
        let words = vec![main("L1", 0), main("L1", 2)];
        let mut e = Editor::new(timed("a b c", &[1.0]));
        e.select_words(words.clone(), vec!["L1".into()]);
        e.grab(words[1].clone());
        assert_eq!(e.selection, Selection { word: Some(words[1].clone()), words, lines: vec!["L1".into()] });
        e.select(main("L1", 1));
        assert_eq!(e.selection.words, [main("L1", 1)]);
    }

    #[test]
    fn steps_through_words_in_reading_order_and_stops_at_the_ends() {
        let mut e = Editor::new(plain("a (x)\nb"));
        e.select_step(1);
        let mut seen = vec![e.selection.word.clone().unwrap()];
        for _ in 0..3 {
            e.select_step(1);
            seen.push(e.selection.word.clone().unwrap());
        }
        assert_eq!(seen, [main("L1", 0), bg("L1", 0), main("L2", 0), main("L2", 0)]);
    }

    #[test]
    fn a_line_spans_its_first_words_begin_to_its_last_words_end() {
        let mut doc = timed("one two three", &[10.0]);
        (doc.sections[0].lines[0].begin, doc.sections[0].lines[0].end) = (Some(2.0), Some(40.0));
        let mut e = Editor::new(doc);
        let span = |e: &Editor| (all_lines(e.doc())[0].begin, all_lines(e.doc())[0].end);
        assert_eq!(span(&e), (Some(10.0), Some(13.0)));
        assert!(!e.is_dirty());
        e.set_time(&main("L1", 2), Edge::End, 15.0, None);
        e.move_words(&[main("L1", 0)], -2.0, None);
        assert_eq!(span(&e), (Some(8.0), Some(15.0)));
    }
}

mod neighbours_give_way {
    use super::*;

    fn abc() -> Editor {
        Editor::new(timed("a b c", &[0.0]))
    }

    #[test]
    fn to_a_dragged_word_which_keeps_its_length_in_one_undo_step() {
        let mut e = abc();
        e.move_words(&[main("L1", 2)], -0.6, Some(1));
        assert_eq!(times(&e, "L1"), spans(&[(0.0, 1.0), (1.0, 1.4), (1.4, 2.4)]));
        e.move_words(&[main("L1", 2)], -0.5, Some(1));
        assert_eq!(times(&e, "L1"), spans(&[(0.0, 1.0), (1.0, 1.5), (1.5, 2.5)]));
        e.undo();
        assert_eq!(times(&e, "L1"), spans(&[(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]));
        assert!(!e.can_undo());
    }

    #[test]
    fn and_come_back_when_the_drag_moves_away_again() {
        let mut e = abc();
        e.move_words(&[main("L1", 2)], -0.8, Some(2));
        e.move_words(&[main("L1", 2)], 0.3, Some(2));
        assert_eq!(times(&e, "L1"), spans(&[(0.0, 1.0), (1.0, 2.0), (2.3, 3.3)]));
    }

    #[test]
    fn by_shrinking_to_the_floor_then_being_pushed_along_never_passed() {
        let mut e = abc();
        e.move_words(&[main("L1", 0)], 2.5, None);
        assert_eq!(times(&e, "L1"), spans(&[(2.5, 3.5), (3.5, 3.55), (3.55, 3.6)]));
    }

    #[test]
    fn when_a_words_start_is_stretched_back_into_the_previous_word() {
        for drag in [Some(4), None] {
            let mut e = abc();
            e.set_time(&main("L1", 1), Edge::Begin, 0.6, drag);
            assert_eq!(times(&e, "L1"), spans(&[(0.0, 0.6), (0.6, 2.0), (2.0, 3.0)]));
        }
    }

    #[test]
    fn when_the_keyboard_nudges_a_start_earlier() {
        let mut e = abc();
        e.select(main("L1", 1));
        e.nudge(Edge::Begin, -0.1);
        e.nudge(Edge::Begin, -0.1);
        assert_eq!(times(&e, "L1"), spans(&[(0.0, 0.8), (0.8, 2.0), (2.0, 3.0)]));
    }

    #[test]
    fn to_selected_words_dragged_together() {
        let mut e = abc();
        e.move_words(&[main("L1", 0), main("L1", 1)], 0.5, Some(5));
        assert_eq!(times(&e, "L1"), spans(&[(0.5, 1.5), (1.5, 2.5), (2.5, 3.0)]));
    }
}

mod singers {
    use super::*;

    #[test]
    fn labelling_and_swapping_are_one_step_to_undo_each() {
        let mut editor = Editor::new(timed("one\ntwo\nthree", &[1.0, 5.0, 9.0]));
        let singers = |editor: &Editor| all_lines(editor.doc()).iter().map(|l| l.agent.clone()).collect::<Vec<_>>();
        editor.label_singers(&[("L1".into(), 0), ("L2".into(), 1), ("L3".into(), 1)]);
        assert_eq!(singers(&editor), ["v1", "v2", "v2"]);
        editor.swap_singers();
        assert_eq!(singers(&editor), ["v2", "v1", "v1"]);
        editor.undo();
        assert_eq!(singers(&editor), ["v1", "v2", "v2"]);
        editor.undo();
        assert_eq!((singers(&editor), editor.doc().agents.len()), (vec!["v1".to_string(); 3], 1));
        assert!(!editor.is_dirty());
    }
}

mod song_info {
    use super::*;

    #[test]
    fn singers_added_meanwhile_stay() {
        let mut editor = Editor::new(timed("one\ntwo", &[1.0, 5.0]));
        let mut named = editor.doc().agents.clone();
        named[0].name = Some("First".into());
        editor.label_singers(&[("L1".into(), 0), ("L2".into(), 1)]);
        editor.set_song_info(Default::default(), Vec::new(), named);
        let agents: Vec<_> = editor.doc().agents.iter().map(|a| (a.id.as_str(), a.name.as_deref())).collect();
        assert_eq!(agents, [("v1", Some("First")), ("v2", None)]);
    }
}

mod lyrics_from_the_song {
    use super::*;

    #[test]
    fn written_lyrics_replace_the_old_ones_in_one_step_and_keep_what_is_known_of_the_song() {
        let mut old = timed("one two\nthree", &[1.0, 5.0]);
        old.info = SongInfo { title: "Song".into(), artists: vec!["Artist".into()], ..SongInfo::default() };
        old.songwriters = vec!["Writer".into()];
        old.agents = vec![Agent { id: "v2".into(), kind: AgentType::Person, name: Some("Singer".into()) }];
        let mut editor = Editor::new(old);
        editor.apply_aligned(&[aligned("L1", vec![at(1.0, 2.0, -9.0), at(2.0, 3.0, -9.0)], vec![])]);
        let before = editor.doc().clone();

        let mut written = timed("Uno dos\nTres", &[2.0, 6.0]);
        written.language = "es".into();
        assert!(editor.replace_lyrics(written, &before));
        let doc = editor.doc().clone();
        assert_eq!((texts(&editor), doc.language.as_str()), (vec!["Uno dos".to_string(), "Tres".into()], "es"));
        assert_eq!(times(&editor, &ids(&editor)[0]), spans(&[(2.0, 3.0), (3.0, 4.0)]));
        assert!(ids(&editor).iter().all(|id| find_line(&before, id).is_none()), "a new line isn't taken for an old one");
        assert_eq!((&doc.info, &doc.songwriters, &doc.agents), (&before.info, &before.songwriters, &before.agents));
        assert!(all_lines(&doc).iter().all(|l| l.agent == "v2"));
        assert_eq!(editor.low_confidence_count(), 0);

        editor.undo();
        assert!(Arc::ptr_eq(editor.doc(), &before));
        assert_eq!(editor.low_confidence_count(), 2);
        editor.redo();
        assert_eq!(texts(&editor), ["Uno dos", "Tres"]);
    }

    #[test]
    fn written_lyrics_only_replace_the_lines_they_were_asked_for() {
        let old = plain("one two\nthree");
        let written = || LyricsDoc { language: "es".into(), ..plain("Uno dos\nTres") };
        let mut editor = Editor::new(old.clone());
        editor.set_language("pt");
        editor.set_song_info(SongInfo { title: "Song".into(), ..SongInfo::default() }, Vec::new(), Vec::new());
        assert!(editor.replace_lyrics(written(), &old), "the song's info isn't replaced");
        assert_eq!((editor.doc().info.title.as_str(), editor.doc().language.as_str()), ("Song", "pt"));

        let mut editor = Editor::new(old.clone());
        editor.edit_line("L2", "tree");
        assert!(!editor.replace_lyrics(written(), &old));
        assert_eq!((texts(&editor), editor.doc().language.as_str()), (vec!["one two".to_string(), "tree".into()], "en"));
    }

    #[test]
    fn corrected_lines_keep_what_is_known_of_the_words_that_stay() {
        let mut editor = Editor::new(plain("one two three\nfour"));
        editor.apply_aligned(&[aligned("L1", vec![at(1.0, 2.0, -1.0), at(2.0, 3.0, -2.0), at(3.0, 4.0, -9.0)], vec![]), aligned("L2", vec![at(5.0, 6.0, -8.0)], vec![])]);
        editor.correct(&[
            (0, EditOp::InsertLine { after: None, before: Some("L1".into()), text: "zero".into() }),
            (1, EditOp::EditLine { line_id: "L1".into(), text: "one three (oh)".into() }),
            (2, EditOp::DeleteLine { line_id: "L2".into() }),
        ]);
        assert_eq!(texts(&editor), ["zero", "one three"]);
        assert_eq!(times(&editor, "L1"), spans(&[(1.0, 2.0), (3.0, 4.0)]));
        assert_eq!(confidences(&editor, &[main("L1", 0), main("L1", 1), main("L1", 2), bg("L1", 0), main("L2", 0)]), [Some(-1.0), Some(-9.0), None, None, None]);
        assert_eq!(word_counts(editor.doc()), (2, 4));

        editor.correct(&[(3, EditOp::DeleteLine { line_id: "L1".into() }), (4, EditOp::DeleteLine { line_id: "gone".into() })]);
        assert_eq!(texts(&editor), ["zero", "one three"], "a line that is gone stops the whole step");
        assert!(!editor.accepted().contains_key(&3));
        editor.undo();
        assert_eq!((texts(&editor), editor.low_confidence_count()), (vec!["one two three".to_string(), "four".into()], 2));
    }
}
