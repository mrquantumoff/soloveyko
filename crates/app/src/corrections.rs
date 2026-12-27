//! What a check of the lyrics found, until it is accepted or dismissed.

use std::ops::Range;

use soloveyko_core::lyrics::ops::{EditOp, all_lines, find_line, locate_line};
use soloveyko_core::lyrics::plain::{line_to_text, split_words};
use soloveyko_core::lyrics::{LyricsDoc, Word};
use soloveyko_core::words::Correction;

use crate::editor::Editor;

pub struct Corrections {
    all: Vec<Correction>,
    /// The lines as they were when the check ended, with the missing ones where they go.
    order: Vec<Spot>,
    dismissed: Vec<usize>,
    /// The user knows that new words have no times.
    pub told: bool,
}

enum Spot {
    Line(String),
    /// By its correction's number.
    Missing(usize),
}

/// The line a correction is about, or for a missing line the one it goes after or before.
pub fn anchor(edit: &EditOp) -> Option<&str> {
    match edit {
        EditOp::EditLine { line_id, .. } | EditOp::DeleteLine { line_id } => Some(line_id),
        EditOp::InsertLine { after, before, .. } => after.as_deref().or(before.as_deref()),
        _ => None,
    }
}

impl Corrections {
    /// None when the lines they are about all changed between `checked` and `doc`, while the check ran.
    pub fn new(mut all: Vec<Correction>, checked: &LyricsDoc, doc: &LyricsDoc) -> Option<Self> {
        let lines = all_lines(doc);
        let unchanged = |edit: &EditOp| {
            let id = anchor(edit)?;
            let at = lines.iter().position(|l| l.id == id)?;
            let beside = match edit {
                EditOp::InsertLine { after: Some(_), .. } => lines.get(at + 1),
                EditOp::InsertLine { .. } => at.checked_sub(1).map(|i| &lines[i]),
                _ => None,
            };
            // The missing line may have been added by hand.
            let added = beside.is_some_and(|l| find_line(checked, &l.id).is_none());
            Some(!added && line_to_text(find_line(checked, id)?) == line_to_text(lines[at]))
        };
        all.retain(|c| unchanged(&c.edit) == Some(true));
        if all.is_empty() {
            return None;
        }
        let missing = |line: &str, behind: bool| {
            let of_line = |c: &Correction| matches!(&c.edit, EditOp::InsertLine { after, .. } if after.is_some() == behind) && anchor(&c.edit) == Some(line);
            all.iter().enumerate().filter(|(_, c)| of_line(c)).map(|(i, _)| Spot::Missing(i)).collect::<Vec<_>>()
        };
        let mut order = Vec::new();
        for line in lines {
            order.extend(missing(&line.id, false));
            order.push(Spot::Line(line.id.clone()));
            order.extend(missing(&line.id, true));
        }
        Some(Corrections { all, order, dismissed: Vec::new(), told: false })
    }

    /// The ones that still fit the lyrics, by their number. Undo brings back an accepted one.
    pub fn open(&self, editor: &Editor) -> Vec<(usize, Correction)> {
        let open = self.all.iter().enumerate().filter(|(i, _)| !self.dismissed.contains(i) && !editor.accepted().contains_key(i));
        open.filter_map(|(i, c)| Some((i, Correction { edit: self.fitted(i, c, editor)?, ..c.clone() }))).collect()
    }

    /// The edit a correction takes now, if it still fits.
    fn fitted(&self, number: usize, correction: &Correction, editor: &Editor) -> Option<EditOp> {
        let EditOp::InsertLine { after, text, .. } = &correction.edit else {
            let line = find_line(editor.doc(), anchor(&correction.edit)?)?;
            return (Some(line_to_text(line)) == correction.now).then(|| correction.edit.clone());
        };
        // The line it goes next to may be gone, and lines that were missing beside it may be there by now.
        let at = self.place(number)?;
        let line = |spot| match spot {
            &Spot::Missing(n) => editor.accepted().get(&n),
            Spot::Line(id) => Some(id),
        };
        // Merged lines count for each line in them, so the last one that is above isn't always the lowest.
        let above = self.order[..at].iter().filter_map(line).filter_map(|id| editor.last_part(id)).max_by_key(|l| locate_line(editor.doc(), &l.id)).map(|l| l.id.clone());
        let below = self.order[at..].iter().filter_map(line).find_map(|id| find_line(editor.doc(), id)).map(|l| l.id.clone());
        let (after, before) = if above.is_some() && (after.is_some() || below.is_none()) { (above, None) } else { (None, Some(below?)) };
        Some(EditOp::InsertLine { after, before, text: text.clone() })
    }

    fn place(&self, missing: usize) -> Option<usize> {
        self.order.iter().position(|s| matches!(s, Spot::Missing(n) if *n == missing))
    }

    pub fn dismiss(&mut self, which: &[usize]) {
        self.dismissed.extend(which);
    }

    /// The edits that make these corrections. Lines come in while the ones they go next to are still there,
    /// and of several after the same line the last goes first.
    pub fn edits(&self, which: &[usize], editor: &Editor) -> Vec<(usize, EditOp)> {
        let picked: Vec<_> = self.open(editor).into_iter().filter(|(i, _)| which.contains(i)).map(|(i, c)| (i, c.edit)).collect();
        let (mut missing, rest): (Vec<_>, Vec<_>) = picked.into_iter().partition(|(_, e)| matches!(e, EditOp::InsertLine { .. }));
        missing.sort_by_key(|(i, _)| self.place(*i));
        let (mut edits, before): (Vec<_>, Vec<_>) = missing.into_iter().partition(|(_, e)| matches!(e, EditOp::InsertLine { after: Some(_), .. }));
        edits.reverse();
        edits.extend(before);
        edits.extend(rest);
        edits
    }
}

/// What a correction does, in words.
pub fn describe(correction: &Correction) -> String {
    let now = correction.now.as_deref().unwrap_or_default();
    match &correction.edit {
        EditOp::EditLine { text, .. } => format!("change “{now}” to “{text}”"),
        EditOp::InsertLine { text, .. } => format!("add “{text}”"),
        _ => format!("remove “{now}”"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mark {
    Removed,
    Added,
}

/// Both versions of a line in one, with the words that go and the ones that come marked.
pub fn difference(correction: &Correction) -> (String, Vec<(Range<usize>, Mark)>) {
    let text = match &correction.edit {
        EditOp::EditLine { text, .. } | EditOp::InsertLine { text, .. } => text,
        _ => "",
    };
    let (mut old, mut new) = (split_words(correction.now.as_deref().unwrap_or_default()), split_words(text));
    // The other version may go on where a line ends.
    [&mut old, &mut new].into_iter().filter_map(|words| words.last_mut()).for_each(|w| w.space_after = true);
    let mut same = vec![vec![0usize; new.len() + 1]; old.len() + 1];
    for i in (0..old.len()).rev() {
        for j in (0..new.len()).rev() {
            same[i][j] = if old[i].text == new[j].text { same[i + 1][j + 1] + 1 } else { same[i + 1][j].max(same[i][j + 1]) };
        }
    }
    let mut out = String::new();
    let mut marks = Vec::new();
    let mut write = |words: &[Word], mark: Option<Mark>| {
        let start = out.len();
        for word in words {
            out.push_str(&word.text);
            if word.space_after {
                out.push(' ');
            }
        }
        if let Some(mark) = mark.filter(|_| !words.is_empty()) {
            marks.push((start..out.trim_end().len(), mark));
        }
    };
    let (mut i, mut j) = (0, 0);
    while i < old.len() || j < new.len() {
        let (from_old, from_new) = (i, j);
        while i < old.len() || j < new.len() {
            if i < old.len() && j < new.len() && old[i].text == new[j].text {
                break;
            }
            if j == new.len() || i < old.len() && same[i + 1][j] >= same[i][j + 1] {
                i += 1;
            } else {
                j += 1;
            }
        }
        write(&old[from_old..i], Some(Mark::Removed));
        write(&new[from_new..j], Some(Mark::Added));
        if i < old.len() && j < new.len() {
            write(&new[j..=j], None);
            (i, j) = (i + 1, j + 1);
        }
    }
    out.truncate(out.trim_end().len());
    (out, marks)
}

#[cfg(test)]
mod tests {
    use soloveyko_core::lyrics::plain::{parse_plain_lyrics, to_plain_text};

    use super::*;

    fn edit(line: &str, now: &str, text: &str) -> Correction {
        Correction { edit: EditOp::EditLine { line_id: line.into(), text: text.into() }, now: Some(now.into()), at: None, gain: 9.0 }
    }

    fn delete(line: &str, now: &str) -> Correction {
        Correction { edit: EditOp::DeleteLine { line_id: line.into() }, ..edit(line, now, "") }
    }

    fn insert(after: Option<&str>, before: Option<&str>, text: &str) -> Correction {
        let edit = EditOp::InsertLine { after: after.map(Into::into), before: before.map(Into::into), text: text.into() };
        Correction { edit, now: None, at: Some(1.0), gain: 9.0 }
    }

    fn setup(all: Vec<Correction>) -> (Editor, Corrections) {
        let editor = Editor::new(parse_plain_lyrics("one two\nthree four\n\nfive\nfive", "en"));
        let corrections = Corrections::new(all, editor.doc(), editor.doc()).unwrap();
        (editor, corrections)
    }

    fn open(corrections: &Corrections, editor: &Editor) -> Vec<usize> {
        corrections.open(editor).into_iter().map(|(i, _)| i).collect()
    }

    fn accept(editor: &mut Editor, corrections: &Corrections, which: &[usize]) {
        editor.correct(&corrections.edits(which, editor));
    }

    fn text(editor: &Editor) -> String {
        to_plain_text(editor.doc()).replace("\n\n", "\n").replace('\n', "/")
    }

    #[test]
    fn a_correction_disappears_when_its_line_changes_and_comes_back_with_it() {
        let (mut editor, corrections) = setup(vec![edit("L1", "one two", "one too"), delete("L2", "three four")]);
        assert_eq!(open(&corrections, &editor), [0, 1]);
        editor.edit_line("L1", "won two");
        assert_eq!(open(&corrections, &editor), [1]);
        editor.delete_line("L2");
        assert!(open(&corrections, &editor).is_empty());
        editor.undo();
        editor.undo();
        assert_eq!(open(&corrections, &editor), [0, 1]);
    }

    #[test]
    fn lines_changed_during_the_check_lose_their_corrections() {
        let checked = parse_plain_lyrics("one two\nthree four\nfive", "en");
        let mut editor = Editor::new(checked.clone());
        editor.edit_line("L1", "won two");
        editor.insert_line(Some("L2"));
        let all = vec![insert(None, Some("L1"), "zero"), insert(Some("L2"), None, "added by hand"), insert(Some("L3"), None, "six"), edit("L2", "three four", "three for")];
        let corrections = Corrections::new(all[..].to_vec(), &checked, editor.doc()).unwrap();
        assert_eq!(corrections.edits(&open(&corrections, &editor), &editor).into_iter().map(|(_, e)| e).collect::<Vec<_>>(), [all[2].edit.clone(), all[3].edit.clone()]);
        assert!(Corrections::new(all[..2].to_vec(), &checked, editor.doc()).is_none());
    }

    #[test]
    fn accepting_everything_is_one_step() {
        let all = vec![
            insert(None, Some("L1"), "Zero"),
            insert(None, Some("L1"), "half"),
            edit("L1", "one two", "one too"),
            delete("L2", "three four"),
            insert(Some("L2"), None, "a"),
            insert(Some("L2"), None, "b (oh)"),
            insert(Some("L4"), None, "end"),
        ];
        let (mut editor, corrections) = setup(all);
        let everything = open(&corrections, &editor);
        accept(&mut editor, &corrections, &everything);
        assert_eq!(text(&editor), "Zero/half/one too/a/b (oh)/five/five/end");
        assert!(open(&corrections, &editor).is_empty());
        editor.undo();
        assert_eq!(text(&editor), "one two/three four/five/five");
        assert_eq!(open(&corrections, &editor), everything);
        assert!(!editor.can_undo());
    }

    #[test]
    fn accepting_one_by_one_in_any_order_gives_the_same_as_all_at_once() {
        let all = || {
            vec![
                insert(None, Some("L1"), "zero"),
                insert(None, Some("L1"), "half"),
                delete("L1", "one two"),
                insert(Some("L1"), None, "a"),
                insert(Some("L1"), None, "b"),
                delete("L2", "three four"),
                insert(Some("L2"), None, "c"),
                delete("L3", "five"),
                delete("L4", "five"),
                insert(Some("L4"), None, "end"),
            ]
        };
        let count = all().len();
        for step in [1, 3, 7, 9] {
            for first in 0..count {
                let (mut editor, corrections) = setup(all());
                for n in 0..count {
                    accept(&mut editor, &corrections, &[(first + n * step) % count]);
                }
                assert_eq!(text(&editor), "zero/half/a/b/c/end", "from {first} by {step}");
                assert!(open(&corrections, &editor).is_empty());
            }
        }
    }

    #[test]
    fn accepting_one_missing_line_leaves_the_others() {
        let (mut editor, mut corrections) = setup(vec![insert(Some("L3"), None, "five"), insert(Some("L4"), None, "five"), insert(None, Some("L1"), "zero")]);
        accept(&mut editor, &corrections, &[0]);
        assert_eq!(open(&corrections, &editor), [1, 2]);
        accept(&mut editor, &corrections, &[2]);
        assert_eq!(text(&editor), "zero/one two/three four/five/five/five");
        assert_eq!(open(&corrections, &editor), [1]);
        corrections.dismiss(&[1]);
        assert!(open(&corrections, &editor).is_empty());
    }

    #[test]
    fn touching_up_a_corrected_line_keeps_its_suggestion_away_until_it_is_undone() {
        let touch_ups: [fn(&mut Editor); 5] = [
            |e| e.edit_line("L5", "Give me your hand"),
            |e| e.split_line("L5", 2),
            |e| e.merge_next("L1"),
            |e| e.delete_line("L5"),
            |e| e.edit_line("L2", "three four"),
        ];
        for touch_up in touch_ups {
            let (mut editor, corrections) = setup(vec![insert(Some("L1"), None, "give me you hand"), edit("L2", "three four", "three for")]);
            accept(&mut editor, &corrections, &[0, 1]);
            assert_eq!(text(&editor), "one two/give me you hand/three for/five/five");
            touch_up(&mut editor);
            assert!(open(&corrections, &editor).is_empty(), "{}", text(&editor));
            editor.undo();
            assert!(open(&corrections, &editor).is_empty());
            editor.undo();
            assert_eq!(open(&corrections, &editor), [0, 1]);
            editor.redo();
            assert!(open(&corrections, &editor).is_empty());
        }
    }

    #[test]
    fn missing_lines_stay_in_order_after_a_merge() {
        let (mut editor, corrections) = setup(vec![insert(Some("L1"), None, "mm"), insert(Some("L2"), None, "xx")]);
        editor.merge_next("L1");
        accept(&mut editor, &corrections, &[0]);
        accept(&mut editor, &corrections, &[1]);
        assert_eq!(text(&editor), "one two three four/mm/xx/five/five");
    }

    #[test]
    fn a_missing_line_goes_after_every_part_of_the_one_above() {
        let accepted = |change: fn(&mut Editor)| {
            let (mut editor, corrections) = setup(vec![insert(Some("L1"), None, "aa bb cc"), insert(Some("L1"), None, "dd"), insert(None, Some("L3"), "ee")]);
            change(&mut editor);
            accept(&mut editor, &corrections, &[0]);
            let added = editor.accepted()[&0].clone();
            editor.split_line(&added, 2);
            editor.split_line(&added, 1);
            accept(&mut editor, &corrections, &[1, 2]);
            text(&editor)
        };
        assert_eq!(accepted(|e| e.split_line("L1", 1)), "one/two/aa/bb/cc/dd/three four/ee/five/five");
        assert_eq!(accepted(|e| e.split_line("L2", 1)), "one two/aa/bb/cc/dd/three/four/ee/five/five");
        let undone = |e: &mut Editor| {
            e.split_line("L1", 1);
            e.undo();
        };
        assert_eq!(accepted(undone), "one two/aa/bb/cc/dd/three four/ee/five/five");
        let break_moved = |e: &mut Editor| {
            e.merge_next("L1");
            e.split_line("L1", 1);
        };
        assert_eq!(accepted(break_moved), "one/aa/bb/cc/dd/two three four/ee/five/five");
    }

    #[test]
    fn a_new_line_never_passes_for_one_that_is_gone() {
        let (mut editor, corrections) = setup(vec![delete("L4", "five"), insert(Some("L1"), None, "new"), insert(Some("L4"), None, "end")]);
        accept(&mut editor, &corrections, &[0]);
        accept(&mut editor, &corrections, &[1]);
        assert_eq!(open(&corrections, &editor), [2]);
        accept(&mut editor, &corrections, &[2]);
        assert_eq!(text(&editor), "one two/new/three four/five/end");
    }

    #[test]
    fn another_check_starts_over() {
        let (mut editor, corrections) = setup(vec![delete("L4", "five")]);
        accept(&mut editor, &corrections, &[0]);
        editor.forget_accepted();
        let corrections = Corrections::new(vec![edit("L1", "one two", "one too")], editor.doc(), editor.doc()).unwrap();
        assert_eq!(open(&corrections, &editor), [0]);
        editor.undo();
        assert_eq!(open(&corrections, &editor), [0]);
        editor.split_line("L2", 1);
        let corrections = Corrections::new(vec![insert(Some("L2"), None, "new")], editor.doc(), editor.doc()).unwrap();
        editor.forget_accepted();
        accept(&mut editor, &corrections, &[0]);
        assert_eq!(text(&editor), "one two/three/new/four/five/five");
    }

    #[test]
    fn the_words_that_change_are_marked() {
        let shown = |c: Correction| {
            let (text, marks) = difference(&c);
            let marks: Vec<_> = marks.into_iter().map(|(r, m)| (text[r].to_string(), m)).collect();
            (text, marks)
        };
        let (gone, new) = (|t: &str| (t.to_string(), Mark::Removed), |t: &str| (t.to_string(), Mark::Added));
        assert_eq!(shown(edit("L1", "hold my hand tonight", "hold your hands tonight")), ("hold my hand your hands tonight".into(), vec![gone("my hand"), new("your hands")]));
        assert_eq!(shown(edit("L1", "stay with me", "oh stay with me now")), ("oh stay with me now".into(), vec![new("oh"), new("now")]));
        assert_eq!(shown(edit("L1", "stay the night", "stay the light")), ("stay the night light".into(), vec![gone("night"), new("light")]));
        assert_eq!(shown(delete("L1", "la la")), ("la la".into(), vec![gone("la la")]));
        assert_eq!(shown(insert(Some("L1"), None, "give me")), ("give me".into(), vec![new("give me")]));
        assert_eq!(shown(edit("L1", "愛してる", "愛してた")), ("愛してる た".into(), vec![gone("る"), new("た")]));
    }
}
