//! What a check of the lyrics found, until it is accepted or dismissed.

use std::ops::Range;
use std::sync::Arc;

use soloveyko_core::lyrics::ops::{EditOp, all_lines, find_line};
use soloveyko_core::lyrics::plain::{line_to_text, parse_line, split_words};
use soloveyko_core::lyrics::{Line, LyricsDoc, Word};
use soloveyko_core::words::Correction;

pub struct Corrections {
    /// The lyrics as they were when the check ended.
    doc: Arc<LyricsDoc>,
    all: Vec<Correction>,
    dismissed: Vec<usize>,
    /// The user knows that new words have no times.
    pub told: bool,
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
    /// Leaves out what is about lines that changed between `checked` and `doc`, while the check ran.
    pub fn new(mut all: Vec<Correction>, checked: &LyricsDoc, doc: Arc<LyricsDoc>) -> Self {
        let unchanged = |id: &str| {
            let text = |doc: &LyricsDoc| find_line(doc, id).map(line_to_text);
            text(checked).is_some() && text(checked) == text(&doc)
        };
        all.retain(|c| anchor(&c.edit).is_some_and(unchanged));
        Corrections { doc, all, dismissed: Vec::new(), told: false }
    }

    /// The ones that still fit `doc`. An accepted one doesn't, until it is undone.
    pub fn open(&self, doc: &LyricsDoc) -> Vec<(usize, &Correction)> {
        self.all.iter().enumerate().filter(|(i, c)| !self.dismissed.contains(i) && self.fits(c, doc)).collect()
    }

    fn fits(&self, correction: &Correction, doc: &LyricsDoc) -> bool {
        let EditOp::InsertLine { after, text, .. } = &correction.edit else {
            return anchor(&correction.edit).and_then(|id| find_line(doc, id)).is_some_and(|l| Some(line_to_text(l)) == correction.now);
        };
        let lines = all_lines(doc);
        let Some(at) = anchor(&correction.edit).and_then(|id| lines.iter().position(|l| l.id == id)) else { return false };
        // Accepting it puts a line there that the checked lyrics didn't have.
        let text = line_to_text(&parse_line(text));
        let is_new = |l: &&&Line| find_line(&self.doc, &l.id).is_none();
        let is_it = |l: &&Line| line_to_text(l) == text;
        let there = if after.is_some() { lines[at + 1..].iter().take_while(is_new).any(is_it) } else { lines[..at].iter().rev().take_while(is_new).any(is_it) };
        !there
    }

    pub fn dismiss(&mut self, which: &[usize]) {
        self.dismissed.extend(which);
    }

    /// The edits that make these corrections. Lines come in while the ones they go next to are still there,
    /// and of several after the same line the last goes first.
    pub fn edits(&self, which: &[usize]) -> Vec<EditOp> {
        let picked = || which.iter().filter_map(|&i| self.all.get(i)).map(|c| c.edit.clone());
        let after = |e: &EditOp| matches!(e, EditOp::InsertLine { after: Some(_), .. });
        let before = |e: &EditOp| matches!(e, EditOp::InsertLine { after: None, .. });
        let mut edits: Vec<EditOp> = picked().filter(after).collect();
        edits.reverse();
        edits.extend(picked().filter(before));
        edits.extend(picked().filter(|e| !after(e) && !before(e)));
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
    use crate::editor::Editor;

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
        let corrections = Corrections::new(all, editor.doc(), editor.doc().clone());
        (editor, corrections)
    }

    fn open(corrections: &Corrections, editor: &Editor) -> Vec<usize> {
        corrections.open(editor.doc()).into_iter().map(|(i, _)| i).collect()
    }

    fn text(editor: &Editor) -> String {
        to_plain_text(editor.doc()).replace("\n\n", "\n").replace('\n', "/")
    }

    #[test]
    fn a_correction_disappears_when_its_line_changes_and_comes_back_with_it() {
        let (mut editor, corrections) = setup(vec![edit("L1", "one two", "one too"), delete("L2", "three four"), insert(Some("L2"), None, "six")]);
        assert_eq!(open(&corrections, &editor), [0, 1, 2]);
        editor.edit_line("L1", "won two");
        assert_eq!(open(&corrections, &editor), [1, 2]);
        editor.delete_line("L2");
        assert!(open(&corrections, &editor).is_empty());
        editor.undo();
        editor.undo();
        assert_eq!(open(&corrections, &editor), [0, 1, 2]);
    }

    #[test]
    fn lines_edited_during_the_check_lose_their_corrections() {
        let checked = parse_plain_lyrics("one two\nthree four", "en");
        let mut editor = Editor::new(checked.clone());
        editor.edit_line("L1", "won two");
        let all = vec![insert(None, Some("L1"), "zero"), edit("L2", "three four", "three for")];
        let corrections = Corrections::new(all, &checked, editor.doc().clone());
        assert_eq!(open(&corrections, &editor), [0]);
        assert_eq!(corrections.edits(&[0]), [EditOp::EditLine { line_id: "L2".into(), text: "three for".into() }]);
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
        editor.correct(&corrections.edits(&everything));
        assert_eq!(text(&editor), "Zero/half/one too/a/b (oh)/five/five/end");
        assert!(open(&corrections, &editor).is_empty());
        editor.undo();
        assert_eq!(text(&editor), "one two/three four/five/five");
        assert_eq!(open(&corrections, &editor), everything);
        assert!(!editor.can_undo());
    }

    #[test]
    fn accepting_one_missing_line_leaves_the_others() {
        let (mut editor, mut corrections) = setup(vec![insert(Some("L3"), None, "five"), insert(Some("L4"), None, "five"), insert(None, Some("L1"), "zero")]);
        editor.correct(&corrections.edits(&[0]));
        assert_eq!(open(&corrections, &editor), [1, 2]);
        editor.correct(&corrections.edits(&[2]));
        assert_eq!(text(&editor), "zero/one two/three four/five/five/five");
        assert_eq!(open(&corrections, &editor), [1]);
        corrections.dismiss(&[1]);
        assert!(open(&corrections, &editor).is_empty());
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
