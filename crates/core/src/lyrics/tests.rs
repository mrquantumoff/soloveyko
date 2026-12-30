use super::lrc::{parse_lrc, to_lrc};
use super::model::{Agent, AgentType, Lane, LyricsDoc, LyricsFormat, SongInfo, Timing, Word};
use super::ops::{
    EditOp, align_lines_input, all_lines, apply_aligned, apply_edits, doc_timing, inspect_doc, label_singers, line_begin, line_end, match_words,
    overlapping, realign_range, snap_overlaps,
};
use super::patch::patch;
use super::plain::{parse_plain_lyrics, to_plain_text};
use super::ttml::{format_time, parse_time, parse_ttml, serialize_ttml};
use super::{detect_format, parse_lyrics};
use crate::aligner::WordTime;
use crate::sync::LineTimes;

const APPLE_FIXTURE: &str = concat!(
    r#"<tt xmlns="http://www.w3.org/ns/ttml" xmlns:itunes="http://music.apple.com/lyric-ttml-internal" xmlns:ttm="http://www.w3.org/ns/ttml#metadata" itunes:timing="Word" xml:lang="en">"#,
    r#"<head><metadata>"#,
    r#"<ttm:agent type="person" xml:id="v1"/>"#,
    r#"<ttm:agent type="person" xml:id="v2"><ttm:name type="full">Pim &amp; Pam</ttm:name></ttm:agent>"#,
    r#"<iTunesMetadata xmlns="http://music.apple.com/lyric-ttml-internal">"#,
    r#"<translations><translation type="subtitle" xml:lang="de"><text for="L1">Hallo Quatsch</text></translation></translations>"#,
    r#"<songwriters><songwriter>Ada Nonsense</songwriter><songwriter>Bo Gibberish</songwriter></songwriters>"#,
    r#"</iTunesMetadata></metadata></head>"#,
    r#"<body dur="1:05.500">"#,
    r#"<div begin="0.500" end="6.250" itunes:songPart="Verse">"#,
    r#"<p begin="0.500" end="3.000" itunes:key="L1" ttm:agent="v1"><span begin="0.500" end="1.000">Flib</span> <span begin="1.000" end="1.500">bo</span><span begin="1.500" end="2.000">ra</span><span begin="2.000" end="3.000">zing</span></p>"#,
    r#"<p begin="3.000" end="6.250" itunes:key="L2" ttm:agent="v2"><span begin="3.000" end="3.500">Quonk</span> <span begin="3.500" end="4.000">the</span> <span begin="4.000" end="5.000">wibble</span> <span ttm:role="x-bg"><span begin="5.000" end="5.500">(ooh</span> <span begin="5.500" end="6.250">la)</span></span></p>"#,
    r#"</div>"#,
    r#"<div begin="6.500" end="9.000" itunes:songPart="Chorus">"#,
    r#"<p begin="6.500" end="9.000" itunes:key="L3" ttm:agent="v1"><span ttm:role="x-bg"><span begin="6.500" end="7.000">(hey)</span></span> <span begin="7.000" end="8.000">Zorp</span> <span begin="8.000" end="9.000">zorp</span></p>"#,
    r#"</div>"#,
    r#"<div begin="1:05.000" end="1:05.500" itunes:songPart="Outro">"#,
    r#"<p begin="1:05.000" end="1:05.500" itunes:key="L4" ttm:agent="v1"><span begin="1:05.000" end="1:05.500">Fin</span></p>"#,
    r#"</div>"#,
    r#"</body></tt>"#
);

fn texts(words: &[Word]) -> Vec<&str> {
    words.iter().map(|w| w.text.as_str()).collect()
}

fn word(begin: Option<f64>, end: Option<f64>) -> Word {
    Word { text: "x".to_string(), begin, end, space_after: false }
}

// ---- plain lyrics ----

#[test]
fn plain_splits_lines_and_sections() {
    let doc = parse_plain_lyrics("one two\nthree\n\n\nfour", "en");
    let counts: Vec<_> = doc.sections.iter().map(|s| s.lines.len()).collect();
    assert_eq!(counts, [2, 1]);
    assert_eq!(doc.language, "en");
    assert_eq!(doc.timing, Timing::None);
    assert_eq!(doc.agents, [Agent { id: "v1".into(), kind: AgentType::Person, name: None }]);
    let meta: Vec<_> = doc.sections.iter().flat_map(|s| &s.lines).map(|l| (l.id.as_str(), l.agent.as_str())).collect();
    assert_eq!(meta, [("L1", "v1"), ("L2", "v1"), ("L3", "v1")]);
}

#[test]
fn plain_splits_whitespace_and_sets_space_after() {
    let line = &parse_plain_lyrics("  la   la\tlo ", "").sections[0].lines[0];
    assert_eq!(texts(&line.words), ["la", "la", "lo"]);
    let spaces: Vec<_> = line.words.iter().map(|w| w.space_after).collect();
    assert_eq!(spaces, [true, true, false]);
    assert!(line.words.iter().all(|w| w.begin.is_none() && w.end.is_none()));
}

#[test]
fn plain_handles_crlf() {
    let doc = parse_plain_lyrics("a\r\nb\r\n\r\nc", "");
    let counts: Vec<_> = doc.sections.iter().map(|s| s.lines.len()).collect();
    assert_eq!(counts, [2, 1]);
}

#[test]
fn plain_section_headers() {
    for (header, expected) in [
        ("[Chorus]", Some("Chorus")),
        ("[Verse 2: Somebody]", Some("Verse")),
        ("[verse 12]", Some("Verse")),
        ("[Pre-Chorus]", Some("PreChorus")),
        ("[pre chorus 2]", Some("PreChorus")),
        ("[Bridge]", Some("Bridge")),
        ("[Intro]", Some("Intro")),
        ("[OUTRO]", Some("Outro")),
        ("[Hook]", Some("Hook")),
        ("[Guitar Solo]", None),
    ] {
        let doc = parse_plain_lyrics(&format!("{header}\nla la"), "");
        assert_eq!(doc.sections.len(), 1);
        assert_eq!(doc.sections[0].song_part.as_deref(), expected);
        assert_eq!(doc.sections[0].lines.len(), 1);
    }

    let doc = parse_plain_lyrics("[Verse]\na\nb\n[Chorus]\n\nc\n\nd", "");
    let parts: Vec<_> = doc.sections.iter().map(|s| (s.song_part.as_deref(), s.lines.len())).collect();
    assert_eq!(parts, [(Some("Verse"), 2), (Some("Chorus"), 1), (None, 1)]);

    let inline = parse_plain_lyrics("a [b] c", "");
    assert_eq!(texts(&inline.sections[0].lines[0].words), ["a", "[b]", "c"]);
}

#[test]
fn plain_background_parentheses() {
    let line = &parse_plain_lyrics("main words (oh yeah)", "").sections[0].lines[0];
    assert_eq!(texts(&line.words), ["main", "words"]);
    assert_eq!(texts(&line.background), ["(oh", "yeah)"]);
    assert!(!line.words[1].space_after);

    let embedded = &parse_plain_lyrics("before (mid) after", "").sections[0].lines[0];
    assert_eq!(texts(&embedded.words), ["before", "after"]);
    assert_eq!(texts(&embedded.background), ["(mid)"]);

    let multi = &parse_plain_lyrics("a (b) c (d e)", "").sections[0].lines[0];
    assert_eq!(texts(&multi.background), ["(b)", "(d", "e)"]);

    let only = &parse_plain_lyrics("(just echo)", "").sections[0].lines[0];
    assert!(only.words.is_empty());
    assert_eq!(texts(&only.background), ["(just", "echo)"]);

    let unbalanced = &parse_plain_lyrics("smile :(", "").sections[0].lines[0];
    assert_eq!(texts(&unbalanced.words), ["smile :("]);

    let empty = &parse_plain_lyrics("a ( ) b", "").sections[0].lines[0];
    assert_eq!(texts(&empty.words), ["a", "b"]);
    assert!(empty.background.is_empty());
}

#[test]
fn plain_cjk_and_thai() {
    let line = &parse_plain_lyrics("你好世界 hello 世界", "").sections[0].lines[0];
    assert_eq!(texts(&line.words), ["你", "好", "世", "界", "hello", "世", "界"]);
    let spaces: Vec<_> = line.words.iter().map(|w| w.space_after).collect();
    assert_eq!(spaces, [false, false, false, true, true, false, false]);

    let kana = &parse_plain_lyrics("らーめん、「すし」", "").sections[0].lines[0];
    assert_eq!(texts(&kana.words), ["ら", "ー", "め", "ん、", "「す", "し」"]);

    let thai = &parse_plain_lyrics("ที่รัก", "").sections[0].lines[0];
    assert_eq!(texts(&thai.words), ["ที่", "รั", "ก"]);

    let mixed = &parse_plain_lyrics("我爱abc你", "").sections[0].lines[0];
    assert_eq!(texts(&mixed.words), ["我", "爱", "abc", "你"]);
}

#[test]
fn punctuation_joins_a_neighbouring_word() {
    let cases: [(&str, &[&str]); 16] = [
        ("туда-сюда — это", &["туда-сюда —", "это"]),
        ("— Привет – мир", &["— Привет –", "мир"]),
        ("« Bonjour » , dit-il !", &["« Bonjour » ,", "dit-il !"]),
        ("¿ Qué tal ?", &["¿ Qué", "tal ?"]),
        ("oh „ ja “", &["oh", "„ ja “"]),
        ("مرحبا ، كيف ؟", &["مرحبا ،", "كيف ؟"]),
        ("नमस्ते । दोस्त ॥", &["नमस्ते ।", "दोस्त ॥"]),
        ("你 — 好 。", &["你 —", "好 。"]),
        ("「 すし 」", &["「 す", "し 」"]),
        ("oh ... - yeah ♪", &["oh ... -", "yeah ♪"]),
        ("wait (", &["wait ("]),
        ("... ♪", &["...", "♪"]),
        ("you & me", &["you", "&", "me"]),
        ("$ 5 + 5", &["$", "5", "+", "5"]),
        ("don't stop-start", &["don't", "stop-start"]),
        ("one (two), three", &["one,", "three"]),
    ];
    for (text, words) in cases {
        let doc = parse_plain_lyrics(text, "");
        assert_eq!(texts(&doc.sections[0].lines[0].words), words, "{text}");
        if !text.contains("(two)") {
            assert_eq!(to_plain_text(&doc), text);
        }
        assert_eq!(parse_ttml(&serialize_ttml(&doc)).unwrap().sections[0].lines[0].words, doc.sections[0].lines[0].words);
    }

    let echoes = &parse_plain_lyrics("(Yeah), (oh - no)!", "").sections[0].lines[0];
    assert!(echoes.words.is_empty());
    assert_eq!(texts(&echoes.background), ["(Yeah,)", "(oh -", "no!)"]);
}

#[test]
fn ttml_keeps_words_outside_spans() {
    for text in ["one (two) three", "你好 (hey hey)", "(only echo)"] {
        let doc = parse_plain_lyrics(text, "");
        assert_eq!(parse_ttml(&serialize_ttml(&doc)).unwrap(), doc, "{text}");
    }
    let lrc = parse_lrc("[00:01.00]one (two)\n[00:03.00]three", "");
    assert_eq!(parse_ttml(&serialize_ttml(&lrc)).unwrap().sections[0].lines[0].words, lrc.sections[0].lines[0].words);

    let xml = r#"<tt xmlns="http://www.w3.org/ns/ttml"><body><div><p>
        <span begin="1" end="2">one</span>, two <span begin="3" end="4">three</span>four
    </p></div></body></tt>"#;
    let doc = parse_ttml(xml).unwrap();
    assert_eq!(to_plain_text(&doc), "one, two threefour");
    let words = &doc.sections[0].lines[0].words;
    assert_eq!(texts(words), ["one,", "two", "three", "four"]);
    assert_eq!(words.iter().map(|w| w.begin).collect::<Vec<_>>(), [Some(1.0), None, Some(3.0), None]);
}

#[test]
fn timed_punctuation_joins_a_word_without_changing_its_time() {
    let ttml = |p: &str| {
        let xml = format!(r#"<tt xmlns="http://www.w3.org/ns/ttml"><body><div><p>{p}</p></div></body></tt>"#);
        parse_ttml(&xml).unwrap()
    };
    let doc = ttml(r#"<span begin="1" end="2">да</span> <span>—</span> <span begin="3" end="4">это</span><span begin="4" end="5">!</span>"#);
    let words = &doc.sections[0].lines[0].words;
    assert_eq!(texts(words), ["да —", "это!"]);
    assert_eq!((words[0].begin, words[0].end, words[1].begin, words[1].end), (Some(1.0), Some(2.0), Some(3.0), Some(4.0)));
    assert_eq!(doc_timing(&doc), Timing::Word);
    assert_eq!(parse_ttml(&serialize_ttml(&doc)).unwrap().sections[0].lines[0].words, *words);

    let lrc = parse_lrc("[00:01.00]<00:01.00>да <00:02.00>— <00:03.00>это <00:04.00>", "");
    assert_eq!(texts(&lrc.sections[0].lines[0].words), ["да —", "это"]);
    assert_eq!(texts(&parse_lrc(&to_lrc(&lrc, true), "").sections[0].lines[0].words), ["да —", "это"]);
    assert_eq!(match_words(&["да", "—", "это"], &["да —", "это"]), [Some(0), Some(2)]);
}

#[test]
fn plain_round_trip() {
    let text = "[Verse]\nfirst line (echo)\nsecond line\n\n[Chorus]\nla la\n\nplain";
    assert_eq!(to_plain_text(&parse_plain_lyrics(text, "")), text);

    let mut doc = parse_plain_lyrics("a (b)", "");
    doc.sections[0].lines[0].background[0].text = "b".into();
    assert_eq!(to_plain_text(&doc), "a (b)");

    let mixed = "你好世界 hello 世界\n\n[Bridge]\n(only echo)";
    let mixed_doc = parse_plain_lyrics(mixed, "");
    assert_eq!(to_plain_text(&mixed_doc), mixed);
    assert_eq!(parse_plain_lyrics(&to_plain_text(&mixed_doc), ""), mixed_doc);
    assert_eq!(to_plain_text(&parse_plain_lyrics("", "")), "");
}

// ---- LRC ----

#[test]
fn lrc_line_synced() {
    let doc = parse_lrc("[ar:Nobody]\n[ti:Nonsense]\n[00:12.50]Hello there\n[00:15.00]General Kenobi\n[00:20.5]last one\n", "");
    let lines = &doc.sections[0].lines;
    let spans: Vec<_> = lines.iter().map(|l| (l.begin, l.end)).collect();
    assert_eq!(spans, [(Some(12.5), Some(15.0)), (Some(15.0), Some(20.5)), (Some(20.5), None)]);
    assert_eq!(texts(&lines[0].words), ["Hello", "there"]);
    assert!(lines[0].words.iter().all(|w| w.begin.is_none()));
    assert_eq!(doc.timing, Timing::Line);
    let ids: Vec<_> = lines.iter().map(|l| l.id.as_str()).collect();
    assert_eq!(ids, ["L1", "L2", "L3"]);
}

#[test]
fn lrc_multi_tag_sort_and_empty_end_markers() {
    let d = parse_lrc("[01:00.00]\n[00:30.00][01:10.00]again\n[00:10.00]first", "");
    let summary: Vec<_> = d.sections[0]
        .lines
        .iter()
        .map(|l| (texts(&l.words).join(" "), l.begin, l.end))
        .collect();
    assert_eq!(
        summary,
        [
            ("first".to_string(), Some(10.0), Some(30.0)),
            ("again".to_string(), Some(30.0), Some(60.0)),
            ("again".to_string(), Some(70.0), None),
        ]
    );
}

#[test]
fn lrc_fractions_and_offset() {
    let d = parse_lrc("[00:01.5]a\n[00:02.25]b\n[00:03.125]c\n[100:00]d", "");
    let begins: Vec<_> = d.sections[0].lines.iter().map(|l| l.begin).collect();
    assert_eq!(begins, [Some(1.5), Some(2.25), Some(3.125), Some(6000.0)]);

    let off = parse_lrc("[offset:500]\n[00:10.00]a", "");
    assert_eq!(off.sections[0].lines[0].begin, Some(9.5));
}

#[test]
fn lrc_background_and_cjk() {
    let doc = parse_lrc("[00:01.00]Blatt, the knees, yeah (woah)\n[00:03.00](Let's go)", "");
    let line = &doc.sections[0].lines[0];
    let adlib_only = &doc.sections[0].lines[1];
    assert_eq!(texts(&line.words), ["Blatt,", "the", "knees,", "yeah"]);
    assert_eq!(texts(&line.background), ["(woah)"]);
    assert_eq!((line.begin, line.end), (Some(1.0), Some(3.0)));
    assert!(adlib_only.words.is_empty());
    assert_eq!(texts(&adlib_only.background), ["(Let's", "go)"]);

    let empty = parse_lrc("[ar:x]\njust some text", "");
    assert!(empty.sections.is_empty());
    assert_eq!(empty.timing, Timing::None);

    let cjk = parse_lrc("[00:01.00]你好 ok", "");
    assert_eq!(texts(&cjk.sections[0].lines[0].words), ["你", "好", "ok"]);
}

#[test]
fn lrc_enhanced_word_synced() {
    let d = parse_lrc("[00:12.00]<00:12.00>Hello <00:12.50>big <00:13.00>world <00:14.00>\n[00:15.00]<00:15.00>Next", "");
    let one = &d.sections[0].lines[0];
    let two = &d.sections[0].lines[1];
    assert_eq!(texts(&one.words), ["Hello", "big", "world"]);
    let word_info: Vec<_> = one.words.iter().map(|w| (w.begin, w.end, w.space_after)).collect();
    assert_eq!(
        word_info,
        [(Some(12.0), Some(12.5), true), (Some(12.5), Some(13.0), true), (Some(13.0), Some(14.0), false)]
    );
    assert_eq!((one.begin, one.end), (None, None));
    assert_eq!(d.timing, Timing::Word);
    assert_eq!(two.words[0].text, "Next");
    assert_eq!((two.words[0].begin, two.words[0].end), (Some(15.0), Some(16.0)));

    let unclosed = parse_lrc("[00:01.00]<00:01.00>a <00:01.40>b\n[00:03.00]<00:03.00>c <00:03.50>", "");
    let ends: Vec<_> = unclosed.sections[0].lines[0].words.iter().map(|w| w.end).collect();
    assert_eq!(ends, [Some(1.4), Some(3.0)]);

    let syl = parse_lrc("[00:01.00]<00:01.00>won<00:01.30>der <00:01.80>", "");
    let sw = &syl.sections[0].lines[0].words;
    assert_eq!(texts(sw), ["won", "der"]);
    assert_eq!(sw.iter().map(|w| w.space_after).collect::<Vec<_>>(), [false, false]);

    let mixed = parse_lrc("[00:01.00]<00:01.00>a <00:02.00>\n[00:03.00]plain", "");
    assert_eq!(mixed.timing, Timing::Line);
}

#[test]
fn lrc_serialize_round_trip() {
    let mut doc = parse_ttml(APPLE_FIXTURE).unwrap();
    doc.info.title = "Test Song".into();
    doc.info.artists = vec!["Artist".into()];
    let enh = to_lrc(&doc, true);
    assert!(enh.contains("[ti:Test Song]"));
    assert!(enh.contains("[ar:Artist]"));
    assert!(enh.contains("<00:00.50>Flib <00:01.00>bo<00:01.50>ra<00:02.00>zing <00:03.00>"));
    let plain_lrc = to_lrc(&doc, false);
    assert!(plain_lrc.contains("[00:00.50]Flib borazing"));
}

// ---- TTML ----

#[test]
fn ttml_parse_and_format_time() {
    for (input, expected) in [
        ("12.345", 12.345),
        ("12", 12.0),
        ("1:02.345", 62.345),
        ("01:02:03.456", 3723.456),
        ("12.3s", 12.3),
        ("1500ms", 1.5),
        ("2m", 120.0),
        ("1h", 3600.0),
        ("  0:07.621 ", 7.621),
        ("02:51.030", 171.03),
    ] {
        assert_eq!(parse_time(input), Some(expected), "failed for {input}");
    }
    for bad in ["", "abc", "1:", "1:2:3:4", "-5", "12x"] {
        assert_eq!(parse_time(bad), None, "expected None for {bad:?}");
    }
    for (val, expected) in [
        (0.0, "0.000"),
        (12.345, "12.345"),
        (59.9996, "1:00.000"),
        (62.345, "1:02.345"),
        (3723.456, "1:02:03.456"),
        (-1.0, "0.000"),
    ] {
        assert_eq!(format_time(val), expected);
    }
    for t in [0.001, 7.621, 61.1, 599.999, 4000.25] {
        assert_eq!(parse_time(&format_time(t)), Some(t));
    }
}

#[test]
fn ttml_apple_fixture_and_round_trip() {
    let doc = parse_ttml(APPLE_FIXTURE).unwrap();
    assert_eq!(doc.language, "en");
    assert_eq!(doc.timing, Timing::Word);
    assert_eq!(
        doc.agents,
        [
            Agent { id: "v1".into(), kind: AgentType::Person, name: None },
            Agent { id: "v2".into(), kind: AgentType::Person, name: Some("Pim & Pam".into()) },
        ]
    );
    assert_eq!(doc.songwriters, ["Ada Nonsense", "Bo Gibberish"]);
    assert!(doc.extra_metadata.contains("<translations>"));
    assert!(doc.extra_metadata.contains("Hallo Quatsch"));
    assert!(!doc.extra_metadata.contains("songwriter"));

    let parts: Vec<_> = doc.sections.iter().map(|s| s.song_part.as_deref()).collect();
    assert_eq!(parts, [Some("Verse"), Some("Chorus"), Some("Outro")]);
    let counts: Vec<_> = doc.sections.iter().map(|s| s.lines.len()).collect();
    assert_eq!(counts, [2, 1, 1]);

    let l1 = &doc.sections[0].lines[0];
    assert_eq!(l1.id, "L1");
    assert_eq!(texts(&l1.words), ["Flib", "bo", "ra", "zing"]);
    assert_eq!(l1.words.iter().map(|w| w.space_after).collect::<Vec<_>>(), [true, false, false, false]);
    assert_eq!((l1.words[1].begin, l1.words[1].end), (Some(1.0), Some(1.5)));
    assert_eq!(l1.begin, None);

    let l2 = &doc.sections[0].lines[1];
    assert_eq!(l2.agent, "v2");
    assert_eq!(texts(&l2.background), ["(ooh", "la)"]);
    assert!(l2.words[2].space_after);
    assert!(l2.background[0].space_after);
    assert!(!l2.background[1].space_after);

    let l3 = &doc.sections[1].lines[0];
    assert_eq!(texts(&l3.background), ["(hey)"]);
    assert_eq!(texts(&l3.words), ["Zorp", "zorp"]);
    assert_eq!((doc.sections[2].lines[0].words[0].begin, doc.sections[2].lines[0].words[0].end), (Some(65.0), Some(65.5)));

    let xml = serialize_ttml(&doc);
    assert_eq!(parse_ttml(&xml).unwrap(), doc);
    assert_eq!(serialize_ttml(&parse_ttml(&xml).unwrap()), xml);
    assert!(!xml.contains('\n'));
    assert!(xml.contains(r#"<body dur="1:05.500">"#));
    assert!(xml.contains(r#"<div begin="0.500" end="6.250" itunes:songPart="Verse">"#));
    assert!(xml.contains(r#"<p begin="3.000" end="6.250" itunes:key="L2" ttm:agent="v2">"#));
    assert!(xml.contains(r#"<span begin="0.500" end="1.000">Flib</span> <span begin="1.000" end="1.500">bo</span><span begin="1.500" end="2.000">ra</span>"#));
    assert!(xml.contains(r#"<span begin="5.000" end="5.500">(ooh</span> <span begin="5.500" end="6.250">la)</span></span></p>"#));
    assert!(xml.contains(r#"<p begin="6.500" end="9.000" itunes:key="L3" ttm:agent="v1"><span ttm:role="x-bg">"#));
    assert!(xml.contains(r#"</span></span> <span begin="7.000" end="8.000">Zorp</span>"#));

    let mut edited = doc.clone();
    edited.sections[0].lines[0].words[0].begin = Some(0.25);
    let edited_xml = serialize_ttml(&edited);
    assert!(edited_xml.contains(r#"<p begin="0.250" end="3.000" itunes:key="L1""#));
    assert!(edited_xml.contains(r#"<div begin="0.250" end="6.250""#));
}

#[test]
fn ttml_other_inputs_and_song_info() {
    let shell = |body: &str, head: &str, timing: &str| {
        format!(
            r#"<tt xmlns="http://www.w3.org/ns/ttml" xmlns:itunes="http://music.apple.com/lyric-ttml-internal" xmlns:ttm="http://www.w3.org/ns/ttml#metadata" itunes:timing="{timing}" xml:lang="fr">{head}<body>{body}</body></tt>"#
        )
    };
    let line_doc = parse_ttml(&shell(r#"<div><p begin="1.5" end="4s" ttm:agent="v1">Nib nab  nub</p></div>"#, "<head><metadata/></head>", "Line")).unwrap();
    let l = &line_doc.sections[0].lines[0];
    assert_eq!(line_doc.timing, Timing::Line);
    assert_eq!(texts(&l.words), ["Nib", "nab", "nub"]);
    assert!(l.words.iter().all(|w| w.begin.is_none() && w.end.is_none()));
    assert_eq!((l.begin, l.end), (Some(1.5), Some(4.0)));
    let line_xml = serialize_ttml(&line_doc);
    assert!(line_xml.contains(r#"itunes:timing="Line""#));
    assert!(line_xml.contains(r#"<p begin="1.500" end="4.000" itunes:key="L1" ttm:agent="v1">Nib nab nub</p>"#));
    assert!(!line_xml.contains("<span"));
    assert_eq!(parse_ttml(&line_xml).unwrap(), line_doc);

    let custom_prefix = shell(r#"<div xx:song-part="Bridge"><p>a</p></div>"#, "<head><metadata/></head>", "Line")
        .replace("itunes:", "xx:")
        .replace("xmlns:itunes", "xmlns:xx");
    assert_eq!(parse_ttml(&custom_prefix).unwrap().sections[0].song_part.as_deref(), Some("Bridge"));

    let mut esc = parse_ttml(&shell("<div><p>Q &amp; A &lt;ok&gt;</p></div>", "<head><metadata/></head>", "Line")).unwrap();
    assert_eq!(texts(&esc.sections[0].lines[0].words), ["Q", "&", "A", "<ok>"]);
    esc.agents[0].name = Some(r#"Say "hi" & <bye>"#.into());
    let esc_xml = serialize_ttml(&esc);
    assert!(esc_xml.contains("Q &amp; A &lt;ok&gt;"));
    assert!(esc_xml.contains(r#"Say "hi" &amp; &lt;bye&gt;"#));
    assert_eq!(parse_ttml(&esc_xml).unwrap(), esc);

    let no_sw = parse_ttml(&shell("<div><p>a</p></div>", "<head><metadata/></head>", "Line")).unwrap();
    assert!(!serialize_ttml(&no_sw).contains("iTunesMetadata"));
    let mut with_sw = no_sw.clone();
    with_sw.songwriters = vec!["X".into()];
    let with_sw_xml = serialize_ttml(&with_sw);
    assert!(with_sw_xml.contains("<iTunesMetadata"));
    assert_eq!(parse_ttml(&with_sw_xml).unwrap().songwriters, ["X"]);

    let mut with_translation = parse_ttml(APPLE_FIXTURE).unwrap();
    with_translation.songwriters = vec!["Only One".into()];
    let merged_xml = serialize_ttml(&with_translation);
    assert_eq!(merged_xml.matches("<iTunesMetadata").count(), 1);
    let reparsed = parse_ttml(&merged_xml).unwrap();
    assert_eq!(reparsed.songwriters, ["Only One"]);
    assert_eq!(reparsed.extra_metadata, with_translation.extra_metadata);

    let untimed = parse_ttml(&shell("<div><p>plain words</p></div>", "<head><metadata/></head>", "None")).unwrap();
    assert_eq!(untimed.timing, Timing::None);
    assert!(serialize_ttml(&untimed).contains(r#"<p itunes:key="L1" ttm:agent="v1">plain words</p>"#));

    assert!(parse_ttml("<tt><body></tt>").is_err());
    assert!(parse_ttml("<html/>").is_err());
    assert!(parse_ttml("").is_err());

    let song_xml = r#"<tt xmlns="http://www.w3.org/ns/ttml" xmlns:ttm="http://www.w3.org/ns/ttml#metadata" xmlns:amll="http://www.example.com/ns/amll"><head><metadata>
    <ttm:title>Ignored when AMLL names it</ttm:title><amll:meta key="musicName" value="Paris Hilton"/>
    <amll:meta key="artists" value="Nettspend"/><amll:meta key="artists" value="Guest"/><amll:meta key="album" value="Bad Ass F*cking Kid"/>
    <amll:meta key="ncmMusicId" value="123"/>
    </metadata></head><body><div><p begin="1" end="2"><span begin="1" end="2">hi</span></p></div></body></tt>"#;
    let info_doc = parse_ttml(song_xml).unwrap();
    assert_eq!(
        info_doc.info,
        SongInfo {
            title: "Ignored when AMLL names it".into(),
            artists: vec!["Nettspend".into(), "Guest".into()],
            album: "Bad Ass F*cking Kid".into(),
            isrc: String::new(),
        }
    );
    assert!(info_doc.extra_metadata.contains(r#"key="ncmMusicId""#));

    let edited_info = LyricsDoc {
        info: SongInfo { title: "Paris Hilton".into(), artists: vec!["Nettspend".into()], album: String::new(), isrc: "USUM72400001".into() },
        ..info_doc.clone()
    };
    let out = serialize_ttml(&edited_info);
    assert!(out.contains(r#"<amll:meta key="isrc" value="USUM72400001"/>"#));
    assert!(out.contains("<ttm:title>Paris Hilton</ttm:title>"));
    assert_eq!(parse_ttml(&out).unwrap().info, edited_info.info);

    let cleared = LyricsDoc { info: SongInfo::default(), ..info_doc };
    assert!(!serialize_ttml(&cleared).contains("musicName"));
}

// ---- ops & sniffing ----

#[test]
fn ops_snap_and_overlap_detection() {
    let mut words = vec![word(Some(0.0), Some(1.2)), word(Some(1.0), Some(2.0)), word(Some(2.0), Some(3.0))];
    assert!(snap_overlaps(&mut words));
    assert_eq!(words.iter().map(|w| (w.begin, w.end)).collect::<Vec<_>>(), [(Some(0.0), Some(1.2)), (Some(1.2), Some(2.0)), (Some(2.0), Some(3.0))]);

    let mut nested = vec![word(Some(0.0), Some(3.0)), word(Some(1.0), Some(2.0))];
    snap_overlaps(&mut nested);
    assert_eq!(nested.iter().map(|w| (w.begin, w.end)).collect::<Vec<_>>(), [(Some(0.0), Some(1.0)), (Some(1.0), Some(2.0))]);

    let mut reordered = vec![word(Some(5.0), Some(6.0)), word(None, None), word(Some(1.0), Some(2.0)), word(Some(6.0), Some(7.0))];
    assert!(!snap_overlaps(&mut reordered));
    assert_eq!(overlapping(&reordered), [false, false, true, false]);
}

#[test]
fn ops_match_words_and_realign_range() {
    let map = match_words(&["hello", "wrld", "now"], &["Hello,", "world!", "now"]);
    assert_eq!(map, [Some(0), Some(1), Some(2)]);

    let doc = parse_ttml(APPLE_FIXTURE).unwrap();
    let (from, to) = realign_range(&doc, &["L2".to_string()], 100.0);
    assert_eq!(from, 2.5);
    assert_eq!(to, 6.75);

    let doc = parse_lrc("[00:01.00]one\n[00:02.00]two\n[00:03.00]three\n[00:04.00]four", "");
    let until = |ids: &[&str]| align_lines_input(&doc, Some(&ids.iter().map(|id| id.to_string()).collect::<Vec<_>>())).into_iter().map(|(_, l)| l.until).collect::<Vec<_>>();
    assert_eq!(until(&["L1", "L2", "L4"]), [None, Some(3.0), None]);
}

#[test]
fn ops_apply_aligned_edits_and_inspect() {
    let mut doc = parse_plain_lyrics("[Verse]\nhello world (yeah)\nsecond line", "en");
    let aligned = vec![
        (
            "L1".to_string(),
            LineTimes {
                words: vec![Some(WordTime { start: 1.0, end: 1.5, confidence: -0.5 }), Some(WordTime { start: 1.5, end: 2.0, confidence: -4.2 })],
                background: vec![Some(WordTime { start: 2.1, end: 2.6, confidence: -1.0 })],
            },
        ),
        (
            "L2".to_string(),
            LineTimes {
                words: vec![Some(WordTime { start: 3.0, end: 3.4, confidence: -0.2 }), Some(WordTime { start: 3.5, end: 4.0, confidence: -0.1 })],
                background: vec![],
            },
        ),
    ];
    let rep = apply_aligned(&mut doc, &aligned);
    assert_eq!(rep.timed_words, 5);
    assert_eq!(rep.total_words, 5);
    assert_eq!(rep.untimed_words, 0);
    assert_eq!(rep.low_confidence.len(), 1);
    assert_eq!(rep.low_confidence[0].text, "world");
    assert_eq!(doc_timing(&doc), Timing::Word);

    let count = apply_edits(
        &mut doc,
        &[
            EditOp::SetSongInfo {
                title: Some("Title".into()),
                artists: Some(vec!["Singer".into()]),
                album: None,
                isrc: None,
                songwriters: None,
                agents: None,
            },
            EditOp::Offset { delta: 0.5, line_ids: None },
            EditOp::FillGaps { max_gap: 0.2 },
            EditOp::EditLine { line_id: "L2".into(), text: "second verse".into() },
        ],
    )
    .unwrap();
    assert_eq!(count, 4);
    assert_eq!(doc.info.title, "Title");
    assert_eq!(line_begin(&doc.sections[0].lines[0]), Some(1.5));
    assert_eq!(line_end(&doc.sections[0].lines[1]), Some(4.5));
    assert_eq!(doc.sections[0].lines[1].words[1].text, "verse");
    assert_eq!(doc.sections[0].lines[1].words[1].begin, Some(4.0));

    let insp = inspect_doc(&doc, Some(LyricsFormat::Ttml));
    assert_eq!(insp.timing, Timing::Word);
    assert_eq!(insp.timed_words, 5);
    assert_eq!(insp.overlap_count, 0);

    let (parsed, fmt) = parse_lyrics("[00:01.00]hello", "en", None).unwrap();
    assert_eq!(fmt, LyricsFormat::Lrc);
    assert_eq!(parsed.language, "en");
    assert_eq!(detect_format("<tt></tt>", None), LyricsFormat::Ttml);
    let _ = Lane::Main;
}

#[test]
fn line_times_outlive_the_word_times_a_sync_writes() {
    use crate::aligner::WordTime;
    let mut doc = parse_lrc("[00:01.00]one\n[00:02.00](hey) two\n[00:03.00](three)\n[00:04.00]<00:04.00>four <00:05.00>", "");
    let given = |doc: &super::LyricsDoc| align_lines_input(doc, None).into_iter().map(|(_, l)| l.begin).collect::<Vec<_>>();
    // The second line's time is its adlib's, and the last line has word times already.
    assert_eq!(given(&doc), [Some(1.0), None, Some(3.0), None]);
    let word = WordTime { start: 1.4, end: 1.8, confidence: 0.0 };
    apply_aligned(&mut doc, &[("L1".into(), LineTimes { words: vec![Some(word)], background: vec![] })]);
    assert_eq!(doc.sections[0].lines[0].begin, Some(1.4));
    assert_eq!(given(&doc)[0], Some(1.0));

    let ttml = |p: &str| parse_ttml(&format!(r#"<tt xmlns="http://www.w3.org/ns/ttml"><body><div>{p}</div></body></tt>"#)).unwrap();
    assert_eq!(given(&ttml(r#"<p begin="1.5" end="4s">one two</p>"#)), [Some(1.5)]);
    assert_eq!(given(&ttml(r#"<p begin="1.5" end="4s"><span begin="1.5" end="2">one</span> two</p>"#)), [None]);
}

#[test]
fn every_line_of_a_file_has_a_name_of_its_own() {
    let xml = r#"<tt xmlns="http://www.w3.org/ns/ttml" xmlns:itunes="http://music.apple.com/lyric-ttml-internal"><body><div><p itunes:key="L2">one</p><p>two</p><p itunes:key="L2">three</p></div></body></tt>"#;
    let ids = || align_lines_input(&parse_lyrics(xml, "", Some("song.ttml")).unwrap().0, None).into_iter().map(|(id, _)| id).collect::<Vec<_>>();
    assert_eq!(ids()[0], "L2");
    assert!(ids()[1] != ids()[2] && !ids()[1..].contains(&"L2".to_string()), "{:?}", ids());
    assert_eq!(ids(), ids(), "the same every time");
}

/// The lines of `xml` with the translations and transliterations that go with them.
fn translated(xml: &str) -> Vec<(String, Vec<String>)> {
    let doc = roxmltree::Document::parse(xml).unwrap();
    let text = |n: roxmltree::Node<'_, '_>| n.descendants().filter(|d| d.is_text()).filter_map(|d| d.text()).collect::<String>();
    let named = |name: &'static str| doc.descendants().filter(move |n| n.tag_name().name() == name);
    let of = |key: &str| named("text").filter(|t| t.attribute("for") == Some(key)).map(text).collect();
    let lines: Vec<_> = named("p").map(|p| (text(p), of(p.attributes().find(|a| a.name() == "key").unwrap().value()))).collect();
    assert_eq!(lines.iter().map(|(_, t): &(_, Vec<_>)| t.len()).sum::<usize>(), named("text").count(), "none is left over: {xml}");
    lines
}

#[test]
fn ttml_translations_follow_their_lines() {
    let xml = concat!(
        r#"<tt xmlns="http://www.w3.org/ns/ttml" xmlns:itunes="http://music.apple.com/lyric-ttml-internal"><head><metadata>"#,
        r#"<iTunesMetadata xmlns="http://music.apple.com/lyric-ttml-internal"><translations><translation xml:lang="de"><text for="L1">eins</text><text for="L2">zwei</text><text for="L3">drei</text></translation></translations>"#,
        r#"<transliterations><transliteration xml:lang="x"><text for="L2"><span begin="2.000" end="3.000" xmlns="http://www.w3.org/ns/ttml">tu</span></text>"#,
        "\n<text\n for='L3' />",
        r#"</transliteration></transliterations></iTunesMetadata></metadata></head>"#,
        r#"<body><div><p itunes:key="L1">one</p><p itunes:key="L2">two</p><p itunes:key="L3">three</p></div></body></tt>"#,
    );
    let doc = parse_ttml(xml).unwrap();
    assert!(serialize_ttml(&doc).contains(&doc.extra_metadata), "nothing changes when the lines don't");

    let edited = |ops: &[EditOp]| {
        let mut doc = parse_ttml(xml).unwrap();
        apply_edits(&mut doc, ops).unwrap();
        let once = serialize_ttml(&doc);
        assert_eq!(serialize_ttml(&parse_ttml(&once).unwrap()), once);
        let lines = translated(&once);
        lines.into_iter().map(|(line, of)| format!("{line}: {}", of.join("/"))).collect::<Vec<_>>()
    };
    let insert = |after: Option<&str>, before: Option<&str>| EditOp::InsertLine { after: after.map(Into::into), before: before.map(Into::into), text: "new".into() };
    let delete = |id: &str| EditOp::DeleteLine { line_id: id.into() };
    assert_eq!(edited(&[insert(None, Some("L1"))]), ["new: ", "one: eins", "two: zwei/tu", "three: drei/"]);
    assert_eq!(edited(&[delete("L1")]), ["two: zwei/tu", "three: drei/"]);
    assert_eq!(edited(&[delete("L3"), insert(Some("L1"), None), delete("L1")]), ["new: ", "two: zwei/tu"], "a new line isn't a deleted one");
    let empty = EditOp::EditLine { line_id: "L2".into(), text: String::new() };
    assert_eq!(edited(&[empty]), ["one: eins", "three: drei/"]);

    let mut doc = parse_ttml(xml).unwrap();
    apply_edits(&mut doc, &[delete("L3")]).unwrap();
    apply_edits(&mut doc, &[insert(Some("L2"), None)]).unwrap();
    assert_eq!(translated(&serialize_ttml(&doc))[2], ("new".into(), vec![]), "nor when it comes later");
}

#[test]
fn a_line_keeps_its_time_when_all_its_words_change() {
    let mut doc = parse_lrc("[00:01.00]<00:01.00>one <00:02.00>two <00:03.00>", "");
    apply_edits(&mut doc, &[EditOp::EditLine { line_id: "L1".into(), text: "something else entirely".into() }]).unwrap();
    assert_eq!(to_lrc(&doc, true), "[00:01.00]something else entirely");
}

#[test]
fn lrc_offsets_move_words_too() {
    let doc = parse_lrc("[offset:500]\n[00:01.00]<00:01.00>one <00:02.00>two <00:03.00>", "");
    assert_eq!(to_lrc(&doc, true), "[00:00.50]<00:00.50>one <00:01.50>two <00:02.50>");
}

/// `text` after `ops`, with everything they don't touch as it was.
fn patched(name: &str, text: &str, ops: &[EditOp]) -> Option<String> {
    let (before, format) = parse_lyrics(text, "", Some(name)).unwrap();
    let mut after = before.clone();
    apply_edits(&mut after, ops).unwrap();
    patch(text, format, &before, &after)
}

#[test]
fn patches_only_the_lines_that_changed() {
    let line = |id: &str| id.to_string();
    let edit = |id: &str, text: &str| EditOp::EditLine { line_id: line(id), text: text.into() };
    let insert = |after: Option<&str>, before: Option<&str>, text: &str| EditOp::InsertLine { after: after.map(line), before: before.map(line), text: text.into() };
    let delete = |id: &str| EditOp::DeleteLine { line_id: line(id) };

    let text = "\u{feff}[Verse 1: HILA]\r\n  (ooh) one  \r\ntwo\r\n\r\n\r\n[Guitar Solo]\r\n\r\nthree\r\nfour (yeah) five";
    assert_eq!(patched("a.txt", text, &[]).as_deref(), Some(text));
    let ops = [insert(None, Some("L1"), "zero"), edit("L2", "too"), delete("L3"), insert(Some("L4"), None, "six"), insert(Some("L4"), None, "after")];
    let after = "\u{feff}[Verse 1: HILA]\r\nzero\r\n  (ooh) one  \r\ntoo\r\n\r\n\r\n[Guitar Solo]\r\n\r\nfour (yeah) five\r\nsix\r\nafter";
    assert_eq!(patched("a.txt", text, &ops).as_deref(), Some(after));
    assert_eq!(patched("a.txt", "one\ntwo\nthree\n", &[delete("L3"), insert(Some("L1"), None, "new")]).as_deref(), Some("one\nnew\ntwo\n"));
    assert_eq!(patched("a.txt", "one\ntwo\n", &[delete("L1"), delete("L2"), insert(None, None, "new")]).as_deref(), Some("new\n"));
    assert_eq!(patched("a.txt", "one two\n[Solo]\nthree", &[EditOp::SplitLine { line_id: line("L1"), at: 1 }]).as_deref(), Some("one\ntwo\n[Solo]\nthree"));
}

#[test]
fn patches_lrc_around_its_tags_and_shared_lines() {
    let edit = |id: &str, text: &str| EditOp::EditLine { line_id: id.into(), text: text.into() };
    let text = "[by:me]\n[ti:Old]\n[offset:+500]\n[00:01.234]<00:01.23>one <00:02.00>two\n[00:03.00] [00:09.123]three (ooh) four\n[00:05.00]\nnotes\n[00:06.5]six";
    assert_eq!(patched("a.lrc", text, &[]).as_deref(), Some(text));
    let after = patched("a.lrc", text, &[edit("L1", "won two"), edit("L2", "tree")]).unwrap();
    assert_eq!(after, "[by:me]\n[ti:Old]\n[offset:+500]\n[00:01.23]<00:01.23>won <00:02.00>two <00:03.00>\n [00:09.123]three (ooh) four\n[00:03.00]tree\n[00:05.00]\nnotes\n[00:06.5]six");
    let title = EditOp::SetSongInfo { title: Some("New".into()), artists: None, album: None, isrc: None, songwriters: None, agents: None };
    assert_eq!(patched("a.lrc", text, &[title]).unwrap(), format!("[ti:New]\n{}", text.replace("[ti:Old]\n", "")));
    assert_eq!(patched("a.lrc", "[00:01.00]one", &[EditOp::InsertLine { after: None, before: None, text: "lost".into() }]), None, "LRC only has lines with times");
}

#[test]
fn leaves_what_it_cannot_patch_to_a_rewrite() {
    let part = EditOp::SetSongPart { section: 0, song_part: Some("Chorus".into()) };
    assert_eq!(patched("a.txt", "[Verse]\none", &[part]), None);
    let header = EditOp::InsertLine { after: None, before: None, text: "[Verse]".into() };
    assert_eq!(patched("a.txt", "one", &[header]), None);
    assert_eq!(patched("a.ttml", r#"<tt><body><div><p>one</p></div></body></tt>"#, &[]), None);

    let insert = |after: Option<&str>, before: Option<&str>| EditOp::InsertLine { after: after.map(str::to_string), before: before.map(str::to_string), text: "new".into() };
    let delete = |id: &str| EditOp::DeleteLine { line_id: id.into() };
    let text = "[Verse 1: A]\none\ntwo\n\n[Chorus: B]\nthree\nfour\n";
    assert_eq!(patched("a.txt", text, &[insert(None, Some("L3"))]), None, "the new line opens the chorus");
    assert_eq!(patched("a.txt", text, &[insert(Some("L3"), None), delete("L3")]), None);
    assert_eq!(patched("a.txt", text, &[insert(Some("L2"), None), delete("L1"), delete("L2")]), None);
    assert_eq!(patched("a.txt", "[Bridge]\none\n\ntwo\n", &[delete("L1")]), None, "the bridge is gone");
    assert_eq!(patched("a.txt", "[Bridge]\none\n\n[Chorus]\ntwo\n", &[delete("L1")]).as_deref(), Some("[Bridge]\n\n[Chorus]\ntwo\n"));
    assert_eq!(patched("a.txt", "one\n\ntwo\n", &[insert(None, Some("L2"))]), None, "nor may it join the stanza before");
}

#[test]
fn patches_lrc_only_while_its_pauses_fit() {
    let text = "[offset:+500]\n[00:10.00]one\n[00:20.00]\n[00:21.00]two\n[00:30.00][00:40.00]\n[00:31.00]<00:31.00>three <00:32.00>four <00:33.00>";
    let offset = |delta: f64, ids: Option<&str>| EditOp::Offset { delta, line_ids: ids.map(|id| vec![id.to_string()]) };
    for delta in [-15.0, -5.0, -0.1, 0.1, 5.0] {
        assert_eq!(patched("a.lrc", text, &[offset(delta, None)]), None, "{delta}");
    }
    assert_eq!(patched("a.lrc", text, &[offset(-5.0, Some("L2"))]), None, "the pause would cut it short");
    assert_eq!(patched("a.lrc", text, &[offset(-0.5, Some("L2"))]), Some(text.replace("[00:21.00]", "[00:20.50]")), "it still ends at the pause");
    assert_eq!(patched("a.lrc", text, &[offset(20.0, Some("L2"))]), None, "it would come after its own pause");
    assert_eq!(patched("a.lrc", "[00:10.00]one\n[00:20.00]\n[00:21.00]two", &[offset(-3.0, Some("L2"))]), None, "the last line has no end");
    assert_eq!(patched("a.lrc", text, &[EditOp::MergeNext { line_id: "L1".into() }]), None);
    let word = EditOp::SetWordTime { line_id: "L3".into(), lane: Lane::Main, index: 0, begin: Some(31.0), end: None };
    assert_eq!(patched("a.lrc", text, &[word]), Some(text.replace("[00:31.00]<00:31.00>", "[00:31.50]<00:31.50>")));
    let edit = EditOp::EditLine { line_id: "L1".into(), text: "won".into() };
    assert_eq!(patched("a.lrc", text, &[edit, EditOp::DeleteLine { line_id: "L2".into() }]), Some(text.replace("]one", "]won").replace("[00:21.00]two\n", "")));
    let bare = text.replace("[00:20.00]\n", "").replace("[00:30.00][00:40.00]\n", "");
    assert!(patched("a.lrc", &bare, &[offset(5.0, None)]).is_some_and(|t| t.contains("[00:15.00]one")));
}

#[test]
fn singers_are_labelled_and_traded() {
    let mut doc = parse_plain_lyrics("one\ntwo\nthree", "en");
    let label = |line: &str, singer| (line.to_string(), singer);
    let singers = |doc: &LyricsDoc| all_lines(doc).iter().map(|l| l.agent.clone()).collect::<Vec<_>>();
    assert!(!label_singers(&mut doc, &[label("L1", 0), label("gone", 1)]), "nothing changes hands");
    assert_eq!(doc.agents.len(), 1);
    assert!(label_singers(&mut doc, &[label("L1", 0), label("L2", 1)]));
    assert_eq!(singers(&doc), ["v1", "v2", "v1"]);
    doc.agents[1].name = Some("Pam".into());
    let third = EditOp::SetAgent { line_ids: vec!["L3".into()], agent: "v3".into() };
    assert_eq!(apply_edits(&mut doc, &[third, EditOp::SwapSingers]).unwrap(), 2);
    assert_eq!(singers(&doc), ["v2", "v1", "v3"]);
    assert_eq!(doc.agents.iter().map(|a| (a.id.as_str(), a.name.as_deref())).collect::<Vec<_>>(), [("v1", None), ("v2", Some("Pam")), ("v3", None)]);
    let again = parse_ttml(&serialize_ttml(&doc)).unwrap();
    assert_eq!((singers(&again), &again.agents), (singers(&doc), &doc.agents));
}
