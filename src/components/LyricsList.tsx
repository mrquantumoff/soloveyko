import { memo, useCallback, useEffect, useMemo, useRef, useState, type Dispatch } from "react";
import type { Line, LyricsDoc, Seconds, Word } from "../lyrics/model";
import { overlapping } from "../lyrics/ops";
import { lineToText } from "../lyrics/plain";
import { allLines, refKey, sameRef, type Lane, type WordRef } from "../editor/doc";
import { LOW_CONFIDENCE, type Action, type Confidence, type Selection, type TapState } from "../editor/state";
import { Icon } from "../ui";

const SONG_PARTS = ["Intro", "Verse", "PreChorus", "Chorus", "Bridge", "Hook", "Outro"];

interface Props {
  doc: LyricsDoc;
  selection: Selection;
  confidence: Confidence;
  tap: TapState | null;
  dispatch: Dispatch<Action>;
  onSeek: (t: Seconds) => void;
}

const fmt = (t: Seconds | null) => (t === null ? "–" : t.toFixed(3));

const confidenceCache = new WeakMap<Confidence, Map<string, (number | undefined)[]>>();

/** One stable array per line and confidence map, so a row's memo only breaks when its own values change. */
function lineConfidence(confidence: Confidence, line: Line): (number | undefined)[] {
  const byLine = confidenceCache.get(confidence) ?? new Map<string, (number | undefined)[]>();
  confidenceCache.set(confidence, byLine);
  const key = `${line.id}:${line.words.length}:${line.background.length}`;
  let values = byLine.get(key);
  if (!values) {
    values = [...line.words.map((_, i) => confidence[refKey({ lineId: line.id, lane: "main", index: i })]), ...line.background.map((_, i) => confidence[refKey({ lineId: line.id, lane: "bg", index: i })])];
    byLine.set(key, values);
  }
  return values;
}

export function LyricsList({ doc, selection, confidence, tap, dispatch, onSeek }: Props) {
  const lines = allLines(doc);
  const agents = doc.agents;
  const agentOptions = useMemo(() => [...agents.map((a) => a.id), `v${agents.length + 1}`], [agents]);
  const live = useRef({ doc, selection });
  live.current = { doc, selection };

  const selectLine = useCallback((id: string, e: React.MouseEvent) => {
    const current = live.current.selection.lines;
    if (e.shiftKey && current.length > 0) {
      const ids = allLines(live.current.doc).map((l) => l.id);
      const a = ids.indexOf(current[0]!);
      const b = ids.indexOf(id);
      dispatch({ type: "selectLines", lines: ids.slice(Math.min(a, b), Math.max(a, b) + 1) });
    } else if (e.ctrlKey || e.metaKey) {
      dispatch({ type: "selectLines", lines: current.includes(id) ? current.filter((x) => x !== id) : [...current, id] });
    } else {
      dispatch({ type: "selectLines", lines: [id] });
    }
  }, [dispatch]);

  if (lines.length === 0) {
    return (
      <div className="lyrics-empty">
        <p>No lyrics yet.</p>
        <button onClick={() => dispatch({ type: "insertLine", after: null })}>
          <Icon name="plus" />
          Add a line
        </button>
      </div>
    );
  }

  let number = 0;
  return (
    <div className="lyrics-list">
      {doc.sections.map((section, si) => {
        const sectionAgent = section.lines.every((l) => l.agent === section.lines[0]?.agent) ? (section.lines[0]?.agent ?? "") : "";
        return (
          <section key={section.lines[0]?.id ?? si} className="lyrics-section">
            <header className="section-head">
              <select
                value={section.songPart ?? ""}
                onChange={(e) => dispatch({ type: "setSongPart", section: si, songPart: e.target.value || null })}
                aria-label="Song part"
              >
                <option value="">Section</option>
                {SONG_PARTS.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>
              <select
                value={sectionAgent}
                onChange={(e) => dispatch({ type: "setAgent", lineIds: section.lines.map((l) => l.id), agent: e.target.value })}
                aria-label="Section singer"
                title="Singer (agent) for every line in this section"
              >
                {sectionAgent === "" && <option value="">mixed</option>}
                {agentOptions.map((a) => (
                  <option key={a} value={a}>
                    {a}
                  </option>
                ))}
              </select>
            </header>
            {section.lines.map((line, li) => (
              <LineRow
                key={line.id}
                line={line}
                number={++number}
                firstInSection={li === 0}
                canMerge={line !== lines.at(-1)}
                selectedLine={selection.lines.includes(line.id)}
                selectedWord={selection.word?.lineId === line.id ? selection.word : null}
                picked={pickedIn(selection, line.id)}
                tapNext={tap?.next?.lineId === line.id ? tap.next : null}
                confidence={lineConfidence(confidence, line)}
                agentOptions={agentOptions}
                dispatch={dispatch}
                onSeek={onSeek}
                onSelectLine={selectLine}
              />
            ))}
          </section>
        );
      })}
    </div>
  );
}

/** Keys of the line's words in a multi-word selection, joined so the memoized row sees a stable value. */
const pickedIn = (selection: Selection, lineId: string): string =>
  selection.words.length > 1
    ? selection.words
        .filter((r) => r.lineId === lineId)
        .map(refKey)
        .join(" ")
    : "";

interface RowProps {
  line: Line;
  number: number;
  firstInSection: boolean;
  canMerge: boolean;
  selectedLine: boolean;
  selectedWord: WordRef | null;
  picked: string;
  tapNext: WordRef | null;
  confidence: (number | undefined)[];
  agentOptions: string[];
  dispatch: Dispatch<Action>;
  onSeek: (t: Seconds) => void;
  onSelectLine: (id: string, e: React.MouseEvent) => void;
}

const LineRow = memo(function LineRow(p: RowProps) {
  const { line, dispatch } = p;
  const empty = line.words.length === 0 && line.background.length === 0;
  const [editing, setEditing] = useState(false);
  const rowRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (p.selectedWord || p.tapNext) rowRef.current?.scrollIntoView({ block: "nearest" });
  }, [p.selectedWord, p.tapNext]);

  const splitAt = p.selectedWord?.lane === "main" ? p.selectedWord.index : 0;

  const bad = { main: overlapping(line.words), bg: overlapping(line.background) };
  const chip = (word: Word, lane: Lane, index: number) => {
    const ref = { lineId: line.id, lane, index };
    const conf = p.confidence[lane === "main" ? index : line.words.length + index];
    const selected = sameRef(ref, p.selectedWord) || p.picked.split(" ").includes(refKey(ref));
    const flags: [string | false, string][] = [
      [lane === "bg" && "chip-bg", "backing vocal"],
      [selected && "selected", ""],
      [sameRef(ref, p.tapNext) && "tap-next", "next to tap"],
      [word.begin === null && "untimed", "untimed"],
      [conf !== undefined && conf < LOW_CONFIDENCE && "low", "low confidence"],
      [bad[lane][index] && "overlap", "starts before the word ahead of it ends"],
    ];
    const on = flags.filter(([cls]) => cls);
    const notes = on.map(([, note]) => note).filter(Boolean);
    return (
      <button
        key={`${lane}${index}`}
        className={["chip", ...on.map(([cls]) => cls)].join(" ")}
        aria-pressed={selected}
        aria-label={[word.text, ...notes].join(", ")}
        title={`${fmt(word.begin)} → ${fmt(word.end)}${conf === undefined ? "" : ` · confidence ${conf.toFixed(1)}`}${bad[lane][index] ? " · starts before the word ahead of it ends" : ""}`}
        onClick={() => {
          dispatch({ type: "select", word: ref });
          if (word.begin !== null) p.onSeek(word.begin);
        }}
      >
        {word.text}
      </button>
    );
  };

  return (
    <div ref={rowRef} className={`line-row ${p.selectedLine ? "selected" : ""}`}>
      <div className="line-gutter">
        <button
          className="line-num"
          onClick={(e) => p.onSelectLine(line.id, e)}
          title="Select line (Shift/Ctrl to extend)"
          aria-label={`Line ${p.number}`}
          aria-pressed={p.selectedLine}
        >
          {p.number}
        </button>
        <select
          className="agent"
          value={line.agent}
          onChange={(e) => dispatch({ type: "setAgent", lineIds: [line.id], agent: e.target.value })}
          aria-label={`Line ${p.number} singer`}
        >
          {p.agentOptions.map((a) => (
            <option key={a} value={a}>
              {a}
            </option>
          ))}
        </select>
      </div>
      {editing || empty ? (
        <LineEditor
          initial={lineToText(line)}
          autoFocus={editing || p.selectedLine}
          onCommit={(text) => {
            setEditing(false);
            if (text !== lineToText(line)) dispatch({ type: "editLine", lineId: line.id, text });
          }}
          onCancel={() => setEditing(false)}
        />
      ) : (
        <div className="line-words" onDoubleClick={() => setEditing(true)}>
          {line.words.map((w, i) => chip(w, "main", i))}
          {line.background.length > 0 && <span className="bg-group">{line.background.map((w, i) => chip(w, "bg", i))}</span>}
        </div>
      )}
      <div className="line-actions">
        <button className="icon-btn" title="Edit text (double-click)"
          aria-label="Edit text" onClick={() => setEditing(true)}>
          <Icon name="edit" />
        </button>
        <button
          className="icon-btn"
          title="Split before the selected word"
          aria-label="Split before the selected word"
          disabled={splitAt <= 0}
          onClick={() => dispatch({ type: "splitLine", lineId: line.id, at: splitAt })}
        >
          <Icon name="split" />
        </button>
        <button className="icon-btn" title="Merge with next line"
          aria-label="Merge with next line" disabled={!p.canMerge} onClick={() => dispatch({ type: "mergeNext", lineId: line.id })}>
          <Icon name="merge" />
        </button>
        <button
          className="icon-btn"
          title={p.firstInSection ? "Join with previous section" : "Start a new section here"}
          aria-label={p.firstInSection ? "Join with previous section" : "Start a new section here"}
          onClick={() => dispatch({ type: "toggleSectionBreak", lineId: line.id })}
        >
          <Icon name="section" />
        </button>
        <button className="icon-btn" title="Insert line below"
          aria-label="Insert line below" onClick={() => dispatch({ type: "insertLine", after: line.id })}>
          <Icon name="plus" />
        </button>
        <button className="icon-btn danger" title="Delete line"
          aria-label="Delete line" onClick={() => dispatch({ type: "deleteLine", lineId: line.id })}>
          <Icon name="trash" />
        </button>
      </div>
    </div>
  );
});

function LineEditor({ initial, autoFocus, onCommit, onCancel }: { initial: string; autoFocus: boolean; onCommit: (text: string) => void; onCancel: () => void }) {
  const [text, setText] = useState(initial);
  const finish = (commit: boolean) => (commit ? onCommit(text.trim()) : onCancel());
  return (
    <input
      className="line-editor"
      value={text}
      autoFocus={autoFocus}
      placeholder="Type lyrics; (parentheses) become backing vocals"
      onChange={(e) => setText(e.target.value)}
      onBlur={() => finish(true)}
      onKeyDown={(e) => {
        if (e.key === "Enter") finish(true);
        if (e.key === "Escape") finish(false);
      }}
    />
  );
}
