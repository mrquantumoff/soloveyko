import type { AlignedLine, WordTime } from "../api";
import type { Agent, Line, LyricsDoc, Seconds, SongInfo, Word } from "../lyrics/model";
import { cloneDoc, docTiming, lineBegin, lineEnd, snapOverlaps } from "../lyrics/ops";
import { lineToText, parseLine } from "../lyrics/plain";
import { earliestBegin, giveWay, type Span } from "./giveWay";
import {
  LANES,
  allLines,
  findLine,
  freshLineId,
  laneWords,
  locateLine,
  matchWords,
  refKey,
  sameRef,
  wordAt,
  wordOrder,
  type Lane,
  type WordRef,
} from "./doc";

/** Alignment confidence per word, keyed by {@link refKey}. Editor-only; never written to TTML. */
export type Confidence = Record<string, number>;

export const LOW_CONFIDENCE = -3;

interface Snapshot {
  doc: LyricsDoc;
  confidence: Confidence;
}

export interface TapState {
  next: WordRef | null;
  last: WordRef | null;
  /** Time of the press still held down, or null when the key is up. */
  downAt: Seconds | null;
  /** The last word's end came from a held press, so the next press must not overwrite it. */
  lastEndFixed: boolean;
}

export interface Selection {
  /** The word the inspector and nudges act on. */
  word: WordRef | null;
  /** Every selected word; dragging one of them moves them all. */
  words: WordRef[];
  lines: string[];
}

export interface EditorState extends Snapshot {
  savedDoc: LyricsDoc;
  selection: Selection;
  past: Snapshot[];
  future: Snapshot[];
  /** Key of the gesture that made the latest history entry; further edits with the same key fold into it. */
  gesture: string | null;
  tap: TapState | null;
}

export type Edge = "begin" | "end";

export type Action =
  | { type: "load"; doc: LyricsDoc }
  | { type: "saved" }
  /** `keepLines` keeps a multi-line selection, so the word can be dragged together with those lines. */
  | { type: "select"; word: WordRef | null; keepLines?: boolean }
  | { type: "selectLines"; lines: string[] }
  | { type: "selectWords"; words: WordRef[]; lines: string[] }
  | { type: "selectStep"; delta: 1 | -1 }
  | { type: "setTime"; ref: WordRef; edge: Edge; time: Seconds; gesture?: string }
  | { type: "moveWord"; ref: WordRef; begin: Seconds; gesture?: string }
  /** Within a gesture, `delta` is measured from where the gesture started. */
  | { type: "moveWords"; refs: WordRef[]; delta: Seconds; gesture?: string }
  | { type: "nudge"; edge: Edge; delta: Seconds }
  | { type: "tapStart"; from: WordRef | null }
  | { type: "tapDown"; time: Seconds }
  | { type: "tapUp"; time: Seconds }
  | { type: "tapStop"; time: Seconds }
  | { type: "fillGaps"; maxGap: Seconds }
  | { type: "offset"; delta: Seconds; lines: string[] | null; gesture?: string }
  | { type: "applyAligned"; result: AlignedLine[] }
  | { type: "editLine"; lineId: string; text: string }
  | { type: "splitLine"; lineId: string; at: number }
  | { type: "mergeNext"; lineId: string }
  | { type: "insertLine"; after: string | null }
  | { type: "deleteLine"; lineId: string }
  | { type: "toggleSectionBreak"; lineId: string }
  | { type: "setSongPart"; section: number; songPart: string | null }
  | { type: "setAgent"; lineIds: string[]; agent: string }
  | { type: "setLanguage"; language: string }
  | { type: "setSongInfo"; info: SongInfo; songwriters: string[]; agents: Agent[] }
  | { type: "undo" }
  | { type: "redo" };

export const HISTORY_LIMIT = 200;
/** A tap held at least this long sets the word's end on release. */
export const HOLD_THRESHOLD = 0.3;
/** Longest end a press gives the previous word; sustained notes beyond this need a held press. */
export const MAX_AUTO_END = 3;

export function initEditor(doc: LyricsDoc): EditorState {
  const unique = settled(dedupeLineIds(doc));
  return {
    doc: unique,
    confidence: {},
    savedDoc: unique,
    selection: NO_SELECTION,
    past: [],
    future: [],
    gesture: null,
    tap: null,
  };
}

const NO_SELECTION: Selection = { word: null, words: [], lines: [] };

const only = (word: WordRef): Selection => ({ word, words: [word], lines: [word.lineId] });

/** Makes each line span its words, from the first word's begin to the last word's end. */
function syncLineTimes(doc: LyricsDoc): boolean {
  let changed = false;
  for (const line of allLines(doc)) {
    const [begin, end] = [lineBegin(line), lineEnd(line)];
    if (line.begin === begin && line.end === end) continue;
    line.begin = begin;
    line.end = end;
    changed = true;
  }
  return changed;
}

function snapAll(doc: LyricsDoc): boolean {
  let changed = false;
  for (const line of allLines(doc)) for (const lane of LANES) changed = snapOverlaps(laneWords(line, lane)) || changed;
  return changed;
}

/** `doc` with no overlapping words and each line spanning its words. */
function settled(doc: LyricsDoc): LyricsDoc {
  const next = cloneDoc(doc);
  const snapped = snapAll(next);
  return syncLineTimes(next) || snapped ? next : doc;
}

export const dragGesture = (n: number): string => `drag:${n}`;

function dedupeLineIds(doc: LyricsDoc): LyricsDoc {
  const ids = allLines(doc).map((l) => l.id);
  if (new Set(ids).size === ids.length && !ids.includes("")) return doc;
  const next = cloneDoc(doc);
  const taken = new Set<string>();
  for (const line of allLines(next)) {
    if (line.id === "" || taken.has(line.id)) line.id = freshLineId(next, new Set([...taken, ...ids]));
    taken.add(line.id);
  }
  return next;
}

export const isDirty = (state: EditorState): boolean => state.doc !== state.savedDoc;

type Mutation = (doc: LyricsDoc, confidence: Confidence) => boolean | void;

const sameJson = (a: unknown, b: unknown): boolean => JSON.stringify(a) === JSON.stringify(b);

/** Reuses every line, section and agent list the edit left untouched, so memoized rows skip re-rendering. */
function shareUnchanged(prev: LyricsDoc, next: LyricsDoc): LyricsDoc {
  const old = new Map(allLines(prev).map((l) => [l.id, l]));
  const sections = next.sections.map((section, i) => {
    const lines = section.lines.map((l) => {
      const o = old.get(l.id);
      return o && sameJson(o, l) ? o : l;
    });
    const p = prev.sections[i];
    const same = p && p.songPart === section.songPart && p.lines.length === lines.length && p.lines.every((l, k) => l === lines[k]);
    return same ? p : { ...section, lines };
  });
  return { ...next, sections, agents: sameJson(prev.agents, next.agents) ? prev.agents : next.agents };
}

const sameConfidence = (a: Confidence, b: Confidence): boolean =>
  Object.keys(a).length === Object.keys(b).length && Object.entries(a).every(([k, v]) => b[k] === v);

/** Applies a mutation to copies of doc and confidence; returns the state unchanged when it reports no change. */
/**
 * The document a gesture started from. Each step of a drag is applied to it afresh, so neighbours a word
 * pushed come back when it moves away again.
 */
const gestureStart = (state: EditorState, gesture: string | null | undefined): LyricsDoc =>
  gesture && gesture === state.gesture && state.past.length > 0 ? state.past[state.past.length - 1]!.doc : state.doc;

function edit(state: EditorState, mutate: Mutation, gesture: string | null = null, from: LyricsDoc = state.doc): EditorState {
  const draft = cloneDoc(from);
  const draftConfidence = { ...state.confidence };
  if (mutate(draft, draftConfidence) === false) return state;
  snapAll(draft);
  syncLineTimes(draft);
  draft.timing = docTiming(draft);
  const doc = shareUnchanged(state.doc, draft);
  const confidence = sameConfidence(state.confidence, draftConfidence) ? state.confidence : draftConfidence;
  const folds = gesture !== null && gesture === state.gesture;
  const past = folds ? state.past : [...state.past, { doc: state.doc, confidence: state.confidence }].slice(-HISTORY_LIMIT);
  return { ...state, doc, confidence, past, future: [], gesture, selection: validSelection(doc, state.selection) };
}

function validSelection(doc: LyricsDoc, selection: Selection): Selection {
  const word = selection.word && wordAt(doc, selection.word) ? selection.word : null;
  const words = selection.words.filter((ref) => wordAt(doc, ref));
  const lines = selection.lines.filter((id) => findLine(doc, id));
  const same = word === selection.word && words.length === selection.words.length && lines.length === selection.lines.length;
  return same ? selection : { word, words, lines };
}

const clampTime = (t: Seconds): Seconds => Math.max(0, Math.round(t * 1000) / 1000);

function setEdge(word: Word, edge: Edge, time: Seconds): boolean {
  const t = clampTime(time);
  const next =
    edge === "begin" ? (word.end === null ? t : Math.min(t, word.end)) : word.begin === null ? t : Math.max(t, word.begin);
  if (word[edge] === next) return false;
  word[edge] = next;
  return true;
}

/**
 * Moves one edge of a word; timed neighbours it runs into give way. An untimed word, or one whose
 * other edge is still unset, just takes the time.
 */
function retimeEdge(doc: LyricsDoc, confidence: Confidence, ref: WordRef, edge: Edge, time: Seconds): boolean {
  const line = findLine(doc, ref.lineId);
  const words = line ? laneWords(line, ref.lane) : [];
  const word = words[ref.index];
  if (!word) return false;
  delete confidence[refKey(ref)];
  if (word.begin === null || word.end === null) return setEdge(word, edge, time);
  const span: Span = { begin: word.begin, end: word.end };
  const t = edge === "begin" ? Math.max(clampTime(time), earliestBegin(words, ref.index, new Set([ref.index]))) : clampTime(time);
  if (edge === "begin") span.begin = Math.min(t, span.end);
  else span.end = Math.max(t, span.begin);
  return giveWay(words, new Map([[ref.index, span]]));
}

/** Shifts words by `delta`, each lane's untouched neighbours giving way. */
function moveWords(doc: LyricsDoc, confidence: Confidence, refs: WordRef[], delta: Seconds): boolean {
  const lanes = new Map<string, { words: Word[]; moving: Set<number> }>();
  for (const ref of refs) {
    const line = findLine(doc, ref.lineId);
    const word = line ? laneWords(line, ref.lane)[ref.index] : undefined;
    if (!line || !word || word.begin === null || word.end === null) continue;
    const key = `${ref.lineId}/${ref.lane}`;
    const lane = lanes.get(key) ?? { words: laneWords(line, ref.lane), moving: new Set<number>() };
    lane.moving.add(ref.index);
    lanes.set(key, lane);
    delete confidence[refKey(ref)];
  }
  let by = delta;
  for (const { words, moving } of lanes.values()) {
    for (const i of moving) by = Math.max(by, earliestBegin(words, i, moving) - words[i]!.begin!);
  }
  if (by === 0) return false;
  let changed = false;
  for (const { words, moving } of lanes.values()) {
    const moved = new Map([...moving].map((i): [number, Span] => [i, { begin: words[i]!.begin! + by, end: words[i]!.end! + by }]));
    changed = giveWay(words, moved) || changed;
  }
  return changed;
}

/** Pulls a line's confidences out of the map as per-lane arrays aligned with its words. */
function takeConfidence(confidence: Confidence, line: Line): Record<Lane, (number | undefined)[]> {
  const out = { main: [] as (number | undefined)[], bg: [] as (number | undefined)[] };
  for (const lane of LANES) {
    laneWords(line, lane).forEach((_, index) => {
      const key = refKey({ lineId: line.id, lane, index });
      out[lane][index] = confidence[key];
      delete confidence[key];
    });
  }
  return out;
}

function putConfidence(confidence: Confidence, lineId: string, values: Record<Lane, (number | undefined)[]>): void {
  for (const lane of LANES) {
    values[lane].forEach((value, index) => {
      if (value !== undefined) confidence[refKey({ lineId, lane, index })] = value;
    });
  }
}

function applyWordTimes(words: Word[], times: (WordTime | null)[], conf: (number | undefined)[]): void {
  words.forEach((word, i) => {
    const t = times[i] ?? null;
    word.begin = t ? clampTime(t.start) : null;
    word.end = t ? clampTime(Math.max(t.start, t.end)) : null;
    conf[i] = t?.confidence;
  });
}

function retokenize(old: Word[], fresh: Word[], conf: (number | undefined)[]): (number | undefined)[] {
  const map = matchWords(
    old.map((w) => w.text),
    fresh.map((w) => w.text),
  );
  return fresh.map((word, i) => {
    const from = map[i];
    if (from === null || from === undefined) return undefined;
    word.begin = old[from]!.begin;
    word.end = old[from]!.end;
    return conf[from];
  });
}

const shift = (t: Seconds | null, delta: Seconds): Seconds | null => (t === null ? null : clampTime(t + delta));

function tapDown(state: EditorState, time: Seconds): EditorState {
  const tap = state.tap;
  if (!tap || tap.downAt !== null) return state;
  const cur = tap.next;
  const gesture = `tap:${cur ? refKey(cur) : "end"}:${time}`;
  const next = edit(
    state,
    (doc, confidence) => {
      const prev = tap.last && !tap.lastEndFixed ? wordAt(doc, tap.last) : undefined;
      if (prev && prev.begin !== null) prev.end = clampTime(Math.min(Math.max(time, prev.begin), prev.begin + MAX_AUTO_END));
      const word = cur ? wordAt(doc, cur) : undefined;
      if (word && cur) {
        word.begin = clampTime(time);
        word.end = null;
        delete confidence[refKey(cur)];
      }
      return Boolean(prev || word);
    },
    gesture,
  );
  if (!cur) return { ...next, tap: { ...tap, downAt: null, lastEndFixed: true } };
  const order = wordOrder(next.doc);
  const after = order[order.findIndex((r) => sameRef(r, cur)) + 1] ?? null;
  return {
    ...next,
    tap: { next: after, last: cur, downAt: time, lastEndFixed: false },
    selection: only(cur),
  };
}

function tapUp(state: EditorState, time: Seconds): EditorState {
  const tap = state.tap;
  if (!tap || tap.downAt === null) return state;
  const held = time - tap.downAt >= HOLD_THRESHOLD;
  const released = { ...tap, downAt: null, lastEndFixed: held };
  if (!held || !tap.last) return { ...state, tap: released };
  const last = tap.last;
  return { ...edit(state, (doc) => setEdge(wordAt(doc, last)!, "end", time), state.gesture), tap: released };
}

function tapStop(state: EditorState, time: Seconds): EditorState {
  const tap = state.tap;
  if (!tap) return state;
  const after = { ...state, tap: null };
  const last = tap.last;
  if (!last || tap.lastEndFixed) return after;
  return {
    ...edit(
      after,
      (doc) => {
        const word = wordAt(doc, last);
        if (!word || word.begin === null || word.end !== null) return false;
        word.end = clampTime(Math.min(Math.max(time, word.begin), word.begin + MAX_AUTO_END));
      },
      state.gesture,
    ),
    tap: null,
  };
}

function restore(state: EditorState, from: "past" | "future"): EditorState {
  const stack = state[from];
  const snapshot = stack.at(-1);
  if (!snapshot) return state;
  const current = { doc: state.doc, confidence: state.confidence };
  const rest = stack.slice(0, -1);
  return {
    ...state,
    ...snapshot,
    past: from === "past" ? rest : [...state.past, current],
    future: from === "future" ? rest : [...state.future, current],
    gesture: null,
    tap: null,
    selection: validSelection(snapshot.doc, state.selection),
  };
}

export function editorReducer(state: EditorState, action: Action): EditorState {
  switch (action.type) {
    case "load":
      return initEditor(action.doc);
    case "saved":
      return { ...state, savedDoc: state.doc, gesture: null };
    case "select": {
      const { word, keepLines } = action;
      if (!word) return { ...state, gesture: null, selection: { ...state.selection, word: null, words: [] } };
      const inWords = state.selection.words.some((r) => sameRef(r, word));
      const selection = keepLines ? { word, words: inWords ? state.selection.words : [word], lines: state.selection.lines } : only(word);
      return { ...state, gesture: null, selection };
    }
    case "selectLines":
      return {
        ...state,
        selection: { word: state.selection.word, words: state.selection.words.filter((r) => action.lines.includes(r.lineId)), lines: action.lines },
      };
    case "selectWords": {
      const word = action.words.find((r) => sameRef(r, state.selection.word)) ?? action.words[0] ?? null;
      return { ...state, gesture: null, selection: { word, words: action.words, lines: action.lines } };
    }
    case "selectStep": {
      const order = wordOrder(state.doc);
      if (order.length === 0) return state;
      const at = order.findIndex((r) => sameRef(r, state.selection.word));
      const index = at < 0 ? (action.delta > 0 ? 0 : order.length - 1) : at + action.delta;
      const word = order[Math.min(order.length - 1, Math.max(0, index))]!;
      return { ...state, gesture: null, selection: only(word) };
    }
    case "setTime":
      return edit(
        state,
        (doc, confidence) => retimeEdge(doc, confidence, action.ref, action.edge, action.time),
        action.gesture ?? null,
        gestureStart(state, action.gesture),
      );
    case "moveWord": {
      const from = gestureStart(state, action.gesture);
      const word = wordAt(from, action.ref);
      if (!word || word.begin === null) return state;
      return edit(
        state,
        (doc, confidence) => moveWords(doc, confidence, [action.ref], action.begin - word.begin!),
        action.gesture ?? null,
        from,
      );
    }
    case "moveWords":
      return edit(
        state,
        (doc, confidence) => moveWords(doc, confidence, action.refs, action.delta),
        action.gesture ?? null,
        gestureStart(state, action.gesture),
      );
    case "nudge": {
      const ref = state.selection.word;
      if (!ref) return state;
      return edit(
        state,
        (doc, confidence) => {
          const value = wordAt(doc, ref)?.[action.edge];
          if (value === null || value === undefined) return false;
          return retimeEdge(doc, confidence, ref, action.edge, value + action.delta);
        },
        `nudge:${action.edge}:${refKey(ref)}`,
      );
    }
    case "tapStart": {
      const from = action.from ?? wordOrder(state.doc)[0] ?? null;
      return { ...state, gesture: null, tap: { next: from, last: null, downAt: null, lastEndFixed: false } };
    }
    case "tapDown":
      return tapDown(state, action.time);
    case "tapUp":
      return tapUp(state, action.time);
    case "tapStop":
      return tapStop(state, action.time);
    case "fillGaps":
      return edit(state, (doc) => {
        let changed = false;
        for (const line of allLines(doc)) {
          for (const lane of LANES) {
            const words = laneWords(line, lane);
            words.slice(0, -1).forEach((word, i) => {
              const nextBegin = words[i + 1]!.begin;
              if (word.end === null || nextBegin === null) return;
              const gap = nextBegin - word.end;
              if (gap > 0 && gap < action.maxGap) {
                word.end = nextBegin;
                changed = true;
              }
            });
          }
        }
        return changed;
      });
    case "offset":
      return edit(state, (doc) => {
        if (action.delta === 0) return false;
        for (const line of allLines(doc)) {
          if (action.lines && !action.lines.includes(line.id)) continue;
          line.begin = shift(line.begin, action.delta);
          line.end = shift(line.end, action.delta);
          for (const word of [...line.words, ...line.background]) {
            word.begin = shift(word.begin, action.delta);
            word.end = shift(word.end, action.delta);
          }
        }
      }, action.gesture ?? null);
    case "applyAligned":
      return edit(state, (doc, confidence) => {
        let changed = false;
        for (const result of action.result) {
          const line = findLine(doc, result.id);
          if (!line || result.words.length !== line.words.length || result.background.length !== line.background.length) {
            continue;
          }
          const conf = takeConfidence(confidence, line);
          applyWordTimes(line.words, result.words, conf.main);
          applyWordTimes(line.background, result.background, conf.bg);
          putConfidence(confidence, line.id, conf);
          changed = true;
        }
        return changed;
      });
    case "editLine":
      return edit(state, (doc, confidence) => {
        const line = findLine(doc, action.lineId);
        if (!line || lineToText(line) === action.text) return false;
        const parsed = parseLine(action.text);
        const conf = takeConfidence(confidence, line);
        const main = retokenize(line.words, parsed.words, conf.main);
        const bg = retokenize(line.background, parsed.background, conf.bg);
        line.words = parsed.words;
        line.background = parsed.background;
        putConfidence(confidence, line.id, { main, bg });
      });
    case "splitLine":
      return edit(state, (doc, confidence) => {
        const at = locateLine(doc, action.lineId);
        if (!at) return false;
        const lines = doc.sections[at.section]!.lines;
        const line = lines[at.index]!;
        if (action.at <= 0 || action.at >= line.words.length) return false;
        const conf = takeConfidence(confidence, line);
        const splitTime = line.words[action.at]!.begin;
        const movesBg = (w: Word) => splitTime !== null && w.begin !== null && w.begin >= splitTime;
        const bgKeep = line.background.flatMap((w, i) => (movesBg(w) ? [] : [i]));
        const bgMove = line.background.flatMap((w, i) => (movesBg(w) ? [i] : []));
        const tail: Line = {
          id: freshLineId(doc),
          agent: line.agent,
          words: line.words.slice(action.at),
          background: bgMove.map((i) => line.background[i]!),
          begin: null,
          end: null,
        };
        line.words = line.words.slice(0, action.at);
        line.background = bgKeep.map((i) => line.background[i]!);
        line.words.at(-1)!.spaceAfter = line.background.length > 0;
        lines.splice(at.index + 1, 0, tail);
        putConfidence(confidence, line.id, { main: conf.main.slice(0, action.at), bg: bgKeep.map((i) => conf.bg[i]) });
        putConfidence(confidence, tail.id, { main: conf.main.slice(action.at), bg: bgMove.map((i) => conf.bg[i]) });
      });
    case "mergeNext":
      return edit(state, (doc, confidence) => {
        const lines = allLines(doc);
        const index = lines.findIndex((l) => l.id === action.lineId);
        const line = lines[index];
        const next = lines[index + 1];
        if (!line || !next) return false;
        const conf = takeConfidence(confidence, line);
        const nextConf = takeConfidence(confidence, next);
        for (const lane of LANES) {
          const head = laneWords(line, lane);
          const last = head.at(-1);
          if (last && laneWords(next, lane).length > 0) last.spaceAfter = true;
          conf[lane] = [...conf[lane], ...nextConf[lane]];
        }
        line.words = [...line.words, ...next.words];
        line.background = [...line.background, ...next.background];
        line.begin = line.begin ?? next.begin;
        line.end = next.end ?? line.end;
        removeLine(doc, next.id);
        putConfidence(confidence, line.id, conf);
      });
    case "insertLine": {
      const id = freshLineId(state.doc);
      const next = edit(state, (doc) => {
        const at = action.after === null ? null : locateLine(doc, action.after);
        if (doc.sections.length === 0) doc.sections.push({ songPart: null, lines: [] });
        const section = doc.sections[at?.section ?? doc.sections.length - 1]!;
        const neighbour = at ? section.lines[at.index] : section.lines.at(-1);
        const line: Line = { ...parseLine(""), id, agent: neighbour?.agent ?? doc.agents[0]?.id ?? "v1" };
        section.lines.splice(at ? at.index + 1 : section.lines.length, 0, line);
      });
      return { ...next, selection: { word: null, words: [], lines: [id] } };
    }
    case "deleteLine":
      return edit(state, (doc, confidence) => {
        const line = findLine(doc, action.lineId);
        if (!line) return false;
        takeConfidence(confidence, line);
        removeLine(doc, line.id);
      });
    case "toggleSectionBreak":
      return edit(state, (doc) => {
        const at = locateLine(doc, action.lineId);
        if (!at) return false;
        const section = doc.sections[at.section]!;
        if (at.index === 0) {
          const prev = doc.sections[at.section - 1];
          if (!prev) return false;
          prev.lines.push(...section.lines);
          doc.sections.splice(at.section, 1);
        } else {
          const tail = section.lines.splice(at.index);
          doc.sections.splice(at.section + 1, 0, { songPart: null, lines: tail });
        }
      });
    case "setSongPart":
      return edit(state, (doc) => {
        const section = doc.sections[action.section];
        if (!section || section.songPart === action.songPart) return false;
        section.songPart = action.songPart;
      });
    case "setAgent":
      return edit(state, (doc) => {
        if (!doc.agents.some((a) => a.id === action.agent)) doc.agents.push({ id: action.agent, type: "person", name: null });
        for (const line of allLines(doc)) if (action.lineIds.includes(line.id)) line.agent = action.agent;
      });
    case "setLanguage":
      return edit(state, (doc) => {
        if (doc.language === action.language) return false;
        doc.language = action.language;
      });
    case "setSongInfo":
      return edit(state, (doc) => {
        const next = { info: action.info, songwriters: action.songwriters, agents: action.agents };
        if (sameJson({ info: doc.info, songwriters: doc.songwriters, agents: doc.agents }, next)) return false;
        Object.assign(doc, next);
      });
    case "undo":
      return restore(state, "past");
    case "redo":
      return restore(state, "future");
  }
}

function removeLine(doc: LyricsDoc, id: string): void {
  const at = locateLine(doc, id);
  if (!at) return;
  doc.sections[at.section]!.lines.splice(at.index, 1);
  if (doc.sections[at.section]!.lines.length === 0) doc.sections.splice(at.section, 1);
}
