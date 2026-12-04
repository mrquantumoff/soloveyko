import { EMPTY_INFO, type Agent, type Line, type LyricsDoc, type Section, type Seconds, type SongInfo, type Word } from "./model";
import { docTiming, isEmptyLine, lineBegin, lineEnd } from "./ops";
import { tokenizeWords, wordsToText } from "./plain";

const NS_TTML = "http://www.w3.org/ns/ttml";
const NS_ITUNES = "http://music.apple.com/lyric-ttml-internal";
const NS_TTM = "http://www.w3.org/ns/ttml#metadata";
/** AMLL's namespace URI is this placeholder; players match it literally. */
const NS_AMLL = "http://www.example.com/ns/amll";
const AMLL_KEYS = { title: "musicName", artists: "artists", album: "album", isrc: "isrc" } as const;

const TEXT_NODE = 3;
const CDATA_NODE = 4;
const ELEMENT_NODE = 1;

const round3 = (n: number): number => Math.round(n * 1000) / 1000;

/** Accepts `12.345`, `1:02.345`, `01:02:03.456`, `12.3s`, `1500ms`, `2m`, `1h`. */
export function parseTime(raw: string): Seconds | null {
  const s = raw.trim();
  const unit = /^(\d+(?:\.\d+)?|\.\d+)(ms|s|m|h)$/.exec(s);
  if (unit) {
    const scale = unit[2] === "ms" ? 0.001 : unit[2] === "s" ? 1 : unit[2] === "m" ? 60 : 3600;
    return round3(Number(unit[1]) * scale);
  }
  const clock = /^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$/.exec(s);
  if (clock) return round3(Number(clock[1] ?? 0) * 3600 + Number(clock[2]) * 60 + Number(clock[3]));
  if (/^(\d+(?:\.\d+)?|\.\d+)$/.test(s)) return round3(Number(s));
  return null;
}

const pad2 = (n: number): string => String(n).padStart(2, "0");

/** Apple style: `ss.mmm` under a minute, `m:ss.mmm` under an hour, `h:mm:ss.mmm` above. */
export function formatTime(t: Seconds): string {
  const ms = Math.max(0, Math.round(t * 1000));
  const h = Math.floor(ms / 3_600_000);
  const m = Math.floor(ms / 60_000) % 60;
  const s = Math.floor(ms / 1000) % 60;
  const frac = String(ms % 1000).padStart(3, "0");
  if (h > 0) return `${h}:${pad2(m)}:${pad2(s)}.${frac}`;
  if (m > 0) return `${m}:${pad2(s)}.${frac}`;
  return `${s}.${frac}`;
}

// ---- parsing ----

/** Matches by local name so any namespace prefix works (and happy-dom's missing getAttributeNS is irrelevant). */
function attr(el: Element, local: string): string | null {
  for (const a of Array.from(el.attributes)) {
    if (a.name === local || a.name.endsWith(`:${local}`)) return a.value;
  }
  return null;
}

const childElements = (el: Element, local?: string): Element[] =>
  Array.from(el.children).filter((c) => local === undefined || c.localName === local);

const timeAttr = (el: Element, name: string): Seconds | null => {
  const v = attr(el, name);
  return v === null ? null : parseTime(v);
};

const isTextNode = (n: Node): boolean => n.nodeType === TEXT_NODE || n.nodeType === CDATA_NODE;
const isBlank = (text: string): boolean => text.length > 0 && !/\S/.test(text);

type Group = "main" | "bg";
interface Item {
  group: Group;
  word: Word;
}

function timedWord(span: Element): Word | null {
  const text = span.textContent ?? "";
  if (text === "") return null;
  return { text, begin: timeAttr(span, "begin"), end: timeAttr(span, "end"), spaceAfter: false };
}

/** Walks inline content, setting `spaceAfter` on the previous word wherever whitespace sits between nodes. */
function collectItems(parent: Element, group: Group, items: Item[]): void {
  for (const node of Array.from(parent.childNodes)) {
    if (isTextNode(node)) {
      if (isBlank(node.textContent ?? "")) {
        const prev = items[items.length - 1];
        if (prev) prev.word.spaceAfter = true;
      }
      continue;
    }
    if (node.nodeType !== ELEMENT_NODE) continue;
    const el = node as Element;
    if (el.localName !== "span") continue;
    const role = attr(el, "role");
    if (role === "x-bg") {
      if (childElements(el, "span").length === 0) {
        for (const word of tokenizeWords(el.textContent ?? "")) items.push({ group: "bg", word });
      } else {
        collectItems(el, "bg", items);
      }
    } else if (role === null) {
      const word = timedWord(el);
      if (word) items.push({ group, word });
    }
  }
}

const minBegin = (words: Word[]): Seconds | null => {
  const times = words.flatMap((w) => (w.begin === null ? [] : [w.begin]));
  return times.length > 0 ? Math.min(...times) : null;
};

/** Backing vocals are written before the main words only when they start earlier. */
function bgComesFirst(main: Word[], bg: Word[]): boolean {
  const mainBegin = minBegin(main);
  const bgBegin = minBegin(bg);
  return main.length > 0 && bg.length > 0 && mainBegin !== null && bgBegin !== null && bgBegin < mainBegin;
}

function parseLine(p: Element, fallbackId: string, defaultAgent: string): Line {
  const hasSpans = childElements(p, "span").length > 0;
  const items: Item[] = [];
  if (hasSpans) collectItems(p, "main", items);
  else for (const word of tokenizeWords(p.textContent ?? "")) items.push({ group: "main", word });

  const main = items.filter((i) => i.group === "main").map((i) => i.word);
  const background = items.filter((i) => i.group === "bg").map((i) => i.word);

  // Whitespace only means something between the two groups; trailing whitespace is noise.
  const fileFirst = items[0]?.group === "bg" ? background : main;
  const gap = fileFirst[fileFirst.length - 1]?.spaceAfter ?? false;
  const [first, second] = bgComesFirst(main, background) ? [background, main] : [main, background];
  if (second.length > 0) second[second.length - 1]!.spaceAfter = false;
  if (first.length > 0) first[first.length - 1]!.spaceAfter = second.length > 0 && gap;

  const words = [...main, ...background];
  const fullyTimed = words.length > 0 && words.every((w) => w.begin !== null && w.end !== null);
  return {
    id: attr(p, "key") ?? fallbackId,
    agent: attr(p, "agent") ?? defaultAgent,
    words: main,
    background,
    begin: fullyTimed ? null : timeAttr(p, "begin"),
    end: fullyTimed ? null : timeAttr(p, "end"),
  };
}

function parseMetadata(metadata: Element | undefined): Pick<LyricsDoc, "agents" | "songwriters" | "info" | "extraMetadata"> {
  const agents: Agent[] = [];
  const songwriters: string[] = [];
  const info: SongInfo = { ...EMPTY_INFO, artists: [] };
  const serializer = new XMLSerializer();
  let extraMetadata = "";
  for (const child of metadata ? childElements(metadata) : []) {
    if (child.localName === "agent") {
      const id = attr(child, "id");
      if (id === null) continue;
      const type = attr(child, "type");
      const name = childElements(child, "name")[0]?.textContent?.trim() || null;
      agents.push({ id, type: type === "person" || type === "group" ? type : "other", name });
    } else if (child.localName === "title") {
      info.title ||= child.textContent?.trim() ?? "";
    } else if (child.localName === "meta" && child.namespaceURI === NS_AMLL) {
      const value = attr(child, "value")?.trim() ?? "";
      const key = attr(child, "key");
      if (!value) continue;
      if (key === AMLL_KEYS.artists) info.artists.push(value);
      else if (key === AMLL_KEYS.title) info.title ||= value;
      else if (key === AMLL_KEYS.album) info.album ||= value;
      else if (key === AMLL_KEYS.isrc) info.isrc ||= value;
      else extraMetadata += serializer.serializeToString(child);
    } else if (child.localName === "iTunesMetadata") {
      const clone = child.cloneNode(true) as Element;
      for (const sw of childElements(child, "songwriters")) {
        for (const w of childElements(sw, "songwriter")) {
          const name = w.textContent?.trim();
          if (name) songwriters.push(name);
        }
      }
      for (const sw of childElements(clone, "songwriters")) clone.removeChild(sw);
      if (clone.children.length > 0) extraMetadata += serializer.serializeToString(clone);
    } else {
      extraMetadata += serializer.serializeToString(child);
    }
  }
  return { agents, songwriters, info, extraMetadata };
}

function parseSections(body: Element, defaultAgent: string): Section[] {
  const sections: Section[] = [];
  let count = 0;
  const lineFrom = (p: Element): Line => parseLine(p, `L${++count}`, defaultAgent);
  let loose: Section | null = null;
  for (const child of childElements(body)) {
    if (child.localName === "div") {
      loose = null;
      const lines = childElements(child, "p").map(lineFrom);
      if (lines.length > 0) sections.push({ songPart: attr(child, "songPart") ?? attr(child, "song-part"), lines });
    } else if (child.localName === "p") {
      if (!loose) {
        loose = { songPart: null, lines: [] };
        sections.push(loose);
      }
      loose.lines.push(lineFrom(child));
    }
  }
  return sections;
}

export function parseTtml(xml: string): LyricsDoc {
  let dom: Document;
  try {
    dom = new DOMParser().parseFromString(xml, "application/xml");
  } catch (e) {
    throw new Error(`Invalid TTML: ${e instanceof Error ? e.message : String(e)}`);
  }
  const root = dom.documentElement;
  if (!root || root.localName !== "tt" || dom.getElementsByTagName("parsererror").length > 0) {
    throw new Error("Invalid TTML: not a well-formed <tt> document");
  }
  const head = childElements(root, "head")[0];
  const meta = parseMetadata(head ? childElements(head, "metadata")[0] : undefined);
  const body = childElements(root, "body")[0];
  const sections = body ? parseSections(body, meta.agents[0]?.id ?? "v1") : [];

  for (const line of sections.flatMap((s) => s.lines)) {
    if (!meta.agents.some((a) => a.id === line.agent)) {
      meta.agents.push({ id: line.agent, type: "person", name: null });
    }
  }
  const doc: LyricsDoc = {
    language: attr(root, "lang") ?? "",
    timing: "None",
    ...meta,
    sections,
  };
  doc.timing = docTiming(doc);
  return doc;
}

// ---- serializing ----

const escapeText = (s: string): string => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const escapeAttr = (s: string): string => escapeText(s).replace(/"/g, "&quot;");

const attrs = (pairs: [string, string | null][]): string =>
  pairs.flatMap(([k, v]) => (v === null ? [] : [` ${k}="${escapeAttr(v)}"`])).join("");

const timeOrNull = (t: Seconds | null): string | null => (t === null ? null : formatTime(t));

function spanXml(word: Word): string {
  return `<span${attrs([["begin", timeOrNull(word.begin)], ["end", timeOrNull(word.end)]])}>${escapeText(word.text)}</span>`;
}

/** Whitespace between spans is meaningful, so it is emitted exactly where `spaceAfter` says. */
function groupXml(words: Word[], timed: boolean): string {
  if (!timed) return escapeText(wordsToText(words));
  return words.map((w, i) => spanXml(w) + (w.spaceAfter && i < words.length - 1 ? " " : "")).join("");
}

function lineXml(line: Line, key: string): string {
  const timed = [...line.words, ...line.background].some((w) => w.begin !== null || w.end !== null);
  const bgFirst = bgComesFirst(line.words, line.background);
  const main = groupXml(line.words, timed);
  const bg = line.background.length > 0 ? `<span ttm:role="x-bg">${groupXml(line.background, timed)}</span>` : "";
  const [first, second] = bgFirst ? [bg, main] : [main, bg];
  const firstWords = bgFirst ? line.background : line.words;
  const gap = firstWords[firstWords.length - 1]?.spaceAfter && first && second ? " " : "";
  const open = attrs([
    ["begin", timeOrNull(lineBegin(line))],
    ["end", timeOrNull(lineEnd(line))],
    ["itunes:key", key],
    ["ttm:agent", line.agent],
  ]);
  return `<p${open}>${first}${gap}${second}</p>`;
}

function extent(lines: Line[]): { begin: Seconds | null; end: Seconds | null } {
  const begins = lines.flatMap((l) => (lineBegin(l) === null ? [] : [lineBegin(l)!]));
  const ends = lines.flatMap((l) => (lineEnd(l) === null ? [] : [lineEnd(l)!]));
  return {
    begin: begins.length > 0 ? Math.min(...begins) : null,
    end: ends.length > 0 ? Math.max(...ends) : null,
  };
}

function agentXml(agent: Agent): string {
  const open = `<ttm:agent type="${agent.type}" xml:id="${escapeAttr(agent.id)}"`;
  return agent.name === null ? `${open}/>` : `${open}><ttm:name type="full">${escapeText(agent.name)}</ttm:name></ttm:agent>`;
}

function infoXml({ title, artists, album, isrc }: SongInfo): string {
  const meta = (key: string, value: string) => (value.trim() ? `<amll:meta key="${key}" value="${escapeAttr(value.trim())}"/>` : "");
  return (
    (title.trim() ? `<ttm:title>${escapeText(title.trim())}</ttm:title>` : "") +
    meta(AMLL_KEYS.title, title) +
    artists.map((a) => meta(AMLL_KEYS.artists, a)).join("") +
    meta(AMLL_KEYS.album, album) +
    meta(AMLL_KEYS.isrc, isrc)
  );
}

const hasInfo = (info: SongInfo) => [info.title, info.album, info.isrc, ...info.artists].some((v) => v.trim() !== "");

function extraXml(doc: LyricsDoc): string {
  const names = doc.songwriters.filter((s) => s.trim() !== "");
  if (names.length === 0) return doc.extraMetadata;
  const songwriters = `<songwriters>${names.map((n) => `<songwriter>${escapeText(n)}</songwriter>`).join("")}</songwriters>`;
  const open = /<iTunesMetadata\b[^>]*[^/]>/.exec(doc.extraMetadata);
  if (!open) return `${doc.extraMetadata}<iTunesMetadata xmlns="${NS_ITUNES}">${songwriters}</iTunesMetadata>`;
  const at = open.index + open[0].length;
  return doc.extraMetadata.slice(0, at) + songwriters + doc.extraMetadata.slice(at);
}

/** Compact single-line output like Apple's files. Never indents inside `<p>`. */
export function serializeTtml(doc: LyricsDoc): string {
  const sections = doc.sections
    .map((s) => ({ ...s, lines: s.lines.filter((l) => !isEmptyLine(l)) }))
    .filter((s) => s.lines.length > 0);
  const lines = sections.flatMap((s) => s.lines);

  const agents = [...doc.agents];
  for (const line of lines) {
    if (!agents.some((a) => a.id === line.agent)) agents.push({ id: line.agent, type: "person", name: null });
  }

  let n = 0;
  const divs = sections
    .map((s) => {
      const { begin, end } = extent(s.lines);
      const open = attrs([
        ["begin", timeOrNull(begin)],
        ["end", timeOrNull(end)],
        ["itunes:songPart", s.songPart],
      ]);
      return `<div${open}>${s.lines.map((l) => lineXml(l, `L${++n}`)).join("")}</div>`;
    })
    .join("");

  const dur = timeOrNull(extent(lines).end);
  const root = attrs([
    ["xmlns", NS_TTML],
    ["xmlns:itunes", NS_ITUNES],
    ["xmlns:ttm", NS_TTM],
    ["xmlns:amll", hasInfo(doc.info) ? NS_AMLL : null],
    ["itunes:timing", docTiming(doc)],
    ["xml:lang", doc.language === "" ? null : doc.language],
  ]);
  return (
    `<tt${root}><head><metadata>${infoXml(doc.info)}${agents.map(agentXml).join("")}${extraXml(doc)}</metadata></head>` +
    `<body${attrs([["dur", dur]])}>${divs}</body></tt>`
  );
}
