import { memo, useEffect, useRef } from "react";
import type { Line, LyricsDoc, Seconds, Word } from "../lyrics/model";
import { isEmptyLine, lineBegin, lineEnd } from "../lyrics/ops";
import { allLines } from "../editor/doc";
import { usePlayerTime, type Player } from "../player";

type Phase = "past" | "active" | "future";

/** The last line that has started, and whether it is still being sung (with a short tail after its end). */
function position(lines: Line[], t: Seconds): { started: number; active: boolean } {
  let started = -1;
  lines.forEach((line, i) => {
    const begin = lineBegin(line);
    if (begin !== null && begin <= t) started = i;
  });
  const line = lines[started];
  const end = line ? lineEnd(line) : null;
  return { started, active: line !== undefined && (end === null || t <= end + 0.5) };
}

const progress = (word: Word, t: Seconds): number => {
  if (word.begin === null) return 0;
  const end = word.end ?? word.begin + 0.3;
  if (t <= word.begin) return 0;
  if (t >= end || end <= word.begin) return 1;
  return (t - word.begin) / (end - word.begin);
};

function Words({ words, phase, t }: { words: Word[]; phase: Phase; t: Seconds }) {
  return words.map((w, i) => (
    <span key={i} className="k-word" style={{ "--p": phase === "past" ? 1 : phase === "future" ? 0 : progress(w, t) } as React.CSSProperties}>
      {w.text}
      {w.spaceAfter ? " " : ""}
    </span>
  ));
}

const KaraokeLine = memo(function KaraokeLine({ line, phase, t, onSeek }: { line: Line; phase: Phase; t: Seconds; onSeek: (t: Seconds) => void }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (phase === "active") ref.current?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [phase]);
  return (
    <div
      ref={ref}
      className={`k-line k-${phase} ${line.agent !== "v1" ? "k-alt" : ""}`}
      onClick={() => {
        const begin = lineBegin(line);
        if (begin !== null) onSeek(begin);
      }}
    >
      <div className="k-main">
        <Words words={line.words} phase={phase} t={t} />
      </div>
      {line.background.length > 0 && (
        <div className="k-bg">
          <Words words={line.background} phase={phase} t={t} />
        </div>
      )}
    </div>
  );
});

export function Karaoke({ doc, player }: { doc: LyricsDoc; player: Player }) {
  const t = usePlayerTime(player);
  const lines = allLines(doc).filter((l) => !isEmptyLine(l));
  const { started, active } = position(lines, t);
  if (lines.length === 0) return <div className="karaoke empty">The karaoke preview appears here once there are lyrics.</div>;
  return (
    <div className="karaoke">
      <div className="k-pad" />
      {lines.map((line, i) => (
        <KaraokeLine
          key={line.id}
          line={line}
          phase={i === started && active ? "active" : i <= started ? "past" : "future"}
          t={i === started && active ? t : 0}
          onSeek={player.seek}
        />
      ))}
      <div className="k-pad" />
    </div>
  );
}
