import { memo, useEffect, useRef } from "react";
import type { Line, LyricsDoc, Seconds, Word } from "../lyrics/model";
import { isEmptyLine, lineBegin, lineEnd } from "../lyrics/ops";
import { allLines } from "../editor/doc";
import { usePlayerTime, type Player } from "../player";

type Phase = "past" | "active" | "future";

/** How long a line stays lit after its last word ends. */
const TAIL = 0.5;

/** Lines overlap when one singer starts before another finishes, so each line is judged on its own span. */
function phaseOf(line: Line, t: Seconds): Phase {
  const begin = lineBegin(line);
  if (begin === null || t < begin) return "future";
  const end = lineEnd(line);
  return end === null || t <= end + TAIL ? "active" : "past";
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
  if (lines.length === 0) return <div className="karaoke empty">The karaoke preview appears here once there are lyrics.</div>;
  return (
    <div className="karaoke">
      <div className="k-pad" />
      {lines.map((line) => {
        const phase = phaseOf(line, t);
        return <KaraokeLine key={line.id} line={line} phase={phase} t={phase === "active" ? t : 0} onSeek={player.seek} />;
      })}
      <div className="k-pad" />
    </div>
  );
}
