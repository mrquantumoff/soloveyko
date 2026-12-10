import { useState } from "react";
import type { Agent, LyricsDoc, SongInfo } from "../lyrics/model";
import { Modal } from "../ui";

interface Props {
  doc: LyricsDoc;
  /** The audio file's name, used to suggest a title and artist for a song that has none. */
  audioName: string | null;
  onSave: (info: SongInfo, songwriters: string[], agents: Agent[]) => void;
  onClose: () => void;
}

const lines = (text: string) =>
  text
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);

/** "Artist - Title.flac" → artist and title, else just the title. */
function guessFromFileName(name: string): Pick<SongInfo, "title" | "artists"> {
  const stem = name.replace(/\.[^.]+$/, "").replace(/^\d+[\s.-]+/, "");
  const [artist, ...rest] = stem.split(" - ");
  return rest.length > 0 ? { title: rest.join(" - ").trim(), artists: [artist!.trim()] } : { title: stem.trim(), artists: [] };
}

export function SongInfoDialog({ doc, audioName, onSave, onClose }: Props) {
  const blank = !doc.info.title && doc.info.artists.length === 0;
  const guess = blank && audioName ? guessFromFileName(audioName) : null;
  const [title, setTitle] = useState(guess?.title ?? doc.info.title);
  const [artists, setArtists] = useState((guess?.artists ?? doc.info.artists).join("\n"));
  const [album, setAlbum] = useState(doc.info.album);
  const [isrc, setIsrc] = useState(doc.info.isrc);
  const [songwriters, setSongwriters] = useState(doc.songwriters.join("\n"));
  const [agents, setAgents] = useState<Agent[]>(doc.agents);
  const setAgent = (id: string, patch: Partial<Agent>) => setAgents((all) => all.map((a) => (a.id === id ? { ...a, ...patch } : a)));

  const save = () => {
    onSave({ title: title.trim(), artists: lines(artists), album: album.trim(), isrc: isrc.trim().toUpperCase() }, lines(songwriters), agents);
    onClose();
  };

  return (
    <Modal
      title="Song info"
      onClose={onClose}
      footer={
        <>
          <span className="spacer" />
          <button onClick={onClose}>Cancel</button>
          <button className="primary" onClick={save}>
            Save
          </button>
        </>
      }
    >
      <div className="song-info">
        {guess && <p className="muted">Title and artist are suggested from the audio file name.</p>}
        <label>
          <span>Title</span>
          <input value={title} onChange={(e) => setTitle(e.target.value)} autoFocus />
        </label>
        <label>
          <span>Artists</span>
          <textarea rows={2} value={artists} onChange={(e) => setArtists(e.target.value)} placeholder="One per line" />
        </label>
        <label>
          <span>Album</span>
          <input value={album} onChange={(e) => setAlbum(e.target.value)} />
        </label>
        <label>
          <span>ISRC</span>
          <input value={isrc} onChange={(e) => setIsrc(e.target.value)} placeholder="e.g. USUM72400001" spellCheck={false} />
        </label>
        <label>
          <span>Songwriters</span>
          <textarea rows={3} value={songwriters} onChange={(e) => setSongwriters(e.target.value)} placeholder="One per line" />
        </label>
        <fieldset>
          <legend>Singers</legend>
          {agents.map((a) => (
            <div key={a.id} className="song-info-agent">
              <code>{a.id}</code>
              <input value={a.name ?? ""} placeholder="Name (optional)" aria-label={`${a.id} name`} onChange={(e) => setAgent(a.id, { name: e.target.value.trim() ? e.target.value : null })} />
              <select value={a.type} onChange={(e) => setAgent(a.id, { type: e.target.value as Agent["type"] })} aria-label={`${a.id} type`}>
                <option value="person">Person</option>
                <option value="group">Group</option>
                <option value="other">Other</option>
              </select>
            </div>
          ))}
        </fieldset>
        <p className="muted">Title, artists, album and ISRC are written as AMLL metadata, which most TTML lyric players read. Songwriters and singers use Apple's own fields.</p>
      </div>
    </Modal>
  );
}
