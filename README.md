<img src="crates/app/icons/128x128@2x.png" width="96" alt="">

# Soloveyko

A desktop app that turns plain lyrics into word-synced Apple Music TTML. The alignment models download once and then run locally on your GPU or CPU. It is a native app, written in Rust with [GPUI](https://www.gpui.rs) and GPUI Kit.

1. Open the song's audio, or paste a Spotify or YouTube link (see [Songs from links](#songs-from-links)).
2. Paste or import the lyrics, or let the app write them from the song (see [Lyrics from the song](#lyrics-from-the-song)). It reads plain text, LRC or TTML. `[Chorus]` headers name sections and `(parentheses)` mark backing vocals, in LRC too. Punctuation standing on its own, like the dash in `one — two`, joins the word next to it in any language.
3. Press **Sync**. The app strips the beat with UVR MDX-Net, listens with [Solovey](https://huggingface.co/qqqnnnttt/Solovey), a model trained on songs, and force-aligns every word.
   Lyrics that are already line-synced (LRC, or TTML with line times) sync more accurately, see [Line-synced lyrics](#line-synced-lyrics).
4. Fix what needs fixing on the waveform timeline (see [Editing](#editing)).
5. Save or export the TTML.

## Install

On Arch Linux and distributions based on it, Soloveyko is in the `[qdrnt]` repository that [qdrnt](https://github.com/mrquantumoff/qdrnt-linux) sets up. With the repository enabled, install one of these packages:

- `soloveyko-gpu` runs on any GPU with Vulkan.
- `soloveyko-cuda` runs on NVIDIA GPUs with CUDA, about twice as fast, and needs the large `cuda` package.
- `soloveyko-cpu` uses only the processor.

```sh
sudo pacman -Syu soloveyko-gpu
```

Installers for Windows and other Linux distributions are on the [releases page](https://github.com/mrquantumoff/soloveyko/releases).

## Editing

Words that may start somewhere else are flagged on the timeline. Point at a word in the lyrics list to see how sure the model is of its place, in percent.

- **Words.** Drag a word to move it. A drag starts once the pointer moves a few pixels, so clicking a word never retimes it. Drag a word's end, or just past the end of a narrow word, to stretch it. `[` and `]` select the previous and next word.
- **Selections.** Drag across empty timeline to box-select words. Shift or Ctrl adds to the selection, and Ctrl-click toggles one word. Drag any selected word to move them all.
- **Lines.** A bar above each line spans its first word's start to its last word's end. Drag it to move the line, or Ctrl/Shift-click bars to select several lines and drag them together. Alt-drag a word to move its whole line. Lines can also be tap-synced or re-aligned on their own.
- **Neighbours give way.** A word you drag, stretch or nudge keeps the time you give it. A word it runs into shrinks, then gets pushed along, and comes back if you drag away again within the same drag. Words never overlap or pass each other.
- **Snapping.** Words snap to their neighbours and the playhead, not to where the drag started. Hold Shift to turn snapping off.
- **Overlaps.** Lines that overlap, such as a second singer starting before the first finishes, split their rows in two and light up together in the preview.
- **Playback.** Click the ruler or empty timeline to seek. Clicking empty timeline also clears the selection, unless you hold Shift or Ctrl. For fast passages, pick a slower speed or a lower volume next to the clock. **Spectrogram** swaps the waveform for a spectrogram, which shows where each syllable starts.
- **Vocals only.** **Vocals** above the waveform plays and draws only the voices, from where the song was. The app separates them with the chosen separator the first time, or uses your own acapella. **Adlibs** does the same for an adlib track you added.
- **Layout.** Drag the borders between panels to resize them. In the timeline, the line under the waveform sizes the main lane, the line under the main lane sizes the gap, and the line above the adlib lane sizes that lane. Double-click a border or line to reset it.
- **Song info** sets the title, artists, album, ISRC, songwriters and singer names written into the TTML.

### Keyboard

Everything works from the keyboard, and Tab reaches every control.

- Space plays or pauses. The arrow keys nudge the selected word.
- On the ruler, the arrow keys, Page Up/Down, Home and End move the playhead.
- On a panel border or lane line, the arrow keys resize it.
- Enter on a line in the preview jumps to it. Escape closes the Models panel.

## Line-synced lyrics

When the lyrics come with a time for each line, Sync keeps each line's first word near its time. This helps where the song repeats itself or has vocals the lyrics leave out. It works in the app, in **Batch…**, from the command line and over MCP, with nothing to turn on.

The times don't have to match your audio exactly. The app first aligns the song without them, works out how early or late they are as a whole, and corrects for it, so lyrics timed for an upload with a longer intro still help. A time that clearly contradicts the voice is outvoted. If too few lines agree on one shift, the times are ignored.

We gave the aligner every other line's time and scored the lines in between, whose times it never saw. Omnilingual 1B with MDX separation, after taking off each song's median offset:

| Songs | Lines scored | Within 300 ms, without → with line times | Within 1 s, without → with |
|---|---|---|---|
| 18 rap songs (LRCLIB times) | 483 | 85.1% → 85.5% | 97.5% → 98.6% |
| 40 songs picked at random from a library, one per artist | 884 | 89.8% → 91.1% | 94.7% → 96.6% |

## Lyrics from the song

Models that turn sound into text can write a song's lyrics, or look for mistakes in the ones you have. They are optional and listed as **Transcribers** in the Models panel. The first one you download brings the program that runs it, [llama.cpp](https://github.com/ggml-org/llama.cpp) (about 30 MB). Like everything else, they run on your computer.

**Write lyrics…** writes and syncs the whole song, broken into lines where the singer pauses. It is a draft to correct. On 24 songs with known lyrics, from separated vocals:

| Model | Words wrong | Characters wrong | English | French | German | Spanish |
|---|---|---|---|---|---|---|
| Cohere Transcribe 2.0 | 17.8% | 8.5% | 20.1% | 27.1% | 6.9% | 16.1% |
| Qwen3-ASR 1.7B | 21.1% | 10.8% | 19.8% | 28.1% | 14.4% | 21.4% |

Mumbled rap is much harder: on English rap songs Cohere Transcribe got 42% of words wrong and Qwen3-ASR 51%. Lines break in more places than in the known lyrics, but 95% of the known line ends are found. If you don't choose a language, the model works it out.

**Check lyrics** suggests corrections: a word that is sung differently, a line that is missing, a line nobody sings. Each suggestion has to fit the voice clearly better than what is there, judged by the aligner. You accept or dismiss each one, or all of them, and re-align the lines that gained words. On the command line, `check --apply` also times those lines, and leaves the rest of a text or LRC file as it was. To measure this, we planted a mistake in about every fourth line of the same 24 songs:

| Mistake | Found by Cohere Transcribe | Put right | Found by both models | Put right |
|---|---|---|---|---|
| Wrong word | 98% | 60% | 80% | 62% |
| One wrong letter | 91% | 70% | 96% | 78% |
| Extra word | 94% | 69% | 78% | 66% |
| Missing word | 59% | 46% | 69% | 59% |
| Missing line | 80% | 52% | 78% | 52% |
| Needless suggestions on 727 good lines | 99 | | 67 | |

## Asking several models

Tick **Also ask** on other models in the Models panel to run the same song through them too.

**Aligners.** The obvious way to combine two answers is to meet in the middle, and we measured that first. It doesn't help. When two aligners differ, one is usually right and the other far off, so the middle is wrong as well. The mean of 1B and Music Lyrics put no more words within 100 ms than 1B alone. A vote does help, so three or more aligners settle on the median time, and two on the one that is surer of itself. On the 24 songs of JamendoLyrics, with MDX separation:

| Aligners | Starts within 50 ms | Within 100 ms | Within 1 s | Ends within 100 ms | Mean error | Words over 0.3 s off that are flagged |
|---|---|---|---|---|---|---|
| Omnilingual 1B | 68.8% | 88.6% | 96.8% | 79.0% | 266 ms | 214 of 240 |
| Music Lyrics | 65.7% | 88.7% | 99.2% | 80.8% | 83 ms | 90 of 102 |
| Music Lyrics and 1B | 65.9% | 88.9% | 99.3% | 80.9% | 78 ms | 65 of 87 |

In version 0.10.0, three aligners timed words better than any one of them: with [Sylla 600M](https://huggingface.co/radiant-lyrics/sylla-600m-v1) as the third, 89.0% of starts were within 100 ms, against 86.8% for the best one alone. We haven't scored three since. Sylla isn't in the list, so add it with its link. Two hardly time words better than Music Lyrics alone. Words that two of them put more than 0.3 s apart are flagged on the timeline, though since version 0.11.0 one aligner marks its own misplaced words just as well. Each aligner adds a few seconds per song. They run one after another, so they need no more memory than the largest.

**Transcribers.** With two or more, **Check lyrics** only suggests what at least two of them heard. That gives a third fewer needless suggestions, as the table above shows. It finds slightly fewer of the mistakes (137 of 174 against 145) and puts slightly more of them right (108 against 101). Writing lyrics uses one model, since putting two transcripts together made no fewer mistakes than the better one.

## Who sings what

When two artists share a song, **Label singers** marks who sings each line. It goes by the sound of the voices, once the lyrics are synced. Whoever sings first is `v1` and the other is `v2`, which the preview shows on the right, as Apple Music does. The button beside it swaps the two. Both are at the top of the lyrics list. To correct a line or a whole section, pick its singer in the lyrics list. Names go under **Song info…**.

It needs [ReDimNet-M](https://github.com/IDRnD/ReDimNet), a 20 MB model listed under **Telling singers apart** in the Models panel, and either a vocal separator or your own acapella. A song takes a few seconds on the CPU once its vocals are separated.

On 60 songs by two artists:

| Lines | Right |
|---|---|
| All 3,750 | 92% |
| Under 1 second | 77% |
| 1 to 2.5 seconds | 93% |
| Longer | 94% |

These figures are estimates. Nobody marked the lines by hand. The right answers came from other voice models that also knew songs by each artist alone, a method that is right for 96% of the lines of such songs. In 49 of the 60 songs at least 90% of the lines were right, but in the worst one only 58% were, so look the result over. `tools/eval/score_singers.py` counts them.

Use it only on songs with two singers. It can't tell that a song has just one, and splits that as well. Songs with three or more singers weren't tested. Lines marked as sung by a group stay as they are.

## Your own stems

If you have the song's voices on their own, add them under **Stems…**. Both are optional.

- **Vocals**, the acapella, is used instead of separating the vocals from the song, so no separator model is needed.
- **Adlibs**, a track of only the adlibs, is where the `(parentheses)` in the lyrics are timed.

Both files must start when the song does. The app shows a notice when their length differs from the song's by more than a second.

## Batch sync

**Batch…** syncs many songs in one go. Add an audio folder and a lyrics folder, pick several files, or drop files and folders on the window. The app pairs files by name and ignores video ids, "(Official Video)" tags, track numbers, accents and case. Pairs found by similar names get a **?**, and you can change any pair. Songs sync one after another with the models picked in the Models panel. Each TTML goes next to its audio file or into a folder you choose. Existing TTML files are skipped unless you tick **Overwrite**. Acapellas and adlib tracks named after their song, such as `Song (Acapella).wav` and `Song (Adlibs).wav`, are used as its stems. You can stop the queue at any time, and **Open** loads a finished song into the editor.

Dropping one audio or lyrics file on the window opens it in the editor.

## Songs from links

**Open link…** downloads a song instead of opening a file. It takes a Spotify track link or any link [yt-dlp](https://github.com/yt-dlp/yt-dlp) can download. Type an artist and title instead to search YouTube and pick a result. You need yt-dlp installed; ffmpeg isn't needed.

Spotify doesn't let apps download its audio. For a Spotify link, the app reads the track's title, artists and length from Spotify, then picks a YouTube upload of the same length (within 3 seconds) that isn't a live, remix or other version. Among those it prefers YouTube's "Topic" uploads of the album audio, then the artist's own channel, then the closest length. YouTube search rarely returns Topic uploads, so the pick is often a lyric video or the artist's audio upload. The TTML is timed against that upload, so a different edit, such as a music video with an intro, would be wrong for the released song. The app shows which upload it picked. If nothing matches, it says so, and you can paste the right YouTube link instead. The title and artists fill in the song info when it's empty.

Downloads go to a temporary folder. The app deletes a download, with its playback copy and spectrogram, when you open other audio. It deletes the rest when its window closes. Downloads a crashed window left behind are deleted at the next start; windows open side by side never delete each other's.

In **Batch…**, **Add links…** takes one link per line. Each song is paired with lyrics by its artist and title, then downloaded when its turn comes and deleted as soon as it's synced. TTML for these songs needs a folder to go in. **Open** on a finished song downloads the same upload again. Links to playlists, albums or channels aren't accepted.

Set `SOLOVEYKO_YTDLP` to use a yt-dlp other than the one on your `PATH`.

## CLI and AI agents

The desktop app (`soloveyko`) and the standalone headless binary (`soloveyko-cli`) both include a CLI and an [MCP](https://modelcontextprotocol.io) server. Scripts and AI agents can use them to batch-sync songs, inspect and edit TTML, and re-align problem lines without the GUI.

```sh
soloveyko system --json                                 # hardware info and recommended models
soloveyko models list --json                            # installed models and fit
soloveyko models download --recommended                 # download default aligner + separator
soloveyko models add facebook/wav2vec2-base-960h        # add and download a model that isn't in the list
soloveyko models update                                 # bring downloaded models up to date
soloveyko match ~/Music/album --json                    # preview audio/lyrics pairings and guesses
soloveyko batch ~/Music/album --jsonl                   # batch-sync folders (streams NDJSON events)
soloveyko sync song.mp3 --lyrics song.txt --transcript  # sync one file and print what the model heard
soloveyko sync song.mp3 --lyrics song.txt --vocals acapella.wav --adlibs adlibs.wav  # with your own stems
soloveyko sync song.mp3 --lyrics song.txt --aligner music-lyrics,omni-1b  # ask two aligners
soloveyko write song.mp3 --lang es                      # write the lyrics from the song
soloveyko check song.mp3 --lyrics song.txt              # suggest corrections (--apply makes them)
soloveyko singers song.mp3 song.ttml                    # mark which of two singers sings each line
soloveyko inspect song.ttml --words --json              # word timings, metadata, and overlap checks
soloveyko realign song.mp3 song.ttml --lines L3,L4      # re-align specific lines in place
soloveyko edit song.ttml --title "Track" --offset -0.1  # edit metadata, timings, or apply JSON patches
soloveyko convert song.ttml --to enhanced-lrc           # convert between plain, LRC, enhanced LRC, TTML, JSON
soloveyko transcribe song.mp3 --json                    # greedy CTC transcript of separated vocals
soloveyko open song.mp3 song.ttml                       # open synced files in the desktop editor
```

`batch` also takes `--pair AUDIO=LYRICS`, `--out-dir`, `--overwrite`, `--skip-guessed`, `--dry-run` and `--manifest file.json`. A manifest is an array of `{ audio, lyrics, vocals, adlibs, output, language, info, songwriters }`, or an object with `pairs`, `outDir`, `overwrite`, `skipGuessed`, `failFast`, `dryRun`, `alignerId` and `separatorId`.

### MCP server

`soloveyko mcp` (or `soloveyko-cli mcp`) runs the server over stdio. It offers these tools: `system_info`, `list_models`, `add_model`, `download_model`, `update_models`, `delete_model`, `match_batch`, `sync_song`, `batch_sync`, `write_lyrics`, `check_lyrics`, `label_singers`, `inspect_lyrics`, `realign_lines`, `edit_lyrics`, `transcribe_audio` and `convert_lyrics`. It also offers the resources `soloveyko://system`, `soloveyko://models` and `soloveyko://cache`, plus workflow prompts. Agents can pass `vocals` and `adlibs` files to `sync_song`, `realign_lines` and the pairs of `batch_sync`, and `vocals` to `transcribe_audio`. The server keeps models loaded between calls. It also keeps the last song's acoustic emissions, so follow-up `transcribe_audio` and `realign_lines` calls skip the neural network.

In the desktop app, **Settings** adds the server to Claude Code, Claude Desktop and Codex. Turn on auto-enable to add it to every detected client and keep its path current at each start. The same works from the terminal:

```sh
soloveyko mcp status                  # inspect Claude Code, Claude Desktop and Codex configs
soloveyko mcp install                 # enable in all detected clients (or pass --all / client IDs)
soloveyko mcp uninstall claude-code   # remove from specific clients (or --all)
```

For other MCP clients, add the server to their config:

```json
{
  "mcpServers": {
    "soloveyko": {
      "command": "soloveyko",
      "args": ["mcp"]
    }
  }
}
```

## Models

The Models panel detects your GPU and VRAM, recommends a setup, and labels every model by how it runs on your machine: recommended, good, slow, or too big.

| Model | Download | Peak VRAM | CPU RAM | Notes |
|---|---|---|---|---|
| [Solovey 1.1](https://huggingface.co/qqqnnnttt/Solovey) | 2.5 GB | 3.9 GB | 4.4 GB | **Default** wherever it fits. Music Lyrics fine-tuned on rap. Tells adlibs from the lead. Loses its place least on JamendoLyrics and transcribes best in our tests |
| [Solovey 1.0](https://huggingface.co/qqqnnnttt/Solovey/tree/v1.0) | 2.3 GB | 3.5 GB | 4.0 GB | The first Solovey, for those who prefer it. Times words about as well and gets more letters wrong |
| Omnilingual 300M | 1.3 GB | 2.5 GB | 3.1 GB | **Default** on small GPUs and slow CPUs |
| Omnilingual 1B | 2.0 GB | 3.5 GB | 6.9 GB | The one to choose for scripts Solovey doesn't know |
| Omnilingual 3B | 6.2 GB | 7.6 GB | 17 GB | Same word timing as 1B, slower |
| Omnilingual 7B | 13.1 GB | 14.5 GB | 35 GB | No accuracy gain in our tests |
| Music Lyrics (w2v-BERT) | 2.3 GB | 3.5 GB | 4.0 GB | Trained on songs. On JamendoLyrics it loses its place less than Omnilingual and hears the words better |
| UVR MDX-Net Voc FT | 67 MB | 2.6 GB | 2.5 GB | **Default** vocal separation before alignment |
| UVR MDX-Net Kim Vocal 2 | 67 MB | 2.6 GB | 2.5 GB | Same network as Voc FT, trained separately; same timing in our tests |
| BS-RoFormer (viperx 1297) | 645 MB | 11 GB | 8.9 GB | Much cleaner vocals (character error rate 51.6% vs 60.0%), same line timing, about 7× slower |
| Mel-Band RoFormer (Kim) | 464 MB | 5.0 GB | 4.7 GB | Leaves fewer words misplaced than Voc FT; less than half the time and memory of BS-RoFormer, about 3× slower than Voc FT |
| Cohere Transcribe 2.0 | 2.3 GB | 2.7 GB | 2.7 GB | **Recommended** for writing and checking lyrics. Knows 14 languages |
| Qwen3-ASR 1.7B | 2.5 GB | 3.2 GB | 3.6 GB | Writes 30 languages, Turkish and Russian among them, and a rough Ukrainian |
| ReDimNet-M | 20 MB | none | 0.2 GB | Tells two singers apart. Always runs on the CPU |

Until the default aligner is downloaded, one that you already have is used, and an aligner you chose stays chosen. When lyrics are in a script the aligner doesn't know, it reads them spelled in letters it does know, and the app says so.

On dedicated GPUs, 2 GB is kept free for the desktop. A model that doesn't fit runs on the CPU, and the app shows a notice if a GPU run fails and falls back.

### Updates to models

Installed models update by themselves. Ten seconds after it starts, and once a day while it runs, the app looks for newer versions and downloads them in the background. The old version keeps working until the new one is complete and its checksums match, and it is never replaced while a song syncs. Only files that changed are downloaded. An update that would leave less than 1 GB free is skipped, and so is a model whose folder is a link to somewhere else. Songs you synced before keep their times.

- **Solovey** follows [its page](https://huggingface.co/qqqnnnttt/Solovey), so improved versions arrive without a new version of the app. A Solovey from before version 0.12.0 becomes 1.1 this way, and a 1.1 from 0.12.0 gets its output for adlibs. **Solovey 1.0** is a model of its own in the list and never changes.
- **Models you added** from Hugging Face or ModelScope follow the page they came from. To stay at one version, add the model with a link to a commit (`https://huggingface.co/owner/name/tree/<commit>`).
- **The other models** stay at the version tested with the app and change only when the app does.

Untick **Update models automatically** in the Models panel to decide yourself: **Check for updates** then finds new versions, and each model's card has a button to get its own. `soloveyko models update` and the `update_models` MCP tool do the same without the app; `--check` only lists what is new. `SOLOVEYKO_NO_MODEL_UPDATES=1` keeps the app from looking by itself.

### Adding your own models

**Add a model…** in the Models panel, `soloveyko models add` and the `add_model` MCP tool all take:

- a Hugging Face model, as `owner/name` or a link to it, one of its folders or one of its files
- a ModelScope link
- a direct https link to an `.onnx` file
- a file or folder on this computer, which is copied

The app reads the model's headers, works out what it does and how to run it, and says why if it can't. Nothing big is downloaded before that. Added models work everywhere the built-in ones do, and removing one also takes it off the list. The memory figures shown for them are estimates.

| Task | What runs |
|---|---|
| Aligner | CTC speech models that write single characters and give a frame every 20 ms. As Hugging Face checkpoints: wav2vec 2.0 (with XLS-R and MMS), HuBERT and w2v-BERT, with `.safetensors` weights. If one marks letters late, `"ctc_frames_late"` in its `config.json` says by how many frames. A w2v-BERT model can also write the backing vocals apart, with a second copy of its last layers and `lm_head` in `adlibs.safetensors`, whose weights are named like the originals after `adlibs.` As ONNX: any network that takes 16 kHz audio or w2v-BERT features. |
| Vocal separator | ONNX exports of BS-RoFormer and Mel-Band RoFormer that take a spectrum or a waveform, and MDX-Net models that Ultimate Vocal Remover knows. |
| Transcriber | GGUF models with an audio part (a file named `mmproj`) that llama.cpp runs, such as Qwen3-ASR, Voxtral, Ultravox and Gemma. |

Models that write word pieces, such as Whisper and Parakeet, can't be aligners, since they don't say when each letter is sung. Neither can phoneme models. In our tests, Gemma 4 E4B got 40% of words wrong and Voxtral Mini 3B 68%, so neither is in the list. If a Hugging Face model only has PyTorch weights, the app uses the `.safetensors` copy that Hugging Face's converter proposed to its owner, if there is one. Set `HF_TOKEN` to use private models and ones that ask you to accept their terms.

### How the recommendation was chosen

We tested on 18 hard-to-understand rap songs: Nettspend, Yeat, Playboi Carti, Mavi (Turkish) and CLONNEX (Ukrainian). Line starts were scored against LRCLIB timestamps, all with MDX separation:

| Model | Lines within 300 ms | Lines within 1 s | Time per song (RTX 5080, CUDA) |
|---|---|---|---|
| 300M | 59.7% | 96.2% | ~2 s |
| 1B | 59.8% | 97.2% | ~3 s |
| 3B | 60.6% | 97.6% | ~4 s |
| 7B | 55.9% | 94.9% | slow on 16 GB |
| Music Lyrics | 61.3% | 96.9% | ~3 s |

1B and 3B put 88% of words within 50 ms of each other. 1B is twice as fast and transcribes sung vocals better (59.9% CER against 72.5%). These figures, and those of the table above, are from before version 0.11.0.

Hand-timed words are a finer test. We scored 24 songs of [JamendoLyrics](https://github.com/f90/jamendolyrics) (English, French, German and Spanish, 5,797 words) by how far each word's start is from the time a person gave it:

| Model | Vocal separation | Starts within 50 ms | Within 100 ms | Within 1 s | Ends within 100 ms | Character errors | Time per song |
|---|---|---|---|---|---|---|---|
| 1B | MDX-Net Voc FT | 68.8% | 88.6% | 96.8% | 79.0% | 23.0% | ~6 s |
| Music Lyrics | None | 66.6% | 88.2% | 98.7% | 74.8% | 14.1% | ~3 s |
| Music Lyrics | MDX-Net Voc FT | 65.7% | 88.7% | 99.2% | 80.8% | 11.9% | ~7 s |
| Solovey 1.0 | None | 64.6% | 90.6% | 99.4% | 75.6% | 11.5% | ~3 s |
| Solovey 1.0 | MDX-Net Voc FT | 64.2% | 90.4% | 99.5% | 80.8% | 9.7% | ~7 s |
| Solovey 1.1 | None | 63.2% | 90.7% | 99.3% | 74.8% | 11.1% | ~3 s |
| Solovey 1.1 | MDX-Net Voc FT | 62.9% | 90.8% | 99.5% | 80.3% | 9.9% | ~7 s |

Solovey 1.1 puts words about 5 ms earlier than 1.0, which is why slightly fewer are within 50 ms. The other differences between the two on these songs could be chance.

Mel-Band RoFormer was last scored in version 0.10.0. There it got fewer letters wrong than Voc FT did (19.2% against 23.0% for 1B, 11.9% against 13.1% for Music Lyrics, 9.8% against 11.1% for Solovey 1.0) and timed words about as well, in about 17 s per song.

Word starts are first found by the aligner, then moved by a small network that listens to the sound around them. Word ends come from how loud the voice is. Both were fitted on the other 55 songs of JamendoLyrics, never on these 24, but the same people timed all of them. So we also checked the starts on a sample of GTSinger, timed by others: the network took Solovey 1.0's starts within 50 ms from 49% to 54%, and within 100 ms from 74% to 78%.

Omnilingual 1B puts the most words within 50 ms, but it loses its place more often: 3.2% of its words are more than a second off, against about 1% for Music Lyrics and 0.5% for Solovey. Those two also hear the words well enough in the full mix to need no vocal separation. The training songs of Music Lyrics aren't published, so some of these may be among them.

Solovey is Music Lyrics fine-tuned on rap. On songs it wasn't trained on, it gets fewer letters wrong than Music Lyrics, and version 1.1 fewer than 1.0:

| Language | Songs | Music Lyrics | Solovey 1.0 | Solovey 1.1 |
|---|---|---|---|---|
| English | 207 | 28.4% | 18.7% | 18.2% |
| Ukrainian | 24 | 30.4% | 15.4% | 13.3% |
| German | 12 | 24.7% | 13.3% | 12.7% |
| Russian | 23 | 7.9% | 7.4% | 6.8% |
| Turkish | 28 | 17.1% | 13.7% | 12.9% |

On another 65 songs by artists none of the training songs are by, 1.1 got 17.7% of letters wrong and 1.0 18.4%. Lines start about as exactly with both.

Solovey also loses its place less: with no separation, 72 of the 5,797 JamendoLyrics words are more than 0.3 s off with 1.1 and 90 with 1.0, against 154 with Music Lyrics. 54 of those 72 are flagged for review, among 3.8% of all words.

Solovey 1.1 also tells adlibs from the lead, with a second output for them. We laid adlibs from other songs by the same artist into 35 songs that weren't used in training, 24 in English and 11 in German, Russian, Turkish or Ukrainian, and compared their starts with where they were put:

| Adlib words | | Without the output | With it |
|---|---|---|---|
| Between the lead's words | Within 0.3 s | 78% | 84% |
| | Over 1 s off | 15% | 9% |
| Over the lead's words | Within 0.3 s | 14% | 31% |
| | Over 1 s off | 55% | 37% |

Adlibs over the lead still go wrong often. If you have a track of only the adlibs, add it under **Stems…**.

So Solovey 1.1 is the default. Solovey and Music Lyrics know Latin, Cyrillic, Greek, Arabic, Hebrew, Thai, Japanese and Korean, and only the most common Chinese characters. For other scripts, choose Omnilingual 1B, which knows the characters of 1,600+ languages.

No CTC model bigger than Omnilingual 7B turned up on Hugging Face, and size didn't help here anyway: training on songs did.

## Building

You need a current stable [Rust](https://rustup.rs). On Linux you also need the development packages for ALSA, Fontconfig, XCB and xkbcommon; on Debian and Ubuntu these are `libasound2-dev libfontconfig1-dev libxcb1-dev libxkbcommon-dev libxkbcommon-x11-dev`.

```sh
cargo app                                  # run in development on Linux, with WebGPU (or cargo run --features webgpu)
cargo run -p soloveyko --features directml # the same on Windows (coreml on macOS)
cargo cli-build                            # standalone headless CLI binary (or cli-build-cuda)
python3 tools/release/package.py webgpu    # installers in dist/
```

### GPU backends

ONNX Runtime's prebuilt binaries come in fixed combinations, so each build includes one set of GPU backends:

| Build | Backends, tried in order | Installers |
|---|---|---|
| Linux | WebGPU over Vulkan: NVIDIA, AMD and Intel | `package.py webgpu` |
| Linux, NVIDIA | CUDA | `package.py cuda` |
| Windows | DirectML | `package.py directml` |
| Windows, NVIDIA | CUDA, then DirectML | `package.py cuda` |
| macOS | CoreML | `package.py coreml` |

CUDA builds need an NVIDIA driver plus the CUDA 13 runtime (`libcudart`, `libcublas`, `libcublasLt`, `libcurand`). The CUDA AppImage uses the runtime installed on the system rather than carrying its own. On this test machine CUDA ran about twice as fast as WebGPU. If CUDA can't start, the app uses the next backend in the list, or the CPU.

`package.py` builds a deb, an rpm and an AppImage on Linux, a setup on Windows, and a dmg on macOS. It installs the packaging tools it needs with `cargo install`. The app plays audio itself, so no media plugins are needed.

### Updates and releases

Installed builds check `api.usequadrant.dev` for updates at startup, the same release service Quadrant uses, and offer to install a newer version. A CUDA build only updates to CUDA builds, and each Linux package type (AppImage, deb, rpm) updates to its own kind. Set `SOLOVEYKO_NO_UPDATER=1` to turn the check off, for example in a distro package. Development builds never check.

Pushing a `v*` tag builds signed installers for every flavor except macOS into a draft GitHub release, and publishes it as the latest release once every installer is uploaded. A version like `v0.2.0-preview.1` is published as a prerelease instead. To build macOS too, set the `BUILD_MACOS` repository variable to `true`, which also adds it to CI, or tick **Also build the macOS installer** when running the release workflow by hand. Then it submits the release's `latest.json` to the updates API. The channel comes from the version: `v0.1.0` goes to `stable` and `v0.2.0-preview.1` to `preview`. On the updates API, stable releases stay private until a release manager publishes them with Relman. Finally, a stable release starts the **Publish [qdrnt] repo** workflow in [qdrnt-linux](https://github.com/mrquantumoff/qdrnt-linux), which builds the Arch packages from the new tag.

The release workflow needs these repository secrets: `TAURI_SIGNING_PRIVATE_KEY` and `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` (the updater signing key, which keeps the name it had when Tauri built the app), plus `VERSION_UPDATE_TRIGGER_TOKEN` (the updates API key) and `QDRNT_WORKFLOW_TOKEN` (a fine-grained GitHub token with read and write access to Actions in `qdrnt-linux`). Running the workflow by hand builds the installers as artifacts without releasing anything.

### Testing the app

`cargo test -p soloveyko --features webgpu` runs the app's tests. `tools/drive/drive.sh` runs the real app on Linux in a hidden KWin session, with settings of its own, and sends it clicks and keys:

```sh
tools/drive/drive.sh start song.flac song.ttml
tools/drive/drive.sh send 'click label:Settings' 'key escape'
tools/drive/drive.sh shot /tmp/settings.png
tools/drive/drive.sh stop
```

### Status

The Linux WebGPU and CUDA builds are tested in the real app and from the command line. The Windows app and its setup are built and unit-tested in CI but have not been run. The macOS build has not been compiled or run since the app moved to GPUI.

## Evaluation tools

`tools/eval` scores alignment against LRCLIB line timestamps:

```sh
cargo eval-build                                    # or eval-build-cuda
python3 tools/eval/fetch_lrclib.py ~/Music/test     # fetch lyrics/<song>.lrc
tools/eval/run.sh ~/Music/test omni1b omni-1b mdx-voc-ft
```

`fetch_jamendo.py` and `score_words.py` score word times against JamendoLyrics:

```sh
python3 tools/eval/fetch_jamendo.py target/jamendo 6    # six songs per language
python3 tools/eval/score_words.py target/jamendo music-lyrics none
python3 tools/eval/score_words.py target/jamendo music-lyrics,omni-1b mdx-voc-ft    # several aligners
```

`eval_words` scores lyrics written from those songs, and corrections to mistakes it plants in the known lyrics:

```sh
target/release/eval_words write cohere-transcribe music-lyrics mdx-voc-ft target/jamendo
target/release/eval_words check cohere-transcribe,qwen3-asr music-lyrics mdx-voc-ft target/jamendo
```

`STAR=logp,...` scores the alignment with other costs for the wildcard that covers sounds the lyrics leave out.

`BG=penalty[:flags[:lead_in]],...` scores the backing-vocal pass against where each `(...)` group sits in the LRC text: how many groups start between the lead words around them, how many land on the lead's identical word, run over 1.5 s or tear apart. Flag `c` sings each group as one phrase, `w` forgets where groups sat (as the editor does), `o` leaves out what the aligner writes of the adlibs apart from the lead, if it does, and `lead_in` is how early before the line's first word adlibs may start. On the ten LRCLIB songs with 10+ adlib groups (332 groups), the old pass (`BG=0:w:1`) placed 41.9% of groups, put 10.4% of adlib words on the lead's identical word and tore 30% of groups apart; the app's settings (`BG=6:cw:0`) place 86.1%, with 1.4% and 0.6%. A lead/backing splitter (UVR Karaoke 2) was also tried: the aligner heard no words in its backing stem, so it isn't used.

`LINE_TIMES=slack:per_second:max,...` scores alignment with line times: it gives the aligner every other line's LRC time, pulled with those settings, and scores the lines in between. It repeats this with every time 7 s late (`shifted`) and with one in five of them 4 s wrong (`some_wrong`). The app uses `0.3:10:30`; `0.3:10:0` is the alignment without line times.

`VARIANTS=window:z:lead,...` also scores word starts snapped to onsets in the separated vocals' spectrogram (`crates/core/src/refine.rs`). On the 18-song LRCLIB set this made line starts less consistent at every setting tried, so the app doesn't snap. `SOLOVEYKO_DEVICE=cpu|gpu` forces a device. `TRANSCRIPT=1` prints what the model heard, and `WORDS=file.json` dumps word times. `tools/eval/vram_peak.sh` and `tools/eval/peak_rss.py` measure memory.

`NUDGE=<file>` writes what the network that moves word starts takes for every word. `tools/train/nudge.py` fits it on those files and hand-timed words, and writes `crates/core/assets/nudge.f32`.

## Licences

The code is MIT. The Inter fonts in `crates/app/assets/fonts` are under the SIL Open Font License; their family name is changed so an installed Inter doesn't replace them. Omnilingual ASR models are Apache-2.0 (Meta). UVR MDX-Net Voc FT and Kim Vocal 2 come from the Ultimate Vocal Remover project's public model repository; check their terms before redistributing. The BS-RoFormer ONNX export ([xycld/BS-RoFormer-ONNX](https://huggingface.co/xycld/BS-RoFormer-ONNX)) is MIT; its weights were trained by viperx on MUSDB18-HQ plus other songs, and their terms are unverified. Music Lyrics ([mrfakename/w2v-bert-2.0-music-lyrics-ctc](https://huggingface.co/mrfakename/w2v-bert-2.0-music-lyrics-ctc)) is MIT, and so is Solovey, which is based on it. ReDimNet-M (ID R&D) is MIT too; its graph, `crates/core/assets/redimnet-m.onnx`, comes with the app. The network that moves word starts, `crates/core/assets/nudge.f32`, was fitted on the word times of [JamendoLyrics](https://huggingface.co/datasets/jamendolyrics/jamendolyrics), whose page states no licence for them. Mel-Band RoFormer is MIT as well, trained by Kimberley Jensen ([ONNX export by audiojs](https://huggingface.co/audiojs/mel-roformer)). Cohere Transcribe 2.0 and Qwen3-ASR are Apache-2.0, and llama.cpp is MIT. Models you add have their own licences, and many on Hugging Face forbid commercial use. The Models panel shows what each one states.
