# AGENTS.md

Soloveyko is a native desktop app, built with GPUI and GPUI Kit, that turns plain lyrics into word-synced Apple Music TTML. Alignment runs locally through ONNX Runtime. Read `README.md` for what the app does for users.

## Layout

- `crates/app/` (`soloveyko`): the desktop app. There is no webview and no JavaScript.
  - `main.rs`: command line and window setup. `workspace.rs`: the main window, opening and saving, keyboard shortcuts. `session.rs`: the open song and lyrics that every panel shares.
  - `editor/`: the lyrics editor without any UI: selection, undo, tap sync, and words giving way to each other.
  - `timeline/`: the waveform editor. `map.rs` places words and finds what the pointer touches, `paint.rs` draws, `mod.rs` handles gestures.
  - `karaoke/`: the preview. `lyrics_list.rs`, `transport.rs`, `top_bar.rs`, `status_bar.rs`, `models_panel.rs` and `dialogs/`: the other panels. `corrections.rs`: suggested corrections to the lyrics, without any UI.
  - `player/`: playback at any speed. `backend.rs`: decoding, peaks and spectrograms. `remote.rs`: downloads songs from links and deletes them afterwards. `updates.rs`: the updater.
  - `theme.rs`: colours and fonts, applied to GPUI Kit's theme. `ui.rs`: small shared widgets. `prefs.rs`: saved settings.
- `crates/core/` (`soloveyko-core`): the alignment engine. Vocal separation (`separate.rs`), CTC alignment (`ctc.rs`, `aligner.rs`), the pipeline (`pipeline.rs`, `sync.rs`), finer word times (`hold.rs` ends words with the voice, `nudge.rs` moves their starts), model catalogue and downloads (`models.rs`), models added by the user (`hub.rs` inspects a link, `custom.rs` stores them and says which version of a model a folder holds, `update.rs` finds newer ones and swaps them in between runs, `native.rs` writes the ONNX graph of a Hugging Face checkpoint), hardware detection (`system.rs`), writing and checking lyrics (`words.rs`; `transcribe.rs` cuts the song and the lines, `llama.rs` installs and runs llama.cpp, `gguf.rs` reads its models, `suggest.rs` scores corrections), settling several aligners (`agree.rs`), telling two singers apart (`singers.rs`), Spotify lookups and yt-dlp downloads (`remote.rs`), lyrics parsers/ops (`lyrics/`; `patch.rs` changes text and LRC files in place), and batch orchestration (`batch.rs`). Binaries live in `src/bin`.
- `crates/cli/` (`soloveyko-cli`): headless CLI (`cli.rs`) and stdio MCP server (`mcp.rs`), with writing and checking lyrics shared by both in `words.rs` and labelling singers in `singers.rs`. Also embedded into the `soloveyko` desktop binary.
- `tools/eval/`: alignment scoring against LRCLIB line times and JamendoLyrics word times (`eval_words` in the core scores written lyrics and corrections). `tools/train/`: fine-tunes the Music Lyrics aligner on local songs and scores the result; `nudge.py` fits the network in `nudge.rs`. `tools/voices/`: writes the graph of the voice model that comes with the app. `tools/release/`: builds the installers and the updater manifest. `tools/drive/`: runs the real app in a hidden session and sends it clicks and keys. `packaging/`: desktop file and Windows setup.

## Commands

```sh
cargo app                                            # run the app (Linux, WebGPU)

cargo test -p soloveyko --features webgpu
cargo test -p soloveyko-core --features webgpu
cargo test -p soloveyko-cli --features webgpu
python3 -m unittest discover tools/release

cargo run -p soloveyko --features webgpu,profiler     # print frame times and the slowest views every second
tools/drive/drive.sh start song.flac song.ttml       # look at a change in the real app
python3 tools/release/package.py webgpu              # installers in dist/
```

The core needs exactly one GPU backend feature set: `webgpu` (Linux), `cuda`, `directml`, `cuda,directml` (Windows) or `coreml` (macOS). Every `cargo` build must pass `--features`. `cargo eval-build` / `cargo eval-build-cuda` and `cargo cli-build` / `cargo cli-build-cuda` are aliases for release builds of the core and CLI.

CI (`.github/workflows/ci.yml`) runs `cargo test` and `cargo build` for every backend. macOS (`coreml`) is skipped in CI and releases unless the `BUILD_MACOS` repository variable is `true`. Run the tests of the crates you changed before committing, and check UI changes in the real app with `tools/drive/drive.sh`.

## Conventions

- Rust edition 2024, one workspace version in the root `Cargo.toml`.
- Tests sit next to the code they cover. Lyrics format changes need round-trip tests in `crates/core/src/lyrics`.
- Use GPUI Kit's components (`gpui_kit::component`) for controls. Every control needs an accessible name and must work from the keyboard.
- Commit subjects are short imperative sentences describing the user-visible change, e.g. "Resize timeline lanes by dragging their edges". No prefixes.
- Update `README.md` when behaviour users see changes (editor gestures, models, build flavours).
- Accuracy claims about models need numbers from `tools/eval`, as in the README tables.
- Releases come from pushing a `v*` tag; see README "Updates and releases". Don't tag without being asked.
