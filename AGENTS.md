# AGENTS.md

Soloveyko is a Tauri 2 desktop app that turns plain lyrics into word-synced Apple Music TTML. Alignment runs locally through ONNX Runtime. Read `README.md` for what the app does for users.

## Layout

- `src/`: React 19 + TypeScript frontend, built with Vite.
  - `lyrics/`: parsing and writing plain text, LRC and TTML (`parse.ts`, `lrc.ts`, `plain.ts`, `ttml.ts`), the lyrics model (`model.ts`) and edit operations (`ops.ts`).
  - `editor/`: editor document and state (`doc.ts`, `state.ts`).
  - `components/`: UI panels, including `Timeline.tsx` (waveform editor), `Karaoke.tsx` (preview), `BatchDialog.tsx` and `ModelsPanel.tsx`.
  - `backend.ts` / `api.ts`: calls into Tauri commands. `mock.ts` stands in when running outside Tauri.
- `src-tauri/`: Tauri shell. `commands.rs` exposes the core to the frontend, `remote.rs` downloads songs from links and deletes them afterwards, `updates.rs` runs the updater. `tauri.<platform>.conf.json` picks each platform's GPU backend features.
- `crates/core/` (`soloveyko-core`): the alignment engine. Vocal separation (`separate.rs`), CTC alignment (`ctc.rs`, `aligner.rs`), the pipeline (`pipeline.rs`, `sync.rs`), model catalogue and downloads (`models.rs`), hardware detection (`system.rs`), Spotify lookups and yt-dlp downloads (`remote.rs`), lyrics parsers/ops (`lyrics/`), and batch orchestration (`batch.rs`). Binaries live in `src/bin`.
- `crates/cli/` (`soloveyko-cli`): headless CLI (`cli.rs`) and stdio MCP server (`mcp.rs`), also embedded into the `soloveyko` desktop binary.
- `tools/eval/`: alignment scoring against LRCLIB timestamps. `tools/release/`: updater manifest scripts.

## Commands

Use Bun, not npm or yarn.

```sh
bun install
bun run build          # tsc -b && vite build
bun run test           # vitest
bun run lint           # oxlint
bun run tauri dev      # run the app

cargo test -p soloveyko-core --features webgpu
cargo test -p soloveyko-cli --features webgpu
cargo build -p soloveyko --features webgpu
```

The core needs exactly one GPU backend feature set: `webgpu` (Linux), `cuda`, `directml`, `cuda,directml` (Windows) or `coreml` (macOS). Plain `cargo` builds must pass `--features`; the app gets them from the Tauri config. `cargo eval-build` / `cargo eval-build-cuda` and `cargo cli-build` / `cargo cli-build-cuda` are aliases for release builds of the core and CLI.

CI (`.github/workflows/ci.yml`) runs the frontend build, tests and lint, then `cargo test` and `cargo build` for every backend. macOS (`coreml`) is skipped in CI and releases unless the `BUILD_MACOS` repository variable is `true`. Run the frontend checks and the core tests before committing.

## Conventions

- Rust edition 2024, one workspace version in the root `Cargo.toml`. Keep it in sync with `package.json` and the Tauri config when releasing.
- Tests sit next to the code they cover (`*.test.ts`). Lyrics format changes need round-trip tests in `src/lyrics`.
- Commit subjects are short imperative sentences describing the user-visible change, e.g. "Resize timeline lanes by dragging their edges". No prefixes.
- Update `README.md` when behaviour users see changes (editor gestures, models, build flavours).
- Accuracy claims about models need numbers from `tools/eval`, as in the README tables.
- Releases come from pushing a `v*` tag; see README "Updates and releases". Don't tag without being asked.
