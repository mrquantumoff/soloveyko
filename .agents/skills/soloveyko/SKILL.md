---
name: soloveyko
description: Word-sync lyrics into Apple Music TTML, batch-sync folders of songs, inspect/edit TTML/LRC files, and QA alignments using Soloveyko's MCP server or headless CLI.
---

# Soloveyko Agent Guide

Soloveyko runs local AI vocal separation and CTC forced alignment to turn plain text or LRC lyrics into word-timed Apple Music TTML (`*.ttml`).

You can drive Soloveyko in two ways:
1. **MCP Server (preferred when available)**: `soloveyko mcp` (or `soloveyko-cli mcp`) over stdio. Keeps ONNX models warm in memory and caches the last processed song's separated vocals and acoustic emissions across tool calls. Users can auto-enable it for Claude Code, Claude Desktop, and Codex from **Settings** in the app, or via `soloveyko mcp install` / `soloveyko mcp status` / `soloveyko mcp uninstall`.
2. **Headless CLI**: `soloveyko <subcommand>` or `soloveyko-cli <subcommand>`. No GUI/WebKit window is opened unless `soloveyko open [paths...]` is called.

## Standard Batch-Sync Workflow

1. **Check hardware & installed models**:
   - MCP: `system_info` and `list_models`
   - CLI: `soloveyko system --json` and `soloveyko models list --json`
   - Download defaults if missing: `download_model` (`recommended: true`) or `soloveyko models download --recommended`
2. **Preview file matching before syncing**:
   - MCP: `match_batch` with `paths: ["/path/to/album"]`
   - CLI: `soloveyko match /path/to/album --json`
   - Inspect `pairs` (`guessed: true` flags fuzzy matches), `unmatchedAudio`, and `unpairedLyrics`.
3. **Run batch alignment**:
   - MCP: `batch_sync` (supports `paths`, explicit `pairs` with per-song `output`/`language`/`info`/`songwriters`, `outDir`, `overwrite`, `skipGuessed`, `dryRun`, `includeTranscript`)
   - CLI: `soloveyko batch /path/to/album --jsonl` (or `--manifest manifest.json --json`)
   - Existing `.ttml` outputs are skipped unless `overwrite: true` (`--overwrite`).
4. **QA and repair**:
   - Check `report.lowConfidence` (words with confidence `< -3.0`) and `overlaps` in sync output or via `inspect_lyrics` (`soloveyko inspect song.ttml --words --json`).
   - Run `transcribe_audio` (`soloveyko transcribe song.mp3 --json`) to compare what the model heard against the lyrics.
   - Fix lyrics typos (keeping existing word timings via LCS matching) or shift timings / update song info with `edit_lyrics` (`soloveyko edit song.ttml ...`).
   - Re-align just a few lines inside an inferred or explicit window with `realign_lines` (`soloveyko realign song.mp3 song.ttml --lines L3,L4`).
5. **Hand off to GUI for manual timeline tweaks** (optional):
   - `soloveyko open song.mp3 song.ttml` launches the desktop editor with both files loaded.

## Useful Environment Variables

- `SOLOVEYKO_MODELS`: Override the model download/cache directory.
- `SOLOVEYKO_DEVICE`: Force `cpu` or `gpu` for testing or troubleshooting.
- `SOLOVEYKO_NO_UPDATER=1`: Disable updater checks in the desktop app.
- `SOLOVEYKO_NO_MODEL_UPDATES=1`: Keep the desktop app from updating installed models by itself.
