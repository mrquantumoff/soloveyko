#!/usr/bin/env bash
# Scores line starts against LRCLIB timestamps for every song with lyrics in <audio_dir>/lyrics.
#   tools/eval/run.sh <audio_dir> <tag> <aligner-id> <separator-id|none> [word|line]
# Language comes from LANGS, a comma list of "prefix=code" matched against file names (default en).
set -euo pipefail
dir=$1 tag=$2 aligner=$3 sep=$4 stars=${5:-word}
root=$(cd "$(dirname "$0")/../.." && pwd)
bin=$root/target/release/eval
out=$dir/results/$tag.jsonl
mkdir -p "$dir/results"; : > "$out"
for audio in "$dir"/*.*; do
  stem=$(basename "${audio%.*}")
  lrc=$dir/lyrics/$stem.lrc
  [ -f "$lrc" ] || continue
  lang=en
  IFS=, read -ra pairs <<< "${LANGS:-}"
  for p in "${pairs[@]}"; do [[ -n "$p" && "$stem" == ${p%%=*}* ]] && lang=${p#*=}; done
  if r=$("$bin" "$aligner" "$sep" "$stars" "$audio" "$lrc" 2>/dev/null); then
    python3 -c 'import json,sys; print(json.dumps({"song": sys.argv[1], "lang": sys.argv[2], "r": json.loads(sys.argv[3])}))' "$stem" "$lang" "$r" >> "$out"
  else
    echo "FAILED $stem" >&2
  fi
done
python3 - "$out" <<'PY'
import json, statistics as st, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
for x in rows:
    r = x["r"]
    print(f'{x["song"][:44]:44} {x["lang"]}  <=300ms {r["within_300ms"]:3.0f}%  <=1s {r["within_1s"]:3.0f}%  debiased <=150ms {r["debiased_within_150ms"]:3.0f}% <=300ms {r["debiased_within_300ms"]:3.0f}%  offset {r["offset_ms"]:+5.0f}ms ({r["secs"]:.1f}s)')
print(f'== {sys.argv[1]}: songs={len(rows)}  mean <=300ms {st.mean(x["r"]["within_300ms"] for x in rows):.1f}%  '
      f'mean <=1s {st.mean(x["r"]["within_1s"] for x in rows):.1f}%  debiased <=150ms {st.mean(x["r"]["debiased_within_150ms"] for x in rows):.1f}%  <=300ms {st.mean(x["r"]["debiased_within_300ms"] for x in rows):.1f}%')
PY
