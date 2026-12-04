#!/usr/bin/env bash
# Peak extra GPU memory (MiB, NVIDIA) used while running a command: tools/eval/vram_peak.sh <cmd...>
base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
peak=$base
"$@" & pid=$!
while kill -0 $pid 2>/dev/null; do
  m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  (( m > peak )) && peak=$m
  sleep 0.2
done
wait $pid; rc=$?
echo "vram_peak_extra_mib=$((peak - base))" >&2
exit $rc
