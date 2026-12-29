#!/usr/bin/env python3
"""Mixes a fine-tuned model's weights with the ones it started from, which often keeps more of what the first one knew.

    blend.py <first model dir> <tuned model dir> <share of the tuned one> <out dir>
"""
import json, pathlib, shutil, sys

from safetensors.torch import load_file, save_file

first, tuned, share, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), float(sys.argv[3]), pathlib.Path(sys.argv[4])
a, b = load_file(first / "model.safetensors"), load_file(tuned / "model.safetensors")
if a.keys() != b.keys():
    sys.exit(f"the models have different weights: {sorted(a.keys() ^ b.keys())[:5]}")
out.mkdir(parents=True, exist_ok=True)
save_file({k: a[k].lerp(b[k], share) if a[k].is_floating_point() else b[k] for k in b}, out / "model.safetensors", metadata={"format": "pt"})
for name in ("config.json", "vocab.json"):
    shutil.copy(tuned / name, out / name)
print(json.dumps({"share": share, "out": str(out)}))
