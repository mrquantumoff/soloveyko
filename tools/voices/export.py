"""Writes crates/core/assets/redimnet-m.onnx: the graph of ReDimNet-M, whose weights stay in the .pt file its makers publish.

A .pt file is a zip that stores its tensors uncompressed, and an ONNX tensor may be a byte range of any file beside the
graph. So the app downloads the original file, and only this graph comes with the app. It takes the log-mel features
`singers.rs` computes, as (1, 72, frames), and returns a voiceprint of 192 numbers.

    pip install torch torchaudio onnx onnxscript onnxruntime
    python3 tools/voices/export.py
"""
import pathlib, shutil, sys, tempfile, zipfile
import numpy as np
import onnx
import onnxruntime
import torch

# MIT licence. The commit and the file `models.rs` downloads.
REPO = "IDRnD/redimnet:ce039a624cb99fe127702ceb94c6080090e5032f"
FILE = "M-vb2+vox2+cnc-ft_mix.pt"
OUT = pathlib.Path(__file__).resolve().parents[2] / "crates/core/assets/redimnet-m.onnx"
# What the weights are called beside the graph.
WEIGHTS = "model.pt"


class Voice(torch.nn.Module):
    """The network after its features."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, mel):
        n = self.net
        return n.linear(n.bn(n.pool(n.backbone(mel.unsqueeze(1)))))


def stored(path):
    """Where each tensor's bytes are in the file: bytes -> (offset, length)."""
    places = {}
    with zipfile.ZipFile(path) as z, open(path, "rb") as f:
        for i in z.infolist():
            if "/data/" not in i.filename:
                continue
            assert i.compress_type == zipfile.ZIP_STORED, i.filename
            f.seek(i.header_offset + 26)
            name, extra = np.frombuffer(f.read(4), "<u2")
            at = i.header_offset + 30 + int(name) + int(extra)
            f.seek(at)
            places.setdefault(f.read(i.file_size), (at, i.file_size))
    return places


def main():
    net = torch.hub.load(REPO, "ReDimNet", model_name="M", train_type="ft_mix", dataset="vb2+vox2+cnc", trust_repo=True).eval()
    weights = pathlib.Path(torch.hub.get_dir()) / "checkpoints" / FILE
    places = stored(weights)
    voice = Voice(net).eval()
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        torch.onnx.export(voice, (torch.randn(1, 72, 201),), d / "whole.onnx", input_names=["mel"], output_names=["voice"],
                          dynamic_axes={"mel": {2: "frames"}}, opset_version=17, do_constant_folding=False, dynamo=False)
        model = onnx.load(d / "whole.onnx")
        out, inline = 0, 0
        for t in model.graph.initializer:
            raw = onnx.numpy_helper.to_array(t).tobytes()
            if len(raw) < 64 or raw not in places:
                inline += len(raw)
                continue
            at, size = places[raw]
            for field in ("raw_data", "float_data", "int64_data"):
                t.ClearField(field)
            t.data_location = onnx.TensorProto.EXTERNAL
            for key, value in (("location", WEIGHTS), ("offset", at), ("length", size)):
                t.external_data.add(key=key, value=str(value))
            out += size
        for node in model.graph.node:
            node.ClearField("doc_string")
        model.producer_name = model.producer_version = ""
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_bytes(model.SerializeToString())
        print(f"{OUT.stat().st_size} bytes with {inline} bytes of numbers; {out} bytes stay in {WEIGHTS}")
        shutil.copy(OUT, d / "graph.onnx")
        shutil.copy(weights, d / WEIGHTS)
        session = onnxruntime.InferenceSession(d / "graph.onnx", providers=["CPUExecutionProvider"])
        for frames in (51, 120, 777, 1501):
            mel = torch.randn(1, 72, frames)
            with torch.no_grad():
                want = voice(mel).numpy()
            got = session.run(None, {"mel": mel.numpy()})[0]
            print(f"{frames} frames: off by at most {np.abs(want - got).max():.1e} of {np.abs(want).max():.1f}")
            assert np.abs(want - got).max() < 1e-3 * np.abs(want).max()


if __name__ == "__main__":
    sys.exit(main())
