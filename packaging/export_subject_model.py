#!/usr/bin/env python
"""Rebuild the subject cut-out model the app downloads (``src/tessellatum/resources/models.json``) from its authors' release.

    python packaging/export_subject_model.py OUT_DIR

Maintainers only: the app, its tests and its users never run this, nor need what it needs. It takes BiRefNet-lite,
the authors' MIT-licensed release on Hugging Face (``ZhengPeng7/BiRefNet_lite`` at the revision pinned below: its
weights, ``model.safetensors``, and the model's code, ``birefnet.py`` and ``BiRefNet_config.py``), each file checked
against its SHA-256, and

1. exports it to ONNX at a 768 x 768 input (the authors train it at 1024; at 768 it finds the same subjects at a
   fraction of the time and memory, see the wiki's Techniques page), opset 19, with torchvision's deformable
   convolution as ONNX's ``DeformConv``;
2. stores its weights as float16, each cast back to float32 where it is used, so the file is half the size and runs
   exactly as before in float32 (the weights' rounding moves no probability by more than a few millionths);
3. checks the result's SHA-256 against the manifest's, so the file published is the file this makes.

The model's code is the authors' own and is imported from the folder it is downloaded to; it reads no files and
makes no network requests of its own. It needs, in a virtual environment of its own (CPU builds are enough):

    pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
    pip install timm==1.0.31 einops==0.8.2 kornia==0.9.2 "transformers==4.57.6" safetensors==0.8.0 onnx==1.23.2 \
        onnxscript==0.7.2 "numpy<3"

Other versions may export a graph that runs the same but whose bytes, and so whose SHA-256, differ: the script then
says so and keeps the file, to be compared with the published one by hand.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO = "ZhengPeng7/BiRefNet_lite"
REVISION = "aa62cd87eafb9cc43056d08ef3615a14628b831d"
UPSTREAM = {  # file: SHA-256, at REVISION
    "model.safetensors": "4417d89795250e698c3cb0ae8df15743810065f646f48a694fdfa7ca052d0815",
    "birefnet.py": "af8568b5be406bf4d2a68a7ed6d72e40f73b37a1fb6fc9ebd71b5b3cbcd069c9",
    "BiRefNet_config.py": "e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52",
}
INPUT = 768
OPSET = 19
MANIFEST = Path(__file__).resolve().parent.parent / "src" / "tessellatum" / "resources" / "models.json"
KEY = "subject-cutout"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_upstream(folder: Path) -> Path:
    """The authors' files at ``REVISION`` in ``folder``/birefnet_lite (a package), each checked; returns the package."""
    package = folder / "birefnet_lite"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").touch()
    for name, sha in UPSTREAM.items():
        path = package / name
        if not path.exists() or _sha256(path) != sha:
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
            print(f"fetching {url}")
            urllib.request.urlretrieve(url, path)
        if _sha256(path) != sha:
            sys.exit(f"{name}: its SHA-256 isn't the pinned one: not the authors' file at {REVISION}")
    return package


def export(package: Path, onnx_path: Path) -> None:
    """BiRefNet-lite at ``INPUT`` x ``INPUT`` to ONNX, in float32."""
    import torch
    from safetensors.torch import load_file
    from torch.onnx import register_custom_op_symbolic, symbolic_helper

    @symbolic_helper.parse_args("v", "v", "v", "v", "v", "i", "i", "i", "i", "i", "i", "i", "i", "b")
    def deform_conv2d(g, x, weight, offset, mask, bias, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups,
                      offset_groups, use_mask):
        inputs = [x, weight, offset, bias] + ([mask] if use_mask else [])
        return g.op("DeformConv", *inputs, strides_i=[stride_h, stride_w], pads_i=[pad_h, pad_w, pad_h, pad_w],
                    dilations_i=[dil_h, dil_w], group_i=groups, offset_group_i=offset_groups)

    register_custom_op_symbolic("torchvision::deform_conv2d", deform_conv2d, OPSET)
    sys.path.insert(0, str(package.parent))
    from birefnet_lite.birefnet import BiRefNet
    from birefnet_lite.BiRefNet_config import BiRefNetConfig

    model = BiRefNet(config=BiRefNetConfig(bb_pretrained=False))
    model.load_state_dict(load_file(str(package / "model.safetensors")))
    model.eval()
    torch.manual_seed(0)
    x = torch.randn(1, 3, INPUT, INPUT)
    with torch.no_grad():
        torch.onnx.export(model, x, str(onnx_path), input_names=["input_image"], output_names=["output_image"],
                          opset_version=OPSET, do_constant_folding=True)


def half_weights(src: Path, dst: Path) -> int:
    """``src`` with each float32 weight of 1024 values or more stored as float16 and cast back where it is used."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src))
    graph = model.graph
    halves, casts = [], []
    for init in list(graph.initializer):
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= 1024:
            graph.initializer.remove(init)
            halves.append(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + "_fp16"))
            casts.append(helper.make_node("Cast", [init.name + "_fp16"], [init.name], to=TensorProto.FLOAT,
                                          name=init.name + "_cast"))
    graph.initializer.extend(halves)
    for node in reversed(casts):
        graph.node.insert(0, node)
    onnx.save(model, str(dst))
    return len(halves)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir", type=Path, help="where the upstream files, the float32 export and the model go")
    args = parser.parse_args(argv)
    entry = json.loads(MANIFEST.read_text(encoding="utf-8"))[KEY]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    package = fetch_upstream(args.out_dir)
    full = args.out_dir / f"birefnet_lite_{INPUT}_fp32.onnx"
    export(package, full)
    out = args.out_dir / entry["file"]
    count = half_weights(full, out)
    sha = _sha256(out)
    print(f"{out}: {count} weights as float16, {out.stat().st_size} bytes, SHA-256 {sha}")
    if sha != entry["sha256"]:
        print(f"not the manifest's SHA-256 ({entry['sha256']}): another exporter's bytes; compare its output to the "
              "published file's before publishing it", file=sys.stderr)
        return 1
    print("matches the manifest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
