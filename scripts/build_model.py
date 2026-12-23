"""Build a self-contained ONNX model from the Hugging Face repo
panchsan123/calories-burned-predictor.

Why this script exists
----------------------
The ``model.onnx`` published on Hugging Face keeps three of its eight weight
tensors in an external file ``model.onnx.data`` that was never uploaded, so the
model cannot be loaded as published. The same weights are available in
``best_model.pt`` (a PyTorch ``state_dict`` with identical tensor names). This
script:

1. downloads the files at a pinned revision and verifies their SHA-256;
2. checks that the tensors that *are* embedded in ``model.onnx`` are bit-identical
   to ``best_model.pt`` (i.e. both files are the same trained model);
3. fills the missing tensors from ``best_model.pt``;
4. prepends the StandardScaler from ``config.json`` (``(x - mean) / std``) so the
   model takes raw, human-readable features;
5. writes ``models/calories/1/model.onnx`` and verifies it (via ``onnx.reference``)
   against an independent PyTorch re-implementation loaded from ``best_model.pt``,
   following the model card's recipe (numpy scaling, then the network).

Note: the model card's example claims "~260.4 kcal" for
``Male, 28, 175 cm, 72 kg, 30 min, 145 bpm, 40.5 C``; the published weights give
323.8 kcal both in PyTorch and in ONNX, so the card's number is stale.
(``model_scripted.pt`` is not used: TorchScript loading was removed from PyTorch.)

Run: ``uv run --group convert python scripts/build_model.py``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

REPO = "panchsan123/calories-burned-predictor"
REVISION = "e46a40dda9410cf65cf7b99ea3171450843d754c"
FILES = {
    "model.onnx": "193a657c42f149ec78129032877380135d90a662dfe7943a0afe784627b0576f",
    "best_model.pt": "86d3d299fb237f99642bd21efa5c935408713177ba75da26bd9fa0e78c8e7e23",
    "config.json": "e984819e0b38986d141cc6eae9c1169d4093c8879b4802e91e0f99fa0d8fa968",
}

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "models" / "calories" / "1" / "model.onnx"


def download(name: str, dest: Path, expected_sha256: str) -> Path:
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
    path = dest / name
    with urllib.request.urlopen(url, timeout=60) as resp:
        path.write_bytes(resp.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        sys.exit(f"SHA-256 mismatch for {name}: got {digest}, expected {expected_sha256}")
    print(f"downloaded {name:18s} sha256={digest}")
    return path


def build(src: Path, out: Path) -> None:
    config = json.loads((src / "config.json").read_text())
    features: list[str] = config["features"]
    mean = np.asarray(config["scaler_mean"], dtype=np.float32)
    std = np.asarray(config["scaler_std"], dtype=np.float32)
    n_features = len(features)
    assert mean.shape == std.shape == (n_features,)

    model = onnx.load(str(src / "model.onnx"), load_external_data=False)
    state = torch.load(src / "best_model.pt", map_location="cpu", weights_only=True)

    # 2-3. Embedded tensors must match the checkpoint; external ones are filled from it.
    for init in model.graph.initializer:
        weight = state[init.name].numpy().astype(np.float32)
        if init.data_location == TensorProto.EXTERNAL:
            init.CopyFrom(numpy_helper.from_array(weight, name=init.name))
            print(f"filled   {init.name:14s} {list(weight.shape)} from best_model.pt")
        else:
            if not np.array_equal(numpy_helper.to_array(init), weight):
                sys.exit(f"{init.name}: embedded ONNX tensor differs from best_model.pt")
            print(f"verified {init.name:14s} {list(weight.shape)} == best_model.pt")

    # 4. Prepend the scaler: features -> (features - mean) / std -> original graph.
    graph = model.graph
    (graph_input,) = graph.input
    raw_name = graph_input.name  # "features"
    scaled_name = "features_scaled"
    for node in graph.node:
        node.input[:] = [scaled_name if i == raw_name else i for i in node.input]
    graph.initializer.extend(
        [
            numpy_helper.from_array(mean, name="scaler_mean"),
            numpy_helper.from_array(std, name="scaler_std"),
        ]
    )
    scaler_nodes = [
        helper.make_node(
            "Sub", [raw_name, "scaler_mean"], ["features_centered"], name="scaler_sub"
        ),
        helper.make_node(
            "Div", ["features_centered", "scaler_std"], [scaled_name], name="scaler_div"
        ),
    ]
    original_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(scaler_nodes + original_nodes)
    graph.name = "calories_burned_predictor"
    graph_input.doc_string = "Raw features: " + ", ".join(features)

    model.doc_string = (
        f"Calories burned regression MLP from https://huggingface.co/{REPO} "
        f"(revision {REVISION}). StandardScaler is embedded: input is raw features "
        f"[{', '.join(features)}], output is kcal."
    )
    del model.metadata_props[:]
    meta = {
        "source": f"https://huggingface.co/{REPO}",
        "source_revision": REVISION,
        "features": json.dumps(features),
        "gender_map": json.dumps(config["gender_map"]),
        "license": "MIT",
    }
    for key, value in meta.items():
        model.metadata_props.add(key=key, value=value)

    onnx.checker.check_model(model, full_check=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out))
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size} bytes)")

    verify(src, out, mean, std, n_features)


def torch_reference(state: dict[str, torch.Tensor]) -> torch.nn.Module:
    """The network as described in the model card, built in plain PyTorch."""
    layers: list[torch.nn.Module] = []
    for idx in (0, 3, 6, 9):
        weight = state[f"net.{idx}.weight"]
        linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
        linear.load_state_dict({"weight": weight, "bias": state[f"net.{idx}.bias"]})
        layers.append(linear)
        if idx != 9:
            layers += [torch.nn.ReLU(), torch.nn.Dropout(0.2)]
    return torch.nn.Sequential(*layers).eval()


def verify(src: Path, out: Path, mean: np.ndarray, std: np.ndarray, n_features: int) -> None:
    """Compare the new ONNX (via onnx.reference) with a PyTorch re-implementation."""
    from onnx.reference import ReferenceEvaluator

    state = torch.load(src / "best_model.pt", map_location="cpu", weights_only=True)
    reference = torch_reference(state)
    session = ReferenceEvaluator(str(out))

    rng = np.random.default_rng(0)
    raw = np.column_stack(
        [
            rng.integers(0, 2, 256),  # Gender
            rng.uniform(20, 79, 256),  # Age
            rng.uniform(123, 222, 256),  # Height
            rng.uniform(36, 132, 256),  # Weight
            rng.uniform(1, 30, 256),  # Duration
            rng.uniform(67, 128, 256),  # Heart_Rate
            rng.uniform(37.1, 41.5, 256),  # Body_Temp
        ]
    ).astype(np.float32)
    assert raw.shape[1] == n_features

    # Reference: the model card's own recipe (numpy scaling, then the network).
    with torch.no_grad():
        expected = reference(torch.from_numpy(((raw - mean) / std).astype(np.float32))).numpy()
    (got,) = session.run(None, {"features": raw})
    max_diff = float(np.max(np.abs(got - expected)))
    print(f"max |onnx - pytorch| over 256 random rows = {max_diff:.2e} kcal")
    if max_diff > 1e-3:
        sys.exit("verification failed: ONNX output differs from PyTorch")

    example = np.array([[1, 28, 175, 72, 30, 145, 40.5]], dtype=np.float32)
    (pred,) = session.run(None, {"features": example})
    print(f"model card example (male, 28, 175, 72, 30, 145, 40.5) -> {pred[0, 0]:.1f} kcal")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        for name, sha in FILES.items():
            download(name, src, sha)
        build(src, args.out.resolve())


if __name__ == "__main__":
    main()
