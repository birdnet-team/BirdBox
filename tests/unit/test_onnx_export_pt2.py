# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""onnx_export.py with a .pt2 network: loaded without TorchScript, and its batch size stays
dynamic in the ONNX export (#127)."""

import json

import numpy as np
import pytest


@pytest.fixture
def onnx_export():
    pytest.importorskip("torch")  # CI runs the unit tests without PyTorch
    from inference import onnx_export
    return onnx_export


def batch_program(tmp_path):
    """A .pt2 whose forward uses the batch size in view, reshape and repeat, as DEIM's decoder does."""
    import torch

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchors = torch.nn.Parameter(torch.arange(6.0).reshape(1, 3, 2))

        def forward(self, images):
            n = images.shape[0]
            pooled = images.mean(dim=(2, 3))                       # (n, 3)
            rows = pooled.view(n * 3, 1).reshape(n, 3, 1)          # batch-dependent shapes
            anchors = self.anchors.repeat(n, 1, 1)                 # (n, 3, 2)
            return torch.cat([anchors * rows, rows], dim=2).transpose(1, 2)  # (n, 3, 3)

    batch = torch.export.Dim("batch", min=1, max=64)
    program = torch.export.export(Net().eval(), (torch.zeros(2, 3, 8, 8),), dynamic_shapes=({0: batch},))
    path = tmp_path / "Just-Bird-N_fp32.pt2"
    meta = {"model": "Just-Bird-N", "image_size": 8, "names": {"0": "bird"}}
    torch.export.save(program, str(path), extra_files={"birdbox.json": json.dumps(meta)})
    return path


def test_pt2_network_loads_with_metadata(onnx_export, tmp_path):
    network, image_size, names, metadata = onnx_export.load_detection_model(str(batch_program(tmp_path)))
    assert image_size == 8 and names == {0: "bird"} and metadata["model"] == "Just-Bird-N"
    network.eval()  # the program itself refuses eval(); the wrapper takes it


def test_pt2_network_export_keeps_the_batch_dynamic(onnx_export, tmp_path):
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    network, *_ = onnx_export.load_detection_model(str(batch_program(tmp_path)))
    path = tmp_path / "net.onnx"
    with torch.no_grad():
        torch.onnx.export(network, (torch.rand(2, 3, 8, 8),), str(path), input_names=["images"],
                          output_names=["out"], dynamic_axes={"images": {0: "n"}, "out": {0: "n"}},
                          opset_version=17, dynamo=False)
    images = np.random.default_rng(0).random((5, 3, 8, 8), dtype=np.float32)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out, = session.run(None, {"images": images})
    with torch.no_grad():
        expected = network(torch.from_numpy(images)).numpy()
    assert out.shape == (5, 3, 3)
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)


def test_torchscript_file_without_torchscript_names_the_pt2(onnx_export, tmp_path, monkeypatch):
    import torch

    monkeypatch.delattr(torch.jit, "load", raising=False)
    with pytest.raises(SystemExit, match="Just-Bird-N_fp32.pt2"):
        onnx_export.load_detection_model(str(tmp_path / "Just-Bird-N_fp32.pt"))
