# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""Decoding the network's output: threshold, strongest class, NMS inside a clip, as the ONNX graph.
Loading a .pt2 (torch.export) and a TorchScript .pt where PyTorch has no TorchScript."""

import json

import numpy as np
import pytest

from inference.utils.model_loading import decode_predictions, load_network


def prediction(boxes, scores):
    """Network output (1, 4 + C, Q) from boxes (Q, 4: cx cy w h) and scores (Q, C)."""
    return np.concatenate([np.asarray(boxes, np.float32).T, np.asarray(scores, np.float32).T])[None]


def test_threshold_is_strict():
    pred = prediction([[50, 50, 10, 10], [150, 150, 10, 10]], [[0.45], [0.46]])
    (boxes, scores, classes), = decode_predictions(pred, conf=0.45)
    assert scores.tolist() == pytest.approx([0.46]) and classes.tolist() == [0]


def test_overlapping_boxes_keep_the_stronger():
    # IoU of the first two is 0.8 (> 0.7): the weaker goes; the third overlaps at 0.5 and stays
    pred = prediction([[50, 50, 20, 10], [50, 50, 16, 10], [60, 50, 20, 10]], [[0.6], [0.9], [0.5]])
    (boxes, scores, _), = decode_predictions(pred, conf=0.1, iou=0.7)
    assert scores.tolist() == pytest.approx([0.9, 0.5])
    assert boxes[0].tolist() == pytest.approx([42, 45, 58, 55])


def test_only_the_strongest_class_competes():
    pred = prediction([[50, 50, 10, 10]], [[0.3, 0.8]])
    (_, scores, classes), = decode_predictions(pred, conf=0.1)
    assert classes.tolist() == [1] and scores.tolist() == pytest.approx([0.8])


def test_boxes_clipped_to_the_image_after_nms():
    pred = prediction([[2, 250, 10, 20]], [[0.9]])
    (boxes, _, _), = decode_predictions(pred, conf=0.1)
    assert boxes[0].tolist() == pytest.approx([0, 240, 7, 256])


def test_at_most_max_det_per_class():
    centres = [[10 + 20 * i, 128, 8, 8] for i in range(12)]
    pred = prediction(centres, [[0.5 + 0.01 * i] for i in range(12)])
    (boxes, scores, _), = decode_predictions(pred, conf=0.1, max_det=5)
    assert len(boxes) == 5 and scores[0] == pytest.approx(0.61)


def test_one_result_per_clip_also_without_boxes():
    pred = np.concatenate([prediction([[50, 50, 10, 10]], [[0.9]]), prediction([[50, 50, 10, 10]], [[0.05]])])
    first, second = decode_predictions(pred, conf=0.1)
    assert len(first[0]) == 1 and len(second[0]) == 0


def test_unknown_format_and_yolo_checkpoint(tmp_path):
    with pytest.raises(ValueError):
        load_network(str(tmp_path / "model.engine"))
    pytest.importorskip("torch")
    old = tmp_path / "Just-Bird_fp32.pt"
    old.write_bytes(b"not a TorchScript zip")
    with pytest.raises(RuntimeError, match="2.2.2"):
        load_network(str(old), device="cpu")


def tiny_program(tmp_path, meta):
    """A .pt2 of a small network in BirdBox's output layout (N, 4 + 1, Q = 3), with metadata."""
    torch = pytest.importorskip("torch")

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(2.0))

        def forward(self, images):
            n = images.shape[0]
            boxes = torch.tensor([[50.0, 60.0, 10.0, 20.0]] * 3).T.expand(n, 4, 3)
            score = images.mean(dim=(1, 2, 3)).reshape(n, 1, 1).expand(n, 1, 3) * self.scale
            return torch.cat([boxes, score], dim=1)

    batch = torch.export.Dim("batch", min=1, max=64)
    program = torch.export.export(Net().eval(), (torch.zeros(2, 3, 256, 256),), dynamic_shapes=({0: batch},))
    path = tmp_path / "Just-Bird-N_fp32.pt2"
    torch.export.save(program, str(path), extra_files={"birdbox.json": json.dumps(meta)})
    return path


def test_pt2_loads_with_metadata_and_any_batch(tmp_path):
    path = tiny_program(tmp_path, {"model": "Just-Bird-N", "default_conf": 0.42, "names": {"0": "bird"}})
    net = load_network(str(path), device="cpu")
    assert net.model_format == "pt" and net.device == "cpu"
    assert net.metadata["default_conf"] == 0.42 and net.names == {0: "bird"}
    images = np.full((3, 3, 256, 256), 0.25, np.float32)
    out = net(images)
    assert out.shape == (3, 5, 3) and out.dtype == np.float32
    assert out[:, 4].ravel().tolist() == pytest.approx([0.5] * 9)
    assert net(images[:1]).shape == (1, 5, 3)


def test_torchscript_without_torchscript_names_the_pt2(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.delattr(torch.jit, "load", raising=False)  # as in PyTorch 2.16
    old = tmp_path / "Just-Bird-N_fp32.pt"
    old.write_bytes(b"a TorchScript zip")
    with pytest.raises(RuntimeError, match=r"Just-Bird-N_fp32\.pt2"):
        load_network(str(old), device="cpu")
