# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""Decoding the network's output: threshold, strongest class, NMS inside a clip, as the ONNX graph."""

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
