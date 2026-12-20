# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""Matching detections to labels (F-beta and confusion matrix tools) and the species mappings."""

import pytest

import config
from evaluation.utils.confusion_matrix import (
    compute_1d_iou,
    compute_2d_iou,
    match_detections_to_labels_optimal,
)


def box(t0, t1, f0, f1, filename='rec.wav', species='bird'):
    """A detection."""
    return {'filename': filename, 'species': species, 'time_start': t0, 'time_end': t1,
            'freq_low_hz': f0, 'freq_high_hz': f1}


def label(t0, t1, f0, f1, filename='rec.wav', species='bird'):
    """A label, with the fields of the annotation CSV."""
    return {'filename': filename, 'species': species, 'start_time': t0, 'end_time': t1,
            'freq_low': f0, 'freq_high': f1}


def test_iou():
    assert compute_1d_iou(0, 2, 1, 3) == pytest.approx(1 / 3)
    assert compute_1d_iou(0, 1, 2, 3) == 0.0
    assert compute_2d_iou(0, 2, 0, 2, 1, 3, 1, 3) == pytest.approx(1 / 7)
    assert compute_2d_iou(0, 1, 0, 1, 0, 1, 0, 1) == 1.0
    assert compute_2d_iou(0, 1, 0, 1, 0, 1, 2, 3) == 0.0


def test_optimal_matching_maximises_total_iou():
    # Detection 0 overlaps both labels and fits label 0 best (IoU 0.53 against 0.41), but
    # detection 1 only fits label 0 (0.8). Pairing each with a different label gives the
    # larger total IoU, so detection 0 goes to label 1.
    labels = [label(0.0, 1.0, 1000, 2000), label(1.0, 2.0, 1000, 2000)]
    detections = [box(0.1, 1.7, 1000, 2000), box(0.0, 0.8, 1000, 2000)]
    matches, unmatched_dets, unmatched_labels = match_detections_to_labels_optimal(
        detections, labels, iou_threshold=0.3)
    assert sorted((d, l) for d, l, _iou in matches) == [(0, 1), (1, 0)]
    assert unmatched_dets == [] and unmatched_labels == []


def test_matching_respects_files_and_threshold():
    labels = [label(0, 1, 1000, 2000, filename='a.wav')]
    detections = [box(0, 1, 1000, 2000, filename='b.wav'), box(0.9, 2, 1000, 2000, filename='a.wav')]
    matches, unmatched_dets, unmatched_labels = match_detections_to_labels_optimal(
        detections, labels, iou_threshold=0.25)
    assert matches == []
    assert sorted(unmatched_dets) == [0, 1] and unmatched_labels == [0]


def test_species_mappings():
    just_bird = config.get_species_mapping('Just-Bird')
    assert just_bird['id_to_ebird'] == {0: 'bird'}
    assert all(code in just_bird['ebird_to_name'] for code in just_bird['id_to_ebird'].values())
    assert set(just_bird['bird_colors']) == set(just_bird['id_to_ebird'])
    assert (just_bird['clip_length'], just_bird['height_width']) == (3, 256)
    # A copy: changing it leaves the configuration alone
    just_bird['id_to_ebird'][0] = 'changed'
    assert config.get_species_mapping('Just-Bird')['id_to_ebird'][0] == 'bird'
    # Birds-With-Labels left BirdBox in 2.3.0
    for gone in ('Birds-With-Labels', 'All-In-One'):
        with pytest.raises(ValueError):
            config.get_species_mapping(gone)


@pytest.mark.parametrize('path, mapping', [
    ('models/Just-Bird_fp32.pt', 'Just-Bird'),
    ('docs/models/Just-Bird_fp16.onnx', 'Just-Bird'),
    ('Just-Bird_int8.tflite', 'Just-Bird'),
])
def test_mapping_from_the_model_file_name(path, mapping):
    assert config.get_species_mapping_for_model(path) == mapping


@pytest.mark.parametrize('path', ['models/All-In-One.pt', 'models/Birds-With-Labels_fp32.pt'])
def test_unknown_model_file_name(path):
    with pytest.raises(ValueError):
        config.get_species_mapping_for_model(path)


def test_annotations_read_the_unknown_class_as_unknown(tmp_path):
    from evaluation.confusion_matrix_analysis import ConfusionMatrixAnalyzer
    from evaluation.f_beta_score_analysis import FBetaScoreAnalyzer
    path = tmp_path / 'labels.csv'
    path.write_text('Filename,Start Time (s),End Time (s),Low Freq (Hz),High Freq (Hz),Species eBird Code\n'
                    'rec.wav,1.0,2.0,1000,4000,????\n'
                    'rec.wav,3.0,4.0,1000,4000,amerob\n')
    # The loaders use no state of the analyzer
    for loaded in (FBetaScoreAnalyzer.load_labels(None, str(path)),
                   ConfusionMatrixAnalyzer.load_labels_csv(None, str(path))):
        assert [l['species'] for l in loaded] == ['unknown', 'amerob']
    assert config.normalize_species_code('????') == config.UNKNOWN_SPECIES == 'unknown'


def test_detection_files_read_the_unknown_class_as_unknown(tmp_path):
    import json
    from evaluation.filter_and_merge_detections import DetectionFilter
    path = tmp_path / 'raw.json'
    path.write_text(json.dumps({'detections': [
        {'species': '????', 'confidence': 0.5, 'alternatives': [{'species': '????', 'confidence': 0.5}]},
        {'species': 'amerob', 'confidence': 0.4}]}))
    dets = DetectionFilter.load_detections(None, str(path))['detections']
    assert [d['species'] for d in dets] == ['unknown', 'amerob']
    assert dets[0]['alternatives'][0]['species'] == 'unknown'
