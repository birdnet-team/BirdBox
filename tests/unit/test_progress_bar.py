# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""The progress bar of detect(): over the windows of a single file, over the files of a folder."""

from concurrent.futures import Future

import pytest

from inference.detect_birds import BirdCallDetector

N_WINDOWS = 5


@pytest.fixture
def detector(tmp_path):
    """A BirdCallDetector with stubbed audio, model and merge; no model is loaded."""
    d = BirdCallDetector.__new__(BirdCallDetector)
    d.verbose = False
    d.num_workers = 1
    d.clip_length = 3
    d.merge_method = 'fusion'
    d.load_audio = lambda path: (None, 32000)
    d.process_audio_to_clips = lambda audio, sr: [{'end_time': 1.5 * i + 3} for i in range(N_WINDOWS)]
    d.detect_in_clip = lambda clip, temp_dir: [{'clip': clip}]
    d.merge_overlapping_detections = lambda detections, **kwargs: detections
    d._close_render_pool = lambda: None

    # For num_workers > 1: rendered in this process, two windows per batch
    def submit(executor, chunk, temp_dir, index):
        futures = []
        for i in range(len(chunk)):
            futures.append(Future())
            futures[-1].set_result(str(tmp_path / f'{index}_{i}.png'))
        return futures

    d._get_cpu_pool = lambda workers: None
    d._infer_batch_size = lambda: 2
    d._submit_render_chunk = submit
    d._yolo_batch_kwargs = lambda size: {}
    d.model = lambda images: list(images)
    d._parse_box_detections = lambda result, clip: [{'clip': clip}]
    return d


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / 'rec.wav'
    path.touch()
    return path


@pytest.mark.parametrize('num_workers', [1, 2])
@pytest.mark.parametrize('folder', [False, True])
def test_one_file_counts_windows(detector, recording, capsys, num_workers, folder):
    detector.num_workers = num_workers
    detections = detector.detect(str(recording.parent if folder else recording))
    out, err = capsys.readouterr()
    assert len(detections) == N_WINDOWS
    assert err.startswith('Analyzing 1 file: rec.wav\n')
    assert 'Windows: 100%' in err
    assert f'{N_WINDOWS}/{N_WINDOWS}' in err
    assert 'Processing files' not in err
    assert out == ''


def test_several_files_count_files(detector, recording, capsys):
    (recording.parent / 'rec2.wav').touch()
    detections = detector.detect(str(recording.parent))
    err = capsys.readouterr().err
    assert len(detections) == 2 * N_WINDOWS
    assert 'Processing files: 100%' in err
    assert '2/2' in err
    assert 'Windows' not in err
    assert 'Analyzing' not in err


@pytest.mark.parametrize('num_workers, bar', [(1, 'Detecting: 100%'), (2, 'Pipeline (2 processes): 100%')])
def test_verbose_keeps_its_bar(detector, recording, capsys, num_workers, bar):
    detector.verbose = True
    detector.num_workers = num_workers
    detector.detect(str(recording))
    err = capsys.readouterr().err
    assert bar in err
    assert 'Windows' not in err
    assert 'Analyzing' not in err


@pytest.mark.parametrize('num_workers', [1, 2])
def test_detect_single_file_stays_silent(detector, recording, capsys, num_workers):
    detector.num_workers = num_workers
    detector.detect_single_file(str(recording))
    out, err = capsys.readouterr()
    assert out == err == ''
