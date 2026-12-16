#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
Detect bird calls in arbitrary-length audio files.

This script loads audio files (WAV, FLAC, OGG, MP3), processes them using the same log-floor
spectrogram pipeline as training, and detects bird calls with BirdBox's Just-Bird models
(DEIM-D-FINE detectors). It returns timestamped detections with species labels and
confidence scores.

Usage:
    python src/inference/detect_birds.py --audio path/to/audio.wav
    python src/inference/detect_birds.py --audio audio.flac --model Just-Bird-N --output-path results
    python src/inference/detect_birds.py --audio audio.mp3 --model models/Just-Bird-S_fp16.onnx --conf 0.3 --verbose
"""

import os
import sys
import argparse
import json
import tempfile
import shutil
import csv
from pathlib import Path
from typing import List, Dict, Tuple, Callable, Optional
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool

# Installed (pip install birdbox), this module is part of the package `birdbox` and uses
# package imports. Run from the repository or imported with src/ on sys.path, it puts
# src/ on sys.path for the top-level imports, as before.
_IN_BIRDBOX_PACKAGE = (__package__ or "").split(".")[0] == "birdbox"
if not _IN_BIRDBOX_PACKAGE:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Spawn workers re-import this file as __mp_main__ when the CLI is the
# program entry point. Skip the model runtimes so worker processes stay CPU-only.
_IS_SPAWN_BOOTSTRAP = (
    __name__ == "__mp_main__"
    or multiprocessing.current_process().name != "MainProcess"
)

# With num_workers > 1 the workers start by spawn and run the top-level code of
# the caller's script again. A script without `if __name__ == "__main__":` then
# creates a detector inside a worker; these messages say how to fix it.
_MAIN_GUARD_HINT = (
    "With num_workers > 1, BirdBox starts its worker processes by spawn, and each "
    "worker runs the top-level code of your script again. Put the code that creates "
    "and runs BirdCallDetector under `if __name__ == \"__main__\":`, or use num_workers=1."
)
_SPAWN_WORKER_ERROR = "BirdCallDetector was created in a spawned worker process. " + _MAIN_GUARD_HINT
_BROKEN_POOL_ERROR = (
    "A BirdBox worker process stopped. " + _MAIN_GUARD_HINT
    + " If your script has that guard, the worker may have run out of memory: try fewer num_workers."
)

if _IS_SPAWN_BOOTSTRAP:
    try:
        from .utils.thread_limits import apply_worker_thread_limits
    except ImportError:
        from utils.thread_limits import apply_worker_thread_limits
    apply_worker_thread_limits(1)

import numpy as np
import librosa
from tqdm import tqdm

try:
    from .utils.spectrogram_render import render_spectrogram_image
    from .utils import clip_images
except ImportError:
    from utils.spectrogram_render import render_spectrogram_image
    from utils import clip_images

if _IN_BIRDBOX_PACKAGE:
    from .. import config
else:
    import config

if not _IS_SPAWN_BOOTSTRAP:
    try:
        from .utils import log_floor
        from .utils.audio_load import load_audio_signal
        from .utils.file_preprocess import preprocess_audio_file_worker
        from .utils.thread_limits import (
            apply_worker_thread_limits,
            configure_parent_inference_threads,
        )
        from .utils.raven_export import save_raven_tables
        from .utils.xeno_canto_export import build_xeno_canto_json
        from .utils.gpu_check import report_gpu_problems
        from .utils.model_assets import resolve_model
        from .utils.model_loading import decode_predictions, is_standalone_onnx, load_network
        from .utils.standalone import StandaloneGraph, resample_to_graph_rate, rows_to_detections
        from .utils.output_paths import (
            algorithm_metadata_json_path,
            format_output_path,
            ensure_output_directory,
            DEFAULT_RESULTS_DIR,
            prepare_results_directory,
            is_default_results_path,
            RAW_DETECTIONS_JSON,
            save_args_yaml,
        )
    except ImportError:
        # If running as script, try relative import
        from utils import log_floor
        from utils.audio_load import load_audio_signal
        from utils.file_preprocess import preprocess_audio_file_worker
        from utils.thread_limits import (
            apply_worker_thread_limits,
            configure_parent_inference_threads,
        )
        from utils.raven_export import save_raven_tables
        from utils.xeno_canto_export import build_xeno_canto_json
        from utils.gpu_check import report_gpu_problems
        from utils.model_assets import resolve_model
        from utils.model_loading import decode_predictions, is_standalone_onnx, load_network
        from utils.standalone import StandaloneGraph, resample_to_graph_rate, rows_to_detections
        from utils.output_paths import (
            algorithm_metadata_json_path,
            format_output_path,
            ensure_output_directory,
            DEFAULT_RESULTS_DIR,
            prepare_results_directory,
            is_default_results_path,
            RAW_DETECTIONS_JSON,
            save_args_yaml,
        )


# Just-Bird has a single class, so time-only song merging chains simultaneous
# calls that sit in different frequency bands. Other mappings keep the time-only
# merger. A negative requested value forces the time-only merger for Just-Bird
# (used when comparing against the historical behavior).
JUST_BIRD_SPECIES_MAPPING = "Just-Bird"
JUST_BIRD_FREQ_IOU = 0.6


def resolve_freq_iou_threshold(
    species_mapping: Optional[str],
    requested: Optional[float],
) -> Optional[float]:
    """
    Frequency-IoU gate for song merging.

    Returns None for the time-only merger. Just-Bird is the only mapping that
    receives a gate. Other mappings ignore ``requested``.
    """
    if species_mapping != JUST_BIRD_SPECIES_MAPPING:
        return None
    if requested is None:
        return JUST_BIRD_FREQ_IOU
    if requested < 0:
        return None
    return requested


def _frequency_iou(low_a: float, high_a: float, low_b: float, high_b: float) -> float:
    """1D IoU of two frequency intervals. Zero when they do not overlap."""
    intersection = min(high_a, high_b) - max(low_a, low_b)
    if intersection <= 0:
        return 0.0
    union = (high_a - low_a) + (high_b - low_b) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def _blank_song(det: Dict, filename: str) -> Dict:
    song = {
        'species': det['species'],
        'species_id': det['species_id'],
        'time_start': det['time_start'],
        'time_end': det['time_end'],
        'avg_confidence': det['confidence'],
        'max_confidence': det['confidence'],
        'detections_merged': det.get('detections_merged', 1),
        'freq_low_hz': det['freq_low_hz'],
        'freq_high_hz': det['freq_high_hz'],
    }
    if filename != '__single_file__':
        song['filename'] = filename
    return song


def _extend_song(song: Dict, det: Dict) -> None:
    # A fused box already stands for several raw detections; count those.
    count = det.get('detections_merged', 1)
    song['time_end'] = max(song['time_end'], det['time_end'])
    song['avg_confidence'] = (
        song['avg_confidence'] * song['detections_merged'] + det['confidence'] * count
    ) / (song['detections_merged'] + count)
    song['max_confidence'] = max(song['max_confidence'], det['confidence'])
    song['detections_merged'] += count
    song['freq_low_hz'] = min(song['freq_low_hz'], det['freq_low_hz'])
    song['freq_high_hz'] = max(song['freq_high_hz'], det['freq_high_hz'])


def _group_detections(detections: List[Dict]) -> Dict:
    """Group by (filename, species_id). Each file has its own timeline at 0."""
    groups = {}
    for det in detections:
        filename = det.get('filename', '__single_file__')
        key = (filename, det['species_id'])
        if key not in groups:
            groups[key] = []
        groups[key].append(det)
    return groups


def _reconstruct_songs_by_time(detections: List[Dict], song_gap_threshold: float) -> List[Dict]:
    """Merge same-species detections whose time gap is within the song gap."""
    merged_songs = []
    for (filename, _species_id), group_detections in _group_detections(detections).items():
        group_detections = sorted(group_detections, key=lambda x: x['time_start'])
        current_song = None
        for det in group_detections:
            if current_song is None:
                current_song = _blank_song(det, filename)
                continue
            gap = det['time_start'] - current_song['time_end']
            if gap <= song_gap_threshold:
                _extend_song(current_song, det)
            else:
                merged_songs.append(current_song)
                current_song = _blank_song(det, filename)
        if current_song is not None:
            merged_songs.append(current_song)
    return sorted(merged_songs, key=lambda x: (x.get('filename', ''), x['time_start']))


def _reconstruct_songs_by_frequency(
    detections: List[Dict],
    song_gap_threshold: float,
    freq_iou_threshold: float,
) -> List[Dict]:
    """
    Merge same-species detections that are close in time and in frequency.

    Several songs of one species can stay open at once, so a low-band call and
    a high-band call that overlap in time remain separate boxes.
    """
    merged_songs = []
    for (filename, _species_id), group_detections in _group_detections(detections).items():
        group_detections = sorted(
            group_detections,
            key=lambda x: (x['time_start'], x['freq_low_hz']),
        )
        active = []
        for det in group_detections:
            still = []
            best = None
            best_score = -1.0
            for song in active:
                if det['time_start'] - song['time_end'] > song_gap_threshold:
                    merged_songs.append(song)
                    continue
                still.append(song)
                score = _frequency_iou(
                    song['freq_low_hz'],
                    song['freq_high_hz'],
                    det['freq_low_hz'],
                    det['freq_high_hz'],
                )
                if score >= freq_iou_threshold and score > best_score:
                    best = song
                    best_score = score
            active = still
            if best is None:
                active.append(_blank_song(det, filename))
            else:
                _extend_song(best, det)
        merged_songs.extend(active)
    return sorted(merged_songs, key=lambda x: (x.get('filename', ''), x['time_start']))


def reconstruct_songs(
    detections: List[Dict],
    song_gap_threshold: float,
    freq_iou_threshold: Optional[float] = None,
) -> List[Dict]:
    """
    Reconstruct continuous bird songs by merging temporally adjacent detections.
    
    Standalone version usable without a BirdCallDetector instance (e.g. in evaluation
    after filtering raw detections by confidence). Matches app/detect_birds workflow:
    filter by confidence first, then merge.
    
    Args:
        detections: List of raw detections (each with time_start, time_end, species_id,
            species, confidence, freq_low_hz, freq_high_hz; optional 'filename' for multi-file)
        song_gap_threshold: Max gap (seconds) between detections to merge into same song
        freq_iou_threshold: If set, also require this frequency IoU before merging.
            None keeps the time-only merger used by multi-species models.
        
    Returns:
        List of merged song segments (with avg_confidence, max_confidence, detections_merged)
    """
    if len(detections) == 0:
        return []
    if freq_iou_threshold is None:
        return _reconstruct_songs_by_time(detections, song_gap_threshold)
    return _reconstruct_songs_by_frequency(
        detections, song_gap_threshold, freq_iou_threshold
    )


# Window fusion (default for Just-Bird). Each call is seen by two
# 50%-overlap windows; the song merge above unions both views, which widens
# boxes and chains fast calls. Fusion instead:
#   1. ownership: keep a box only from the window whose middle half holds its
#      centre (the first window also owns the file start, the last the end).
#      These middles tile the file, so each call is kept once, from its most
#      central view;
#   2. weighted box fusion: boxes of one window that overlap at 2D IoU >= 0.4
#      (the per-window NMS at 0.7 leaves such near-duplicates) are averaged,
#      weighted by confidence, with the strongest member's confidence;
#   3. drop nested boxes: a box with at least 80% of its area inside a larger
#      box of the same species is removed (a syllable inside its phrase box).
#      Neutral on Hawaii val, +0.012 F1 at IoU 0.5 on the held-out site, and
#      about 10-25% fewer boxes. It runs before the join, so a removed box
#      cannot reshape a joined box: dropped after the join, a hidden call
#      could link to a visible one as the gap grew and change its box without
#      any visible box joining it (same scores within 0.002, BirdBox-Train
#      phrase_gap/RESULTS.md);
#   4. join boxes that overlap in time by at least 0.05 s with frequency IoU
#      >= 0.8 (a long call split across windows). The join links pairs of
#      boxes and takes every connected group as one box, repeated on the
#      joined boxes until nothing joins (_link_songs). The former single pass,
#      which compared each box with the growing box of an open song, could
#      split boxes when the gap grew and leave two overlapping boxes in one
#      band (BirdBox-Train phrase_gap/RESULTS.md).
# Chosen on Hawaii val full files and checked on a held-out site; see
# BirdBox-Train training_and_validation/runs/Just-Bird/holdout_ssn/RESULTS.md.
# With phrase_gap above 0, step 4 instead joins boxes closer than phrase_gap
# seconds, with the same frequency IoU >= 0.8: syllables into one phrase box, for
# annotation conventions that box whole phrases. Just-Bird defaults to 0.05 s
# (FUSION_DEFAULT_PHRASE_GAP), other mappings to 0 (off). Only the time rule
# changes with the gap, so the output changes gradually from 0 upwards. The
# former phrase rule, frequency IoU >= 0.3, mostly merged boxes at the same time
# in neighbouring bands: at 0.01 s it cost 0.047 F1 at IoU 0.5 on Hawaii val
# (0.8: 0.003), with no gain on phrase or song labels; see BirdBox-Train
# training_and_validation/runs/Just-Bird/phrase_gap/RESULTS.md.
MERGE_METHODS = ('fusion', 'reconstruct')
# Mappings that use fusion by default: models that box single calls. On
# call-labelled test sets fusion beats the song merge (IoU 0.5 micro F1, former
# single-dataset models: Hawaii 0.582 vs 0.515, Southern-Sierra-Nevada 0.637 vs
# 0.615).
FUSION_SPECIES_MAPPINGS = (JUST_BIRD_SPECIES_MAPPING,)
FUSION_WBF_IOU = 0.4
FUSION_JOIN_GAP = -0.05
FUSION_JOIN_FREQ_IOU = 0.8
FUSION_NESTED_RATIO = 0.8
# Default phrase gap per mapping (0 = off). Just-Bird runs on recordings of
# any annotation convention. A 0.05 s gap, IoU 0.5 micro F1 against off, each
# at its best confidence: Western-US val (song labels, deployed model) 0.230 ->
# 0.230, the Southern Sierra Nevada hold-out (partly phrase labels) 0.387 ->
# 0.391, Hawaii val (call labels) 0.579 -> 0.574.
FUSION_DEFAULT_PHRASE_GAP = {JUST_BIRD_SPECIES_MAPPING: 0.05}
# Default confidence threshold per mapping for direct use. Just-Bird: the best
# IoU 0.5 micro F1 is at 0.13 to 0.14 on Hawaii val and 0.16 on Western-US val;
# 0.15 is within 0.005 of the best there and on the Southern Sierra Nevada
# hold-out (best at 0.08 to 0.09, not used for tuning). Each BirdBox model has its own
# default (config.MODELS: the best F1 at IoU 0.5 on the Hawai'i val recordings); a
# mapping's default is that of the default model (Just-Bird-S).
DEFAULT_CONF = 0.2
MAPPING_DEFAULT_CONF = {JUST_BIRD_SPECIES_MAPPING: config.MODELS[config.DEFAULT_MODEL]['conf']}


def resolve_merge_method(species_mapping: Optional[str], requested: Optional[str]) -> str:
    """'fusion' for the mappings in FUSION_SPECIES_MAPPINGS and 'reconstruct'
    for the others, unless requested."""
    if requested in (None, 'auto'):
        return 'fusion' if species_mapping in FUSION_SPECIES_MAPPINGS else 'reconstruct'
    if requested not in MERGE_METHODS:
        raise ValueError(f"Unknown merge method: {requested}")
    return requested


def resolve_conf(species_mapping: Optional[str], requested: Optional[float] = None,
                 model: Optional[str] = None) -> float:
    """Confidence threshold: the requested value, else the model's default (config.MODELS),
    else the mapping's (MAPPING_DEFAULT_CONF, DEFAULT_CONF for other mappings)."""
    if requested is None and model in config.MODELS:
        requested = config.MODELS[model]['conf']
    if requested is None:
        requested = MAPPING_DEFAULT_CONF.get(species_mapping, DEFAULT_CONF)
    return float(requested)


def resolve_phrase_gap(
    species_mapping: Optional[str],
    merge_method: str,
    requested: Optional[float],
) -> Optional[float]:
    """
    Phrase gap for window fusion: the requested value, else the mapping's
    default (FUSION_DEFAULT_PHRASE_GAP, 0 for other mappings). 0 means off and
    is kept as 0.0, so a saved model_config records it. None for 'reconstruct'.
    """
    if merge_method != 'fusion':
        return None
    if requested is None:
        requested = FUSION_DEFAULT_PHRASE_GAP.get(species_mapping, 0.0)
    return max(float(requested), 0.0)


def _box_iou_2d(a: Dict, b: Dict) -> float:
    t = min(a['time_end'], b['time_end']) - max(a['time_start'], b['time_start'])
    f = min(a['freq_high_hz'], b['freq_high_hz']) - max(a['freq_low_hz'], b['freq_low_hz'])
    if t <= 0 or f <= 0:
        return 0.0
    inter = t * f
    union = (
        (a['time_end'] - a['time_start']) * (a['freq_high_hz'] - a['freq_low_hz'])
        + (b['time_end'] - b['time_start']) * (b['freq_high_hz'] - b['freq_low_hz'])
        - inter
    )
    return inter / union if union > 0 else 0.0


def _owned(det: Dict, file_end: float) -> bool:
    """True if the box centre lies in the part of the file its window owns."""
    if 'clip_start' not in det or 'clip_end' not in det:
        return True
    quarter = (det['clip_end'] - det['clip_start']) / 4
    centre = (det['time_start'] + det['time_end']) / 2
    lo = det['clip_start'] + quarter if det['clip_start'] > 0 else float('-inf')
    hi = det['clip_end'] - quarter if det['clip_end'] < file_end else float('inf')
    return lo <= centre < hi


def _weighted_box_fusion(detections: List[Dict], iou_threshold: float) -> List[Dict]:
    """Greedy clusters by confidence (2D IoU >= threshold), confidence-weighted average."""
    order = sorted(detections, key=lambda d: d['confidence'], reverse=True)
    by_start = sorted(range(len(order)), key=lambda i: order[i]['time_start'])
    starts = [order[i]['time_start'] for i in by_start]
    max_len = max(d['time_end'] - d['time_start'] for d in order)
    assigned = [False] * len(order)
    fused = []
    for i, head in enumerate(order):
        if assigned[i]:
            continue
        assigned[i] = True
        members = [head]
        # Boxes can only overlap if their times overlap.
        lo = int(np.searchsorted(starts, head['time_start'] - max_len, 'left'))
        hi = int(np.searchsorted(starts, head['time_end'], 'right'))
        for j in by_start[lo:hi]:
            if not assigned[j] and _box_iou_2d(head, order[j]) >= iou_threshold:
                assigned[j] = True
                members.append(order[j])
        weights = np.array([m['confidence'] for m in members], dtype=np.float64)
        if weights.sum() <= 0:
            weights = np.ones(len(members))
        box = dict(head)
        for key in ('time_start', 'time_end', 'freq_low_hz', 'freq_high_hz'):
            box[key] = float(np.dot(weights, [m[key] for m in members]) / weights.sum())
        box['confidence'] = head['confidence']
        box['detections_merged'] = len(members)
        fused.append(box)
    return fused


def _link_pass(songs: List[Dict], gap: float, freq_iou: float) -> List[Dict]:
    """
    One pass of the link join over the songs of one file and species: two
    songs are linked when their time gap is at most ``gap`` (negative: they
    overlap by at least -gap) and their frequency IoU is at least
    ``freq_iou``. Every connected group becomes one song (bounding box, max
    confidence, average confidence weighted by detections_merged), in the
    order of its first member.
    """
    n = len(songs)
    if n < 2:
        return songs
    t0 = np.array([s['time_start'] for s in songs])
    t1 = np.array([s['time_end'] for s in songs])
    f0 = np.array([s['freq_low_hz'] for s in songs])
    f1 = np.array([s['freq_high_hz'] for s in songs])
    tgap = np.maximum(t0[:, None], t0[None]) - np.minimum(t1[:, None], t1[None])
    inter = np.minimum(f1[:, None], f1[None]) - np.maximum(f0[:, None], f0[None])
    union = (f1 - f0)[:, None] + (f1 - f0)[None] - inter
    with np.errstate(divide='ignore', invalid='ignore'):
        fiou = np.where((inter > 0) & (union > 0), inter / union, 0.0)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(np.triu((tgap <= gap) & (fiou >= freq_iou), 1))):
        ri, rj = root(int(i)), root(int(j))
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(songs[i])
    linked = []
    for members in groups.values():
        song = dict(members[0])
        count = sum(m['detections_merged'] for m in members)
        song['time_start'] = min(m['time_start'] for m in members)
        song['time_end'] = max(m['time_end'] for m in members)
        song['freq_low_hz'] = min(m['freq_low_hz'] for m in members)
        song['freq_high_hz'] = max(m['freq_high_hz'] for m in members)
        song['max_confidence'] = max(m['max_confidence'] for m in members)
        song['avg_confidence'] = sum(m['avg_confidence'] * m['detections_merged'] for m in members) / count
        song['detections_merged'] = count
        linked.append(song)
    return linked


def _link_songs(songs: List[Dict], gap: float, freq_iou: float) -> List[Dict]:
    """
    Link join of window fusion (step 4): ``_link_pass`` repeated on its own
    output until no song joins any more. A larger gap only adds links, so
    songs merge but never split, and no two songs of one band overlap by more
    than the join allows.
    """
    joined = []
    for _key, group in _group_detections(songs).items():
        linked = sorted(group, key=lambda s: (s['time_start'], s['freq_low_hz']))
        while True:
            again = _link_pass(linked, gap, freq_iou)
            if len(again) == len(linked):
                break
            linked = again
        joined.extend(linked)
    return sorted(joined, key=lambda x: (x.get('filename', ''), x['time_start']))


def _drop_nested(songs: List[Dict], ratio: float) -> List[Dict]:
    """
    Remove boxes that lie at least ``ratio`` of their area inside a larger box
    of the same species and file (window fusion, step 3). Of two boxes of
    equal area, the one with the lower max_confidence (then the later one)
    counts as the inner box.
    """
    kept = []
    for _key, group in _group_detections(songs).items():
        t0 = np.array([s['time_start'] for s in group])
        t1 = np.array([s['time_end'] for s in group])
        f0 = np.array([s['freq_low_hz'] for s in group])
        f1 = np.array([s['freq_high_hz'] for s in group])
        conf = np.array([s['max_confidence'] for s in group])
        area = (t1 - t0) * (f1 - f0)
        index = np.arange(len(group))
        for i, song in enumerate(group):
            inter = (np.clip(np.minimum(t1[i], t1) - np.maximum(t0[i], t0), 0, None)
                     * np.clip(np.minimum(f1[i], f1) - np.maximum(f0[i], f0), 0, None))
            larger = (area > area[i]) | ((area == area[i]) & (
                (conf > conf[i]) | ((conf == conf[i]) & (index < i))))
            inside = (inter >= ratio * area[i]) & larger & (index != i)
            if not inside.any():
                kept.append(song)
    return sorted(kept, key=lambda x: (x.get('filename', ''), x['time_start']))


def file_ends_from_raw(detections: List[Dict]) -> Dict[str, float]:
    """Latest clip_end per filename of a raw (unfiltered) detection list.

    Evaluation filters raw detections by confidence before merging. Taking the
    file end from the unfiltered list keeps window ownership the same as in
    live detection, where the last window is known.
    """
    ends: Dict[str, float] = {}
    for det in detections:
        name = det.get('filename', '__single_file__')
        end = det.get('clip_end', det['time_end'])
        if end > ends.get(name, float('-inf')):
            ends[name] = end
    return ends


def fuse_window_detections(
    detections: List[Dict],
    phrase_gap: Optional[float] = None,
    file_end=None,
) -> List[Dict]:
    """
    Window fusion of raw detections (see the comment above MERGE_METHODS).

    Args:
        detections: Raw detections with clip_start / clip_end (optional
            'filename' for multi-file input). Filter by confidence first.
        phrase_gap: If above 0, join same-band boxes closer than this many
            seconds into one phrase box. None or 0 keeps call-level boxes.
        file_end: End of the last window: a float (one file), a dict of
            filename -> end (file_ends_from_raw), or None to take it per file
            as the latest clip_end among the detections.

    Returns:
        Merged segments in the reconstruct_songs format.
    """
    if len(detections) == 0:
        return []
    fused = []
    for (filename, _species_id), group in _group_detections(detections).items():
        end = file_end.get(filename) if isinstance(file_end, dict) else file_end
        if end is None:
            end = max(d.get('clip_end', d['time_end']) for d in group)
        owned = [d for d in group if _owned(d, end)]
        if owned:
            fused.extend(_blank_song(d, filename) for d in _weighted_box_fusion(owned, FUSION_WBF_IOU))
    kept = _drop_nested(fused, FUSION_NESTED_RATIO)
    join_gap = FUSION_JOIN_GAP if phrase_gap is None or phrase_gap <= 0 else phrase_gap
    return _link_songs(kept, join_gap, FUSION_JOIN_FREQ_IOU)


def merge_detections(
    detections: List[Dict],
    merge_method: str,
    song_gap_threshold: float,
    freq_iou_threshold: Optional[float] = None,
    phrase_gap: Optional[float] = None,
    file_end=None,
) -> List[Dict]:
    """Merge raw detections with 'fusion' or 'reconstruct' (filter by confidence first).

    file_end is passed to fuse_window_detections (float, filename dict or None).
    """
    if merge_method == 'fusion':
        return fuse_window_detections(detections, phrase_gap=phrase_gap, file_end=file_end)
    return reconstruct_songs(detections, song_gap_threshold, freq_iou_threshold=freq_iou_threshold)


def resolve_merge_settings(
    model_config: Dict,
    song_gap: Optional[float] = None,
    freq_iou: Optional[float] = None,
    merge_method: Optional[str] = None,
    phrase_gap: Optional[float] = None,
) -> Dict:
    """
    merge_detections keyword arguments for a raw detections JSON.

    Explicit arguments win, then the JSON model_config, then the defaults
    (fusion for Just-Bird, song merge with gap 0.1 s otherwise; phrase gap
    from resolve_phrase_gap).
    """
    species_mapping = model_config.get('species_mapping')
    if song_gap is None:
        song_gap = float(model_config.get('song_gap_threshold', 0.1))
    if freq_iou is None:
        freq_iou = model_config.get('freq_iou_threshold')
    if merge_method in (None, 'auto'):
        merge_method = model_config.get('merge_method')
    method = resolve_merge_method(species_mapping, merge_method)
    if phrase_gap is None:
        phrase_gap = model_config.get('phrase_gap')
    return {
        'merge_method': method,
        'song_gap_threshold': song_gap,
        'freq_iou_threshold': resolve_freq_iou_threshold(species_mapping, freq_iou),
        'phrase_gap': resolve_phrase_gap(species_mapping, method, phrase_gap),
    }


def describe_merge_settings(settings: Dict) -> str:
    """One-line description of resolve_merge_settings output for logs."""
    if settings['merge_method'] == 'fusion':
        gap = settings['phrase_gap']
        return "fusion" + (f", phrase_gap={gap}s" if gap else ", phrase_gap off")
    freq = settings['freq_iou_threshold']
    return (f"reconstruct, song_gap={settings['song_gap_threshold']}s, "
            f"freq_iou={'time-only' if freq is None else freq}")


# Progress bar over the windows of a single file (detect() without verbose)
WINDOW_BAR = {'desc': "Windows", 'unit': "window"}


class BirdCallDetector:
    """
    Detector for bird calls in audio files.

    This class handles the complete pipeline from audio loading to detection,
    using the same processing approach as training.
    """

    # Frequency range constants (same as in dataset_conversion/get_labels.py)
    MAX_FREQ = 15000  # Hz
    MIN_FREQ = 50     # Hz

    def __init__(self, model_path: Optional[str] = None, species_mapping: Optional[str] = None,
                 conf_threshold: Optional[float] = None,
                 nms_iou_threshold: float = 0.7, song_gap_threshold: float = 0.1,
                 num_workers: int = 1, verbose: bool = True,
                 freq_iou_threshold: Optional[float] = None,
                 merge_method: Optional[str] = None,
                 phrase_gap: Optional[float] = None,
                 model_format: Optional[str] = None,
                 precision: Optional[str] = None,
                 device: Optional[str] = None):
        """
        Initialize the bird call detector.

        Args:
            model_path: A model file (.pt, .onnx, .tflite, or the standalone .onnx), or
                the name of a BirdBox model ('Just-Bird-S', 'Just-Bird-N'), which is
                taken from ./models/, the model cache or the release of this BirdBox
                version (model_assets.resolve_model). None: Just-Bird-S.
            species_mapping: Species mapping of the model ('Just-Bird'). None takes it
                from the model file.
            conf_threshold: Confidence threshold for detections (0-1). None uses the
                model's default (0.45 for Just-Bird-S, 0.35 for Just-Bird-N).
                Pass 0.001 to keep nearly all boxes for evaluation.
            nms_iou_threshold: IoU threshold for the NMS inside each clip (0-1)
            song_gap_threshold: 'reconstruct' merge only. Max gap (seconds) between
                detections to merge into the same song (default: 0.1)
            num_workers: Number of CPU processes for spectrogram features and (when
                detecting a folder) whole-file preprocess (default: 1). The network
                runs in this process, in batches.
            verbose: If True, print per-file details and clip-level progress bars.
                If False, show a single progress bar: over the windows of a
                single file, or over the files of a folder.
            freq_iou_threshold: Just-Bird frequency IoU gate. None uses the Just-Bird
                default. Other species mappings always keep the time-only merger.
                Used by the 'reconstruct' merge only.
            merge_method: 'fusion' (window ownership + weighted box fusion) or
                'reconstruct' (song merge). None / 'auto' picks fusion for
                Just-Bird.
            phrase_gap: Fusion only. Join same-band boxes closer than this many
                seconds into one phrase box. 0 keeps call-level boxes. None uses
                the mapping's default (0.05 s for Just-Bird).
            model_format: With a model name: 'pt' (default), 'onnx', 'tflite' or
                'standalone'.
            precision: With a model name: 'fp32' (pt), 'fp16' or 'int8' (onnx, tflite),
                'fp16' (standalone). None: the first of these per format.
            device: 'cuda' or 'cpu'. None: the GPU if the runtime can use it.
        """
        if _IS_SPAWN_BOOTSTRAP:
            raise RuntimeError(_SPAWN_WORKER_ERROR)
        self.verbose = verbose
        model_path = resolve_model(model_path, model_format, precision, verbose=verbose)
        self.standalone = is_standalone_onnx(model_path)
        if self.standalone:
            self.network = StandaloneGraph(model_path, device)
        else:
            self.network = load_network(model_path, device)
        self.device = self.network.device
        configure_parent_inference_threads(num_workers, self.device)
        if self.network.model_format == "pt":
            report_gpu_problems()  # says why a present NVIDIA GPU is not used or cannot be used
        self.model_path = str(model_path)
        self.model_format = self.network.model_format
        metadata = self.network.metadata
        self.model_name = metadata.get('model') or config.model_name_from_path(model_path)
        known = config.MODELS.get(self.model_name, {})
        if species_mapping is None:
            species_mapping = metadata.get('species_mapping') or known.get('species_mapping') or 'Just-Bird'
        if conf_threshold is None and metadata.get('default_conf') is not None:
            conf_threshold = float(metadata['default_conf'])
        conf_threshold = resolve_conf(species_mapping, conf_threshold, self.model_name)
        self.conf_threshold = conf_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.song_gap_threshold = song_gap_threshold
        self.freq_iou_threshold = resolve_freq_iou_threshold(species_mapping, freq_iou_threshold)
        if self.standalone:
            merge_method = self.network.merge_method
        self.merge_method = resolve_merge_method(species_mapping, merge_method)
        self.phrase_gap = resolve_phrase_gap(species_mapping, self.merge_method, phrase_gap)
        self.num_workers = num_workers
        self._cpu_pool: Optional[ProcessPoolExecutor] = None
        self._cpu_pool_workers: Optional[int] = None
        self.settings = log_floor.get_spectrogram_settings()

        # Load species-specific mappings
        self.species_mapping = species_mapping
        self.species_mappings = config.get_species_mapping(species_mapping)
        self.id_to_ebird = self.species_mappings['id_to_ebird']
        self.bird_colors = self.species_mappings['bird_colors']
        names = self.network.names
        if names and len(names) != len(self.id_to_ebird):
            raise ValueError(
                f"{Path(model_path).name} has {len(names)} classes, the species mapping "
                f"{species_mapping} {len(self.id_to_ebird)}. Pass the mapping the model was trained with."
            )

        # Feature (log-floor) and spectrogram settings (same as training)
        self.colormap = 'inferno'
        self.vmin = 0.0
        self.vmax = 100.0
        self.clip_length = self.species_mappings['clip_length']  # 3 seconds
        self.clip_hop = self.clip_length / 2  # 1.5 seconds (50% overlap)
        self.height_width = self.species_mappings['height_width']  # 256
        self.feature_segment_seconds = self.species_mappings['feature_segment_seconds']  # 60 s compute segments

        # Precompute mel scale range for frequency conversion
        self.max_mel = librosa.hz_to_mel(self.MAX_FREQ, htk=True)
        self.min_mel = librosa.hz_to_mel(self.MIN_FREQ, htk=True)
        self.mel_range = self.max_mel - self.min_mel

        self._log(f"Loaded model: {model_path}" + (f" ({self.model_name})" if self.model_name else ""))
        self._log(f"Format: {'standalone graph' if self.standalone else self.model_format}, device: {self.device}")
        self._log(f"Species mapping: {self.species_mapping}")
        self._log(f"Species count: {len(self.id_to_ebird)}")
        self._log(f"Confidence threshold: {conf_threshold}")
        if not self.standalone:
            self._log(f"NMS IoU threshold: {nms_iou_threshold}")
        self._log(f"Merge method: {self.merge_method}")
        if self.merge_method == 'fusion':
            self._log(f"Phrase gap: {self.phrase_gap}s" if self.phrase_gap else "Phrase gap: off")
        else:
            self._log(f"Song gap threshold: {song_gap_threshold}s")
            if self.freq_iou_threshold is not None:
                self._log(f"Frequency IoU gate (Just-Bird): {self.freq_iou_threshold}")
        if num_workers > 1:
            self._log(
                f"CPU process pool: {num_workers} workers "
                f"(features, multi-file preprocess)"
            )

    def _log(self, *args, **kwargs):
        """Print only when verbose logging is enabled."""
        if self.verbose:
            print(*args, **kwargs)

    def pixels_to_hz(self, y_pixel):
        """
        Convert y-axis pixel coordinates to frequency in Hz.

        This reverses the conversion done in dataset_conversion/get_labels.py (BirdBox-Train repository):
        1. Hz → Mel (HTK) → Normalize [0,1] → Invert y-axis → Pixels [0,256]

        Args:
            y_pixel: Y-coordinate(s) in pixels (0-256, where 0 is top/high freq)

        Returns:
            Frequency in Hz, rounded (an int for a scalar, an int array for an array)
        """
        # Pixel to [0, 1], y-axis un-inverted (in get_labels.py: y_center = 1 - y_center),
        # then mel (HTK, as in training) to Hz
        mel_value = (1.0 - np.asarray(y_pixel, dtype=np.float64) / self.height_width) * self.mel_range + self.min_mel
        freq_hz = np.clip(librosa.mel_to_hz(mel_value, htk=True), self.MIN_FREQ, self.MAX_FREQ)
        rounded = np.rint(freq_hz).astype(np.int64)
        return int(rounded) if rounded.ndim == 0 else rounded

    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file with automatic fallback for compatibility.

        Supports multiple formats: WAV, FLAC, OGG, MP3
        Uses soundfile (fast) with librosa fallback for problematic files.

        Note: Model was trained on WAV files. Lossy formats (MP3, OGG) may affect
        detection performance, especially for faint calls or high frequencies.

        Args:
            audio_path: Path to the audio file

        Returns:
            audio: Audio signal as numpy array
            sr: Sample rate

        Raises:
            Exception: If file cannot be loaded by any method
        """
        self._log(f"\nLoading audio: {audio_path}")

        # Check for lossy formats and warn user
        audio_path_obj = Path(audio_path)
        lossy_formats = {'.mp3', '.ogg'}
        if audio_path_obj.suffix.lower() in lossy_formats:
            self._log("⚠️  Warning: Lossy audio format detected (.mp3 or .ogg)")
            self._log("   Compression can hide faint calls. For best results:")
            self._log("   - Use WAV or FLAC formats")
            self._log("   - If using MP3/OGG, ensure high bitrate (≥256 kbps)")
            self._log("   - Be aware of potential performance degradation for faint/distant calls\n")

        used_fallback = False

        def log_fallback(sf_error: Exception) -> None:
            nonlocal used_fallback
            used_fallback = True
            self._log(f"⚠️  soundfile failed ({sf_error})")
            self._log("   Attempting to load with librosa fallback...")

        audio, sr = load_audio_signal(audio_path, on_fallback=log_fallback)
        if used_fallback:
            self._log("✓ Successfully loaded using librosa fallback")

        duration = len(audio) / sr
        self._log(f"Duration: {duration:.2f} seconds")
        self._log(f"Sample rate: {sr} Hz")
        if used_fallback:
            self._log("(Loaded via librosa fallback)")

        return audio, sr

    def create_spectrogram_image(self, features: np.ndarray, output_path: str):
        """
        Write the spectrogram image of one clip as a PNG file, as in training.

        Detection itself computes the same pixels in memory (clip_images); this
        writes them with matplotlib, for looking at a clip.

        Args:
            features: log-floor features (0..100 image scale)
            output_path: Where to save the image
        """
        render_spectrogram_image(
            features,
            output_path,
            sr=self.settings["sr"],
            hop_length=self.settings["hop_length"],
            colormap=self.colormap,
            vmin=self.vmin,
            vmax=self.vmax,
        )

    def process_audio_to_clips(self, audio: np.ndarray, sr: int) -> List[Dict]:
        """
        Process audio into feature clips with sliding window.

        Args:
            audio: Audio signal
            sr: Sample rate

        Returns:
            List of clips with features and timing information
        """
        self._log(
            "\nComputing log-floor spectrograms "
            + (f"(rolling {self.settings['floor_window']:g} s floor)..." if self.settings['floor_window']
               else "(60 s segment floor, deprecated)...")
        )

        # Inference-specific feature processing that handles continuous audio
        # (unlike training which must avoid cross-boundary clips between chunks)
        executor = None
        workers = 1
        if self.num_workers > 1:
            executor = self._get_cpu_pool(self.num_workers)
            workers = self.num_workers
        clips, _ = log_floor.compute_features_for_inference(
            audio,
            sr,
            segment_length_seconds=self.feature_segment_seconds,
            verbose=self.verbose,
            executor=executor,
            num_workers=workers,
        )

        return clips

    def clip_image(self, clip_data: Dict) -> np.ndarray:
        """The network's input image of one clip, RGB uint8 (256, 256, 3): from its
        'features', or from the colormap 'levels' a worker computed."""
        if 'levels' in clip_data:
            return clip_images.levels_to_image(clip_data['levels'], self.colormap)
        return clip_images.levels_to_image(
            clip_images.colormap_levels(clip_data['features'], self.vmin, self.vmax), self.colormap)

    def _detect_clip_batch(self, clips: List[Dict]) -> List[Dict]:
        """Images, network, NMS and detection dicts for a batch of clips."""
        if not clips:
            return []
        images = clip_images.network_input(self.clip_image(c) for c in clips)
        predictions = self.network(images)
        detections = []
        for (boxes, scores, classes), clip_data in zip(
            decode_predictions(predictions, self.conf_threshold, self.nms_iou_threshold), clips
        ):
            detections.extend(self.boxes_to_detections(boxes, scores, classes, clip_data))
        return detections

    def detect_in_clip(self, clip_data: Dict, temp_dir: Optional[Path] = None) -> List[Dict]:
        """
        Run detection on a single clip.

        Args:
            clip_data: Dictionary with 'features', 'start_time', 'end_time'
            temp_dir: Unused, kept for callers of earlier versions

        Returns:
            List of detections with timing and species information
        """
        if self.standalone:
            raise ValueError("The standalone graph detects whole recordings; use detect() or a network file")
        return self._detect_clip_batch([clip_data])

    def boxes_to_detections(self, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray,
                            clip_data: Dict) -> List[Dict]:
        """
        Detection dicts of one clip's boxes (xyxy in pixels of the 256x256 image).

        Time from x, frequency from y (pixels_to_hz); boxes that lie in the silence
        padded after a short file are dropped or cut at its end.
        Thread-safe: only reads immutable instance attributes (clip_length, id_to_ebird, etc.).
        """
        detections = []
        if len(boxes) == 0:
            return detections
        boxes = np.asarray(boxes, dtype=np.float64)
        image_width = 256
        starts = clip_data['start_time'] + boxes[:, 0] / image_width * self.clip_length
        ends = clip_data['start_time'] + boxes[:, 2] / image_width * self.clip_length
        # y1 (top of box) = high frequency, y2 (bottom of box) = low frequency
        highs = self.pixels_to_hz(boxes[:, 1])
        lows = self.pixels_to_hz(boxes[:, 3])
        # Silence padding extends a short file to one full clip.
        # Keep only the part that overlaps the original audio.
        content_end = clip_data.get('content_end_time')
        for start, end, low, high, conf, cls in zip(starts, ends, lows, highs, scores, classes):
            start, end = float(start), float(end)
            if content_end is not None:
                if start >= content_end:
                    continue
                if end > content_end:
                    end = content_end
                if end <= start:
                    continue
            cls = int(cls)
            detections.append({
                'species': self.id_to_ebird.get(cls, f"unknown_{cls}"),
                'species_id': cls,
                'confidence': float(conf),
                'time_start': start,
                'time_end': end,
                'freq_low_hz': int(low),
                'freq_high_hz': int(high),
                'clip_start': clip_data['start_time'],
                'clip_end': clip_data['end_time'],
            })
        return detections

    def _get_cpu_pool(self, num_workers: int) -> ProcessPoolExecutor:
        """Reuse a spawn process pool across files so workers are not respawned."""
        if self._cpu_pool is not None and self._cpu_pool_workers != num_workers:
            self._close_cpu_pool()
        if self._cpu_pool is None:
            ctx = multiprocessing.get_context("spawn")
            self._cpu_pool = ProcessPoolExecutor(
                max_workers=num_workers,
                mp_context=ctx,
                initializer=apply_worker_thread_limits,
                initargs=(1,),
            )
            self._cpu_pool_workers = num_workers
        return self._cpu_pool

    def _close_cpu_pool(self) -> None:
        """Shut down CPU workers if they were started."""
        if self._cpu_pool is not None:
            self._cpu_pool.shutdown(wait=True)
            self._cpu_pool = None
            self._cpu_pool_workers = None

    def _close_render_pool(self) -> None:
        """Backward-compatible alias used by detect() cleanup."""
        self._close_cpu_pool()

    def _infer_batch_size(self) -> int:
        """Clips per network call (the network splits them further if its input has a fixed batch)."""
        return max(64, self.num_workers * 4)

    def _detect_clips(self, clips: List[Dict], progress_callback=None, window_bar: bool = False) -> List[Dict]:
        """Detect in all clips of a file, a batch at a time."""
        batch_size = self._infer_batch_size()
        all_detections = []
        progress_bar = None
        if progress_callback is None:
            bar = WINDOW_BAR if window_bar else {'desc': "Detecting"}
            progress_bar = tqdm(total=len(clips), disable=not (self.verbose or window_bar),
                                dynamic_ncols=True, **bar)
        try:
            for start in range(0, len(clips), batch_size):
                chunk = clips[start:start + batch_size]
                all_detections.extend(self._detect_clip_batch(chunk))
                done = start + len(chunk)
                if progress_callback:
                    progress_callback(done, len(clips), f"Detecting bird calls in {self.clip_length} second clips...")
                elif progress_bar is not None:
                    progress_bar.update(len(chunk))
        finally:
            if progress_bar is not None:
                progress_bar.close()
        return all_detections

    def merge_overlapping_detections(
        self,
        detections: List[Dict],
        merge_mode: str = 'reconstruct',
        file_end: Optional[float] = None,
    ) -> List[Dict]:
        """
        Merge detections using different strategies.
        
        Args:
            detections: List of all detections from all clips
            merge_mode: Strategy for merging
                - 'nms': Traditional NMS to remove duplicates (keeps highest confidence)
                - 'reconstruct': the detector's merge_method ('fusion' or the song merge)
            file_end: End of the file's last window (fusion ownership). None takes
                the latest clip_end among the detections.
            
        Returns:
            Filtered/merged list of detections
        """
        if len(detections) == 0:
            return []
        
        if merge_mode == 'nms':
            return self._merge_with_nms(detections)
        elif merge_mode == 'reconstruct':
            return self._reconstruct_songs(detections, file_end=file_end)
        else:
            raise ValueError(f"Unknown merge_mode: {merge_mode}")
    
    def _merge_with_nms(self, detections: List[Dict]) -> List[Dict]:
        """
        Traditional NMS: Remove duplicate detections from overlapping windows.
        Keeps the detection with highest confidence.
        """
        # Sort by confidence (highest first)
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        keep = []
        
        for detection in detections:
            should_keep = True
            
            for kept in keep:
                # Only compare detections of the same species
                if detection['species_id'] != kept['species_id']:
                    continue
                
                # Calculate temporal IoU
                time_overlap_start = max(detection['time_start'], kept['time_start'])
                time_overlap_end = min(detection['time_end'], kept['time_end'])
                
                if time_overlap_start < time_overlap_end:
                    overlap_duration = time_overlap_end - time_overlap_start
                    detection_duration = detection['time_end'] - detection['time_start']
                    kept_duration = kept['time_end'] - kept['time_start']
                    
                    intersection = overlap_duration
                    union = detection_duration + kept_duration - intersection
                    iou = intersection / union if union > 0 else 0
                    
                    if iou > self.nms_iou_threshold:
                        should_keep = False
                        break
            
            if should_keep:
                keep.append(detection)
        
        # Sort by time
        keep = sorted(keep, key=lambda x: x['time_start'])
        return keep
    
    def _reconstruct_songs(self, detections: List[Dict], file_end: Optional[float] = None) -> List[Dict]:
        """
        Merge the overlapping windows' detections with the detector's merge method.
        Delegates to module-level merge_detections for consistency with evaluation.
        """
        return merge_detections(
            detections,
            self.merge_method,
            self.song_gap_threshold,
            freq_iou_threshold=self.freq_iou_threshold,
            phrase_gap=self.phrase_gap,
            file_end=file_end,
        )
    
    def detect_multiple_files(self, audio_paths: List[str], output_path: str = None, output_formats: List[str] = None, no_merge: bool = False) -> List[Dict]:
        """
        Detect bird calls in multiple audio files.
        
        Args:
            audio_paths: List of paths to WAV files
            output_path: Optional output directory for result files
            output_formats: One or more output formats - 'json-with-algorithm-metadata',
                'simplified-csv', 'xeno-canto-annota-json', 'raven-selection-table', or 'all'
            no_merge: If True, return raw (unmerged) detections; add filename to each for later merge.
            
        Returns:
            List of all detections from all files with timing and species information
        """
        if output_formats is None:
            output_formats = ['json-with-algorithm-metadata']

        self._log(f"\nProcessing {len(audio_paths)} audio files...")

        if self.num_workers > 1 and len(audio_paths) > 1 and not self.standalone:
            all_detections = self._detect_files_parallel(audio_paths, no_merge=no_merge)
        else:
            all_detections = self._detect_files_sequential(audio_paths, no_merge=no_merge)
        
        self._log(f"\n{'='*60}")
        self._log(f"TOTAL DETECTIONS ACROSS ALL FILES: {len(all_detections)}")
        self._log(f"{'='*60}")
        
        # Save results if output path is specified
        if output_path and all_detections:
            self.save_results(
                all_detections,
                output_path,
                audio_paths[0] if audio_paths else None,
                output_formats,
                no_merge=no_merge,
            )
        
        return all_detections

    def _attach_file_metadata(self, detections: List[Dict], audio_path: str) -> List[Dict]:
        filename = Path(audio_path).name
        for detection in detections:
            detection['filename'] = filename
            detection['file_path'] = str(audio_path)
        return detections

    def _report_file_error(self, audio_path: str, error: Exception) -> None:
        err = f"Error processing {audio_path}: {error}"
        if self.verbose:
            print(err)
        else:
            tqdm.write(err)

    def _detect_files_sequential(self, audio_paths: List[str], no_merge: bool = False) -> List[Dict]:
        all_detections = []
        path_iter = audio_paths
        if not self.verbose:
            path_iter = tqdm(audio_paths, desc="Processing files", unit="file", dynamic_ncols=True)

        for i, audio_path in enumerate(path_iter, 1):
            self._log(f"\n{'='*60}")
            self._log(f"Processing file {i}/{len(audio_paths)}: {Path(audio_path).name}")
            self._log(f"{'='*60}")
            try:
                file_detections = self.detect_single_file(audio_path, no_merge=no_merge)
                self._attach_file_metadata(file_detections, audio_path)
                all_detections.extend(file_detections)
                self._log(f"Found {len(file_detections)} detections in this file")
            except Exception as e:
                self._report_file_error(audio_path, e)
                continue
        return all_detections

    def _detect_files_parallel(self, audio_paths: List[str], no_merge: bool = False) -> List[Dict]:
        """
        Preprocess many files in the CPU pool (load, features, colormap levels).
        The network stays in the parent and runs as each file's clips are ready.
        """
        num_workers = min(self.num_workers, len(audio_paths))
        self._log(
            f"Preprocessing files with {num_workers} processes "
            f"(batched inference in parent)..."
        )
        executor = self._get_cpu_pool(num_workers)
        per_file: List[Optional[List[Dict]]] = [None] * len(audio_paths)

        jobs = [{
            "audio_path": audio_path,
            "feature_segment_seconds": self.feature_segment_seconds,
            "vmin": self.vmin,
            "vmax": self.vmax,
        } for audio_path in audio_paths]

        in_flight = {}
        job_iter = enumerate(jobs)

        def submit_more():
            while len(in_flight) < num_workers:
                try:
                    index, job = next(job_iter)
                except StopIteration:
                    break
                future = executor.submit(preprocess_audio_file_worker, job)
                in_flight[future] = index

        submit_more()
        progress_bar = None
        if not self.verbose:
            progress_bar = tqdm(
                total=len(audio_paths),
                desc="Processing files",
                unit="file",
                dynamic_ncols=True,
            )

        while in_flight:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                index = in_flight.pop(future)
                audio_path = audio_paths[index]
                result = future.result()
                try:
                    if result["error"]:
                        raise Exception(result["error"])
                    clips = result["clips"]
                    file_detections = []
                    for start in range(0, len(clips), self._infer_batch_size()):
                        file_detections.extend(self._detect_clip_batch(clips[start:start + self._infer_batch_size()]))
                    if not no_merge:
                        file_end = max((c["end_time"] for c in clips), default=None)
                        file_detections = self.merge_overlapping_detections(
                            file_detections, merge_mode='reconstruct', file_end=file_end
                        )
                    self._attach_file_metadata(file_detections, audio_path)
                    per_file[index] = file_detections
                    self._log(
                        f"Found {len(file_detections)} detections in {Path(audio_path).name}"
                    )
                except Exception as e:
                    self._report_file_error(audio_path, e)
                    per_file[index] = []
                submit_more()
                if progress_bar is not None:
                    progress_bar.update(1)

        if progress_bar is not None:
            progress_bar.close()

        all_detections = []
        for file_detections in per_file:
            if file_detections:
                all_detections.extend(file_detections)
        return all_detections

    def detect_single_file(
        self,
        audio_path: str,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        no_merge: bool = False
    ) -> List[Dict]:
        """
        Detect bird calls in a single audio file (renamed from detect method).

        Args:
            audio_path: Path to the WAV file
            progress_callback: Optional callback function(current, total, message) for progress updates
            no_merge: If True, return raw (unmerged) detections for later filter-then-merge (e.g. F-score sweep).

        Returns:
            List of detections with timing and species information (merged or raw per no_merge)
        """
        return self._detect_file(audio_path, progress_callback, no_merge=no_merge)

    def _detect_file_standalone(self, audio_path: str, no_merge: bool = False) -> List[Dict]:
        """The standalone graph on a whole recording: it returns merged detections."""
        if no_merge:
            raise ValueError(
                "The standalone graph returns merged detections only. For raw detections "
                "(--no-merge) use a network file (.pt, .onnx or .tflite) of the same model."
            )
        audio, sr = self.load_audio(audio_path)
        audio = resample_to_graph_rate(audio, sr)
        gap = self.phrase_gap if self.merge_method == 'fusion' else self.song_gap_threshold
        rows = self.network(audio, self.conf_threshold, gap or 0.0)
        names = self.network.names or self.id_to_ebird
        detections = rows_to_detections(rows, names)
        self._log(f"Final count: {len(detections)} merged detections (standalone graph)")
        return detections

    def _detect_file(
        self,
        audio_path: str,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        no_merge: bool = False,
        window_bar: bool = False,
    ) -> List[Dict]:
        """detect_single_file(); window_bar shows the bar over the file's windows also when not verbose."""
        if self.standalone:
            return self._detect_file_standalone(audio_path, no_merge)

        # Load audio
        audio, sr = self.load_audio(audio_path)

        # Process to clips
        clips = self.process_audio_to_clips(audio, sr)

        # Run detection on each clip, a batch at a time
        self._log(f"\nRunning detection on {len(clips)} clips...")
        all_detections = self._detect_clips(clips, progress_callback, window_bar)

        self._log(f"\nFound {len(all_detections)} raw detections")

        if no_merge:
            return all_detections

        # Merge detections with the detector's merge method
        if progress_callback:
            progress_callback(len(clips), len(clips), "Merging detections...")
        self._log(f"Merging detections ({self.merge_method})...")
        file_end = max((c['end_time'] for c in clips), default=None)
        final_detections = self.merge_overlapping_detections(
            all_detections, merge_mode='reconstruct', file_end=file_end
        )

        self._log(f"Final count: {len(final_detections)} merged detections")

        return final_detections

    def detect(self, audio_path: str, output_path: str = None, output_formats: List[str] = None, no_merge: bool = False) -> List[Dict]:
        """
        Detect bird calls in an audio file or directory.
        
        Supports WAV, FLAC, OGG, and MP3 formats.
        
        Args:
            audio_path: Path to audio file or directory containing audio files
            output_path: Optional output directory for result files
            output_formats: One or more output formats - 'json-with-algorithm-metadata',
                'simplified-csv', 'xeno-canto-annota-json', 'raven-selection-table', or 'all'
            no_merge: If True, save raw (unmerged) detections for filter-then-merge workflows (e.g. F-score sweep).
            
        Returns:
            List of detections with timing and species information
        """
        if output_formats is None:
            output_formats = ['json-with-algorithm-metadata']
        if no_merge and self.standalone:
            raise ValueError(
                "The standalone graph returns merged detections only. For raw detections "
                "(--no-merge) use a network file (.pt, .onnx or .tflite) of the same model."
            )
        # Find all audio files
        audio_files = find_audio_files(audio_path, verbose=self.verbose)
        
        if not audio_files:
            print("No audio files found to process")
            return []
        if output_path:
            Path(output_path).mkdir(parents=True, exist_ok=True)

        try:
            if len(audio_files) == 1:
                # Single file: a file-level bar would stay at 0/1, so the bar counts windows
                if not self.verbose:
                    # On stderr, like the bar
                    tqdm.write(f"Analyzing 1 file: {Path(audio_files[0]).name}", file=sys.stderr)
                detections = self._detect_file(audio_files[0], no_merge=no_merge, window_bar=not self.verbose)
                if output_path:
                    self.save_results(
                        detections,
                        output_path,
                        audio_files[0],
                        output_formats,
                        no_merge=no_merge,
                    )
                return detections
            else:
                # Multiple files - use new batch processing
                return self.detect_multiple_files(audio_files, output_path, output_formats, no_merge=no_merge)
        except BrokenProcessPool as e:
            raise RuntimeError(_BROKEN_POOL_ERROR) from e
        finally:
            self._close_render_pool()
    
    def _convert_to_json_serializable(self, obj):
        """
        Convert numpy types and other non-JSON-serializable objects to standard Python types.
        """
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._convert_to_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_json_serializable(item) for item in obj]
        else:
            return obj

    def save_detections(self, detections: List[Dict], output_path: str, audio_path: str = None):
        """
        Save detections to JSON file.
        
        Args:
            detections: List of detections
            output_path: Path to save JSON file
            audio_path: Original audio file path (for metadata, optional for multi-file)
        """
        # Determine if this is multi-file output
        is_multi_file = any('filename' in det for det in detections)
        
        if is_multi_file:
            # Multi-file output
            unique_files = list(set(det.get('file_path', 'unknown') for det in detections))
            output = {
                'audio_files': unique_files,
                'file_count': len(unique_files),
                'model_config': {
                    'model': self.model_path,
                    **({'model_name': self.model_name} if self.model_name else {}),
                    'model_format': 'standalone' if self.standalone else self.model_format,
                    'confidence_threshold': self.conf_threshold,
                    'nms_iou_threshold': self.nms_iou_threshold,
                    'song_gap_threshold': self.song_gap_threshold,
                    'species_mapping': self.species_mapping,
                    'merge_method': self.merge_method,
                    'floor_window_seconds': self.settings['floor_window'] or 'segment',
                    **(
                        {'freq_iou_threshold': self.freq_iou_threshold}
                        if self.freq_iou_threshold is not None else {}
                    ),
                    **({'phrase_gap': self.phrase_gap} if self.phrase_gap is not None else {}),
                },
                'detection_count': len(detections),
                'detections': detections
            }
        else:
            # Single file output
            output = {
                'audio_file': str(audio_path) if audio_path else 'unknown',
                'model_config': {
                    'model': self.model_path,
                    **({'model_name': self.model_name} if self.model_name else {}),
                    'model_format': 'standalone' if self.standalone else self.model_format,
                    'confidence_threshold': self.conf_threshold,
                    'nms_iou_threshold': self.nms_iou_threshold,
                    'song_gap_threshold': self.song_gap_threshold,
                    'species_mapping': self.species_mapping,
                    'merge_method': self.merge_method,
                    'floor_window_seconds': self.settings['floor_window'] or 'segment',
                    **(
                        {'freq_iou_threshold': self.freq_iou_threshold}
                        if self.freq_iou_threshold is not None else {}
                    ),
                    **({'phrase_gap': self.phrase_gap} if self.phrase_gap is not None else {}),
                },
                'detection_count': len(detections),
                'detections': detections
            }
        
        # Convert all numpy types to JSON-serializable types
        output = self._convert_to_json_serializable(output)
        
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)
        
        print(f"\nSaved detections to: {output_path}")
    
    def save_detections_csv(self, detections: List[Dict], output_path: str, audio_path: str = None):
        """
        Save detections to CSV file in the same format as annotations.csv.
        
        Args:
            detections: List of detections
            output_path: Path to save CSV file
            audio_path: Original audio file path (for metadata, optional for multi-file)
        """
        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Write header (same as annotations.csv, plus Confidence)
            writer.writerow(['Filename', 'Start Time (s)', 'End Time (s)', 'Low Freq (Hz)', 'High Freq (Hz)', 'Species eBird Code', 'Confidence'])
            
            # Write detection data
            for det in detections:
                # Use filename from detection if available (for multi-file), otherwise use audio_path
                if 'filename' in det:
                    filename = det['filename']
                elif audio_path:
                    filename = Path(audio_path).name
                else:
                    filename = 'unknown'
                
                # Merged detections have avg_confidence; raw have confidence
                confidence = det['avg_confidence'] if 'detections_merged' in det else det['confidence']
                
                writer.writerow([
                    filename,
                    f"{det['time_start']:.1f}",
                    f"{det['time_end']:.1f}",
                    round(det['freq_low_hz']),
                    round(det['freq_high_hz']),
                    det['species'],
                    f"{confidence:.3f}"
                ])
        
        print(f"\nSaved detections to CSV: {output_path}")

    def save_detections_raven_txt(self, detections: List[Dict], output_path: str, audio_path: str = None):
        """
        Save detections as Raven Selection Tables (.txt, tab-separated).

        Single-file mode writes one .txt file.
        Multi-file mode writes one .txt file per source audio into a directory.

        Args:
            detections: List of detections
            output_path: Output directory (multi-file Raven tables go in a raven/ subdirectory)
            audio_path: Original audio file path (optional for multi-file)
        """
        output_dir = Path(output_path)
        written = save_raven_tables(
            detections,
            single_file_path=format_output_path(str(output_dir), 'raven-selection-table'),
            multi_file_dir=output_dir / 'raven',
        )
        if written.is_dir():
            print(f"\nSaved Raven Selection Tables to directory: {written}")
        else:
            print(f"\nSaved Raven Selection Table: {written}")

    def save_detections_xc_json(self, detections: List[Dict], output_path: str, audio_path: str = None):
        """
        Save detections to Xeno-Canto Annota-JSON.

        Args:
            detections: List of detections
            output_path: Path to save Xeno-Canto Annota-JSON file
            audio_path: Original audio file path (for metadata, optional for multi-file)
        """
        output = build_xeno_canto_json(
            detections,
            audio_path=audio_path,
            species_mappings=self.species_mappings,
        )

        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)

        print(f"\nSaved detections to Xeno-Canto Annota-JSON: {output_path}")
    
    def save_results(
        self,
        detections: List[Dict],
        output_path: str,
        audio_path: str = None,
        output_formats: List[str] = None,
        no_merge: bool = False,
    ):
        """
        Save detections in the specified format(s).
        
        Args:
            detections: List of detections
            output_path: Output directory for result files
            audio_path: Original audio file path (for metadata, optional for multi-file)
            output_formats: One or more output formats - 'json-with-algorithm-metadata',
                'simplified-csv', 'xeno-canto-annota-json', 'raven-selection-table', or 'all'
            no_merge: If True, write only raw_detections.json (evaluation pipeline).
        """
        if output_formats is None:
            output_formats = ['json-with-algorithm-metadata']

        if no_merge:
            self.save_detections(
                detections,
                str(algorithm_metadata_json_path(output_path, raw=True)),
                audio_path,
            )
            return

        use_all = 'all' in output_formats
        if use_all or 'json-with-algorithm-metadata' in output_formats:
            self.save_detections(
                detections,
                str(algorithm_metadata_json_path(output_path, raw=False)),
                audio_path,
            )

        if use_all or 'simplified-csv' in output_formats:
            self.save_detections_csv(
                detections,
                str(format_output_path(output_path, 'simplified-csv')),
                audio_path,
            )

        if use_all or 'xeno-canto-annota-json' in output_formats:
            self.save_detections_xc_json(
                detections,
                str(format_output_path(output_path, 'xeno-canto-annota-json')),
                audio_path,
            )

        if use_all or 'raven-selection-table' in output_formats:
            self.save_detections_raven_txt(detections, output_path, audio_path)
    
    def print_summary(self, detections: List[Dict]):
        """Print a summary of detections."""
        if len(detections) == 0:
            print("\nNo bird calls detected.")
            return
        
        print(f"\n{'='*80}")
        print("DETECTION SUMMARY")
        print(f"{'='*80}")
        
        # Group by species
        species_counts = {}
        for det in detections:
            species = det['species']
            if species not in species_counts:
                species_counts[species] = []
            species_counts[species].append(det)
        
        print(f"\nTotal detections: {len(detections)}")
        print(f"Species detected: {len(species_counts)}")
        
        # Check if these are reconstructed songs (have 'detections_merged' field)
        is_reconstructed = 'detections_merged' in detections[0] if detections else False
        
        print()
        
        for species, dets in sorted(species_counts.items()):
            print(f"{species}: {len(dets)} {'merged detections' if is_reconstructed else 'detections'}")
            
            for det in dets[:5]:  # Show first 5 for each species
                duration = det['time_end'] - det['time_start']
                
                if is_reconstructed:
                    print(f"  {det['time_start']:6.2f}s - {det['time_end']:6.2f}s "
                          f"({duration:5.2f}s duration, "
                          f"{det['detections_merged']:2d} raw boxes merged, "
                          f"avg conf: {det['avg_confidence']:.3f}, "
                          f"max conf: {det['max_confidence']:.3f})")
                else:
                    print(f"  {det['time_start']:6.2f}s - {det['time_end']:6.2f}s "
                          f"(confidence: {det['confidence']:.3f})")
            
            if len(dets) > 5:
                print(f"  ... and {len(dets) - 5} more")
            
            # Print statistics for this species
            if is_reconstructed:
                durations = [d['time_end'] - d['time_start'] for d in dets]
                merged_counts = [d['detections_merged'] for d in dets]
                print(f"  Stats: avg duration {sum(durations)/len(durations):.2f}s, "
                      f"avg raw boxes merged {sum(merged_counts)/len(merged_counts):.1f}")
            
            print()


def find_audio_files(audio_path: str, verbose: bool = True) -> List[str]:
    """
    Find all supported audio files in the given path (file or directory).
    
    Supported formats: WAV, FLAC, OGG, MP3
    
    Args:
        audio_path: Path to a single audio file or directory containing audio files
        verbose: If True, print how many files were found in a directory
        
    Returns:
        Sorted list of paths to audio files (relative if audio_path is relative)
    """
    # Supported audio extensions (soundfile supports these natively)
    SUPPORTED_EXTENSIONS = {'.wav', '.flac', '.ogg', '.mp3'}
    
    audio_path_obj = Path(audio_path)
    
    if audio_path_obj.is_file():
        # Single file
        if audio_path_obj.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [str(audio_path_obj)]
        else:
            print(f"Warning: {audio_path} is not a supported audio file format. Supported: WAV, FLAC, OGG, MP3")
            return []
    
    elif audio_path_obj.is_dir():
        # Directory - find all supported audio files recursively
        # One pass with a case-insensitive suffix check: globbing '*.wav' and
        # '*.WAV' separately lists each file twice where file names ignore case
        # (Windows, macOS) and misses mixed case such as '.Wav'.
        audio_files = sorted(
            str(audio_file)
            for audio_file in audio_path_obj.rglob('*')
            if audio_file.suffix.lower() in SUPPORTED_EXTENSIONS and audio_file.is_file()
        )
        if verbose:
            print(f"Found {len(audio_files)} audio files in directory: {audio_path}")
        return audio_files
    
    else:
        print(f"Error: {audio_path} is neither a file nor a directory")
        return []


def main():
    parser = argparse.ArgumentParser(
        description="Detect bird calls in audio files with BirdBox's Just-Bird models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic detection (single file) with Just-Bird-S, the default model - supports WAV, FLAC, OGG, MP3
  python src/inference/detect_birds.py --audio recording.wav

  # Process entire folder of audio files, all output formats
  python src/inference/detect_birds.py --audio /path/to/audio/folder --output-path results --output-format all

  # The small, fast model, as ONNX with fp16 weights
  python src/inference/detect_birds.py --audio recording.flac --model Just-Bird-N --format onnx

  # A model file
  python src/inference/detect_birds.py --audio recording.wav --model models/Just-Bird-S_fp32.pt

  # The standalone graph (audio in, merged detections out)
  python src/inference/detect_birds.py --audio recording.wav --model Just-Bird-S --format standalone

  # Save results to simplified CSV
  python src/inference/detect_birds.py --audio recording.mp3 --output-path results --output-format simplified-csv

  # Save selected formats (space-separated)
  python src/inference/detect_birds.py --audio recording.wav --output-path results --output-format json-with-algorithm-metadata raven-selection-table

  # Adjust thresholds
  python src/inference/detect_birds.py --audio audio.wav --conf 0.5 --nms-iou 0.6

  # Verbose per-file logging
  python src/inference/detect_birds.py --audio /path/to/audio/folder --verbose

A model name (Just-Bird-S, Just-Bird-N) is taken from ./models/, the model cache or the
release of this BirdBox version (downloaded once, SHA-256 checked).
        """
    )

    parser.add_argument(
        '--audio',
        type=str,
        required=True,
        help='Path to audio file (WAV/FLAC/OGG/MP3) or directory containing audio files'
    )

    parser.add_argument(
        '--model',
        type=str,
        default=config.DEFAULT_MODEL,
        help=(
            f'A BirdBox model ({", ".join(config.MODELS)}; default: {config.DEFAULT_MODEL}) '
            'or a model file (.pt, .onnx, .tflite, or a standalone .onnx)'
        ),
    )

    parser.add_argument(
        '--format',
        dest='model_format',
        choices=list(config.MODEL_FORMATS),
        default=None,
        help=(
            f'With a model name: the file format (default: {config.DEFAULT_FORMAT}). '
            'pt: PyTorch (TorchScript), on the GPU if PyTorch has CUDA. onnx: ONNX Runtime. '
            'tflite: LiteRT, CPU. standalone: the whole pipeline in one ONNX graph.'
        ),
    )

    parser.add_argument(
        '--precision',
        choices=['fp32', 'fp16', 'int8'],
        default=None,
        help=(
            'With a model name: the stored weights. pt: fp32; onnx and tflite: fp16 (default) or '
            'int8 (Just-Bird-S); standalone: fp16. Every format computes in float32.'
        ),
    )

    parser.add_argument(
        '--device',
        choices=['cuda', 'cpu'],
        default=None,
        help='Run the network on the GPU (cuda) or the CPU. Default: the GPU if the runtime can use it.',
    )

    parser.add_argument(
        '--species-mapping',
        type=str,
        default=None,
        choices=sorted(config.SPECIES_MAPPING),
        help='Species mapping the model was trained with (default: from the model file)'
    )

    parser.add_argument(
        '--output-path',
        type=str,
        default=None,
        help=(
            f'Output directory for result files (default: {DEFAULT_RESULTS_DIR}; '
            'auto-versions to results/run_N if results/ already has outputs).'
        ),
    )
    
    parser.add_argument(
        '--output-format',
        nargs='+',
        choices=[
            'json-with-algorithm-metadata',
            'simplified-csv',
            'xeno-canto-annota-json',
            'raven-selection-table',
            'all',
        ],
        default=['json-with-algorithm-metadata'],
        help=(
            'One or more output formats (space-separated): json-with-algorithm-metadata, '
            'simplified-csv, xeno-canto-annota-json, raven-selection-table, or all'
        )
    )
    
    parser.add_argument(
        '--conf',
        type=float,
        default=None,
        help=('Confidence threshold for detections (default: the model\'s, '
              + ', '.join(f"{m} {v['conf']}" for m, v in config.MODELS.items()) + ')')
    )
    
    # this value can be further explored
    parser.add_argument(
        '--nms-iou',
        type=float,
        default=0.7,
        help='IoU threshold for the NMS inside each clip (default: 0.7)'
    )
    
    # this value can be further explored
    parser.add_argument(
        '--song-gap',
        type=float,
        default=0.1,
        help='Max gap (seconds) between detections to merge into same song (default: 0.1)'
    )

    parser.add_argument(
        '--freq-iou',
        type=float,
        default=None,
        help=(
            'Just-Bird only. Minimum frequency IoU required to merge two detections '
            f'of class bird into one song (default: {JUST_BIRD_FREQ_IOU}). '
            'Pass a negative value to use the time-only merger. '
            'Ignored for every other species mapping.'
        ),
    )

    parser.add_argument(
        '--merge',
        choices=['auto', *MERGE_METHODS],
        default='auto',
        help=(
            'How detections from the 50%%-overlap windows are merged. fusion: keep each '
            'box from the window that sees it most centrally, average near-duplicates, '
            'join only overlapping boxes (tighter boxes). reconstruct: song merge with '
            '--song-gap / --freq-iou. auto (default): fusion for Just-Bird.'
        ),
    )

    parser.add_argument(
        '--phrase-gap',
        type=float,
        default=None,
        metavar='SECONDS',
        help=(
            'Fusion only. Join same-band boxes closer than SECONDS into one phrase box, '
            'for annotation conventions that box whole phrases or songs rather than '
            'single calls or syllables. 0 keeps call-level boxes. Default: '
            f'{FUSION_DEFAULT_PHRASE_GAP[JUST_BIRD_SPECIES_MAPPING]}.'
        ),
    )
    
    # select amount of workers based on available hardware
    parser.add_argument(
        '--num-workers',
        type=int,
        default=1,
        metavar='N',
        help=(
            'Number of CPU processes for spectrogram features and multi-file '
            'preprocess. The network runs in the parent, in batches. (default: 1)'
        )
    )
    
    parser.add_argument(
        '--no-merge',
        action='store_true',
        help=(
            'Evaluation mode: write only raw_detections.json (ignores --output-format). '
            'Use low --conf (e.g. 0.001) for F-beta / filter-and-merge workflows.'
        ),
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help=(
            'Print per-file processing details and clip-level progress bars. '
            'Default is a single progress bar, over the windows of a single file '
            'or the files of a folder.'
        ),
    )
    
    args = parser.parse_args()

    if args.no_merge and args.output_format != ['json-with-algorithm-metadata']:
        print(
            f"Note: --no-merge writes only {RAW_DETECTIONS_JSON}; "
            f"ignoring --output-format {args.output_format!r}."
        )
    output_formats = ['json-with-algorithm-metadata'] if args.no_merge else args.output_format
    if args.output_path is None or is_default_results_path(args.output_path):
        output_path = prepare_results_directory(args.output_path)
    else:
        output_path = args.output_path
    
    # Validate inputs
    if not Path(args.audio).exists():
        print(f"Error: Audio file or directory not found: {args.audio}", file=sys.stderr)
        sys.exit(1)
    
    if args.model not in config.MODELS and not Path(args.model).exists():
        print(f"Error: Model file not found: {args.model} "
              f"(or pass one of BirdBox's models: {', '.join(config.MODELS)})", file=sys.stderr)
        sys.exit(1)
    if args.model not in config.MODELS and (args.model_format or args.precision):
        print("Note: --format and --precision only apply to a model name; the file is used as it is.")
    
    # Ensure output directory exists (ask user if it needs to be created)
    if output_path and not ensure_output_directory(output_path):
        sys.exit(1)

    args.output_path = output_path
    
    # Create detector
    try:
        detector = BirdCallDetector(
            model_path=args.model,
            species_mapping=args.species_mapping,
            conf_threshold=args.conf,
            nms_iou_threshold=args.nms_iou,
            song_gap_threshold=args.song_gap,
            num_workers=args.num_workers,
            verbose=args.verbose,
            freq_iou_threshold=args.freq_iou,
            merge_method=args.merge,
            phrase_gap=args.phrase_gap,
            model_format=args.model_format,
            precision=args.precision,
            device=args.device,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    # The settings the run used, with the model's defaults filled in
    args.conf = detector.conf_threshold
    args.species_mapping = detector.species_mapping
    save_args_yaml(args, output_path)
    
    # Run detection
    try:
        detections = detector.detect(args.audio, output_path, output_formats, no_merge=args.no_merge)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    
    # Print summary
    if args.verbose:
        detector.print_summary(detections)


if __name__ == '__main__':
    main()

