# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
Per-file CPU preprocess for inference: load audio, log-floor features, clip images.

Torch-free so spawn workers do not initialize CUDA.
"""

from __future__ import annotations

from typing import Dict, List

try:
    from .audio_load import load_audio_signal
    from .clip_images import colormap_levels
    from .log_floor import compute_features_for_inference
    from .spectrogram_render import render_spectrogram_image
    from .thread_limits import apply_worker_thread_limits
except ImportError:
    from utils.audio_load import load_audio_signal
    from utils.clip_images import colormap_levels
    from utils.log_floor import compute_features_for_inference
    from utils.spectrogram_render import render_spectrogram_image
    from utils.thread_limits import apply_worker_thread_limits


def preprocess_audio_file_worker(job: Dict) -> Dict:
    """
    Process one audio file into its clips.

    ``job`` keys: audio_path, feature_segment_seconds; optional vmin, vmax (0, 100).
    Each clip of the result has start_time, end_time (and content_end_time for a padded
    file) and ``levels``: its colormap levels (uint8, n_mels x frames), from which
    ``clip_images.levels_to_image`` makes the network's image, a quarter of the size of
    the float features.

    With ``temp_dir`` in the job (and sr, hop_length, colormap), each clip is written as a
    PNG file into it instead, as matplotlib draws it, and the clip has ``image_path``.
    """
    apply_worker_thread_limits(1)
    audio_path = job["audio_path"]
    vmin, vmax = job.get("vmin", 0.0), job.get("vmax", 100.0)
    try:
        audio, sr = load_audio_signal(audio_path)
        clips, _ = compute_features_for_inference(
            audio,
            sr,
            segment_length_seconds=job["feature_segment_seconds"],
            verbose=False,
        )
        out: List[Dict] = []
        for index, clip in enumerate(clips):
            entry = {"start_time": clip["start_time"], "end_time": clip["end_time"]}
            if clip.get("content_end_time") is not None:
                entry["content_end_time"] = clip["content_end_time"]
            if job.get("temp_dir"):
                image_path = f"{job['temp_dir']}/clip_{index:05d}_{clip['start_time']:.3f}s.png"
                render_spectrogram_image(
                    clip["features"],
                    image_path,
                    sr=job["sr"],
                    hop_length=job["hop_length"],
                    colormap=job.get("colormap", "inferno"),
                    vmin=vmin,
                    vmax=vmax,
                )
                entry["image_path"] = image_path
            else:
                entry["levels"] = colormap_levels(clip["features"], vmin, vmax)
            out.append(entry)
        return {"audio_path": audio_path, "clips": out, "error": None}
    except Exception as exc:
        return {"audio_path": audio_path, "clips": [], "error": str(exc)}
