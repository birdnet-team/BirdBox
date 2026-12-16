# SPDX-FileCopyrightText: 2025-2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
Bird call detection inference module.

This module provides tools to detect bird calls in arbitrary-length audio files
with the Just-Bird models (DEIM-D-FINE detectors).
"""

__all__ = ['BirdCallDetector', 'merge_detections', 'reconstruct_songs', 'log_floor']


def __getattr__(name):
    # Imported on first use (PEP 562). Importing detect_birds here up front would make
    # `python -m birdbox.inference.detect_birds` find the module already imported by its
    # own package and print a RuntimeWarning.
    if name in ('BirdCallDetector', 'merge_detections', 'reconstruct_songs'):
        from . import detect_birds
        return getattr(detect_birds, name)
    if name == 'log_floor':
        from .utils import log_floor
        return log_floor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
