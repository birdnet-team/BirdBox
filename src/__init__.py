# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
BirdBox: bird call detection in time and frequency, and its evaluation.

Installed with ``pip install birdbox``, this folder (``src/`` in the repository) is the
package ``birdbox``:

- ``birdbox.inference``: ``BirdCallDetector`` and the command ``birdbox-detect``
- ``birdbox.evaluation``: F-beta, confusion matrix, filtering and merging of detections
- ``birdbox.config``: species mappings and default settings

Run from the repository (``python src/inference/detect_birds.py``), the modules import each
other through ``src/`` on ``sys.path`` instead, as before.
"""

__version__ = "2.2.1"
