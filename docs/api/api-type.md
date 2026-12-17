# API Type

BirdBox is a **Python library**. There is no server, no HTTP endpoint, and no REST API. You import the classes directly into your own Python scripts and call them as regular functions.

```python
from birdbox.inference.detect_birds import BirdCallDetector
```

If you are looking for a point-and-click interface or want to run detection without writing code, use the [CLI Reference](../cli/workflows.md) or the [Demo](../demo.md) instead.

---

## Module Overview

| Module | Key class / function | What it does |
| :--- | :--- | :--- |
| `birdbox.inference.detect_birds` | [`BirdCallDetector`](detect-birds.md) | Load a model and run detection on audio files |
| `birdbox.evaluation.f_beta_score_analysis` | [`FBetaScoreAnalyzer`](f-beta-score-analysis.md) | Sweep confidence thresholds, compute F-beta scores |
| `birdbox.evaluation.filter_and_merge_detections` | [`DetectionFilter`](filter-and-merge-detections.md) | Filter raw detections by confidence and merge them |
| `birdbox.evaluation.confusion_matrix_analysis` | [`ConfusionMatrixAnalyzer`](confusion-matrix-analysis.md) | Build a per-species confusion matrix |

---

## Setup

Install the package `birdbox` into a Python 3.12 environment, as in [Install with pip](../installation.md#install-with-pip):

```bash
pip install birdbox
```

The models are not part of the package. BirdBox downloads a model the first time you name it (`model_path="Just-Bird-S"`, see [Model Download](../installation.md#model-download)); a file in a folder `models/` next to your script is used without download, as in the examples. Then import:

```python
from birdbox.inference.detect_birds import BirdCallDetector
```

**From a repository checkout.** In the BirdBox environment of the [repository install](../installation.md#install-from-the-repository), install the checkout once as a package, from the project root:

```bash
pip install --no-deps .
```

Then the examples work as they are. Run it again after you change files in `src/`: an editable install (`pip install -e .`) is not possible, because the folder `src/` becomes the package `birdbox`. Without the install, put `src/` on the import path and leave out `birdbox.`:

```python
import sys
sys.path.insert(0, "src")   # run from the project root

from inference.detect_birds import BirdCallDetector
```

---

## Scripts with Worker Processes

With `num_workers` greater than 1, `BirdCallDetector` and `FBetaScoreAnalyzer.analyze_confidence_thresholds` start worker processes. `BirdCallDetector` starts them by spawn on every system, `FBetaScoreAnalyzer` on macOS and Windows. Each spawned worker runs the top-level code of your script again, so put the code that runs BirdBox under `if __name__ == "__main__":`:

```python
from birdbox.inference.detect_birds import BirdCallDetector


def main():
    detector = BirdCallDetector(
        model_path="Just-Bird-S",
        num_workers=4,
    )
    detector.detect("recording.wav", output_path="results")


if __name__ == "__main__":
    main()
```

Without the guard, `BirdCallDetector` stops with an error that says so. Imports and definitions may stay at the top level. In a Jupyter notebook, the guard is not needed.
