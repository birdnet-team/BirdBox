# BirdBox

BirdBox detects bird calls in audio recordings and boxes each call in time and frequency.
It runs YOLO object detection on spectrogram images of 3-second windows and merges the
detections over whole recordings. It also has tools to evaluate the detections against
labels (F-beta score, confusion matrix).

Documentation, interactive demo, model metrics and the full CLI reference:
<https://birdnet-team.github.io/BirdBox/>

## Install

```bash
pip install birdbox
```

BirdBox needs Python 3.12. It uses PyTorch 2.5.1, the version its models were tested with.
pip installs it from PyPI: on Linux with CUDA 12.4, on macOS and Windows for the CPU. For
another CUDA build, install `torch==2.5.1` and `torchvision==0.20.1` from the
[PyTorch index](https://pytorch.org/get-started/previous-versions/) first. The `.onnx`,
`.tflite` and `.engine` model formats need extras (see
[Installation](https://birdnet-team.github.io/BirdBox/installation/)):

```bash
pip install "birdbox[onnx]"     # .onnx models with ONNX Runtime (CPU)
pip install "birdbox[tflite]"   # .tflite models with LiteRT
pip install "birdbox[engine]"   # .engine models with TensorRT (NVIDIA; proprietary license)
```

## Models

The models are not part of the package. Download them from the
[BirdBox release](https://github.com/birdnet-team/BirdBox/releases) that matches your
version, or from the [TUC-Cloud](https://tuc.cloud/index.php/s/ET4KE4LdSaysSSL). Start with
`Just-Bird_fp32.pt`, the recommended model: one class, "bird call", for any species.
`Birds-With-Labels_fp32.pt` also names the species (632 species).

## Detect

```bash
birdbox-detect --audio recording.wav --model Just-Bird_fp32.pt --species-mapping Just-Bird \
    --output-path results --output-format all
```

`--audio` takes a file (WAV, FLAC, OGG, MP3) or a folder. The output formats include JSON,
CSV, Raven selection tables and Xeno-canto Annota JSON. From Python:

```python
from birdbox.inference import BirdCallDetector
```

The evaluation commands are `birdbox-f-beta`, `birdbox-confusion-matrix`,
`birdbox-filter-and-merge` and `birdbox-hyperopt-merge`
([CLI reference](https://birdnet-team.github.io/BirdBox/cli/workflows/)).

## License

BirdBox's own code is MIT; one function, adapted from librosa, is ISC. It runs on
Ultralytics YOLO, which is AGPL-3.0, and the BirdBox model weights are AGPL-3.0, so using
BirdBox with Ultralytics or the weights falls under AGPL-3.0. The bundled
Cornell-to-AviList species mapping is CC-BY-4.0. Details: `NOTICE.md` in the package's
license files and in the
[repository](https://github.com/birdnet-team/BirdBox/blob/main/NOTICE.md).
