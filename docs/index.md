<div align="center">
  <h1>BirdBox</h1>
  <img src="img/logo_birdbox.png" width="250" alt="BirdBox-Logo" />
  
  
  <p><strong>Deep Learning Bird Call Detection & Evaluation System</strong></p>
  
  <a href="#license"><img src="https://img.shields.io/badge/license-MIT%20code%20%7C%20Apache--2.0%20weights-brightgreen.svg" alt="License: MIT code, Apache-2.0 model weights"></a>
  <a href="https://www.python.org/downloads/release/python-31210/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12"></a>

</div>

BirdBox is a comprehensive system for detecting and evaluating bird calls in audio recordings using deep learning. It runs an object detector (DEIM-D-FINE, a DETR) on spectrogram images to identify and localize bird vocalizations in time and frequency.

⚠️ **Note**: This project is still under active development. Performance may vary.

---

## Scope

This code repository focuses on model inference and post-processing for bioacoustic event detection.
Additionally, one can evaluate the performance of the model inference with ground truth annotations.
Metrics like precision, recall, F$\beta$ and confusion matrices are already implemented and ready to go.

What's not covered here is the model training.
For this see [BirdBox-Train](https://github.com/birdnet-team/BirdBox-Train){ target="_blank" rel="noopener noreferrer" } (currently only available from within the BirdNET-Team).

---

## Example Detection

The image shows 15 seconds of a soundscape from Hawai'i (`tests/test.wav`, 195 to 210 s) as the model sees it: the [log-floor mel spectrogram](how-it-works/spectrogram.md) from 50 Hz to 15 kHz.
The boxes are the detections of [Just-Bird](models-and-metrics/just-bird.md) with the default settings, each with its confidence. Each box localizes a call or a phrase in time and frequency.

<img src="img/example_viz.png" width="1000" alt="Log-floor spectrogram of 15 seconds of a Hawaiian soundscape with eleven Just-Bird boxes around bird calls and phrases, labelled with their confidence">

!!! info "Spectrogram Not Stored"
    The inference software takes in audio files and outputs detections in various [formats](data/outputs.md). The spectrogram is computed internally but never written to disk unless explicitly visualized.

---

## Key Features

- **Browser Demo** - Runs Just-Bird in the browser, with no installation
- **Multiple Audio Formats** - Supports WAV, FLAC, OGG, MP3 (WAV/FLAC recommended for best results) 
- **Arbitrary-Length Audio Processing** - Handle audio from seconds to hours  
- **Window Fusion and Song Reconstruction** - Merge the boxes of overlapping windows into calls or phrases, or adjacent detections into continuous songs
- **Batch Processing** - Process entire directories of audio files
- **Log-Floor Spectrograms** - Log power above each band's noise floor, independent of the recording level
- **Comprehensive Evaluation** - F-beta analysis, confusion matrices, optimal threshold finding  
- **Multiple Output Formats** - JSON with algorithm metadata, simplified CSV, xeno-canto Annota-JSON and Raven Selection Table  
- **Multiple Model Formats** - Works with `.pt2` (PyTorch), `.onnx` and `.tflite` model formats

---

## Quick Links

- [Installation](installation.md) - set up the environment
- [Demo](demo.md) - BirdBox in your browser
- [How it works](how-it-works/introduction.md) - pipeline and demo description
- [Data In/Out](data/fileflows.md) - datasets and output-format descriptions
- [Models and Metrics](models-and-metrics/overview.md) - list of models with corresponding metrics
- [CLI Reference](cli/workflows.md) - command line interface
- [API Reference](api/api-type.md) - application programming interface
- [GitHub Repository](https://github.com/birdnet-team/BirdBox)

---

## License

BirdBox's own source code is licensed under the [MIT License](https://github.com/birdnet-team/BirdBox/blob/main/LICENSE).

The model weights (Just-Bird-N, in every format) are a DEIM-D-FINE-N detector fine-tuned by BirdNET-Team from the COCO checkpoint of [DEIM](https://github.com/Intellindust-AI-Lab/DEIM){ target="_blank" rel="noopener noreferrer" }, and like it are licensed under the [Apache License 2.0](https://github.com/birdnet-team/BirdBox/blob/main/LICENSE-APACHE-2.0){ target="_blank" rel="noopener noreferrer" }. Its training labels were made without YOLO: no Ultralytics code, YOLO weights or YOLO-made labels are behind the shipped weights, and BirdBox contains no AGPL-3.0 code. BirdBox does not depend on DEIM's code either: the model files hold the whole computation.

A few files are under other licenses (a function adapted from librosa, xeno-canto audio samples, AviList-derived taxonomy data). See [NOTICE.md](https://github.com/birdnet-team/BirdBox/blob/main/NOTICE.md) for the full breakdown.
