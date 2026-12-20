<div align="center">
  <h1>BirdBox</h1>
  <img src="https://raw.githubusercontent.com/birdnet-team/BirdBox/main/docs/img/logo_birdbox.png" width="250" alt="BirdBox-Logo" />
  
  
  <p><strong>Deep Learning Bird Call Detection & Evaluation System</strong></p>
  
  <a href="#license"><img src="https://img.shields.io/badge/license-MIT%20code%20%7C%20Apache--2.0%20weights-brightgreen.svg" alt="License: MIT code, Apache-2.0 model weights"></a>
  <a href="https://www.python.org/downloads/release/python-31210/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12"></a>

</div>

BirdBox is a comprehensive system for detecting and evaluating bird calls in audio recordings using deep learning. It runs an object detector (DEIM-D-FINE, a real-time detection transformer) on spectrogram images to identify and localize bird vocalizations in time and frequency. Its model, Just-Bird-N, is small and fast: the same model runs on the desktop and in the browser demo.

⚠️ **Note**: This project is still under active development. Performance may vary.

## Documentation

Everything you need, including installation instructions, an interactive demo, model metrics, and the CLI Reference, can be found in the [BirdBox Documentation](https://birdnet-team.github.io/BirdBox/).

## Install

```bash
pip install birdbox            # Python 3.12
pip install "birdbox[repro]"   # the tested library versions of the repository install
```

Then run:

```bash
birdbox-detect --audio recording.wav                     # Just-Bird-N, downloaded on first use
birdbox-detect --audio recording.wav --format onnx       # the same model for ONNX Runtime
```

The model files of each version are attached to its [release](https://github.com/birdnet-team/BirdBox/releases/latest) with a `SHA256SUMS.txt`; BirdBox checks the files it downloads against it. The YOLO11 models of BirdBox 2.2.2 and earlier (including Birds-With-Labels, AGPL-3.0) need `pip install birdbox==2.2.2`.

If an NVIDIA GPU is not used, see [GPU and NVIDIA Driver](https://birdnet-team.github.io/BirdBox/installation/#gpu-and-nvidia-driver): PyTorch must fit the driver, and `uv pip install birdbox --torch-backend=auto` picks the build for it. For the other model formats and the pipeline scripts, see [Installation](https://birdnet-team.github.io/BirdBox/installation/).

## Quick Links

- [Installation](https://birdnet-team.github.io/BirdBox/installation/) - set up the environment
- [Data Flow](https://birdnet-team.github.io/BirdBox/data/fileflows/) - pipeline description
- [Models and Metrics](https://birdnet-team.github.io/BirdBox/models-and-metrics/overview/) - list of models with corresponding metrics
- [CLI Reference](https://birdnet-team.github.io/BirdBox/cli/workflows/) - command line interface
- [API Reference](https://birdnet-team.github.io/BirdBox/api/api-type/) - application programming interface

## Demo

Try the [Demo](https://birdnet-team.github.io/BirdBox/demo/) in your browser: it runs the Just-Bird model on your device, with no installation and no upload. Load a recording, tune the confidence and phrase gap, review and edit the boxes, and export them in the BirdBox output formats.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/birdnet-team/BirdBox/main/docs/img/demo_screenshot_dark.png">
  <img src="https://raw.githubusercontent.com/birdnet-team/BirdBox/main/docs/img/demo_screenshot_light.png" alt="The BirdBox Demo with the sample soundscape">
</picture>

## Citation

Feel free to use BirdBox for your acoustic analyses and research. If you do, please cite as:

```bibtex
@software{Schlosser_BirdBox,
    author = {Schlosser, Elias and Kahl, Stefan and Eibl, Maximilian},
    license = {MIT (code), Apache-2.0 (model weights)},
    title = {{BirdBox}},
    url = {https://github.com/birdnet-team/BirdBox}
}
```

## License

BirdBox's own source code is licensed under the [MIT License](https://github.com/birdnet-team/BirdBox/blob/main/LICENSE).

The model weights (Just-Bird-N, in every format) are a DEIM-D-FINE-N detector fine-tuned by BirdNET-Team from the COCO checkpoint of [DEIM](https://github.com/Intellindust-AI-Lab/DEIM), and like it are licensed under the [Apache License 2.0](https://github.com/birdnet-team/BirdBox/blob/main/LICENSE-APACHE-2.0). Its training labels were made without YOLO: human annotations, with bout boxes refined by DEIM-D-FINE teacher models that learned from human call annotations. No Ultralytics code, YOLO weights or YOLO-made labels are behind the shipped weights, and BirdBox contains no AGPL-3.0 code and does not depend on any. BirdBox does not depend on DEIM's code either: the model files hold the whole computation.

A few files are under other licenses (a function adapted from librosa, xeno-canto audio samples, AviList-derived taxonomy data). See [NOTICE.md](https://github.com/birdnet-team/BirdBox/blob/main/NOTICE.md) for the full breakdown.

## Funding

Our work in the K. Lisa Yang Center for Conservation Bioacoustics is made possible by the generosity of K. Lisa Yang to advance innovative conservation technologies to inspire and inform the conservation of wildlife and habitats.

The development of BirdNET is supported by the German Federal Ministry of Research, Technology and Space (FKZ 01|S22072), the German Federal Ministry for the Environment, Climate Action, Nature Conservation and Nuclear Safety (FKZ 67KI31040E), the German Federal Ministry of Economic Affairs and Energy (FKZ 16KN095550), the Deutsche Bundesstiftung Umwelt (project 39263/01) and the European Social Fund.

## Partners

BirdNET is a joint effort of partners from academia and industry.
Without these partnerships, this project would not have been possible.
Thank you!

![Logos of all partners](https://tuc.cloud/index.php/s/KSdWfX5CnSRpRgQ/download/box_logos.png)
