# Installation

BirdBox is a Python package. It needs **Python 3.12** and runs on Linux, Windows and Macs with Apple Silicon (M1 or later).

## Install with pip

```bash
pip install birdbox
```

Then detect the bird calls in a recording:

```bash
birdbox-detect --audio recording.wav
```

The first run downloads the default model, [Just-Bird-S](models-and-metrics/just-bird.md), from the release of the installed BirdBox version (42 MB, see [Model Download](#model-download)). The detections are saved in the folder `results/`. See [Detecting Birds](cli/detect-birds.md) for all options.

- **No Python 3.12?** Create a [Python environment](#python-environment) first. With another Python version, pip says `No matching distribution found for birdbox`.
- **NVIDIA GPU?** Install BirdBox [with uv](#gpu-and-nvidia-driver) instead, so that it uses the GPU.
- **Pipeline scripts, or changes to the code?** [Install from the repository](#install-from-the-repository).
- **Disk space:** about 2 GB, or up to 8 GB with GPU support. On Linux, pip always includes GPU support. Without an NVIDIA GPU, [uv](#gpu-and-nvidia-driver) leaves it out.

### Python Environment

An environment keeps BirdBox and its libraries apart from your other software. Conda brings Python 3.12 along. The other ways need [Python 3.12](https://www.python.org/downloads/release/python-31210/){ target="_blank" rel="noopener noreferrer" } installed.

=== "Conda"

    ```bash
    conda create -n birdbox python=3.12 pip
    conda activate birdbox
    ```

=== "Linux / macOS"

    ```bash
    # Debian and Ubuntu also need the package python3.12-venv
    python3.12 -m venv .venv
    source .venv/bin/activate
    ```

=== "Windows (PowerShell)"

    ```powershell
    py -3.12 -m venv .venv
    # If PowerShell refuses to run the next line, first run:
    # Set-ExecutionPolicy -Scope Process RemoteSigned
    .venv\Scripts\Activate.ps1
    ```

=== "Windows (CMD)"

    ```cmd
    py -3.12 -m venv .venv
    .venv\Scripts\activate.bat
    ```

Activate the environment again in every new terminal, with the last line.

### Commands

The [CLI Reference](cli/workflows.md) shows the scripts of the repository. After a pip install, use these commands instead. They take the same options.

| Command | Script in the CLI Reference |
| :--- | :--- |
| `birdbox-detect` | `python src/inference/detect_birds.py` |
| `birdbox-filter-and-merge` | `python src/evaluation/filter_and_merge_detections.py` |
| `birdbox-f-beta` | `python src/evaluation/f_beta_score_analysis.py` |
| `birdbox-confusion-matrix` | `python src/evaluation/confusion_matrix_analysis.py` |
| `birdbox-hyperopt-merge` | `python src/evaluation/hyperopt_merge.py` |

To use BirdBox in your own Python code, see the [API Reference](api/api-type.md#setup).

### Extras

| Install | What it adds |
| :--- | :--- |
| `pip install "birdbox[onnx]"` | Runs `.onnx` models, on the CPU. |
| `pip install "birdbox[tflite]"` | Runs `.tflite` models, on the CPU. |
| `pip install "birdbox[repro]"` | Installs the exact library versions BirdBox is tested with, instead of newer ones. Use it for reproducible results. |

---

## GPU and NVIDIA Driver

BirdBox runs on the CPU or, much faster, on an NVIDIA GPU. For the GPU, PyTorch must fit the NVIDIA driver, and the version that pip installs often does not. The installer [uv](https://docs.astral.sh/uv/){ target="_blank" rel="noopener noreferrer" } picks one that fits:

```bash
pip install uv
uv pip install birdbox --torch-backend=auto
```

If BirdBox is already installed, let uv replace PyTorch:

```bash
uv pip install birdbox --torch-backend=auto --reinstall-package torch
```

To check, run this. It prints `True` if BirdBox can use the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If BirdBox finds an NVIDIA GPU that it cannot use, it says so when it starts and prints what to install.

??? info "Without uv"

    Look up the driver version with `nvidia-smi` and choose the PyTorch build:

    | GPU | Driver | Build |
    | :--- | :--- | :--- |
    | RTX 50 series and other Blackwell GPUs | 570 or newer | `cu128` |
    | Other NVIDIA GPUs | 525 or newer | `cu126` |
    | Other NVIDIA GPUs | 450 to 524 | `cu118` |

    Then install that build, here `cu126`. For another one, replace all three `cu126`.

    ```bash
    pip install torch==2.7.1+cu126 --index-url https://download.pytorch.org/whl/cu126
    pip install birdbox
    ```

---

## Model Download

BirdBox has two models, [Just-Bird-S and Just-Bird-N](models-and-metrics/just-bird.md). Both find bird vocalizations with one `bird` class. Just-Bird-S is more accurate and the default of `birdbox-detect` and the Python API; Just-Bird-N is smaller and faster, and the default of the [Demo](demo.md).

You do not need to download them yourself. Name the model, the format and the precision of its weights, and BirdBox takes the file from the folder `models/` in the current folder if it is there, or else downloads it once from the [GitHub release](https://github.com/birdnet-team/BirdBox/releases){ target="_blank" rel="noopener noreferrer" } of the installed BirdBox version, checks it against the release's `SHA256SUMS.txt` and keeps it in a cache (`~/.cache/birdbox/models/`, or `BIRDBOX_MODEL_DIR`):

```bash
birdbox-detect --audio recording.wav --model Just-Bird-N --format onnx --precision fp16
```

| `--format` | File | Runs with | `--precision` |
| :--- | :--- | :--- | :--- |
| `pt` (default) | `Just-Bird-S_fp32.pt` | PyTorch, on the CPU or an NVIDIA GPU | `fp32` |
| `onnx` | `Just-Bird-S_fp16.onnx`, `Just-Bird-S_int8.onnx` | ONNX Runtime, on the CPU or an NVIDIA GPU | `fp16` (default) or `int8` |
| `tflite` | `Just-Bird-S_fp16.tflite`, `Just-Bird-S_int8.tflite` | LiteRT, on the CPU | `fp16` (default) or `int8` |
| `standalone` | `Just-Bird-S_standalone_fp16.onnx` | ONNX Runtime: the whole pipeline in one graph, see [below](#standalone-onnx-model) | `fp16` |

`fp16` and `int8` describe how the weights are stored; every format computes in fp32, see [Model Types](models-and-metrics/just-bird-model-types.md). Not every model is released in every precision: Just-Bird-N has no `int8` ONNX file, because it would be only 17% smaller.

A path works as well: `--model models/Just-Bird-S_fp16.onnx` runs that file as it is. All model files are available from two places, under the same names:

- **[GitHub releases](https://github.com/birdnet-team/BirdBox/releases){ target="_blank" rel="noopener noreferrer" }** keep the files of each BirdBox version unchanged. Use them to reproduce published results.
- **[TUC-Cloud](https://tuc.cloud/index.php/s/ET4KE4LdSaysSSL){ target="_blank" rel="noopener noreferrer" }** always has the current files.

The YOLO11 models of BirdBox 2.2.2 and earlier (`Just-Bird_fp32.pt`, Birds-With-Labels) do not run in this version; use `pip install birdbox==2.2.2` for them.

??? info "Check a downloaded file"

    BirdBox checks the files it downloads. For a file you downloaded yourself, `SHA256SUMS.txt` in each release lists the checksum of every model file. Run this in the folder with the downloaded files:

    === "Linux"

        ```bash
        sha256sum -c SHA256SUMS.txt --ignore-missing
        ```

        Each file should report `OK`.

    === "macOS"

        ```bash
        shasum -a 256 -c SHA256SUMS.txt --ignore-missing
        ```

        Each file should report `OK`.

    === "Windows (PowerShell)"

        ```powershell
        Get-FileHash Just-Bird-S_fp32.pt -Algorithm SHA256
        ```

        Compare the hash with the line for that file in `SHA256SUMS.txt`.

You can also train your own model with [BirdBox-Train](https://github.com/birdnet-team/BirdBox-Train){ target="_blank" rel="noopener noreferrer" }, which is currently only available to members of the BirdNET Team.

---

## Install from the Repository

You need the repository for the pipeline scripts (`run_pipeline`) or to change the code. Activate a [Python 3.12 environment](#python-environment), then run:

```bash
git clone https://github.com/birdnet-team/BirdBox.git
cd BirdBox
python install.py
```

[install.py](https://github.com/birdnet-team/BirdBox/blob/main/install.py){ target="_blank" rel="noopener noreferrer" } installs the tested library versions. If it finds an NVIDIA GPU, it picks the PyTorch build for it, also for the RTX 50 series. Run it in a new environment, because pip keeps a PyTorch build that is already installed.

The pipeline scripts use the environment that is active. If the repository folder contains an environment named `.venv`, they use that one.

??? info "Without Git"

    Download the repository as a [ZIP file](https://github.com/birdnet-team/BirdBox/archive/refs/heads/main.zip), unpack it and run `python install.py` in the unpacked folder.

    Windows blocks PowerShell scripts from downloaded ZIP files. Before you run `run_pipeline.ps1`, run `Unblock-File run_pipeline.ps1` once.

### Install Parameters

| Parameter | Type / Default | Required? | Description |
| :--- | :--- | :--- | :--- |
| `--model-format` | `CHOICE` / `pt` | No | Model format to install the runtime for, see below. |
| `--mode` | `CHOICE` / `auto` | No | `auto` installs CUDA packages if `nvidia-smi` finds an NVIDIA GPU, `cpu` always installs CPU packages, and `cuda` always installs CUDA packages. |
| `--blackwell` | flag / off | No | Treats the GPU as a Blackwell GPU (RTX 50 series). Only needed when `nvidia-smi` is not available. |

### Model Formats

| `--model-format` | Runs | On an NVIDIA GPU |
| :--- | :--- | :--- |
| `pt` (default) | `.pt` | Yes, with driver 450 or newer |
| `onnx` | `.pt`, `.onnx` and the standalone graph | Yes, with driver 525 or newer |
| `tflite` | `.pt` and `.tflite` | No, CPU only |

Blackwell GPUs need driver 570 or newer. Use a separate environment for each format.

If ONNX Runtime does not work on the GPU, `install.py` says so and installs the CPU version.

How closely the formats agree: [Just-Bird](models-and-metrics/just-bird-model-types.md).

---

## Standalone ONNX Model

`Just-Bird-N_standalone_fp16.onnx` and `Just-Bird-S_standalone_fp16.onnx` run without BirdBox, for example in your own program. They are attached to every release from v2.3.0 on and are on the TUC-Cloud. The [Demo](demo.md) runs the same files.

The files take audio and return finished detections. The spectrogram, the network, NMS and merging are all inside, so they only need ONNX Runtime. `birdbox-detect --model Just-Bird-S --format standalone` runs them as well; its results match the other formats, except that it has no raw (unmerged) output for `--no-merge`.

This example needs `pip install onnxruntime librosa`:

```python
import json

import librosa
import numpy as np
import onnxruntime as ort

audio, _ = librosa.load("recording.wav", sr=32000, mono=True)

session = ort.InferenceSession(
    "models/Just-Bird-N_standalone_fp16.onnx", providers=["CPUExecutionProvider"]
)
meta = session.get_modelmeta().custom_metadata_map
detections = session.run(["detections"], {
    "audio": audio,
    "conf": np.array([float(meta["default_conf"])], dtype=np.float32),
    "song_gap": np.array([float(meta["default_song_gap"])], dtype=np.float32),
})[0]

names = json.loads(meta["names"])
for start, end, low, high, confidence, _, _, class_id in detections:
    name = names[str(int(class_id))]
    print(f"{start:.2f}-{end:.2f} s, {low:.0f}-{high:.0f} Hz, {name}, confidence {confidence:.2f}")
```

| Input | Shape | Meaning |
| :--- | :--- | :--- |
| `audio` | `(num_samples,)` | Mono audio at **32 kHz**, values from -1 to 1. The model does not resample. At another sample rate, the detections are wrong, without an error. |
| `conf` | `(1,)` | Confidence threshold. The model's default is in its metadata (`default_conf`), see [Just-Bird](models-and-metrics/just-bird.md). |
| `song_gap` | `(1,)` | The [phrase gap](how-it-works/overview.md#phrase-gap) in seconds, 0.05 by default in BirdBox (`default_song_gap`). 0 turns it off. |

All inputs are `float32`. The output `detections` has one row per box: start and end in seconds, lower and upper frequency in Hz, average and maximum confidence, the number of merged detections and the class. The example looks up the name of the class, which is an eBird code or `bird`.

The whole recording is one input, so memory grows with its length. A 3-hour recording took about 5.5 GB of RAM with either model, 1.3 GB of it for the audio itself (ONNX Runtime 1.27 on the CPU).
