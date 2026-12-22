## Models

BirdBox has one model, **Just-Bird-N**, with a single `bird` class: the default of `detect_birds.py`, the Python API and the [Demo](../docs/demo.md). See [Just-Bird](../docs/models-and-metrics/just-bird.md).

You do not need to download them by hand: `--model Just-Bird-N` (the default), with `--format pt|onnx|tflite|standalone` and `--precision`, takes the file from this folder if it is here, else downloads it once from the GitHub release of the installed BirdBox version and checks it against the release's `SHA256SUMS.txt`.

The files of each version are attached to its **[GitHub release](https://github.com/birdnet-team/BirdBox/releases)**, with a `SHA256SUMS.txt` to check them, and are on **[TUC-Cloud](https://tuc.cloud/index.php/s/ET4KE4LdSaysSSL)**:

| File | What it is |
|---|---|
| `<model>_fp32.pt2` | a `torch.export` program, runs with PyTorch 2.7 or newer (CPU or GPU). BirdBox 2.3.0 shipped a TorchScript `<model>_fp32.pt`, which needs PyTorch 2.15 or older |
| `<model>_fp16.onnx` | the network for ONNX Runtime, weights stored as fp16, computed in fp32 |
| `<model>_fp16.tflite` | the network for LiteRT (CPU), weights stored as fp16, computed in fp32 |
| `<model>_standalone_fp16.onnx` | the whole pipeline in one ONNX graph: audio in, detections out. Runs without BirdBox, see [Standalone ONNX Model](../docs/installation.md#standalone-onnx-model); `--model` accepts it as well |

The model weights are licensed under the [Apache License 2.0](../LICENSE-APACHE-2.0), in every format: they are fine-tuned from DEIM's Apache-2.0 COCO checkpoint, on labels made without YOLO. See [NOTICE.md](../NOTICE.md).

The YOLO11 models of BirdBox 2.2.2 and earlier (Just-Bird with YOLO11s, Birds-With-Labels; AGPL-3.0) stay usable with `pip install birdbox==2.2.2` and the [v2.2.2 release](https://github.com/birdnet-team/BirdBox/releases/tag/v2.2.2).

You can train your own model on a custom dataset with the code in the **[BirdBox-Train](https://github.com/birdnet-team/BirdBox-Train)** repository (currently only accessible from within the BirdNET-Team). Pass its file to `--model`.

**Important:** The species mapping in the `conf.yaml` file the model is trained with and the model's `id_to_ebird` dictionary in `SPECIES_MAPPING` in [`src/config.py`](../src/config.py) have to match.
