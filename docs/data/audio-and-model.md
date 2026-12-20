# Audio and Model Inputs

BirdBox reads field recordings and a model file, then maps neural-network class IDs to species using a named mapping in `src/config.py`. This page documents the accepted formats for the `--audio`, `--model`, and `--species-mapping` inputs. For CLI flags, defaults, and invocation examples see the [detect-birds](../cli/detect-birds.md) reference.

---

## Audio inputs

`--audio` may be a **single file** or a **directory**. Directories are searched **recursively** for supported files.

### Supported extensions

| Extension | Recommended? | Notes |
| :--- | :--- | :--- |
| `.wav` | Yes | Lossless. Fully supported. |
| `.flac` | Yes | Lossless. Fully supported. |
| `.ogg` | Use with care | Lossy. May reduce recall on faint or high-frequency calls. |
| `.mp3` | Use with care | Lossy. Same caveat as OGG. |

Case is ignored (`.WAV` and `.wav` are both found).

### Processing behavior

- **Mono conversion:** Stereo recordings are averaged to mono before the spectrogram is computed.
- **Sample rate:** Audio at a rate other than 32 kHz is resampled to 32 kHz.
- **Arbitrary length:** Recordings of any length are processed in 3 s windows that overlap by half (see [Merging the Windows](../how-it-works/overview.md#merging-the-windows)).
- **Batch mode:** Point `--audio` at a folder to process every supported file under it in one run. Batch mode starts at two recordings. A folder with one recording gives the same outputs as that file alone (see [Detection Output Formats](outputs.md#single-recording-and-batch-mode)). Outputs and evaluation identify recordings by file name only, so give each recording a unique name across subfolders.

!!! warning "Lossy audio formats"
    MP3 and OGG are supported via `soundfile`, but compression can hide faint calls. In a study of avian recordings, MP3 compression reduced the detections of human listeners and automated recognisers [[20]](#ref-macphail). If detections look weak on a compressed file, run the original WAV or FLAC recording before tuning thresholds. Converting an MP3 to WAV does not bring back what the compression removed. If only a compressed copy exists, a bitrate of 256 kbps or more keeps the losses small.

---

## Model files

`--model` takes a BirdBox model by name, `Just-Bird-N` (the default), with `--format` and `--precision` (see [Model Download](../installation.md#model-download)), or the path of a model file. Every model file holds the whole network, so BirdBox needs no network code to run it:

| Format | Typical use | Runtime |
| :--- | :--- | :--- |
| `.pt2` | A `torch.export` program, fp32. The reference that the other formats are compared against. BirdBox 2.3.0 shipped a TorchScript `.pt` instead, which PyTorch 2.16 no longer loads. | PyTorch (CUDA or CPU) |
| `.onnx` | Cross-platform deployment, weights stored as fp16. | ONNX Runtime (GPU or CPU) |
| `.tflite` | Edge devices and mobile targets, weights stored as fp16. | LiteRT / ai-edge-litert (CPU) |
| standalone `.onnx` | The whole pipeline in one graph: audio in, merged detections out. The [Demo](../demo.md) runs it. | ONNX Runtime (GPU or CPU) |

Every format computes in fp32: fp16 only describes how the weights are stored (see [Model Types](../models-and-metrics/just-bird-model-types.md)). A standalone graph has no raw output, so `--no-merge` needs one of the other formats. Custom models can be trained with [BirdBox-Train](https://github.com/birdnet-team/BirdBox-Train){ target="_blank" rel="noopener noreferrer" }. The YOLO11 models of BirdBox 2.2.2 and earlier need `pip install birdbox==2.2.2`.

Each format needs an environment with its runtime. Install it before you switch formats.

!!! danger "Environment must match the model format"
    An environment runs PyTorch models (`.pt2`) and the format it was installed for. Loading a `.onnx` or `.tflite` model without its runtime stops with an error that names the install command. Run `python install.py --model-format <FORMAT>` in a separate environment for each format. See [Install Parameters](../installation.md#install-parameters) for the full format-to-runtime table.

!!! info "Format parity"
    Detection quality of the `.onnx` and `.tflite` formats is validated by running inference on the same audio and comparing results against the `.pt2` baseline. See [Just-Bird format parity](../models-and-metrics/just-bird-model-types.md) for the current scores.

---

## Species Mapping

The `--species-mapping` name must match the label space the model was trained on. It is **not** inferred from the weights filename. You pass it explicitly.
For specific mappings see `SPECIES_MAPPING` in [src/config.py](https://github.com/birdnet-team/BirdBox/blob/main/src/config.py){ target="_blank" rel="noopener noreferrer" }.

Allowed values for the species-mapping parameter:

| Value | Classes |
| :--- | :--- |
| `Just-Bird` | One `bird` class for calls of any species |

Each key resolves to `id_to_ebird`, `ebird_to_name`, and display colors in `src/config.py`. The mapping name is stored in detection JSON as `model_config.species_mapping`.

!!! danger "Mapping must match the model"
    If `--species-mapping` does not match the class list the model was trained with, outputs carry **wrong eBird codes** with no error. Always pair model file and mapping from the same release (e.g. `Just-Bird-N_fp32.pt` with `Just-Bird`). BirdBox 2.3.0 reads the mapping from the model file when `--species-mapping` is not given.

---

## References

<a id="ref-macphail"></a>
**[20]** MacPhail, A. G., Yip, D. A., Knight, E. C., Hedley, R., Knaggs, M., Shonfield, J., Upham-Mills, E., & Bayne, E. M. (2024). "Audio data compression affects acoustic indices and reduces detections of birds by human listening and automated recognisers." *Bioacoustics*, 33(1):74–90.
