# Just-Bird-S Format Parity

BirdBox's models are released in several runtime formats to cover different deployment targets ([Model Types](just-bird-model-types.md)). This page covers **Just-Bird-S**. It shows how each format compares against the PyTorch baseline on identical recordings, so you can confirm that conversion or reduced weight precision does not degrade detection quality.

---

What each format is and what fp16 and int8 mean for these models: [Model Types](just-bird-model-types.md). Each format runs in an environment with its runtime, see [Install Parameters](../installation.md#install-parameters).

---

## Format parity test

The table below is produced automatically by running `python tests/model_format_parity.py` from the repository root. The PyTorch model is the baseline. Every other format runs inference on the same recordings and its boxes after window fusion are matched against the baseline box by box. All formats use the same confidence threshold. It need not be the model's default, because the test compares the formats with each other, not with labels.

!!! note "Last run"
    Generated on 2026-12-17 22:40. Audio: 13 recordings, 36 minutes (see [Test recordings](#test-recordings)), species mapping: `Just-Bird`, confidence threshold: `0.45` (the model's default), baseline: `Just-Bird-S_fp32.pt` (1404 detections).

### At a glance

| Model | Format | Size | Detections | Verdict |
| :--- | :--- | ---: | ---: | :---: |
| `Just-Bird-S_fp32.pt` | `.pt` | 39.6 MiB | 1404 | _baseline_ |
| `Just-Bird-S_fp16.onnx` | `.onnx` | 19.9 MiB | 1404 | :material-check-circle: PASS |
| `Just-Bird-S_fp16.tflite` | `.tflite` | 21.0 MiB | 1408 | :material-check-circle: PASS |
| `Just-Bird-S_int8.onnx` | `.onnx` | 15.1 MiB | 1408 | :material-check-circle: PASS |
| `Just-Bird-S_standalone_fp16.onnx` | `.onnx` | 21.8 MiB | 1402 | :material-check-circle: PASS |

### Detection matching

| Model | Matched | Missed | Extra | Match Rate | Mean IoU |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Just-Bird-S_fp32.pt` | — | — | — | _baseline_ | — |
| `Just-Bird-S_fp16.onnx` | 1401 | 3 | 3 | 99.8% | 0.999 |
| `Just-Bird-S_fp16.tflite` | 1401 | 3 | 7 | 99.8% | 0.999 |
| `Just-Bird-S_int8.onnx` | 1390 | 14 | 18 | 99.0% | 0.993 |
| `Just-Bird-S_standalone_fp16.onnx` | 1401 | 3 | 1 | 99.8% | 0.999 |

### Match rate per recording

Share of the baseline detections in each recording that the other formats reproduce. A format that only fails on some recordings shows up here.

**fp16**

| Recording | Length | Baseline | `fp16.onnx` | `fp16.tflite` |
| :--- | ---: | ---: | ---: | ---: |
| `test.wav` | 5:00 | 141 | 99% | 100% |
| `XC1010642_Rwanda.mp3` | 4:56 | 176 | 100% | 100% |
| `XC1073923_Ethiopia.wav` | 2:16 | 97 | 99% | 99% |
| `XC1170114_South-Africa.wav` | 4:19 | 229 | 100% | 100% |
| `XC1174845_France.mp3` | 2:00 | 68 | 100% | 100% |
| `XC1180150_Estonia.wav` | 3:21 | 157 | 100% | 100% |
| `XC1181792_Spain.mp3` | 4:39 | 219 | 100% | 100% |
| `XC1184153_Spain.wav` | 1:03 | 14 | 100% | 100% |
| `XC1184684_Austria.wav` | 3:20 | 135 | 100% | 100% |
| `XC1185879_Sweden.wav` | 1:29 | 58 | 100% | 98% |
| `XC692092_Kenya.mp3` | 1:02 | 35 | 100% | 100% |
| `XC782384_Sierra-Leone.wav` | 1:07 | 33 | 100% | 100% |
| `XC889825_Zimbabwe.wav` | 1:46 | 42 | 100% | 100% |

**int8**

| Recording | Length | Baseline | `int8.onnx` |
| :--- | ---: | ---: | ---: |
| `test.wav` | 5:00 | 141 | 100% |
| `XC1010642_Rwanda.mp3` | 4:56 | 176 | 98% |
| `XC1073923_Ethiopia.wav` | 2:16 | 97 | 99% |
| `XC1170114_South-Africa.wav` | 4:19 | 229 | 98% |
| `XC1174845_France.mp3` | 2:00 | 68 | 100% |
| `XC1180150_Estonia.wav` | 3:21 | 157 | 100% |
| `XC1181792_Spain.mp3` | 4:39 | 219 | 99% |
| `XC1184153_Spain.wav` | 1:03 | 14 | 100% |
| `XC1184684_Austria.wav` | 3:20 | 135 | 99% |
| `XC1185879_Sweden.wav` | 1:29 | 58 | 100% |
| `XC692092_Kenya.mp3` | 1:02 | 35 | 100% |
| `XC782384_Sierra-Leone.wav` | 1:07 | 33 | 97% |
| `XC889825_Zimbabwe.wav` | 1:46 | 42 | 98% |

**standalone fp16**

| Recording | Length | Baseline | `standalone_fp16.onnx` |
| :--- | ---: | ---: | ---: |
| `test.wav` | 5:00 | 141 | 99% |
| `XC1010642_Rwanda.mp3` | 4:56 | 176 | 100% |
| `XC1073923_Ethiopia.wav` | 2:16 | 97 | 99% |
| `XC1170114_South-Africa.wav` | 4:19 | 229 | 100% |
| `XC1174845_France.mp3` | 2:00 | 68 | 100% |
| `XC1180150_Estonia.wav` | 3:21 | 157 | 100% |
| `XC1181792_Spain.mp3` | 4:39 | 219 | 100% |
| `XC1184153_Spain.wav` | 1:03 | 14 | 100% |
| `XC1184684_Austria.wav` | 3:20 | 135 | 100% |
| `XC1185879_Sweden.wav` | 1:29 | 58 | 100% |
| `XC692092_Kenya.mp3` | 1:02 | 35 | 100% |
| `XC782384_Sierra-Leone.wav` | 1:07 | 33 | 97% |
| `XC889825_Zimbabwe.wav` | 1:46 | 42 | 100% |

### Confidence and timing

| Model | Mean Conf Δ | Max Conf Δ | Load (s) | Detect (s) |
| :--- | ---: | ---: | ---: | ---: |
| `Just-Bird-S_fp32.pt` | — | — | 3.8 | 556.8 |
| `Just-Bird-S_fp16.onnx` | 0.0007 | 0.0656 | 1.8 | 67.7 |
| `Just-Bird-S_fp16.tflite` | 0.0008 | 0.0531 | 1.5 | 825.5 |
| `Just-Bird-S_int8.onnx` | 0.0035 | 0.1436 | 5.0 | 70.7 |
| `Just-Bird-S_standalone_fp16.onnx` | 0.0007 | 0.0522 | 2.6 | 51.2 |

### Verdict criteria

!!! success "PASS"
    The model matches at least 90% of baseline detections, adds no more than 10% extra detections, and keeps the mean confidence difference at or below 0.05. The export is safe to use in place of the baseline.

!!! warning "WARN"
    One or more thresholds were exceeded. The model runs but performance may have degraded after conversion or quantization. Inspect the per-model detail below and compare detections on your own audio before deploying.

!!! failure "FAIL"
    The worker subprocess exited with an error. The model did not produce any detections. Check the per-model detail below for the full traceback.

### Metric glossary

Matching is one-to-one and recording by recording: a candidate detection can match a baseline detection of the same species when their 2D IoU (time and frequency) is at least `0.5`. Pairs are taken in order of decreasing IoU, and each detection is used at most once.

| Metric | What it tells you |
| :--- | :--- |
| **Mean IoU** | Average time-and-frequency box overlap between matched pairs. `1.000` is a perfect overlap. Lower values mean boxes drifted in position or size. |
| **Mean Conf Δ** | Average absolute confidence difference on matched detections. Near `0.000` means the converted model is as confident as the baseline. |
| **Max Conf Δ** | Largest single confidence difference among matched detections. Surfaces worst-case outliers that the mean hides. |
| **Mean start-time shift** | Average absolute difference in start time between matched pairs, in seconds. Shown in the per-model detail. |
| **Load (s)** | Wall-clock seconds to load the model file and build the detector. |
| **Detect (s)** | Wall-clock seconds spent running inference on all recordings. The times come from one machine and depend on whether a runtime uses the GPU, so they are not a speed benchmark. |

### Test recordings { #test-recordings }

| Recording | Length | Source |
| :--- | ---: | :--- |
| `test.wav` | 5:00 | [UHH_001_S01_20161121_150000](https://doi.org/10.5281/zenodo.7078499), Hawaii, Navine et al. (2022), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `XC1010642_Rwanda.mp3` | 4:56 | [XC1010642](https://xeno-canto.org/1010642), Rwanda, Alain Malengreau, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| `XC1073923_Ethiopia.wav` | 2:16 | [XC1073923](https://xeno-canto.org/1073923), Ethiopia, He Wenjin/文进, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| `XC1170114_South-Africa.wav` | 4:19 | [XC1170114](https://xeno-canto.org/1170114), South Africa, Walter Wallner, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| `XC1174845_France.mp3` | 2:00 | [XC1174845](https://xeno-canto.org/1174845), France, Lucien Hueber, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| `XC1180150_Estonia.wav` | 3:21 | [XC1180150](https://xeno-canto.org/1180150), Estonia, Fernand Deroussen, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| `XC1181792_Spain.mp3` | 4:39 | [XC1181792](https://xeno-canto.org/1181792), Spain, Esperanza Poveda, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| `XC1184153_Spain.wav` | 1:03 | [XC1184153](https://xeno-canto.org/1184153), Spain, Esperanza Poveda, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| `XC1184684_Austria.wav` | 3:20 | [XC1184684](https://xeno-canto.org/1184684), Austria, Walter Wallner, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| `XC1185879_Sweden.wav` | 1:29 | [XC1185879](https://xeno-canto.org/1185879), Sweden, Ulf Elman, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| `XC692092_Kenya.mp3` | 1:02 | [XC692092](https://xeno-canto.org/692092), Kenya, isaac kilusu, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| `XC782384_Sierra-Leone.wav` | 1:07 | [XC782384](https://xeno-canto.org/782384), Sierra Leone, Joost van Bruggen, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| `XC889825_Zimbabwe.wav` | 1:46 | [XC889825](https://xeno-canto.org/889825), Zimbabwe, Peter Ward, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |

The xeno-canto soundscapes are not part of the repository. Fetch them with `python tests/parity_audio/download.py`.

---

## Per-model detail

---

### Just-Bird-S_fp32.pt

!!! info "Baseline"
    All other formats are compared against this model. Its detections define what a correct result looks like.

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1404 | 1404 |

File size: 39.6 MiB. Load time: 3.8 s. Detection time: 556.8 s.

---

### Just-Bird-S_fp16.onnx

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1404 | 1404 |

!!! success "PASS"
    Matched 1401 of 1404 baseline detections (99.8%), with 3 missed and 3 extra. Mean IoU: 0.999. Mean Conf Δ: 0.0007. Mean start-time shift: 0.000 s.

File size: 19.9 MiB. Load time: 1.8 s. Detection time: 67.7 s.

---

### Just-Bird-S_fp16.tflite

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1404 | 1408 |

!!! success "PASS"
    Matched 1401 of 1404 baseline detections (99.8%), with 3 missed and 7 extra. Mean IoU: 0.999. Mean Conf Δ: 0.0008. Mean start-time shift: 0.000 s.

File size: 21.0 MiB. Load time: 1.5 s. Detection time: 825.5 s.

---

### Just-Bird-S_int8.onnx

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1404 | 1408 |

!!! success "PASS"
    Matched 1390 of 1404 baseline detections (99.0%), with 14 missed and 18 extra. Mean IoU: 0.993. Mean Conf Δ: 0.0035. Mean start-time shift: 0.004 s.

File size: 15.1 MiB. Load time: 5.0 s. Detection time: 70.7 s.

---

### Just-Bird-S_standalone_fp16.onnx

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1404 | 1402 |

!!! success "PASS"
    Matched 1401 of 1404 baseline detections (99.8%), with 3 missed and 1 extra. Mean IoU: 0.999. Mean Conf Δ: 0.0007. Mean start-time shift: 0.001 s.

File size: 21.8 MiB. Load time: 2.6 s. Detection time: 51.2 s.

---
