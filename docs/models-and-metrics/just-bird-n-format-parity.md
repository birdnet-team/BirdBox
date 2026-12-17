# Just-Bird-N Format Parity

BirdBox's models are released in several runtime formats to cover different deployment targets ([Model Types](just-bird-model-types.md)). This page covers **Just-Bird-N**. It shows how each format compares against the PyTorch baseline on identical recordings, so you can confirm that conversion or reduced weight precision does not degrade detection quality.

---

What each format is and what fp16 and int8 mean for these models: [Model Types](just-bird-model-types.md). Each format runs in an environment with its runtime, see [Install Parameters](../installation.md#install-parameters).

---

## Format parity test

The table below is produced automatically by running `python tests/model_format_parity.py` from the repository root. The PyTorch model is the baseline. Every other format runs inference on the same recordings and its boxes after window fusion are matched against the baseline box by box. All formats use the same confidence threshold. It need not be the model's default, because the test compares the formats with each other, not with labels.

!!! note "Last run"
    Generated on 2026-12-17 17:18. Audio: 13 recordings, 36 minutes (see [Test recordings](#test-recordings)), species mapping: `Just-Bird`, confidence threshold: `0.36` (the model's default), baseline: `Just-Bird-N_fp32.pt` (1702 detections).

### At a glance

| Model | Format | Size | Detections | Verdict |
| :--- | :--- | ---: | ---: | :---: |
| `Just-Bird-N_fp32.pt` | `.pt` | 14.8 MiB | 1702 | _baseline_ |
| `Just-Bird-N_fp16.onnx` | `.onnx` | 7.5 MiB | 1702 | :material-check-circle: PASS |
| `Just-Bird-N_fp16.tflite` | `.tflite` | 8.2 MiB | 1707 | :material-check-circle: PASS |
| `Just-Bird-N_int8.tflite` | `.tflite` | 4.9 MiB | 1685 | :material-check-circle: PASS |
| `Just-Bird-N_standalone_fp16.onnx` | `.onnx` | 9.2 MiB | 1702 | :material-check-circle: PASS |

### Detection matching

| Model | Matched | Missed | Extra | Match Rate | Mean IoU |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Just-Bird-N_fp32.pt` | — | — | — | _baseline_ | — |
| `Just-Bird-N_fp16.onnx` | 1697 | 5 | 5 | 99.7% | 0.997 |
| `Just-Bird-N_fp16.tflite` | 1702 | 0 | 5 | 100.0% | 0.998 |
| `Just-Bird-N_int8.tflite` | 1621 | 81 | 64 | 95.2% | 0.967 |
| `Just-Bird-N_standalone_fp16.onnx` | 1697 | 5 | 5 | 99.7% | 0.997 |

### Match rate per recording

Share of the baseline detections in each recording that the other formats reproduce. A format that only fails on some recordings shows up here.

**fp16**

| Recording | Length | Baseline | `fp16.onnx` | `fp16.tflite` |
| :--- | ---: | ---: | ---: | ---: |
| `test.wav` | 5:00 | 121 | 98% | 100% |
| `XC1010642_Rwanda.mp3` | 4:56 | 207 | 100% | 100% |
| `XC1073923_Ethiopia.wav` | 2:16 | 120 | 100% | 100% |
| `XC1170114_South-Africa.wav` | 4:19 | 276 | 100% | 100% |
| `XC1174845_France.mp3` | 2:00 | 77 | 100% | 100% |
| `XC1180150_Estonia.wav` | 3:21 | 234 | 99% | 100% |
| `XC1181792_Spain.mp3` | 4:39 | 244 | 100% | 100% |
| `XC1184153_Spain.wav` | 1:03 | 17 | 100% | 100% |
| `XC1184684_Austria.wav` | 3:20 | 157 | 100% | 100% |
| `XC1185879_Sweden.wav` | 1:29 | 86 | 100% | 100% |
| `XC692092_Kenya.mp3` | 1:02 | 51 | 100% | 100% |
| `XC782384_Sierra-Leone.wav` | 1:07 | 51 | 98% | 100% |
| `XC889825_Zimbabwe.wav` | 1:46 | 61 | 100% | 100% |

**int8**

| Recording | Length | Baseline | `int8.tflite` |
| :--- | ---: | ---: | ---: |
| `test.wav` | 5:00 | 121 | 96% |
| `XC1010642_Rwanda.mp3` | 4:56 | 207 | 97% |
| `XC1073923_Ethiopia.wav` | 2:16 | 120 | 96% |
| `XC1170114_South-Africa.wav` | 4:19 | 276 | 96% |
| `XC1174845_France.mp3` | 2:00 | 77 | 94% |
| `XC1180150_Estonia.wav` | 3:21 | 234 | 93% |
| `XC1181792_Spain.mp3` | 4:39 | 244 | 95% |
| `XC1184153_Spain.wav` | 1:03 | 17 | 94% |
| `XC1184684_Austria.wav` | 3:20 | 157 | 97% |
| `XC1185879_Sweden.wav` | 1:29 | 86 | 99% |
| `XC692092_Kenya.mp3` | 1:02 | 51 | 92% |
| `XC782384_Sierra-Leone.wav` | 1:07 | 51 | 90% |
| `XC889825_Zimbabwe.wav` | 1:46 | 61 | 95% |

**standalone fp16**

| Recording | Length | Baseline | `standalone_fp16.onnx` |
| :--- | ---: | ---: | ---: |
| `test.wav` | 5:00 | 121 | 98% |
| `XC1010642_Rwanda.mp3` | 4:56 | 207 | 100% |
| `XC1073923_Ethiopia.wav` | 2:16 | 120 | 100% |
| `XC1170114_South-Africa.wav` | 4:19 | 276 | 100% |
| `XC1174845_France.mp3` | 2:00 | 77 | 100% |
| `XC1180150_Estonia.wav` | 3:21 | 234 | 99% |
| `XC1181792_Spain.mp3` | 4:39 | 244 | 100% |
| `XC1184153_Spain.wav` | 1:03 | 17 | 100% |
| `XC1184684_Austria.wav` | 3:20 | 157 | 100% |
| `XC1185879_Sweden.wav` | 1:29 | 86 | 100% |
| `XC692092_Kenya.mp3` | 1:02 | 51 | 100% |
| `XC782384_Sierra-Leone.wav` | 1:07 | 51 | 98% |
| `XC889825_Zimbabwe.wav` | 1:46 | 61 | 100% |

### Confidence and timing

| Model | Mean Conf Δ | Max Conf Δ | Load (s) | Detect (s) |
| :--- | ---: | ---: | ---: | ---: |
| `Just-Bird-N_fp32.pt` | — | — | 2.1 | 732.1 |
| `Just-Bird-N_fp16.onnx` | 0.0012 | 0.1220 | 2.8 | 69.9 |
| `Just-Bird-N_fp16.tflite` | 0.0007 | 0.0621 | 1.9 | 548.6 |
| `Just-Bird-N_int8.tflite` | 0.0129 | 0.1219 | 3.6 | 483.4 |
| `Just-Bird-N_standalone_fp16.onnx` | 0.0012 | 0.1221 | 4.9 | 47.5 |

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

### Just-Bird-N_fp32.pt

!!! info "Baseline"
    All other formats are compared against this model. Its detections define what a correct result looks like.

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1702 | 1702 |

File size: 14.8 MiB. Load time: 2.1 s. Detection time: 732.1 s.

---

### Just-Bird-N_fp16.onnx

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1702 | 1702 |

!!! success "PASS"
    Matched 1697 of 1702 baseline detections (99.7%), with 5 missed and 5 extra. Mean IoU: 0.997. Mean Conf Δ: 0.0012. Mean start-time shift: 0.001 s.

File size: 7.5 MiB. Load time: 2.8 s. Detection time: 69.9 s.

---

### Just-Bird-N_fp16.tflite

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1702 | 1707 |

!!! success "PASS"
    Matched 1702 of 1702 baseline detections (100.0%), with 0 missed and 5 extra. Mean IoU: 0.998. Mean Conf Δ: 0.0007. Mean start-time shift: 0.001 s.

File size: 8.2 MiB. Load time: 1.9 s. Detection time: 548.6 s.

---

### Just-Bird-N_int8.tflite

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1702 | 1685 |

!!! success "PASS"
    Matched 1621 of 1702 baseline detections (95.2%), with 81 missed and 64 extra. Mean IoU: 0.967. Mean Conf Δ: 0.0129. Mean start-time shift: 0.010 s.

File size: 4.9 MiB. Load time: 3.6 s. Detection time: 483.4 s.

---

### Just-Bird-N_standalone_fp16.onnx

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1702 | 1702 |

!!! success "PASS"
    Matched 1697 of 1702 baseline detections (99.7%), with 5 missed and 5 extra. Mean IoU: 0.997. Mean Conf Δ: 0.0012. Mean start-time shift: 0.001 s.

File size: 9.2 MiB. Load time: 4.9 s. Detection time: 47.5 s.

---
