# Just-Bird-N Format Parity

BirdBox's models are released in several runtime formats to cover different deployment targets ([Model Types](just-bird-model-types.md)). This page covers **Just-Bird-N**. It shows how each format compares against the PyTorch baseline on identical recordings, so you can confirm that conversion or reduced weight precision does not degrade detection quality.

---

What each format is and what fp16 and int8 mean for these models: [Model Types](just-bird-model-types.md). Each format runs in an environment with its runtime, see [Install Parameters](../installation.md#install-parameters).

---

## Format parity test

The table below is produced automatically by running `python tests/model_format_parity.py` from the repository root. The PyTorch model is the baseline. Every other format runs inference on the same recordings and its boxes after window fusion are matched against the baseline box by box. All formats use the same confidence threshold. It need not be the model's default, because the test compares the formats with each other, not with labels.

!!! note "Last run"
    Generated on 2026-12-20 22:59. Audio: 13 recordings, 36 minutes (see [Test recordings](#test-recordings)), species mapping: `Just-Bird`, confidence threshold: `0.42` (the model's default), baseline: `Just-Bird-N_fp32.pt2` (1740 detections).

!!! info "Not released"
    `Just-Bird-N_int8.tflite` passes this test but is not released: on Powdermill it changed F1 at IoU 0.5 by more than 0.003 against the PyTorch file ([Accuracy of Each File](just-bird-model-types.md#accuracy-of-each-file)).

!!! info "`.pt` and `.pt2`"
    `Just-Bird-N_fp32.pt` is the TorchScript file of BirdBox 2.3.0, which PyTorch 2.16 no longer loads. The `.pt2` replaces it ([#127](https://github.com/birdnet-team/BirdBox/issues/127)); both find the same 1740 detections.

### At a glance

| Model | Format | Size | Detections | Verdict |
| :--- | :--- | ---: | ---: | :---: |
| `Just-Bird-N_fp32.pt2` | `.pt2` | 15.8 MiB | 1740 | _baseline_ |
| `Just-Bird-N_fp16.onnx` | `.onnx` | 7.5 MiB | 1742 | :material-check-circle: PASS |
| `Just-Bird-N_fp16.tflite` | `.tflite` | 8.2 MiB | 1743 | :material-check-circle: PASS |
| `Just-Bird-N_fp32.pt` | `.pt` | 14.8 MiB | 1740 | :material-check-circle: PASS |
| `Just-Bird-N_int8.tflite` | `.tflite` | 4.9 MiB | 1764 | :material-check-circle: PASS |
| `Just-Bird-N_standalone_fp16.onnx` | `.onnx` | 9.1 MiB | 1741 | :material-check-circle: PASS |

### Detection matching

| Model | Matched | Missed | Extra | Match Rate | Mean IoU |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Just-Bird-N_fp32.pt2` | — | — | — | _baseline_ | — |
| `Just-Bird-N_fp16.onnx` | 1732 | 8 | 10 | 99.5% | 0.998 |
| `Just-Bird-N_fp16.tflite` | 1737 | 3 | 6 | 99.8% | 0.998 |
| `Just-Bird-N_fp32.pt` | 1740 | 0 | 0 | 100.0% | 1.000 |
| `Just-Bird-N_int8.tflite` | 1665 | 75 | 99 | 95.7% | 0.965 |
| `Just-Bird-N_standalone_fp16.onnx` | 1732 | 8 | 9 | 99.5% | 0.998 |

### Match rate per recording

Share of the baseline detections in each recording that the other formats reproduce. A format that only fails on some recordings shows up here.

**fp16**

| Recording | Length | Baseline | `fp16.onnx` | `fp16.tflite` |
| :--- | ---: | ---: | ---: | ---: |
| `test.wav` | 5:00 | 133 | 100% | 100% |
| `XC1010642_Rwanda.mp3` | 4:56 | 207 | 100% | 100% |
| `XC1073923_Ethiopia.wav` | 2:16 | 127 | 100% | 100% |
| `XC1170114_South-Africa.wav` | 4:19 | 245 | 100% | 100% |
| `XC1174845_France.mp3` | 2:00 | 85 | 100% | 100% |
| `XC1180150_Estonia.wav` | 3:21 | 193 | 99% | 99% |
| `XC1181792_Spain.mp3` | 4:39 | 346 | 100% | 100% |
| `XC1184153_Spain.wav` | 1:03 | 18 | 100% | 100% |
| `XC1184684_Austria.wav` | 3:20 | 181 | 99% | 99% |
| `XC1185879_Sweden.wav` | 1:29 | 61 | 100% | 100% |
| `XC692092_Kenya.mp3` | 1:02 | 39 | 97% | 100% |
| `XC782384_Sierra-Leone.wav` | 1:07 | 40 | 100% | 100% |
| `XC889825_Zimbabwe.wav` | 1:46 | 65 | 98% | 98% |

**fp32**

| Recording | Length | Baseline | `fp32.pt` |
| :--- | ---: | ---: | ---: |
| `test.wav` | 5:00 | 133 | 100% |
| `XC1010642_Rwanda.mp3` | 4:56 | 207 | 100% |
| `XC1073923_Ethiopia.wav` | 2:16 | 127 | 100% |
| `XC1170114_South-Africa.wav` | 4:19 | 245 | 100% |
| `XC1174845_France.mp3` | 2:00 | 85 | 100% |
| `XC1180150_Estonia.wav` | 3:21 | 193 | 100% |
| `XC1181792_Spain.mp3` | 4:39 | 346 | 100% |
| `XC1184153_Spain.wav` | 1:03 | 18 | 100% |
| `XC1184684_Austria.wav` | 3:20 | 181 | 100% |
| `XC1185879_Sweden.wav` | 1:29 | 61 | 100% |
| `XC692092_Kenya.mp3` | 1:02 | 39 | 100% |
| `XC782384_Sierra-Leone.wav` | 1:07 | 40 | 100% |
| `XC889825_Zimbabwe.wav` | 1:46 | 65 | 100% |

**int8**

| Recording | Length | Baseline | `int8.tflite` |
| :--- | ---: | ---: | ---: |
| `test.wav` | 5:00 | 133 | 95% |
| `XC1010642_Rwanda.mp3` | 4:56 | 207 | 94% |
| `XC1073923_Ethiopia.wav` | 2:16 | 127 | 99% |
| `XC1170114_South-Africa.wav` | 4:19 | 245 | 96% |
| `XC1174845_France.mp3` | 2:00 | 85 | 93% |
| `XC1180150_Estonia.wav` | 3:21 | 193 | 93% |
| `XC1181792_Spain.mp3` | 4:39 | 346 | 95% |
| `XC1184153_Spain.wav` | 1:03 | 18 | 94% |
| `XC1184684_Austria.wav` | 3:20 | 181 | 98% |
| `XC1185879_Sweden.wav` | 1:29 | 61 | 100% |
| `XC692092_Kenya.mp3` | 1:02 | 39 | 97% |
| `XC782384_Sierra-Leone.wav` | 1:07 | 40 | 95% |
| `XC889825_Zimbabwe.wav` | 1:46 | 65 | 98% |

**standalone fp16**

| Recording | Length | Baseline | `standalone_fp16.onnx` |
| :--- | ---: | ---: | ---: |
| `test.wav` | 5:00 | 133 | 100% |
| `XC1010642_Rwanda.mp3` | 4:56 | 207 | 100% |
| `XC1073923_Ethiopia.wav` | 2:16 | 127 | 100% |
| `XC1170114_South-Africa.wav` | 4:19 | 245 | 100% |
| `XC1174845_France.mp3` | 2:00 | 85 | 100% |
| `XC1180150_Estonia.wav` | 3:21 | 193 | 99% |
| `XC1181792_Spain.mp3` | 4:39 | 346 | 100% |
| `XC1184153_Spain.wav` | 1:03 | 18 | 100% |
| `XC1184684_Austria.wav` | 3:20 | 181 | 99% |
| `XC1185879_Sweden.wav` | 1:29 | 61 | 100% |
| `XC692092_Kenya.mp3` | 1:02 | 39 | 97% |
| `XC782384_Sierra-Leone.wav` | 1:07 | 40 | 100% |
| `XC889825_Zimbabwe.wav` | 1:46 | 65 | 98% |

### Confidence and timing

| Model | Mean Conf Δ | Max Conf Δ | Load (s) | Detect (s) |
| :--- | ---: | ---: | ---: | ---: |
| `Just-Bird-N_fp32.pt2` | — | — | 7.4 | 56.1 |
| `Just-Bird-N_fp16.onnx` | 0.0010 | 0.1134 | 2.0 | 41.5 |
| `Just-Bird-N_fp16.tflite` | 0.0005 | 0.0930 | 1.1 | 343.0 |
| `Just-Bird-N_fp32.pt` | 0.0000 | 0.0000 | 1.2 | 52.0 |
| `Just-Bird-N_int8.tflite` | 0.0151 | 0.1469 | 0.9 | 296.0 |
| `Just-Bird-N_standalone_fp16.onnx` | 0.0009 | 0.1134 | 2.3 | 26.9 |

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

### Just-Bird-N_fp32.pt2

!!! info "Baseline"
    All other formats are compared against this model. Its detections define what a correct result looks like.

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1740 | 1740 |

File size: 15.8 MiB. Load time: 7.4 s. Detection time: 56.1 s.

---

### Just-Bird-N_fp16.onnx

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1740 | 1742 |

!!! success "PASS"
    Matched 1732 of 1740 baseline detections (99.5%), with 8 missed and 10 extra. Mean IoU: 0.998. Mean Conf Δ: 0.0010. Mean start-time shift: 0.001 s.

File size: 7.5 MiB. Load time: 2.0 s. Detection time: 41.5 s.

---

### Just-Bird-N_fp16.tflite

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1740 | 1743 |

!!! success "PASS"
    Matched 1737 of 1740 baseline detections (99.8%), with 3 missed and 6 extra. Mean IoU: 0.998. Mean Conf Δ: 0.0005. Mean start-time shift: 0.001 s.

File size: 8.2 MiB. Load time: 1.1 s. Detection time: 343.0 s.

---

### Just-Bird-N_fp32.pt

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1740 | 1740 |

!!! success "PASS"
    Matched 1740 of 1740 baseline detections (100.0%), with 0 missed and 0 extra. Mean IoU: 1.000. Mean Conf Δ: 0.0000. Mean start-time shift: 0.000 s.

File size: 14.8 MiB. Load time: 1.2 s. Detection time: 52.0 s.

---

### Just-Bird-N_int8.tflite

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1740 | 1764 |

!!! success "PASS"
    Matched 1665 of 1740 baseline detections (95.7%), with 75 missed and 99 extra. Mean IoU: 0.965. Mean Conf Δ: 0.0151. Mean start-time shift: 0.015 s.

File size: 4.9 MiB. Load time: 0.9 s. Detection time: 296.0 s.

---

### Just-Bird-N_standalone_fp16.onnx

| Species | Baseline | This model |
| :--- | ---: | ---: |
| `bird` | 1740 | 1741 |

!!! success "PASS"
    Matched 1732 of 1740 baseline detections (99.5%), with 8 missed and 9 extra. Mean IoU: 0.998. Mean Conf Δ: 0.0009. Mean start-time shift: 0.001 s.

File size: 9.1 MiB. Load time: 2.3 s. Detection time: 26.9 s.

---
