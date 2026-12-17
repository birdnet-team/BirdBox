# Just-Bird Model Types

Just-Bird comes in two sizes and in several file formats. All files of one size hold the same trained network; they differ in the runtime they need and in how precisely the weights are stored. This page shows what each file is, how large and fast it is, and how close its detections come to the PyTorch file.

---

## Two Sizes

| | Just-Bird-N | Just-Bird-S |
| :--- | :--- | :--- |
| Network | DEIM-D-FINE-N | DEIM-D-FINE-S |
| Parameters | 3.7 million | 10.2 million |
| Default threshold | 0.36 | 0.45 |
| Default in | the [Demo](../demo.md) | `birdbox-detect` |

Just-Bird-S scores higher, mostly through fewer false alarms, and fits calls more closely; Just-Bird-N is about three times smaller and, in the browser, more than twice as fast, so the demo uses it. [Model and Performance](just-bird.md) compares both on recordings from sites they were not trained on.

---

## Formats

Pick a model with `--model Just-Bird-S` or `--model Just-Bird-N`, a format with `--format` and a weight precision with `--precision` ([Model Download](../installation.md#model-download)). Each format needs its runtime, see [Install Parameters](../installation.md#install-parameters).

| File | Just-Bird-N | Just-Bird-S |
| :--- | ---: | ---: |
| `_fp32.pt` | 15.6 MB | 41.5 MB |
| `_fp16.onnx` | 7.8 MB | 20.8 MB |
| `_int8.onnx` | – | 15.8 MB |
| `_fp16.tflite` | 8.6 MB | 22.0 MB |
| `_int8.tflite` | 5.1 MB | – |
| `_standalone_fp16.onnx` | 9.6 MB | 22.8 MB |

- **`.pt`** is a TorchScript file: PyTorch runs it without the code it was trained with. It is the reference the other formats are compared with, and the default of `birdbox-detect`.
- **`.onnx`** runs in ONNX Runtime, on the CPU or an NVIDIA GPU, and in other languages (C++, Java, C#, JavaScript).
- **`.tflite`** runs in LiteRT (formerly TensorFlow Lite), on the CPU, for example on a Raspberry Pi or a phone. It takes one window at a time.
- **The standalone graph** (`_standalone_fp16.onnx`) takes audio and returns finished detections: the spectrogram, the network, NMS and the merge are inside. The [Demo](../demo.md) runs it in the browser. See [Standalone ONNX Model](../installation.md#standalone-onnx-model).

---

## fp32, fp16 and int8

The suffix names how the weights are **stored**. All files compute in 32-bit floating point (fp32):

- **fp32**: every weight as a 32-bit float, as trained.
- **fp16**: the weights as 16-bit floats, turned back into fp32 when the model runs. The file is half as large. Rounding a weight to fp16 changes it by at most 0.05%, except for the tiniest weights, and the detections hardly change (see [Accuracy of Each File](#accuracy-of-each-file)).
- **int8**: the weights of the linear layers as 8-bit integers with one scale per output channel, the other weights as fp16 (`.onnx`); in the `.tflite` file the convolutions too. The file is smaller again, and the detections change more.

None of the files quantizes the activations, the values computed between the layers. As every file computes in fp32, a smaller file loads faster but does not run faster.

Two files are not released:

- **Just-Bird-N as int8 `.onnx`:** most of Just-Bird-N's weights sit in convolutions, which the `.onnx` int8 file keeps in fp16. It would be only 17% smaller than the fp16 file.
- **Just-Bird-S as int8 `.tflite`:** it found 0.005 less F1 at IoU 0.25 on Powdermill than the `.pt` file, more than the 0.003 a released file may lose (see below).

---

## Accuracy of Each File

Each file was run through `birdbox-detect` on the 77 Powdermill recordings (6.4 hours, a site none of the training datasets covers) and scored against the labels: F1 at the model's default threshold, window fusion with phrase gap 0.05 s. A file is released only if it stays within 0.003 of the `.pt` file at IoU 0.25 and at IoU 0.5.

| File | Just-Bird-N, IoU 0.25 | IoU 0.5 | Just-Bird-S, IoU 0.25 | IoU 0.5 |
| :--- | ---: | ---: | ---: | ---: |
| `_fp32.pt` | 0.6297 | 0.4175 | 0.6284 | 0.4296 |
| `_fp16.onnx` | +0.0006 | +0.0009 | −0.0001 | +0.0002 |
| `_int8.onnx` | (+0.0007) | (+0.0010) | +0.0004 | +0.0002 |
| `_fp16.tflite` | +0.0003 | +0.0004 | +0.0003 | +0.0002 |
| `_int8.tflite` | +0.0024 | +0.0023 | (**−0.0054**) | (−0.0004) |
| `_standalone_fp16.onnx` | +0.0006 | +0.0009 | 0.0000 | +0.0002 |

Differences to the `.pt` file; in brackets the files that are not released. The standalone graph is compared with the Python path of the fp16 `.onnx` file, whose detections it reproduces up to 0.02%.

Each file's detections are also compared box by box with those of the `.pt` file on the recordings of the [format parity test](just-bird-s-format-parity.md#test-recordings):

- [Just-Bird-N format parity](just-bird-n-format-parity.md)
- [Just-Bird-S format parity](just-bird-s-format-parity.md)

The network keeps its 300 strongest candidate boxes. A small numerical difference can move a candidate just above or below that cut, so a few boxes appear in one format and not in another, mostly weak ones near the threshold. The F1 scores above show what this does to the results.

---

## Speed

Time for the 5-minute `tests/test.wav` on the CPU (a 12-core desktop processor that other jobs were using, so the numbers are rough), `birdbox-detect` with one worker and its default threads. Each includes about 5 s for starting Python, reading the audio and computing the spectrogram.

| File | Just-Bird-N | Just-Bird-S |
| :--- | ---: | ---: |
| `_fp32.pt` | 14 s | 19 s |
| `_fp16.onnx` | 11 s | 15 s |
| `_int8.onnx` | – | 14 s |
| `_fp16.tflite` | 65 s | 139 s |
| `_int8.tflite` | 57 s | – |
| `_standalone_fp16.onnx` | 9 s | 11 s |

- **ONNX Runtime is the fastest on the CPU**, and the standalone graph a little faster still.
- **`.tflite` is slow on a desktop CPU:** LiteRT runs one window at a time. It is meant for small devices where PyTorch and ONNX Runtime do not fit.
- **On an NVIDIA GPU**, `.pt` and `.onnx` run on the GPU when PyTorch or ONNX Runtime finds one (not measured here).
- **In the browser** (the [Demo](../demo.md), ONNX Runtime Web with one thread, measured in Node.js on the same machine), 60 s of audio take 5.3 s with Just-Bird-N and 12.6 s with Just-Bird-S. The YOLO11s graph of BirdBox 2.2.2 took 6.1 s.
