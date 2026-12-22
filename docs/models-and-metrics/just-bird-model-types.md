# Just-Bird Model Types

Just-Bird-N comes in several file formats. All files hold the same trained network; they differ in the runtime they need and in how precisely the weights are stored. This page shows what each file is, how large and fast it is, and how close its detections come to the PyTorch file.

| | Just-Bird-N |
| :--- | :--- |
| Network | DEIM-D-FINE-N |
| Parameters | 3.7 million |
| Default threshold | 0.42 |

[Model and Performance](just-bird.md) shows how it does on recordings from sites it was not trained on.

---

## Formats

Pick a format with `--format` and a weight precision with `--precision` ([Model Download](../installation.md#model-download)). Each format needs its runtime, see [Install Parameters](../installation.md#install-parameters).

| File | Size |
| :--- | ---: |
| `Just-Bird-N_fp32.pt2` | 16.6 MB |
| `Just-Bird-N_fp16.onnx` | 7.8 MB |
| `Just-Bird-N_fp16.tflite` | 8.6 MB |
| `Just-Bird-N_standalone_fp16.onnx` | 9.5 MB |

- **`.pt2`** is a `torch.export` program: PyTorch 2.7 or newer runs it without the code it was trained with. It is the reference the other formats are compared with, and the default of `birdbox-detect`. It replaces the TorchScript `Just-Bird-N_fp32.pt` of BirdBox 2.3.0, which PyTorch 2.16 no longer loads ([#127](https://github.com/birdnet-team/BirdBox/issues/127)). Both hold the same network: on the CPU they give identical detections on Powdermill, and the `.pt2` finds the same boxes in every PyTorch version from 2.7.1 to 2.16.0.
- **`.onnx`** runs in ONNX Runtime, on the CPU or an NVIDIA GPU, and in other languages (C++, Java, C#, JavaScript).
- **`.tflite`** runs in LiteRT (formerly TensorFlow Lite), on the CPU, for example on a Raspberry Pi or a phone. It takes one window at a time.
- **The standalone graph** (`_standalone_fp16.onnx`) takes audio and returns finished detections: the spectrogram, the network, NMS and the merge are inside. The [Demo](../demo.md) runs it in the browser. See [Standalone ONNX Model](../installation.md#standalone-onnx-model).

---

## fp32, fp16 and int8

The suffix names how the weights are **stored**. All files compute in 32-bit floating point (fp32):

- **fp32**: every weight as a 32-bit float, as trained.
- **fp16**: the weights as 16-bit floats, turned back into fp32 when the model runs. The file is half as large. Rounding a weight to fp16 changes it by at most 0.05%, except for the tiniest weights, and the detections hardly change (see [Accuracy of Each File](#accuracy-of-each-file)).
- **int8**: the weights as 8-bit integers with one scale per output channel. The file is smaller again, and the detections change more. Just-Bird-N has no int8 file (below).

None of the files quantizes the activations, the values computed between the layers. As every file computes in fp32, a smaller file loads faster but does not run faster.

**Not released:**

- **`Just-Bird-N_int8.onnx`** (6.5 MB) would be only 17% smaller than the fp16 `.onnx` file: the ONNX int8 format stores only the linear layers as int8, and most of Just-Bird-N's weights sit in the convolutions of its backbone.
- **`Just-Bird-N_int8.tflite`** (5.1 MB) changed F1 at IoU 0.5 on Powdermill by 0.0037 against the PyTorch file, more than the 0.003 a file may differ ([below](#accuracy-of-each-file)). Its score was higher, not lower, but a file is released only if it reproduces the `.pt` file's results.

---

## Accuracy of Each File

Each file was run through `birdbox-detect` on the 77 Powdermill recordings (6.4 hours, a site none of the training datasets covers) and scored against the labels: F1 at the default threshold 0.42, window fusion with phrase gap 0.05 s. A file is released only if it stays within 0.003 of the PyTorch file at IoU 0.25 and at IoU 0.5.

| File | F1, IoU 0.25 | Difference | F1, IoU 0.5 | Difference | Detections |
| :--- | :---: | :---: | :---: | :---: | ---: |
| `_fp32.pt2` | 0.6415 | | 0.4239 | | 15,917 |
| (`_fp32.pt`, BirdBox 2.3.0) | 0.6415 | 0 | 0.4239 | 0 | 15,917 |
| `_fp16.onnx` | 0.6413 | −0.0002 | 0.4242 | +0.0003 | 15,901 |
| `_fp16.tflite` | 0.6413 | −0.0001 | 0.4242 | +0.0003 | 15,915 |
| `_standalone_fp16.onnx` | 0.6414 | < 0.0001 | 0.4242 | < 0.0001 | 15,902 |
| (`_int8.onnx`) | 0.6416 | +0.0001 | 0.4245 | +0.0006 | 15,915 |
| (`_int8.tflite`) | 0.6425 | +0.0010 | 0.4276 | **+0.0037** | 15,854 |

Differences to the `.pt2` file; in brackets the files that are not released. The `.pt2` and BirdBox 2.3.0's `.pt` give the same raw detections to the last digit (PyTorch 2.7.1, CPU); with PyTorch 2.16.0 the `.pt2` has the same F1 and detections. The standalone graph is compared with the Python path of the fp16 `.onnx` file, whose detections it reproduces up to one in 15,901 (0.006%).

Each file's detections are also compared box by box with those of the `.pt2` file on the recordings of the [format parity test](just-bird-n-format-parity.md#test-recordings): [Just-Bird-N format parity](just-bird-n-format-parity.md).

The network keeps its 300 strongest candidate boxes. A small numerical difference can move a candidate just above or below that cut, so a few boxes appear in one format and not in another, mostly weak ones near the threshold. The F1 scores above show what this does to the results.

---

## Speed

Time for the 5-minute `tests/test.wav`, `birdbox-detect` with one worker and its default threads, on a 12-core desktop processor that other jobs were also using lightly. Each includes about 5 s for starting Python, reading the audio and computing the spectrogram.

| File | CPU | NVIDIA GPU |
| :--- | ---: | ---: |
| `_fp32.pt2` | 11 s | 8 s |
| `_fp16.onnx` | 9 s | – |
| `_fp16.tflite` | 53 s | – |
| `_standalone_fp16.onnx` | 6 s | – |

- **ONNX Runtime is the fastest on the CPU**, and the standalone graph faster still.
- **`.tflite` is slow on a desktop CPU:** LiteRT runs one window at a time. It is meant for small devices where PyTorch and ONNX Runtime do not fit.
- **The `.pt2` takes about 1 s longer on the CPU** than the TorchScript `.pt` of BirdBox 2.3.0: 10.9 s against 9.9 s, and on the GPU 8.3 s against 8.0 s (the two files alternately, median of 3, PyTorch 2.7.1). The other rows of the table were measured in an earlier session.
- **On an NVIDIA GPU** the network itself is fast, and the spectrogram on the CPU sets the time for a short file. On Powdermill the `.pt2` on the GPU scored F1 0.641 / 0.424 at IoU 0.25 / 0.5, as on the CPU.
- **In the browser** (the [Demo](../demo.md), ONNX Runtime Web with one thread, measured in Node.js on the same machine), 60 s of audio take about 4.9 s with Just-Bird-N, and 4.6 s with the YOLO11s graph of BirdBox 2.2.2.

**Against YOLO11s of BirdBox 2.2.2.** The same file on the same machine's CPU, each version with its own code and model files, one worker and its default threads, PyTorch 2.7.1 and ONNX Runtime 1.27.0 in both. The two versions ran alternately, and the table shows the median of 3 runs:

| File | 2.3.0, Just-Bird-N | 2.2.2, YOLO11s |
| :--- | ---: | ---: |
| `.pt` (fp32, BirdBox 2.3.0's TorchScript file) | 10 s | 16 s |
| `.onnx` (fp16) | 9 s | 18 s |

Just-Bird-N works through the 3-second windows 2.4 times as fast with the `.pt` file (46 windows per second, against 19) and 4 times as fast with the `.onnx` file (70, against 17). Part of the gain comes from the smaller network (3.7 million parameters, YOLO11s 9.4 million). The rest comes from BirdBox 2.3.0, which draws the network's images in memory instead of as matplotlib PNG files. In the browser the order is reversed, as above.
