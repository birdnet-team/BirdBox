# BirdBox licensing notice

Copyright (c) 2025-2026 BirdNET-Team

This file explains which license applies to which part of BirdBox. The license
texts themselves ([LICENSE](LICENSE), [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0)) are
authoritative.

## Summary

- **BirdBox's own code is MIT.** Source code, scripts, documentation and images
  written by BirdNET-Team and contributors are licensed under the
  [MIT License](LICENSE), unless a file or the table below says otherwise.
- **The model weights are Apache-2.0.** Just-Bird-N is a DEIM-D-FINE-N detector,
  fine-tuned by BirdNET-Team from the COCO checkpoint of
  [DEIM](https://github.com/Intellindust-AI-Lab/DEIM), which is licensed under the
  [Apache License 2.0](LICENSE-APACHE-2.0), on labels made without YOLO. The
  fine-tuned weights are distributed under the same license, in every format (`.pt2`,
  `.pt`, `.onnx`, `.tflite`, the standalone graph). Attribution, training labels and changes
  [below](#model-weights).
- **No AGPL-3.0.** BirdBox contains no AGPL-3.0 code and does not depend on any:
  Ultralytics is no longer used, and no Ultralytics code, YOLO weights or YOLO-made
  labels are behind the shipped weights. The YOLO11 models of BirdBox 2.2.2 and
  earlier keep their AGPL-3.0 terms.
- **No network code is shipped.** BirdBox loads the models as `torch.export` programs
  (`.pt2`; TorchScript `.pt` in BirdBox 2.3.0), ONNX or TFLite files that hold the whole
  computation. DEIM's code is not part of BirdBox
  and not needed to run the models.

Earlier versions of BirdBox keep the license terms they were published with.

## License by path

Paths are those of the repository. In the installed package `birdbox`, `src/` is `birdbox/`, and `taxonomies/Cornell-to-AviList-mapping.json` is `birdbox/data/Cornell-to-AviList-mapping.json`.

| Path | License | Notes |
|---|---|---|
| Everything authored by BirdNET-Team and contributors not listed below (`src/`, `tests/`, `taxonomies/*.py`, `install.py`, `run_*.sh`/`.ps1`/`.bat`, `docs/`, configuration) | MIT | Source files carry `SPDX-License-Identifier: MIT` headers. |
| `mel_filterbank()` in `src/inference/onnx_export.py` | ISC | Adapted from `librosa.filters.mel` (librosa 0.11.0), marked with `SPDX-Snippet` tags. Rest of the file is MIT. Notice [below](#librosa). |
| Inferno, magma and viridis colormap tables in `docs/javascripts/demo/colormaps.js` | CC0-1.0 | 8-bit samples of the matplotlib colormaps by Nathaniel J. Smith and Stéfan van der Walt, released under CC0. |
| `docs/models/Just-Bird-N_fp16.onnx` | Apache-2.0 | The standalone graph of the model (spectrogram, network, merge); their network weights are DEIM-D-FINE weights fine-tuned by BirdNET-Team. Notice [below](#model-weights). |
| Model weights distributed outside this repository (the release assets of each [GitHub release](https://github.com/birdnet-team/BirdBox/releases), [TUC-Cloud](https://tuc.cloud/index.php/s/ET4KE4LdSaysSSL)) | Apache-2.0 | The same models as `.pt`, `.onnx`, `.tflite` and standalone `.onnx` files. Notice [below](#model-weights). |
| `tests/test.wav` and the spectrogram image `docs/img/example_viz.png` | CC-BY-4.0 | Soundscape `UHH_001_S01_20161121_150000` from the BirdNET Hawaii soundscape collection, and a spectrogram of it. Attribution [below](#audio-samples). |
| `docs/audio/BirdNET_soundscape_32kHz.flac`, the screenshots `docs/img/demo_screenshot_light.png`, `docs/img/demo_screenshot_dark.png` and the figures `docs/img/how-it-works/window_fusion.png`, `docs/img/how-it-works/window_fusion_dark.png`, `docs/img/how-it-works/window_fusion_steps.png`, `docs/img/how-it-works/window_fusion_steps_dark.png`, `docs/img/how-it-works/spectrogram_views_stft.png`, `docs/img/how-it-works/spectrogram_views_logfloor.png`, `docs/img/how-it-works/spectrogram_views_window.png`, `docs/img/how-it-works/spectrogram_start_long.png`, `docs/img/how-it-works/spectrogram_start_cut.png`, `docs/img/how-it-works/spectrogram_start_diff.png` | MIT | Example soundscape `birdnet_analyzer/example/soundscape.wav` of [BirdNET-Analyzer](https://github.com/birdnet-team/BirdNET-Analyzer) (Copyright (c) 2024 birdnet-team, MIT License), resampled from 48 kHz to 32 kHz. The same file is the sample of the BirdNET website demo. The screenshots show it in the Demo tab; the figures show a spectrogram of it with BirdBox detections. |
| `docs/img/metrics/just_bird_label_example.png`, `docs/img/metrics/just_bird_label_example_dark.png` | CC-BY-4.0 | Spectrogram of a training clip from the Northeastern United States soundscape collection, with annotation boxes. Attribution [below](#training-clips-in-the-documentation-figures). |
| `docs/img/metrics/just_bird_refine_cases.png`, `docs/img/metrics/just_bird_refine_cases_dark.png` | CC-BY-4.0 | Spectrograms of six training clips from the Northeastern United States, Western United States and Southwestern Amazon Basin soundscape collections, with annotation boxes. Attribution [below](#training-clips-in-the-documentation-figures). |
| `taxonomies/eBird_taxonomy_codes_2024E.json` | MIT | Copy of `birdnet_analyzer/eBird_taxonomy_codes_2024E.json` of [BirdNET-Analyzer](https://github.com/birdnet-team/BirdNET-Analyzer) (Copyright (c) 2024 birdnet-team, MIT License). Species codes and names of the eBird/Clements taxonomy. Attribution [below](#ebird-taxonomy). |
| `taxonomies/Cornell-to-AviList-mapping.json` | CC-BY-4.0 | Data derived from the AviList v2025 checklist. Attribution [below](#avilist). |
| Soundscapes fetched by `tests/parity_audio/download.py` | Not MIT | Not part of the repository. xeno-canto recordings under the Creative Commons licenses listed in `tests/parity_audio/recordings.csv`. |

## Third-party dependencies

BirdBox installs or loads third-party packages that are not part of this
repository and keep their own licenses: the Python packages in
`requirements.txt`, `model_format_requirements/` and `install.py`, and the
scripts the documentation site loads from
CDNs (see `extra_javascript` in `mkdocs.yml`, and ONNX Runtime Web in
`docs/javascripts/demo/ort-worker.js` for the Demo tab).

## Model weights

The weights of Just-Bird-N (the network inside every model file and inside
`docs/models/Just-Bird-N_fp16.onnx`) were made by BirdNET-Team by fine-tuning this
checkpoint:

| Model | Start checkpoint | Source | License |
|---|---|---|---|
| Just-Bird-N | `deim_dfine_hgnetv2_n_coco.pth` (DEIM-D-FINE-N, COCO), SHA-256 `8536a97a57bad2951cb4679e8578be225e4a19db678ab568a44e538f4f0fc917` | [DEIM](https://github.com/Intellindust-AI-Lab/DEIM) model zoo, commit `09d35d5` | Apache-2.0 |

> DEIM: DETR with Improved Matching for Fast Convergence. Copyright (C)
> INTELLINDUST INFORMATION TECHNOLOGY (SHENZHEN) CO., LTD. and all its affiliates.
> Licensed under the Apache License, Version 2.0. DEIM builds on
> [D-FINE](https://github.com/Peterande/D-FINE) and RT-DETR (Apache-2.0).

Pretraining of this checkpoint, as its sources state: detection on COCO 2017
(annotations CC BY 4.0, images under the Flickr terms of their owners), with an
HGNetV2-B0 backbone initialized from PaddlePaddle's PP-HGNetV2 ImageNet-1k weights
(Apache-2.0).

Changes: the network was trained further on BirdBox's spectrogram images of bird
vocalizations (one class, `bird`, 256 x 256 log-floor spectrograms), and exported in
deploy mode with an output in the layout BirdBox decodes, as `torch.export` (`.pt2`;
TorchScript `.pt` in BirdBox 2.3.0), ONNX and TFLite files; the ONNX and TFLite variants store their weights as fp16 and compute in
fp32. Training code: [BirdBox-Train](https://github.com/birdnet-team/BirdBox-Train),
`training_and_validation/dfine/`.

Training labels: the boxes the network was trained on were made without YOLO. The
Hawai'i and Southern Sierra Nevada collections keep their human call annotations. In
the four others (Northeastern United States, Western United States, Southwestern
Amazon Basin, Bird-Sounds-Global) the human annotations mark whole bouts; their boxes
were refined in two rounds by DEIM-D-FINE-L teacher models, also fine-tuned from
DEIM's Apache-2.0 COCO checkpoint: the first teacher trained on the Hawai'i human
call annotations only, the second on a quarter of the Hawai'i clips and the first
teacher's refined boxes.
No Ultralytics code, no YOLO weights and no labels made by a YOLO model were used to
make the shipped weights. Only the design of the refinement (two rounds, the same box
rules) follows the earlier YOLO11 label chain of BirdBox 2.2.2. The training
recordings keep their own licenses; see
[Training](docs/models-and-metrics/just-bird-training.md).

## Audio samples

`tests/test.wav` and the spectrogram images listed above are taken from or made
from:

> Amanda Navine, Stefan Kahl, Ann Tanimoto-Johnson, Holger Klinck, Patrick Hart
> (2022). *A collection of fully-annotated soundscape recordings from the Island
> of Hawai'i* (Version 1) [Data set]. Zenodo.
> https://doi.org/10.5281/zenodo.7078499

Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

Changes: `tests/test.wav` is recording `UHH_001_S01_20161121_150000`, converted
from FLAC to 16-bit mono WAV at 32 kHz. The samples are identical to the original.
`docs/img/example_viz.png` shows a spectrogram of `tests/test.wav` with BirdBox
detections drawn on top.

## Training clips in the documentation figures

`docs/img/metrics/just_bird_label_example*.png` and
`docs/img/metrics/just_bird_refine_cases*.png` show 3 s training clips of the
Just-Bird model. They are taken from:

> Stefan Kahl, Russell Charif, Holger Klinck (2022). *A collection of
> fully-annotated soundscape recordings from the Northeastern United States*
> (Version 2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.7079380
> (clip `SSW_101_9_12.0s_to_15.0s` in both figures; clips
> `SSW_240_40_7.5s_to_10.5s`, `SSW_109_10_13.5s_to_16.5s` and
> `SSW_060_53_39.0s_to_42.0s` in `just_bird_refine_cases*.png`)

> Stefan Kahl, Connor M. Wood, Philip Chaon, M. Zachariah Peery, Holger Klinck
> (2022). *A collection of fully-annotated soundscape recordings from the Western
> United States* (Version 1) [Data set]. Zenodo.
> https://doi.org/10.5281/zenodo.7050014 (clip
> `SNE_022_19_1.5s_to_4.5s` in `just_bird_refine_cases*.png`)

> W. Alexander Hopping, Stefan Kahl, Holger Klinck (2022). *A collection of
> fully-annotated soundscape recordings from the Southwestern Amazon Basin*
> (Version 1) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.7079124
> (clip `PER_018_54_36.0s_to_39.0s`)

These three collections are licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

Changes: each clip is a 3 s excerpt, converted to a PCEN mel spectrogram. The human
annotation boxes and the boxes of the BirdBox label refinement are drawn on top.

## AviList

`taxonomies/Cornell-to-AviList-mapping.json` is derived from:

> AviList Core Team. 2025. *AviList: The Global Avian Checklist*, v2025.
> https://doi.org/10.2173/avilist.v2025

AviList: The Global Avian Checklist © 2025 by AviList Core Team is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Changes: generated from `AviList-v2025-11Jun-extended.xlsx` by
`taxonomies/create_cornell_to_AviList_mapping.py`. Only species-rank rows with a
Cornell Lab species code are kept, reduced to the columns
`Species_code_Cornell_Lab`, `Scientific_name` and `English_name_AviList`. Species
codes are lowercased and deduplicated (first row wins), and a missing English
name is replaced by the scientific name.

## eBird taxonomy

`taxonomies/eBird_taxonomy_codes_2024E.json` is an unchanged copy of
`birdnet_analyzer/eBird_taxonomy_codes_2024E.json` from
[BirdNET-Analyzer](https://github.com/birdnet-team/BirdNET-Analyzer), added there
in commit `838385cc5a8eb5afadb359ca5113b875c9897d87` (2025-05-08). BirdNET-Analyzer
is Copyright (c) 2024 birdnet-team and licensed under the
[MIT License](https://github.com/birdnet-team/BirdNET-Analyzer/blob/main/LICENSE).

The file maps the eBird species codes of the 6,522 BirdNET V2.4 classes to
"Genus species_Common Name" and back. The codes and names come from the eBird
taxonomy of the Cornell Lab of Ornithology, version 2024 according to the file
name: *The eBird/Clements Checklist of Birds of the World*, v2024.
See [The eBird Taxonomy](https://science.ebird.org/en/use-ebird-data/the-ebird-taxonomy)
and the [Clements Checklist](https://www.birds.cornell.edu/clementschecklist/) for the
full citation.

## librosa

`mel_filterbank()` in `src/inference/onnx_export.py` is adapted from librosa,
which is distributed under the following license:

```text
ISC License

Copyright (c) 2013--2023, librosa development team.

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```
