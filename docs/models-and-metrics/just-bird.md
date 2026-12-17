# Just-Bird Models

Just-Bird finds bird vocalizations of any species and draws a tight box around each call. It has a single class, `bird`. It comes in two sizes:

- **Just-Bird-S**, the default of `birdbox-detect`: the more accurate one.
- **Just-Bird-N**, the default of the [Demo](../demo.md): about three times smaller and, in the browser, more than twice as fast.

Both are DEIM-D-FINE detection transformers [[37]](#ref-huang) [[38]](#ref-peng), started from DEIM's COCO weights [[18]](#ref-coco). They replace the YOLO11s model of BirdBox 2.2.2, which stays usable with `pip install birdbox==2.2.2`. Detections are merged with [window fusion](../how-it-works/overview.md#window-fusion) by default, which also joins same-band boxes less than 0.05 s apart into one phrase box (`--phrase-gap`, `0` keeps one box per call).

Just-Bird-S was trained on 7 December 2026, Just-Bird-N on 17 December 2026. They see [log-floor spectrograms](../how-it-works/spectrogram.md#stage-5-log-floor-normalization) with the [rolling noise floor](../how-it-works/spectrogram.md#stage-5-log-floor-normalization), as BirdBox computes them, and all scores on this page were measured with BirdBox's own detection.

More on Just-Bird:

- [Training](just-bird-training.md): how the call labels were made, the detector's recipe, training curves and boxes per split.
- [Label Refinement](just-bird-label-refinement.md): how the bout labels of four datasets were split into call labels.
- [Model Types](just-bird-model-types.md): the file formats, fp16 and int8, and how closely they match the PyTorch model.
- [Species from BirdNET](just-bird-species-from-birdnet.md): naming the species of the boxes with BirdNET V3.0, and where its window should sit.

---

## Which Model

| | Just-Bird-S | Just-Bird-N |
| :--- | :---: | :---: |
| Network | DEIM-D-FINE-S, 10.2 million parameters | DEIM-D-FINE-N, 3.7 million parameters |
| Default in | `birdbox-detect` | the [Demo](../demo.md) |
| Default threshold | 0.45 | 0.36 |
| F1 at IoU 0.5, Powdermill (unseen site) | **0.430** | 0.418 |
| F1 at IoU 0.75, Powdermill | **0.168** | 0.142 |
| F1 at IoU 0.5, Hawai'i val | **0.621** | 0.568 |
| `.pt` / fp16 `.onnx` file | 41.5 MB / 20.8 MB | 15.6 MB / 7.8 MB |
| 5 minutes of audio, CPU, fp16 `.onnx` | 15 s | 11 s |
| 60 s of audio in the browser | 12.6 s | **5.3 s** |

On the unseen sites Just-Bird-N is level with the YOLO11s model of BirdBox 2.2.2, and Just-Bird-S scores higher, mostly through fewer false alarms, and fits the calls more closely ([below](#performance-on-unseen-sites)). Use Just-Bird-S unless speed or size matter more, for example in the browser or on a small device. Sizes and speed of every file: [Model Types](just-bird-model-types.md).

---

## Training Data

The models were trained on six datasets:

- [Southwestern Amazon Basin](https://doi.org/10.5281/zenodo.7079124){ target="_blank" rel="noopener noreferrer" }
- [Island of Hawai'i](https://doi.org/10.5281/zenodo.7078499){ target="_blank" rel="noopener noreferrer" }
- [Northeastern United States](https://doi.org/10.5281/zenodo.7079380){ target="_blank" rel="noopener noreferrer" }
- [Southern Sierra Nevada mountain range](https://doi.org/10.5281/zenodo.7525805){ target="_blank" rel="noopener noreferrer" }
- [Western United States](https://doi.org/10.5281/zenodo.7050014){ target="_blank" rel="noopener noreferrer" }
- Bird-Sounds-Global: annotated soundscapes from [xeno-canto](https://xeno-canto.org){ target="_blank" rel="noopener noreferrer" } (Lifeplan and SystemShift projects) from many countries

**Labels.** Hawai'i and Southern Sierra Nevada are annotated per call. The other datasets mostly put one box around a whole song or bout. Their boxes were replaced by single-call boxes in two rounds of self-training: a model trained on call-level labels found the calls inside each human box. A clip with a human box it could not replace was discarded, together with all its other boxes. Two further rules refine the labels. A call-sized human box is kept when a teacher box covers at least half of it ([looser rule](just-bird-label-refinement.md#the-looser-rule-for-call-sized-boxes)). Of two nested boxes, only the larger one is kept ([nested boxes](just-bird-label-refinement.md#nested-boxes-in-the-refined-labels)). The labels are those of the YOLO11s model of BirdBox 2.2.2. [Training](just-bird-training.md#training-recipe) shows why, and [Just-Bird Label Refinement](just-bird-label-refinement.md) how.

**Recipe.** DEIM-D-FINE-S and DEIM-D-FINE-N, each started from DEIM's COCO weights of its size, trained for 8 epochs with batch 32. Mixup augmentation [[36]](#ref-mixup) (probability 0.3) is switched off for the last 2 epochs; there are no flips, colour changes, zooms or mosaics, because the axes of a spectrogram are time and frequency. There is no early stopping. Details: [Detector](just-bird-training.md#detector).

---

## Performance on Unseen Sites

None of the training datasets covers these two sets, so they show how the models do on recordings from new sites:

- [**Powdermill**](https://doi.org/10.5061/dryad.d2547d81z){ target="_blank" rel="noopener noreferrer" }, Pennsylvania, USA: 6.4 hours of recordings, 16,052 call labels.
- [**Colombia and Costa Rica**](https://doi.org/10.5281/zenodo.7525349){ target="_blank" rel="noopener noreferrer" }: 34 hours of dawn recordings, 7,338 labels. It is sparsely labelled (3.6 labels per minute, against 42 on Powdermill), so many correct boxes count as false alarms and precision is understated for every model alike.

The score is F1 over boxes on full recordings: a box counts as found when it overlaps a label by at least the given IoU, each label matched once. Boxes are merged with window fusion as BirdBox runs it (phrase gap 0.05 s), and each model uses its default threshold, chosen on the Hawai'i validation recordings ([Thresholds](#thresholds)). IoU 0.5 and 0.75 show how well a box fits the call; IoU 0.25 only asks whether the call was found.

F1 at the default threshold:

| Model (threshold) | Powdermill, IoU 0.25 | IoU 0.5 | IoU 0.75 | Colombia and Costa Rica, IoU 0.25 | IoU 0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Just-Bird-S (0.45) | 0.628 | **0.430** | **0.168** | **0.183** | **0.077** |
| Just-Bird-N (0.36) | **0.630** | 0.418 | 0.142 | 0.165 | 0.068 |
| YOLO11s, BirdBox 2.2.2 (0.13) | 0.617 | 0.410 | 0.141 | 0.167 | 0.070 |

YOLO11s is shown at 0.13, its best threshold on Hawai'i val; its default in BirdBox 2.2.2 was 0.15.

Against YOLO11s, paired bootstrap over the recordings (95% interval):

- **Just-Bird-S is ahead on every set and IoU,** most where the fit of a box counts: on Powdermill +0.011 at IoU 0.25 (+0.005 to +0.018), +0.020 at IoU 0.5 (+0.012 to +0.028) and +0.027 at IoU 0.75 (+0.020 to +0.035); on Colombia and Costa Rica +0.016 (+0.008 to +0.024) and +0.008 (+0.004 to +0.012).
- **Just-Bird-N is level with YOLO11s at less than half its size:** on Powdermill +0.013 at IoU 0.25 (+0.008 to +0.017), +0.008 at IoU 0.5 (+0.001 to +0.014) and +0.001 at IoU 0.75 (−0.004 to +0.007); on Colombia and Costa Rica −0.002 (−0.007 to +0.004) and −0.001 (−0.004 to +0.001).

Before the switch, these were the conditions for shipping each model, fixed before the final runs: at IoU 0.25 on both sets, Just-Bird-S not below YOLO11s and Just-Bird-N at most 0.010 below it. Both passed.

The graph shows F1 at IoU 0.5 for every confidence threshold, on the Hawai'i validation recordings and on Powdermill. The dots mark each model's default threshold.

<img src="../../img/metrics/just_bird_models_F1.png#only-light" width="1000" alt="F1 at IoU 0.5 over the confidence threshold for Just-Bird-S, Just-Bird-N and the YOLO11s model of BirdBox 2.2.2, on the Hawai'i validation recordings and on Powdermill">
<img src="../../img/metrics/just_bird_models_F1_dark.png#only-dark" width="1000" alt="F1 at IoU 0.5 over the confidence threshold for Just-Bird-S, Just-Bird-N and the YOLO11s model of BirdBox 2.2.2, on the Hawai'i validation recordings and on Powdermill">

---

## A Site Left Out of Training

The labels' recipe was worked out with Southern Sierra Nevada left out of training ([Training](just-bird-training.md#training-recipe)). The same test was run for the detector: the Just-Bird-S recipe trained without Southern Sierra Nevada and run on its full recordings, against the YOLO11s recipe of BirdBox 2.2.2 trained the same way. This is a test on a domain the model never saw, like the camera-trap test of the WILDS benchmark, where models are evaluated on camera locations that are not in their training data [[14]](#ref-koh). The curves come from these hold-out models, not from the released weights, which were trained on Southern Sierra Nevada. Here the phrase gap is off, as in the label study.

| Recipe | IoU 0.25 | IoU 0.5 | IoU 0.75 | IoU 0.5, best threshold |
| :--- | :---: | :---: | :---: | :---: |
| Just-Bird-S (DEIM-D-FINE-S) | 0.542 | 0.376 | **0.149** | 0.390 |
| YOLO11s (BirdBox 2.2.2) | **0.559** | 0.388 | 0.112 | 0.390 |

Each recipe at its threshold chosen on Hawai'i val (0.43 and 0.13), paired bootstrap over the 100 recordings:

- **IoU 0.75:** Just-Bird-S fits the calls more closely, +0.037 (95% interval +0.027 to +0.047).
- **IoU 0.5:** the two tie at their best thresholds (0.390 each). At the Hawai'i-val thresholds, Just-Bird-S is 0.012 lower (−0.025 to +0.001).
- **IoU 0.25:** Just-Bird-S finds slightly fewer calls, −0.017 (−0.034 to −0.002). Some Southern Sierra Nevada labels box a whole phrase where the models box single syllables.

<img src="../../img/metrics/just_bird_F1.png#only-light" width="1000" alt="Precision, recall and F1 at IoU 0.5 on the Southern Sierra Nevada hold-out over the confidence threshold, Just-Bird-S recipe against the YOLO11s recipe">
<img src="../../img/metrics/just_bird_F1_dark.png#only-dark" width="1000" alt="Precision, recall and F1 at IoU 0.5 on the Southern Sierra Nevada hold-out over the confidence threshold, Just-Bird-S recipe against the YOLO11s recipe">

At IoU 0.75 a box has to fit the call closely. Here the Just-Bird-S recipe is ahead of the YOLO11s recipe from threshold 0.3 on:

<img src="../../img/metrics/just_bird_F1_iou075.png#only-light" width="1000" alt="F1 at IoU 0.75 on the Southern Sierra Nevada hold-out over the confidence threshold, Just-Bird-S recipe against the YOLO11s recipe">
<img src="../../img/metrics/just_bird_F1_iou075_dark.png#only-dark" width="1000" alt="F1 at IoU 0.75 on the Southern Sierra Nevada hold-out over the confidence threshold, Just-Bird-S recipe against the YOLO11s recipe">

---

## Thresholds

- **Confidence threshold:** each model's default is its best threshold for F1 at IoU 0.5 on the full Hawai'i validation recordings (window fusion, phrase gap 0.05 s): **0.45** for Just-Bird-S, **0.36** for Just-Bird-N. It is stored in each model file and used by `birdbox-detect` and the [Demo](../demo.md) unless you pass `--conf`. On the unseen sites it is close to the best there: on Powdermill Just-Bird-S reaches 0.430 at its default and 0.430 at its best threshold, Just-Bird-N 0.418 against 0.431 (at 0.48). The scores of these models sit higher than those of YOLO11s, so its default 0.15 is far too low for them.

- **Phrase gap:** some labels box a whole phrase where the model boxes single syllables. The default phrase gap of 0.05 s joins same-band boxes less than 0.05 s apart. For these models it hardly matters, F1 at IoU 0.5 at the default thresholds without and with the gap: Hawai'i val 0.623 and 0.621 (Just-Bird-S), 0.571 and 0.568 (Just-Bird-N); Powdermill 0.431 and 0.430, 0.418 and 0.418; Western-US validation minutes 0.214 and 0.213, 0.211 and 0.212. The default stays at 0.05 s, as in BirdBox 2.2.2. If your annotations box single calls, pass `--phrase-gap 0`.

- **Western-US validation:** on these song-labelled minutes, which no model trained on, Just-Bird-S reaches 0.213 at IoU 0.5 and Just-Bird-N 0.212, against 0.207 for YOLO11s (the intervals include zero). At IoU 0.25 they reach 0.527, 0.528 and 0.521. [Phrase Gap](../how-it-works/overview.md#phrase-gap) shows the other gaps.

- **In-domain:** on the full Hawai'i validation recordings, which chose the thresholds and the checkpoints, Just-Bird-S reaches F1 0.621 at IoU 0.5 and 0.383 at IoU 0.75, against 0.563 and 0.232 for YOLO11s. Just-Bird-N reaches 0.568 and 0.252.

---

## References

<a id="ref-koh"></a>
**[14]** Koh, P. W., Sagawa, S., Marklund, H., et al. (2021). "WILDS: A benchmark of in-the-wild distribution shifts." Proceedings of the 38th International Conference on Machine Learning (ICML), PMLR 139:5637–5664.

<a id="ref-coco"></a>
**[18]** Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). "Microsoft COCO: Common objects in context." Computer Vision – ECCV 2014, 740–755.

<a id="ref-mixup"></a>
**[36]** Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). "mixup: Beyond empirical risk minimization." International Conference on Learning Representations (ICLR).

<a id="ref-huang"></a>
**[37]** Huang, S., Lu, Z., Cun, X., Yu, Y., Zhou, X., & Shen, X. (2025). "DEIM: DETR with Improved Matching for Fast Convergence." Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). [https://github.com/Intellindust-AI-Lab/DEIM](https://github.com/Intellindust-AI-Lab/DEIM){ target="_blank" rel="noopener noreferrer" }

<a id="ref-peng"></a>
**[38]** Peng, Y., Li, H., Wu, P., Zhang, Y., Sun, X., & Wu, F. (2025). "D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement." International Conference on Learning Representations (ICLR).
