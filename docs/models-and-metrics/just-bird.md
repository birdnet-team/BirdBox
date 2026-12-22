# Just-Bird Model

Just-Bird finds bird vocalizations of any species and draws a tight box around each call. It has a single class, `bird`. BirdBox has one Just-Bird model, **Just-Bird-N**: the default of `birdbox-detect`, the Python API and the [Demo](../demo.md).

Just-Bird-N is a DEIM-D-FINE-N detection transformer [[11]](#ref-huang) [[23]](#ref-peng), started from DEIM's COCO weights [[16]](#ref-coco) and trained on labels made without YOLO. It replaces the YOLO11s model of BirdBox 2.2.2, which stays usable with `pip install birdbox==2.2.2`. Detections are merged with [window fusion](../how-it-works/overview.md#window-fusion) by default, which also joins same-band boxes less than 0.05 s apart into one phrase box (`--phrase-gap`, `0` keeps one box per call).

Just-Bird-N was trained on 19 December 2026 (BirdBox-Train pull request #62, label chain B). It sees [log-floor spectrograms](../how-it-works/spectrogram.md#stage-5-log-floor-normalization) with the [rolling noise floor](../how-it-works/spectrogram.md#stage-5-log-floor-normalization), as BirdBox computes them, and all scores on this page were measured with BirdBox's own detection.

More on Just-Bird:

- [Training](just-bird-training.md): how the call labels were made, the detector's recipe, training curves and boxes per split.
- [Label Refinement](just-bird-label-refinement.md): how the bout labels of four datasets were split into call labels, and the teachers of BirdBox 2.3.0.
- [Model Types](just-bird-model-types.md): the file formats, what fp16 means, and how closely they match the PyTorch model.
- [Species from BirdNET](just-bird-species-from-birdnet.md): naming the species of the boxes with BirdNET V3.0, and where its window should sit.

---

## At a Glance

| | Just-Bird-N |
| :--- | :---: |
| Network | DEIM-D-FINE-N, 3.7 million parameters |
| Default threshold | 0.42 |
| F1 at IoU 0.5 / 0.75, Powdermill (unseen site) | 0.424 / 0.143 |
| F1 at IoU 0.5 / 0.75, Hawai'i val | 0.597 / 0.345 |
| `.pt2` / fp16 `.onnx` file | 16.6 MB / 7.8 MB |
| 5 minutes of audio, CPU, fp16 `.onnx` | 9 s |
| 60 s of audio in the browser | 4.9 s (YOLO11s of 2.2.2: 4.6 s) |

Against the YOLO11s model of BirdBox 2.2.2, at less than half its size, Just-Bird-N is ahead on Powdermill and draws much tighter boxes on the Hawai'i validation recordings, but finds fewer of the long, phrase-level labels of Colombia and Costa Rica ([below](#performance-on-unseen-sites)). Sizes and speed of every file: [Model Types](just-bird-model-types.md).

---

## Training Data

The model was trained on six datasets:

- [Southwestern Amazon Basin](https://doi.org/10.5281/zenodo.7079124){ target="_blank" rel="noopener noreferrer" }
- [Island of Hawai'i](https://doi.org/10.5281/zenodo.7078499){ target="_blank" rel="noopener noreferrer" }
- [Northeastern United States](https://doi.org/10.5281/zenodo.7079380){ target="_blank" rel="noopener noreferrer" }
- [Southern Sierra Nevada mountain range](https://doi.org/10.5281/zenodo.7525805){ target="_blank" rel="noopener noreferrer" }
- [Western United States](https://doi.org/10.5281/zenodo.7050014){ target="_blank" rel="noopener noreferrer" }
- Bird-Sounds-Global: annotated soundscapes from [xeno-canto](https://xeno-canto.org){ target="_blank" rel="noopener noreferrer" } (Lifeplan and SystemShift projects) from many countries

**Labels.** Hawai'i and Southern Sierra Nevada are annotated per call. The other datasets mostly put one box around a whole song or bout. Their boxes were replaced by single-call boxes in two rounds of self-training: a teacher model trained on call-level labels found the calls inside each human box. A clip with a human box it could not replace was discarded, together with all its other boxes. Two further rules refine the labels. A call-sized human box is kept when a teacher box covers at least half of it ([looser rule](just-bird-label-refinement.md#the-looser-rule-for-call-sized-boxes)). Of two nested boxes, only the larger one is kept ([nested boxes](just-bird-label-refinement.md#nested-boxes-in-the-refined-labels)). The teachers are DEIM-D-FINE-L models, the first trained on the Hawai'i call labels only: **no YOLO model, YOLO weights or YOLO-made label is behind Just-Bird-N** ([The Labels of BirdBox 2.3.0](just-bird-label-refinement.md#the-labels-of-birdbox-230)). The rules were worked out with YOLO11s teachers for BirdBox 2.2.2; [Training](just-bird-training.md#training-recipe) shows why, and [Just-Bird Label Refinement](just-bird-label-refinement.md) how.

**Recipe.** DEIM-D-FINE-N, started from DEIM's COCO weights, trained for 8 epochs with batch 32. Mixup augmentation [[35]](#ref-mixup) (probability 0.3) is switched off for the last 2 epochs; there are no flips, colour changes, zooms or mosaics, because the axes of a spectrogram are time and frequency. There is no early stopping. Details: [Detector](just-bird-training.md#detector).

---

## Performance on Unseen Sites

None of the training datasets covers these two sets, so they show how the model does on recordings from new sites:

- [**Powdermill**](https://doi.org/10.5061/dryad.d2547d81z){ target="_blank" rel="noopener noreferrer" }, Pennsylvania, USA: 6.4 hours of recordings, 16,052 call labels.
- [**Colombia and Costa Rica**](https://doi.org/10.5281/zenodo.7525349){ target="_blank" rel="noopener noreferrer" }: 34 hours of dawn recordings, 7,338 labels. It is sparsely labelled (3.6 labels per minute, against 42 on Powdermill), so many correct boxes count as false alarms and precision is understated for every model alike.

The score is F1 over boxes on full recordings: a box counts as found when it overlaps a label by at least the given IoU, each label matched once. Boxes are merged with window fusion as BirdBox runs it (phrase gap 0.05 s), and each model uses its default threshold, chosen on the Hawai'i validation recordings ([Thresholds](#thresholds)). IoU 0.5 and 0.75 show how well a box fits the call; IoU 0.25 only asks whether the call was found.

F1 at the default threshold:

| Model (threshold) | Powdermill, IoU 0.25 | IoU 0.5 | IoU 0.75 | Colombia and Costa Rica, IoU 0.25 | IoU 0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Just-Bird-N (0.42) | **0.641** | **0.424** | **0.143** | 0.151 | 0.062 |
| YOLO11s, BirdBox 2.2.2 (0.13) | 0.617 | 0.410 | 0.141 | **0.167** | **0.070** |

YOLO11s is shown at 0.13, its best threshold on Hawai'i val; its default in BirdBox 2.2.2 was 0.15.

Against YOLO11s, paired bootstrap over the recordings (95% interval):

- **Powdermill:** +0.024 at IoU 0.25 (+0.016 to +0.033), +0.014 at IoU 0.5 (+0.001 to +0.028) and +0.002 at IoU 0.75 (−0.007 to +0.011).
- **Colombia and Costa Rica:** −0.016 at IoU 0.25 (−0.028 to −0.002) and −0.008 at IoU 0.5 (−0.013 to −0.001). Both models put out about as many boxes (51,511 and 50,170); Just-Bird-N matches 4,451 of the 7,338 labels at IoU 0.25, YOLO11s 4,798. The loss is spread over the recordings (24 of 34 lose matches, 8 gain).

The condition for shipping the model, fixed before it was scored, was: at IoU 0.25 on both sets, at most 0.010 below YOLO11s. **On Colombia and Costa Rica it is not met** (−0.016). Just-Bird-N is released anyway, as a decision that weighs this loss against the gains on Powdermill and in box tightness and against labels made without YOLO; neither the condition nor the threshold was changed after the scores were known.

**Why Colombia and Costa Rica.** Its labels are long phrases. Models trained on labels made with DEIM-D-FINE teachers cut such phrases into more, shorter boxes, and a short box inside a long label does not reach IoU 0.25. The same model trained on the YOLO11s chain's labels was level with YOLO11s there (0.165). If your recordings are labelled in long phrases, check Just-Bird-N on a few of them first; YOLO11s stays usable with `pip install birdbox==2.2.2`.

The graph shows F1 at IoU 0.5 for every confidence threshold, on the Hawai'i validation recordings and on Powdermill. The dots mark each model's default threshold.

<img src="../../img/metrics/just_bird_models_F1.png#only-light" width="1000" alt="F1 at IoU 0.5 over the confidence threshold for Just-Bird-N and the YOLO11s model of BirdBox 2.2.2, on the Hawai'i validation recordings and on Powdermill">
<img src="../../img/metrics/just_bird_models_F1_dark.png#only-dark" width="1000" alt="F1 at IoU 0.5 over the confidence threshold for Just-Bird-N and the YOLO11s model of BirdBox 2.2.2, on the Hawai'i validation recordings and on Powdermill">

**Models that are not released.** Just-Bird-N's recipe was also trained on the labels of the YOLO11s chain. Against that model, Just-Bird-N scores +0.011 at IoU 0.25 and +0.006 at IoU 0.5 on Powdermill, and −0.014 and −0.006 on Colombia and Costa Rica ([The Labels of BirdBox 2.3.0](just-bird-label-refinement.md#the-labels-of-birdbox-230)). The larger DEIM-D-FINE-S fits calls more closely when trained on the YOLO11s chain's labels (Powdermill at IoU 0.75: 0.168 against Just-Bird-N's 0.143), but on labels without YOLO it lost about 0.03 on Colombia and Costa Rica against itself, so BirdBox 2.3.0 has no S model.

---

## Thresholds

- **Confidence threshold:** the default is the best threshold for F1 at IoU 0.5 on the full Hawai'i validation recordings (window fusion, phrase gap 0.05 s): **0.42**. It is stored in each model file and used by `birdbox-detect` and the [Demo](../demo.md) unless you pass `--conf`. On the unseen sites it is close to the best there: on Powdermill Just-Bird-N reaches 0.424 at 0.42 and 0.425 at its best threshold there (0.41). The scores of this model sit higher than those of YOLO11s, so its default 0.15 is far too low for it.

- **Phrase gap:** some labels box a whole phrase where the model boxes single syllables. The default phrase gap of 0.05 s joins same-band boxes less than 0.05 s apart. For this model it hardly matters, F1 at IoU 0.5 at the default threshold without and with the gap: Hawai'i val 0.597 and 0.597; Powdermill 0.425 and 0.424; Western-US validation minutes 0.201 and 0.203. The default stays at 0.05 s, as in BirdBox 2.2.2. If your annotations box single calls, pass `--phrase-gap 0`.

- **Western-US validation:** on these song-labelled minutes, which no model trained on, Just-Bird-N reaches 0.203 at IoU 0.5, against 0.207 for YOLO11s (−0.004, 95% interval −0.015 to +0.009). At IoU 0.25 they reach 0.518 and 0.521. [Phrase Gap](../how-it-works/overview.md#phrase-gap) shows the other gaps.

- **In-domain:** on the full Hawai'i validation recordings, which chose the threshold and the checkpoint, Just-Bird-N reaches F1 0.597 at IoU 0.5 and 0.345 at IoU 0.75, against 0.563 and 0.232 for YOLO11s.

---

## References

<a id="ref-huang"></a>
**[11]** Huang, S., Lu, Z., Cun, X., Yu, Y., Zhou, X., & Shen, X. (2025). "DEIM: DETR with Improved Matching for Fast Convergence." Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). [https://github.com/Intellindust-AI-Lab/DEIM](https://github.com/Intellindust-AI-Lab/DEIM){ target="_blank" rel="noopener noreferrer" }

<a id="ref-coco"></a>
**[16]** Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). "Microsoft COCO: Common objects in context." Computer Vision – ECCV 2014, 740–755.

<a id="ref-peng"></a>
**[23]** Peng, Y., Li, H., Wu, P., Zhang, Y., Sun, X., & Wu, F. (2025). "D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement." International Conference on Learning Representations (ICLR).

<a id="ref-mixup"></a>
**[35]** Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). "mixup: Beyond empirical risk minimization." International Conference on Learning Representations (ICLR).
