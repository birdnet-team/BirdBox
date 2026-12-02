# Birds-With-Labels Model

The Birds-With-Labels model combines all five Zenodo datasets mentioned in the [introduction](overview.md#available-models) with Bird-Sounds-Global, annotated soundscapes from [xeno-canto](https://xeno-canto.org){ target="_blank" rel="noopener noreferrer" }.
The five datasets bring almost 407 hours of soundscape recordings with 155,584 bounding box labels of 281 bird species. Bird-Sounds-Global adds 111 hours with 62,030 labels of 765 species from many countries.
The model has 634 classes: the 281 species of the five datasets, the 351 Bird-Sounds-Global species with at least 10 training labels in at least 3 recordings, the class `unknown` for the rest, and `bird` for calls of any species. Annotation files write `unknown` as `????` (see [Labels of unknown species](../data/annotations.md)).

It finds calls as [Just-Bird](just-bird.md) does, with one tight box per call, and names each box after its species when it is sure. Otherwise the box is named `bird`. [Species Names](../how-it-works/overview.md#species-names) explains how.

<img src="../../img/metrics/birds_with_labels_example.png#only-light" width="1000" alt="Eight seconds of a Powdermill recording: seven human labels, four long boxes of the previous model, and eleven call boxes of Birds-With-Labels, two of them named">
<img src="../../img/metrics/birds_with_labels_example_dark.png#only-dark" width="1000" alt="Eight seconds of a Powdermill recording: seven human labels, four long boxes of the previous model, and eleven call boxes of Birds-With-Labels, two of them named">

Eight seconds from [Powdermill](#performance-on-unseen-sites), a place the model was not trained on. White boxes are named `bird`. The model boxes six of the seven labelled vocalizations, names two of them correctly and leaves the others as `bird`. It also boxes five short sounds at 5 to 8 kHz that have no label. The [previous model](birds-with-labels-training.md#models-and-terms) draws four boxes of several seconds.

More on Birds-With-Labels:

- [Training](birds-with-labels-training.md): the three training steps and what each of them changed, training curves, and boxes per species and split.
- [Call Labels](birds-with-labels-call-labels.md): how the song labels were split into call labels that keep their species.
- [Bird Class and Names](birds-with-labels-bird-class.md): how the model finds calls and names them, and how far the names can be trusted.
- [Model Types](birds-with-labels-model-types.md): the export formats and how closely they match the PyTorch model.

The detections behind the scores of Birds-With-Labels come from BirdBox as it ships: the rolling noise floor (each test minute after the audio before it) and names at a species score of 0.25. Merge, threshold and NMS differ, and each section says which ones it uses. *Chosen on val* means the ones that score best on the val splits with the human labels. All test labels are the human labels.

---

## Finding Calls

With species ignored, the model finds calls as well as Just-Bird. Every box and every label counts as `bird`, so F1 measures finding calls alone. Both models use NMS at IoU 0.5, stricter than BirdBox's default of 0.7, and the merge and threshold that score best on val.

| Test set | Just-Bird | Birds-With-Labels |
| :--- | :---: | :---: |
| Five datasets, IoU 0.25 | 0.404 | 0.412 |
| Five datasets, IoU 0.5 | 0.223 | 0.235 |
| Bird-Sounds-Global, IoU 0.25 | 0.367 | 0.377 |
| Bird-Sounds-Global, IoU 0.5 | 0.195 | 0.197 |
| Hawai'i and Southern Sierra Nevada (labelled per call), IoU 0.5 | 0.558 | 0.576 |
| Hawai'i and Southern Sierra Nevada (labelled per call), IoU 0.75 | 0.297 | 0.291 |

Just-Bird was trained on the test splits of Birds-With-Labels too, so it has seen these recordings. A second check uses 14 soundscapes without human labels, so Just-Bird's boxes (confidence 0.15) serve as the reference.
{: #fourteen-soundscapes }

- the sample of the [BirdNET website demo](https://birdnet.cornell.edu/demo/#birdbox){ target="_blank" rel="noopener noreferrer" }
- the 12 xeno-canto soundscapes from Europe and Africa of the [format parity test](birds-with-labels-model-types.md#test-recordings)
- `tests/test.wav`, a Hawai'i recording from the train split, which both models trained on

The first 13 come from places outside the training data. The model draws about as many boxes, covers 76% of Just-Bird's (each by at least half of its duration), and 7% of its boxes lie elsewhere. The previous model covered 31%.

---

## Performance on Unseen Sites

Two sets with human boxes come from none of the training sources. They show how the model does in places it was not trained on:

- **Powdermill**, Pennsylvania ([Chronister et al.](https://doi.org/10.5061/dryad.d2547d81z){ target="_blank" rel="noopener noreferrer" }): 6.4 hours of morning recordings with 16,052 boxes. 40 of its 48 species are among the model's classes.
- **Colombia and Costa Rica** ([Vega-Hidalgo et al.](https://doi.org/10.5281/zenodo.7525349){ target="_blank" rel="noopener noreferrer" }): 34 hours on coffee farms with 7,338 boxes. 29 of its 90 species are among the model's classes.

**Finding calls.** F1 with species ignored, each model at its default threshold and merge, with NMS at IoU 0.5 instead of the default 0.7:

| Test set | Just-Bird | Previous model | Birds-With-Labels |
| :--- | :---: | :---: | :---: |
| Powdermill, IoU 0.25 | 0.620 | 0.277 | **0.656** |
| Powdermill, IoU 0.5 | 0.415 | 0.112 | **0.465** |
| Colombia and Costa Rica, IoU 0.25 | 0.172 | 0.173 | **0.182** |
| Colombia and Costa Rica, IoU 0.5 | 0.071 | 0.066 | **0.078** |

Precision and recall at IoU 0.25 over all confidence thresholds. The dots are the default thresholds:

<img src="../../img/metrics/birds_with_labels_outside.png#only-light" width="1000" alt="Precision against recall at IoU 0.25 of Just-Bird, Birds-With-Labels and the previous model on Powdermill and on Colombia and Costa Rica">
<img src="../../img/metrics/birds_with_labels_outside_dark.png#only-dark" width="1000" alt="Precision against recall at IoU 0.25 of Just-Bird, Birds-With-Labels and the previous model on Powdermill and on Colombia and Costa Rica">

- **The model finds calls at least as well as Just-Bird** in both places.
- **The default threshold carries over.** On Powdermill the best threshold and merge would gain only 0.001 at IoU 0.25.
- **Colombia and Costa Rica is sparsely labelled.** It has 3.6 labels per minute against 42 on Powdermill, and 27% of the model's boxes with a score of at least 0.7 lie more than 0.5 s from any label. So many boxes count as wrong for every model, and only the comparison tells something.

**Every threshold on Powdermill.** The two figures below give precision, recall and F1 at IoU 0.5 for every confidence threshold from 0.01, summed over all boxes and labels of Powdermill. Each model uses its default merge and NMS at IoU 0.5. The dotted line is the default threshold of Birds-With-Labels, 0.21. First with species ignored, as in the table above:

<img src="../../img/metrics/birds_with_labels_powdermill_boxes.png#only-light" width="1000" alt="Precision, recall and F1 at IoU 0.5 on Powdermill with species ignored, for every confidence threshold from 0.01: Birds-With-Labels reaches F1 0.46 at its default threshold of 0.21, above Just-Bird at almost every threshold and far above the previous model">
<img src="../../img/metrics/birds_with_labels_powdermill_boxes_dark.png#only-dark" width="1000" alt="Precision, recall and F1 at IoU 0.5 on Powdermill with species ignored, for every confidence threshold from 0.01: Birds-With-Labels reaches F1 0.46 at its default threshold of 0.21, above Just-Bird at almost every threshold and far above the previous model">

- **The default threshold lies on the plateau of F1.** The best threshold, 0.34, adds only 0.003.
- **Recall stays below 0.5 at every threshold.** At 0.05 the boxes overlap 98% of the labels, but only 46% of the labels get a box at IoU 0.5. The boxes that come close (IoU 0.1 to 0.5) are mostly larger than the label, at the median 1.5 times as long and 1.4 times as wide. And in the dawn chorus 56% of the labels overlap a label of another species. One box then covers the calls of several species, and it can match only one of their labels. The recall of Just-Bird stays below 0.5 as well.
- **Below 0.05, recall falls.** The weak boxes reach almost every remaining label (99% at 0.01), but the boxes get larger (median length 1.14 s at 0.05, 1.20 s at 0.01), and fewer of them fit at IoU 0.5: 42% of the labels get one at 0.01.

With species, a box counts only if it overlaps a label of its own species at IoU 0.5. Boxes named `bird` are left out, because they claim no species:

<img src="../../img/metrics/birds_with_labels_powdermill_species.png#only-light" width="1000" alt="Precision, recall and F1 at IoU 0.5 on Powdermill with species, boxes named bird left out, for every confidence threshold from 0.01: Birds-With-Labels reaches F1 0.19 at its default threshold of 0.21, the previous model at most 0.09">
<img src="../../img/metrics/birds_with_labels_powdermill_species_dark.png#only-dark" width="1000" alt="Precision, recall and F1 at IoU 0.5 on Powdermill with species, boxes named bird left out, for every confidence threshold from 0.01: Birds-With-Labels reaches F1 0.19 at its default threshold of 0.21, the previous model at most 0.09">

- **The model scores twice as high as the previous one:** F1 0.19 at the default threshold, against at most 0.09.
- **Recall stays near 0.12 at every threshold.** On Powdermill only 19% of the boxes get a name. Whether a box gets one depends on the label threshold (0.25), not on the confidence threshold. A lower confidence adds named boxes, but almost no correct ones.
- **Precision is lower than in [How Reliable Are the Names](birds-with-labels-bird-class.md#how-reliable-are-the-names)** (74% on Powdermill). There a name counts as right when the box lies on a call of that species. Here the box also has to match the label at IoU 0.5, one box per label, and named boxes off any label count as wrong.

**Names carry over less.** On Powdermill 19% of the boxes get a name. Of the named boxes on a call of a labelled species, 74% are right. On the test splits of the five datasets it is 45% and 94%. [How Reliable Are the Names](birds-with-labels-bird-class.md#how-reliable-are-the-names) has all numbers.

---

## Species

Two kinds of test tell apart how well the model names species and how well its boxes match the labels. Most labels of the five datasets and Bird-Sounds-Global box a whole song, while the model boxes each call. Thresholds are chosen on val. The box-by-box tests also choose the merge on val, the others use the boxes before merging.

**Which species are there, and where.** These tests barely depend on the shape of the boxes, except *boxes inside a label*. Presence compares the species detected in each 3 s segment or whole recording with the species labelled there. A species that is detected but not labelled counts as wrong. Bout-aware matching counts a label as found when boxes of its species lie inside it, and a box as correct when it lies inside a label of its species. At least half of the box has to lie inside. *Either way* also accepts a label that lies at least half inside a box. Macro F1 over the labelled species of the five datasets and Bird-Sounds-Global together:

| Test | Previous model | Birds-With-Labels |
| :--- | :---: | :---: |
| Presence, 3 s segments | 0.515 | 0.512 |
| Presence, whole recordings | 0.610 | 0.621 |
| Bout-aware, boxes inside a label | 0.440 | 0.477 |
| Bout-aware, either way | 0.477 | 0.486 |

The model names species as well as the previous one: presence and *either way* change by −0.003 to +0.011. The gain of *boxes inside a label* (0.440 to 0.477) is partly shape, because a short call box fits into a label more easily than a song box.

**Box by box.** Each box has to overlap a label of its species at the given IoU:

| Test set | Previous model | Birds-With-Labels |
| :--- | :---: | :---: |
| Five datasets, IoU 0.25 | 0.524 | 0.389 |
| Bird-Sounds-Global, IoU 0.25 | 0.337 | 0.304 |
| Hawai'i and Southern Sierra Nevada (labelled per call), IoU 0.5 | 0.488 | 0.492 |
| Hawai'i and Southern Sierra Nevada (labelled per call), IoU 0.75 | 0.247 | 0.260 |

On labels per call the model is level with the previous one, at IoU 0.75 as well: the interval of the difference includes 0. On song labels it scores lower: one song label meets several call boxes, and at most one of them can match it.

Boxes named `bird` are not counted in these tests. They claim a call, not a species.

---

## Precision, Recall and F1-Score

The graph below shows precision, recall and F1 on the **test splits** against the confidence threshold, each averaged over the species with test labels (macro average), at IoU 0.25. The boxes are merged as BirdBox ships, by window fusion with a 0.05 s phrase gap, and the best threshold is read off the test split. So the values differ a little from the box-by-box table above.
The upper plot is the test split of the five datasets, the lower one the test split of Bird-Sounds-Global. The confidence is the bird score, so the threshold decides which calls are found. Which of them get a species name is decided by the species score.
Both test splits are labelled mostly per song, so the scores are lower than on call labels (see [Species](#species)). The default threshold is 0.21.

<img src="../../img/metrics/birds_with_labels_F1.png#only-light" width="1000" alt="Macro precision, recall and F1 for every confidence threshold, best F1 0.394 at 0.21 on the test split of the five datasets and 0.292 at 0.15 on the Bird-Sounds-Global test split">
<img src="../../img/metrics/birds_with_labels_F1_dark.png#only-dark" width="1000" alt="Macro precision, recall and F1 for every confidence threshold, best F1 0.394 at 0.21 on the test split of the five datasets and 0.292 at 0.15 on the Bird-Sounds-Global test split">

!!! info "Average over the labelled species"
    The F-beta analysis (`f_beta_score_analysis.py`) also averages over species that have detections but no test labels, each with an F1 of 0 (`Overall_Macro`). A model with more classes has more of them, so this page averages over the labelled species only: 184 in the test split of the five datasets, 357 in Bird-Sounds-Global.

!!! info "Starting at 0.05"
    The test detections were made at a confidence of 0.05, so the curves start there.

---

## Top Performing Species

The figure shows the F1-score against the confidence threshold for the 12 best species among the 82 with at least 50 labels in the test split of the five datasets.
Species with fewer labels are left out: with only a few labels, a high F1 is mostly chance. The 12 species reach a best F1 of 0.78 to 0.95.

<img src="../../img/metrics/birds_with_labels_top.png#only-light" width="1000" alt="F1 against the confidence threshold for the 12 best species with at least 50 test labels in the five datasets">
<img src="../../img/metrics/birds_with_labels_top_dark.png#only-dark" width="1000" alt="F1 against the confidence threshold for the 12 best species with at least 50 test labels in the five datasets">
