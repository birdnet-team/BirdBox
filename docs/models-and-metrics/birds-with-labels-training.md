# Birds-With-Labels Training

How the [Birds-With-Labels model](birds-with-labels.md) was trained, in three steps: species from human labels (step 1), call boxes (step 2) and the bird class (step 3). The page also shows what each step changed, the training curves, what else was tried, and the data. Two pages go into detail. [Call Labels](birds-with-labels-call-labels.md) shows how the training labels were made, and [Bird Class and Names](birds-with-labels-bird-class.md) how the model finds and names calls.

---

## Models and Terms

Three models take part in the three training steps. Two of them are teachers:

| Model | What it is | What it does here |
| :--- | :--- | :--- |
| **Previous model**, also called the **species teacher** when it teaches | The result of step 1, a model that draws one box per species over a whole song. | Step 2 starts from its weights. A copy that no longer changes is the species teacher. It picks the species of a call when [several are possible](birds-with-labels-call-labels.md#one-call-several-species), and keeps the student from forgetting species in steps 2 and 3. |
| **Call teacher** | Teacher 2 of the [Just-Bird recipe](just-bird-training.md#training-recipe). It has one class. | Finds the calls inside the human boxes. |
| **Student** | The model being trained in steps 2 and 3. | Its best epoch in step 3 is Birds-With-Labels. |

These terms are used on this page and on the two detail pages:

| Term | Meaning |
| :--- | :--- |
| **Human labels** | The boxes people drew. Most of them cover a whole song or several calls. The Just-Bird pages call these bout labels. |
| **Call labels** | Mostly one box per call, made from the human labels (see [Call Labels](birds-with-labels-call-labels.md)). |
| **Class score** | A number between 0 and 1 that the model gives each class, its confidence that the class is there. The scores of the species are the species scores. |
| **Position** | One of the points in the image at which YOLO predicts a box and its class scores, 1,344 in a 256×256 image. |
| **Target** | What the model should have given, a class score or the edges of a box. |
| **Loss** | How far the model's class scores and boxes are from their targets. Training makes it smaller. |
| **Distillation** | Training a student on the class scores of a teacher, in addition to the labels. |

---

## Training Recipe

The model has to do two things that pull in different directions. It should find every call and box it tightly, as [Just-Bird](just-bird.md) does. And it should know 632 species, many of them from a few dozen examples. The recipe learns these one after the other, and each step starts from the weights of the step before:

```mermaid
flowchart TD
  human["Human labels,<br/>per song and per call<br/>five datasets<br/>+ Bird-Sounds-Global"]
  coco["YOLO11l<br/>COCO weights"]
  jb["Call teacher<br/>(Just-Bird's teacher 2)"]
  s1["Step 1: species<br/>two runs on human labels,<br/>15 + 13 epochs kept"]
  prev["Previous model,<br/>the species teacher"]
  labels["Call labels<br/>one box per call, with species"]
  s2["Step 2: call boxes<br/>10 epochs, with distillation"]
  s3["Step 3: bird class<br/>10 epochs, with distillation"]
  out["Birds-With-Labels<br/>632 species, unknown, bird"]
  coco --> s1
  human --> s1
  s1 --> prev
  prev -- "starting weights" --> s2
  prev -.-> s2
  prev -.-> s3
  prev -- "which species" --> labels
  jb -- "where" --> labels
  human --> labels
  labels --> s2
  labels --> s3
  s2 --> s3
  s3 --> out
```

Dotted arrows are distillation: the later steps also learn the species scores of the previous model, which keeps them from forgetting species. Solid arrows are everything else that goes into a step, such as weights and labels. The call teacher says where the calls are, and the species teacher says which species they are. [Models and Terms](#models-and-terms) explains the names.

| | Step 1: species | Step 2: call boxes | Step 3: bird class |
| :--- | :--- | :--- | :--- |
| Starts from | COCO weights [[18]](#ref-coco) | previous model (step 1) | step 2 |
| Labels | human | call labels | call labels |
| Classes | 633 | 633 | 634, with `bird` |
| Distillation | none | from the previous model, weight 2 | from the previous model, weight 2 |
| Epochs run | 30, then 23 | 10 | 10 |
| Learning rate | 1e-3, then 8.6e-4 | 3e-4 | 3e-4 |
| Kept epoch | 15, then 13 | 10 | 9 |
| Training time per epoch | 21 min | 20 min | 21 min |

All steps train YOLO11l on 256×256 pixel images of 3 s clips, with AdamW, weight decay 0.01 and batches of 64. The augmentation includes mixup [[36]](#ref-mixup) and cutmix. Only the first run of step 1 switched them off for its last 10 epochs, after the kept epoch. Mosaic and flips are not used. The images have the [rolling noise floor](../how-it-works/spectrogram.md#stage-5-log-floor-normalization), so the model sees in training what it sees in a recording.

Rare species appear more often in training than in the data. Each epoch repeats an image more often the rarer its rarest species is (repeat-factor sampling [[7]](#ref-gupta), threshold 0.001). In steps 2 and 3 this turns 270,949 images into 293,839 per epoch. The rarest are shown up to 12 times.

### Step 1: Species From Human Labels

The first step learns the species, from the boxes people drew. Its result is the previous model.

- **First run:** 30 epochs with a cosine decay of the learning rate. Validation mAP50 on the human labels peaked at epoch 15 (0.416) and fell to 0.393 by epoch 30.
- **Second run:** from epoch 15 of the first run. The learning rate goes back up to 8.6e-4 and then decays linearly, by about 1% of that per epoch. So it stays high (7.5e-4 at the kept epoch), while the cosine decay of the first run had already reached 5.6e-4 at epoch 15. Validation mAP50 rose to 0.423 at epoch 13 of this run, and it stopped early after epoch 23.

These values are on the human labels of the val splits. On the [call labels](#what-the-call-labels-change), the same model has a validation mAP50 of only 0.232, because it draws song boxes.

Most of these labels box a whole song. So on the song-labelled datasets the previous model draws boxes of 2 to 3 s, over the pauses between the calls as well.

### Step 2: Call Boxes Without Forgetting Species

The second step replaces the song boxes with call boxes. The call teacher finds the calls inside each human box, and each call takes the species of that box. [Call Labels](birds-with-labels-call-labels.md) explains the rule.

The step does two things. The call labels change the shape of the boxes. Distillation keeps the species while that happens.

#### What the Call Labels Change

The call labels alone turn song boxes into call boxes. Here the previous model is compared with the same model trained on the call labels without distillation, with distillation, and after step 3:

| | Previous model | Call labels, no distillation | Call labels, distillation | After step 3 (released) |
| :--- | ---: | ---: | ---: | ---: |
| Match with the call labels (mAP50-95) | 0.094 | 0.282 | 0.247 | 0.256 |
| Median box length, Northeastern US test | 2.99 s | 0.65 s | 1.26 s | 0.56 s |
| Presence, 3 s segments (macro F1) | 0.515 | 0.492 | 0.516 | 0.512 |

The match is the mAP50-95 on the val splits with the call labels. Distillation uses weight 2. [What Distillation Protects](#what-distillation-protects) compares the tests.

- **The call labels reshape the boxes.** Without distillation the match triples, and the boxes shrink to about a fifth.
- **Distillation keeps the species.** It gives up part of the new shape for them. The match falls from 0.282 to 0.247, and the boxes get longer, from 0.65 s to 1.26 s.
- **Step 3 tightens the boxes again.** They end at 0.56 s, close to the call labels (0.65 s on the same split).

The change is largest where the human labels are longer than one call. The table shows mAP50-95 on the test clips, without distillation. Call labels were made for the test clips too, but only for this comparison. All other tests use the human labels:

| Dataset | Human labels | Match with call labels: previous → new | Match with human labels: previous → new |
| :--- | :--- | ---: | ---: |
| Northeastern US | per song | 0.027 → **0.351** | 0.289 → 0.024 |
| Western US | per song | 0.063 → **0.380** | 0.218 → 0.033 |
| Amazon Basin | per song | 0.132 → **0.280** | 0.304 → 0.118 |
| Bird-Sounds-Global | mixed, mostly more than one call | 0.086 → **0.278** | 0.182 → 0.059 |
| Hawai'i | per call | 0.273 → 0.277 | same labels |
| Southern Sierra Nevada | per call | 0.247 → 0.238 | same labels |

Song boxes and call boxes cannot both match. So a model that draws call boxes loses against the human song labels, even if every call is right. The two datasets labelled per call stay level, because the previous model already drew call boxes there.

**Why the match triples and presence barely moves.** The two scores ask different questions and use different labels. Take a song of 3 s with six calls of 0.3 s:

| | Previous model: one box of 3 s | New model: six call boxes |
| :--- | :--- | :--- |
| Match with the six call labels | none found, the IoU is at most 0.1 | all six found |
| Presence, 3 s segments | right | right |
| Bout-aware, either way | right | right |

The previous model already knew the species and only drew the box differently. So the [species tests that ignore box shape](#what-distillation-protects) have little to gain. The numbers fit this:

- **The stricter the overlap, the larger the gain.** Without distillation, mAP50 rises from 0.232 to 0.438 (1.9 times) and mAP50-95 from 0.094 to 0.282 (3 times).
- **Where the labels did not change, nothing is gained.** Hawai'i and Southern Sierra Nevada stay level. If the model named species better in general, they should rise too.

So the rise of the match is mostly new box shapes. It does not show that the model names species better. Step 2 alone also covers no more of Just-Bird's boxes in the [14 soundscapes](birds-with-labels.md#fourteen-soundscapes). It covers [31% of them](#what-each-step-changes), as the previous model does. The jump comes with step 3.

!!! note "What the Match Can Tell"
    The call labels come from the call teacher, which trained on some of these clips. So the match measures agreement with the call teacher, not with people. The independent test is [Powdermill](birds-with-labels.md#performance-on-unseen-sites), labelled by people at an unseen site. There F1 for finding calls at IoU 0.25 rises from 0.277 for the previous model to 0.656 for the released model, which includes step 3.

#### What Distillation Protects

Training on the call labels alone makes the model worse at some species. Where the call teacher finds only a few calls of a song, the rest of that song becomes background. The model then learns to ignore the species there. The species are not gone, but some are found [less often](#which-species-are-found-less-often).

Distillation repairs this [[10]](#ref-hinton). The species teacher looks at the same image, and its species scores become a second target. The labels say where the calls are, and the species teacher says which species are heard. Training a model on new labels while holding it to the answers it gave before is known as learning without forgetting [[17]](#ref-lwf).

The loss of the class scores has two parts:

$$
L_{\text{cls}} = \underbrace{\text{BCE}(\text{student}, \text{call labels})}_{\text{match the call labels}} + w \cdot \underbrace{\text{KL}(\text{species teacher} \,\|\, \text{student})}_{\text{stay close to the previous model}}
$$

**BCE** is binary cross-entropy, the usual classification loss of YOLO. At every position, the model answers one yes-or-no question per class: is this an Ovenbird? Is this a Veery? For a score $p$ and a target $y$ the loss is

$$
\text{BCE}(p, y) = -\big[\, y \log p + (1 - y) \log (1 - p) \,\big]
$$

Say the target is 1. A score of 0.9 then costs 0.11, and a score of 0.1 costs 2.30. YOLO's own targets for a call lie between 0 and 1. They are higher where the predicted box fits the label better, and 0 at positions without a label.

**KL** is the Kullback-Leibler divergence. It measures how far the student's score $p$ is from the score $q$ of the species teacher. It is 0 when they agree:

$$
\text{KL}(q \,\|\, p) = \text{BCE}(p, q) - \text{BCE}(q, q)
$$

It is computed at every position and for each of the 633 classes, in steps 2 and 3. At the start of step 2 it is 0, because the student still equals the species teacher. The new class `bird` of step 3 has no KL part. The box loss uses the call labels only.

**An example.** An Ovenbird sings, but the call teacher misses one of the bird's calls, so this call has no label. BCE alone then teaches that nothing is there. The species teacher still hears the Ovenbird, so KL pulls the class score back up. At weight 2 the two balance at two thirds of the species teacher's score.

The weight $w$ sets how much the species teacher counts. Five runs were compared. The figure has three plots, one below the other, with the weight at the bottom:

- **Plot A:** how well the species are found, as the change against the previous model.
- **Plot B:** how well the boxes match the call labels.
- **Plot C:** how long the boxes are.

**Weight 0 means no distillation at all.** All five runs train on the call labels, also the one at weight 0. So the step from the previous model to weight 0 is what the call labels do. The way from weight 0 to the right is what distillation does.

<img src="../../img/metrics/birds_with_labels_distillation.png#only-light" width="1000" alt="Three plots for distillation weights 0, 0.5, 1, 2 and 4: change of the macro F1 of three species tests against the previous model, mAP50-95 on the call labels, and median box length, with the previous model as a line in each">
<img src="../../img/metrics/birds_with_labels_distillation_dark.png#only-dark" width="1000" alt="Three plots for distillation weights 0, 0.5, 1, 2 and 4: change of the macro F1 of three species tests against the previous model, mAP50-95 on the call labels, and median box length, with the previous model as a line in each">

Seen from weight 0, distillation wins back species in plot A. It costs some of the match in plot B, and the boxes get longer in plot C. The large rise in plot B, from 0.094 to 0.282, comes from the call labels alone. Plot A has three tests, and plot B has the match with the call labels. All four need the right species. They differ in the place and shape of the box, and in the labels they compare with:

| Test | What counts as right | Place | Box shape | Compared with |
| :--- | :--- | :--- | :--- | :--- |
| **Presence, 3 s segments** | The species is detected and labelled in the segment. Detected but not labelled counts as wrong. | only the segment | ignored | human labels, test |
| **Bout-aware, either way** | A box of the species lies at least half inside the label, or the label at least half inside the box. | roughly | ignored | human labels, test |
| **Box by box, IoU 0.25** | A box and a label of one species overlap with an IoU of at least 0.25. A label can match only one box. | yes | loosely | human labels, test |
| **Match (mAP50-95)** | As box by box, but at ten IoU thresholds from 0.5 to 0.95, on 3 s clips and without merging boxes. | yes | strictly | call labels, val |

All four use the five datasets and Bird-Sounds-Global together. The scores are calculated in two ways:

- **Macro F1** (the first three) is the F1 of each species at one confidence threshold, averaged over the species. The threshold is chosen on the val splits with the human labels, for each model and test.
- **mAP50-95** (the match) is the average precision of each class over all confidence thresholds, averaged over the classes and the ten IoU thresholds. The classes are the species and the class `unknown`.

So the match also needs the right species. Its rise comes mostly from the shape of the boxes, as [explained above](#what-the-call-labels-change).

**An example.** In the song of 3 s from above, the human label is one box. The model draws six correct call boxes of 0.3 s in it, as tall as the label.

- **Presence:** right, the species is found in the segment.
- **Bout-aware:** right, the label is found.
- **Box by box:** each call box covers a tenth of the label, so its IoU is 0.1. The label counts as missed, and all six boxes count as wrong.
- **Match:** right, because it compares with the call labels. Each box has its own.

**Why box by box falls while the match rises.** They compare with different labels, and call boxes cannot match both. Box by box uses the human labels, which mostly box a whole song. The match uses the call labels, one box per call. The [table per dataset](#what-the-call-labels-change) shows it with the same score on the same clips. On Northeastern US, mAP50-95 rises from 0.027 to 0.351 against the call labels. Against the human labels it falls from 0.289 to 0.024. So box by box falls mostly because the boxes change shape, and this is what raises the match.

Box by box loses much less than mAP50-95 on the human labels, 0.073 of 0.406. There are three likely reasons, which were not measured one by one:

- **Boxes are merged first.** The merge is chosen on the val splits with the human labels. It joins part of the call boxes into songs again.
- **An IoU of 0.25 is loose.** mAP50-95 needs at least 0.5, and at 0.5 box by box loses more as well (0.310 to 0.202).
- **Not every label is a song of several calls.** Labels per call and songs without pauses lose little or nothing.

Not all of the 0.073 is shape. Without distillation the model also finds some species less often, as presence shows (−0.022). At weight 2 presence is back, but box by box still loses 0.025. This rest is mostly shape.

**How to read plot A.** Each value is the change of macro F1 against the previous model, which is the line at 0. The points at weight 0 show the call labels alone, so comparing the others with them shows what distillation does. It wins back all of the loss in the first two tests, and two thirds of it box by box:

| Test | Previous model | Without distillation | Weight 2 |
| :--- | ---: | ---: | ---: |
| Presence, 3 s segments | 0.515 | −0.022 | +0.001 |
| Bout-aware, either way | 0.477 | −0.015 | +0.003 |
| Box by box, IoU 0.25 | 0.406 | −0.073 | −0.025 |

**How to read plots B and C.** Weight 0 is the call labels alone, without distillation. From there the match with the call labels falls with every weight, from 0.282 to 0.229, and the boxes get longer. Both stay far from the previous model (0.094 in plot B, 2.99 s in plot C) even at weight 4. So distillation gives up part of the new shape, but does not undo it.

- **Without distillation** (weight 0) the boxes are tightest. The species tests that ignore box shape lose only 0.015 to 0.022. Training still starts from the previous model, and every call label carries its species.
- **Up to weight 2** this loss disappears. At 2, presence and bout-aware matching are level with the previous model.
- **At weight 4** precision falls, and the boxes get longer. The model drifts back to the previous one.
- **Box by box** (dashed in plot A) is mostly about box shape, as in the example. It stays below the previous model at every weight, because that model draws song boxes. It is highest at weight 4, partly because the boxes are longer there. So it is no reason for a weight above 2. On the two datasets labelled per call, weight 0 is level with the previous model (0.488 for both at IoU 0.5).

Weight 2 is the balance: the species are level with the previous model, and the boxes are much closer to call boxes than to song boxes. The boxes it draws are still longer than the call labels, 1.26 s against 0.65 s. Step 3 closes that gap.

#### Which Species Are Found Less Often

The average hides that the loss is uneven. It is largest for species whose songs have few call labels. The table groups the 495 species of the presence test by the share of the time of their human boxes that the call labels cover. Recall is the share of labelled 3 s segments in which the species is found. The values are the mean change against the previous model:

| Covered by call labels | Species | Recall without distillation | Recall at weight 2 |
| :--- | ---: | ---: | ---: |
| up to 30% | 32 | −0.177 | −0.034 |
| 30 to 45% | 86 | −0.062 | −0.004 |
| 45 to 60% | 163 | −0.034 | −0.008 |
| 60 to 75% | 158 | −0.021 | 0.000 |
| above 75% | 56 | −0.013 | −0.009 |
| **all** | **495** | **−0.041** | **−0.007** |

The loss is one of recall. Precision changes little on average, by −0.002 without distillation and +0.006 at weight 2.

### Step 3: The Bird Class

After step 2 the model boxes calls and knows its species. But in the [14 soundscapes](birds-with-labels.md#fourteen-soundscapes) it covered only a third of the boxes Just-Bird draws. Just-Bird learns one class from every box. Here each species class learns from its own boxes, half of the species from fewer than 134.

The third step adds a class `bird` that every box trains, whatever its species. Its score finds the calls, and the species scores name them. [Bird Class and Names](birds-with-labels-bird-class.md) explains both.

### What Each Step Changes

<img src="../../img/metrics/birds_with_labels_steps.png#only-light" width="1000" alt="Just-Bird's boxes covered in 14 soundscapes, box length and the macro F1 of two species tests after each of the three training steps">
<img src="../../img/metrics/birds_with_labels_steps_dark.png#only-dark" width="1000" alt="Just-Bird's boxes covered in 14 soundscapes, box length and the macro F1 of two species tests after each of the three training steps">

- **Calls in 14 soundscapes:** the bird class brings the jump, from 31% to 76% of Just-Bird's boxes. Thirteen of them come from places outside the training data ([which ones](birds-with-labels.md#fourteen-soundscapes)). No human labels exist for them, so Just-Bird's boxes are the reference, right or wrong. Each model runs at its own threshold. Two sets with human labels are tested in [Performance on Unseen Sites](birds-with-labels.md#performance-on-unseen-sites).
- **Box length:** each step makes the boxes shorter. The 1.26 s after step 2 include distillation. The released model's are as long as Just-Bird's (0.56 s on Northeastern US for both).
- **Species:** both tests that ignore the shape of the boxes stay nearly level. By these two tests, finding and boxing calls costs almost nothing in species. The last bar of each is the released model as BirdBox ships it, with names at a species score of 0.25.

**Box by box gets lower, and the figure does not show it.** On the human labels of the five datasets and Bird-Sounds-Global together, macro F1 at IoU 0.25 falls with each step:

| | Previous model | Step 2 | Step 3 (released) |
| :--- | ---: | ---: | ---: |
| Box by box, IoU 0.25 | 0.406 | 0.381 | 0.339 |
| Change against the previous model | | −0.025 | −0.067 |

Most of this is box shape, as [explained above](#what-distillation-protects). One more part comes from the merge: BirdBox merges the boxes of the released model without looking at their species. So it cannot join the calls of one species into a song. With boxes merged per species and thresholds on the species score, the value is 0.367.

---

## Training Results

The figure shows the validation mAP of the species, the box loss and the classification loss after each epoch of steps 2 and 3. The validation set is the val splits with the call labels. The dashed line marks the start of the bird class, which adds its own term to the classification loss. The dots at 0 are the previous model on the same call labels, so most of the rise comes in the first epoch.

<img src="../../img/metrics/birds_with_labels_train.png#only-light" width="1000" alt="Validation mAP, box loss and classification loss per epoch of the call-box run and the bird-class run, 20 epochs, bird class from epoch 11">
<img src="../../img/metrics/birds_with_labels_train_dark.png#only-dark" width="1000" alt="Validation mAP, box loss and classification loss per epoch of the call-box run and the bird-class run, 20 epochs, bird class from epoch 11">

The validation classification loss lies above the training loss, and this is not overfitting: it still falls in both runs. The gap is the KL part. Without distillation the two end at 1.51 and 1.40, and the gap grows with the weight, to 2.36 at weight 2. A likely cause is batch normalization. In validation the student uses its stored statistics, while the species teacher uses those of the batch.

!!! info "Model Checkpoint"
    Each run kept the weights with the highest mAP50-95 on the validation split: epoch 10 of the call-box run (0.247) and epoch 9 of the bird-class run (0.256), which is epoch 19 in the figure.

---

## What Else Was Tried

| Idea | Result |
| :--- | :--- |
| Train on the call labels from COCO weights, 30 epochs and a second run | About the same on calls as fine-tuning for 10 epochs, and a larger loss in presence (−0.034 and −0.031 against −0.022, all without distillation) |
| Keep the previous model and take the boxes from Just-Bird at inference | Keeps the species and draws call boxes, but needs two models per run |
| Lower learning rate on the call labels (1e-4), without distillation | Level on every test, slightly looser boxes |
| Let Just-Bird's scores teach the bird class in step 3 | Covers more of Just-Bird's boxes in the 14 soundscapes (82% against 76%), but more boxes lie elsewhere (11% against 7%), and the validation mAP50-95 of the species falls from 0.256 to 0.247 |
| Start step 1 from an earlier model of the five datasets, not from COCO weights | Learns the Bird-Sounds-Global species much worse (validation mAP50 on the human labels of that dataset 0.305 against 0.356), and the species of the five datasets slightly better (0.537 against 0.530) |

---

## Data Splits

The model trains on the train splits, picks its checkpoint on the val splits and is tested on the test splits, about 70/15/15 (see [Dataset Splits](overview.md#dataset-splits)). The val splits are used twice. The checkpoints of steps 2 and 3 are picked with the call labels, the thresholds and merges of the tests with the human labels. The tests themselves use the human labels. Boxes and images of the training split, counted per 3 s clip. Consecutive clips overlap by half, so most calls are counted twice:

| Dataset | Human labels | Clips, step 1 | Boxes, step 1 | Clips, steps 2 and 3 | Boxes, steps 2 and 3 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Northeastern US | per song | 116,866 | 151,396 | 108,824 | 230,902 |
| Western US | per song | 35,082 | 55,835 | 27,212 | 48,350 |
| Amazon Basin | per song | 30,801 | 79,086 | 19,342 | 66,223 |
| Bird-Sounds-Global | mixed | 84,404 | 125,354 | 70,879 | 134,104 |
| Hawai'i | per call | 33,496 | 63,261 | 33,496 | 63,261 |
| Southern Sierra Nevada | per call | 11,196 | 16,528 | 11,196 | 16,528 |
| **All** | | **311,845** | **491,460** | **270,949** | **559,368** |

Northeastern US has fewer clips and more boxes in steps 2 and 3, because one song box becomes several call boxes. Amazon Basin loses the most clips. Its recordings are dense choruses with long, overlapping labels, and the call teacher often finds no call for one of them.

---

## Species Distribution Across Splits

The following table shows the human labels in total and for each species, counted per 3 s clip as in [Data Splits](#data-splits). Consecutive clips overlap by half, so most labels count twice. The unique labels are 155,584 in the five datasets and 62,030 in Bird-Sounds-Global. Steps 2 and 3 trained on the [call labels](birds-with-labels-call-labels.md) made from them.
Id 0 is `unknown`, and ids 1 to 281 are the species of the five datasets. The other 351 are the Bird-Sounds-Global species with at least 10 training labels in at least 3 recordings. Boxes of the other Bird-Sounds-Global species count as `unknown`. Bird-Sounds-Global is split by recording, not by species, so some species have no val or test boxes there.

| Species | Train | Val | Test | Total | 70/15/15 Quality {: data-sort-method="mixed-split" } |
| :--- | :---: | :---: | :---: | :---: | :--- |
| ***Total*** | ***491,460*** | ***105,457*** | ***109,737*** | ***706,654*** | ***69.5/14.9/15.5*** {: data-sort-method="none" } |
| unknown | 16,964 | 3,805 | 4,134 | 24,903 | 68.1/15.3/16.6 |
| akepa1 | 962 | 199 | 209 | 1,370 | 70.2/14.5/15.3 |
| aldfly | 1,556 | 328 | 333 | 2,217 | 70.2/14.8/15.0 |
| alpacc1 | 210 | 40 | 39 | 289 | 72.7/13.8/13.5 |
| altori | 622 | 136 | 135 | 893 | 69.7/15.2/15.1 |
| amabaw1 | 391 | 85 | 89 | 565 | 69.2/15.0/15.8 |
| amapyo1 | 303 | 68 | 63 | 434 | 69.8/15.7/14.5 |
| amecro | 6,512 | 1,390 | 1,714 | 9,616 | 67.7/14.5/17.8 |
| amegfi | 6,243 | 1,344 | 1,476 | 9,063 | 68.9/14.8/16.3 |
| amepip | 2,757 | 581 | 637 | 3,975 | 69.4/14.6/16.0 |
| amerob | 14,118 | 3,036 | 3,109 | 20,263 | 69.7/15.0/15.3 |
| amewoo | 186 | 41 | 41 | 268 | 69.4/15.3/15.3 |
| annhum | 85 | 20 | 30 | 135 | 63.0/14.8/22.2 |
| apapan | 7,265 | 1,544 | 1,482 | 10,291 | 70.6/15.0/14.4 |
| apptet1 | 35 | 16 | 12 | 63 | 55.6/25.4/19.0 |
| arcnew1 | 410 | 81 | 75 | 566 | 72.4/14.3/13.3 |
| arcter | 58 | 13 | 15 | 86 | 67.4/15.1/17.4 |
| ashcus2 | 183 | 41 | 39 | 263 | 69.6/15.6/14.8 |
| ausmag2 | 172 | 37 | 34 | 243 | 70.8/15.2/14.0 |
| ausrav1 | 235 | 47 | 51 | 333 | 70.6/14.1/15.3 |
| azaspi1 | 29 | 6 | 0 | 35 | 82.9/17.1/0.0 |
| azwmag3 | 168 | 37 | 32 | 237 | 70.9/15.6/13.5 |
| baffal1 | 868 | 201 | 197 | 1,266 | 68.6/15.9/15.6 |
| balori | 1,734 | 365 | 402 | 2,501 | 69.3/14.6/16.1 |
| banana | 90 | 24 | 18 | 132 | 68.2/18.2/13.6 |
| barant1 | 28 | 0 | 3 | 31 | 90.3/0.0/9.7 |
| bargoo | 108 | 24 | 22 | 154 | 70.1/15.6/14.3 |
| barpet | 598 | 117 | 130 | 845 | 70.8/13.8/15.4 |
| barswa | 65 | 15 | 28 | 108 | 60.2/13.9/25.9 |
| bartin2 | 238 | 57 | 50 | 345 | 69.0/16.5/14.5 |
| bawcow4 | 591 | 109 | 131 | 831 | 71.1/13.1/15.8 |
| bbfgle1 | 203 | 39 | 36 | 278 | 73.0/14.0/12.9 |
| bcwfin2 | 32 | 0 | 7 | 39 | 82.1/0.0/17.9 |
| belkin1 | 177 | 37 | 40 | 254 | 69.7/14.6/15.7 |
| bervan1 | 41 | 8 | 2 | 51 | 80.4/15.7/3.9 |
| bkcchi | 9,259 | 1,985 | 2,176 | 13,420 | 69.0/14.8/16.2 |
| bkhgro | 3,843 | 825 | 838 | 5,506 | 69.8/15.0/15.2 |
| bkhgul | 108 | 22 | 26 | 156 | 69.2/14.1/16.7 |
| bknsti | 82 | 0 | 13 | 95 | 86.3/0.0/13.7 |
| blackc1 | 717 | 148 | 149 | 1,014 | 70.7/14.6/14.7 |
| blagro1 | 101 | 18 | 21 | 140 | 72.1/12.9/15.0 |
| blakit1 | 85 | 18 | 23 | 126 | 67.5/14.3/18.3 |
| blapar1 | 2,607 | 557 | 565 | 3,729 | 69.9/14.9/15.2 |
| blared1 | 484 | 98 | 103 | 685 | 70.7/14.3/15.0 |
| blawoo1 | 139 | 28 | 29 | 196 | 70.9/14.3/14.8 |
| blbman1 | 113 | 20 | 22 | 155 | 72.9/12.9/14.2 |
| blbthr1 | 983 | 209 | 224 | 1,416 | 69.4/14.8/15.8 |
| blcbec1 | 113 | 24 | 28 | 165 | 68.5/14.5/17.0 |
| blfant1 | 4,185 | 902 | 906 | 5,993 | 69.8/15.1/15.1 |
| blfcot1 | 98 | 22 | 22 | 142 | 69.0/15.5/15.5 |
| blfjac1 | 212 | 76 | 54 | 342 | 62.0/22.2/15.8 |
| blfnun1 | 187 | 41 | 41 | 269 | 69.5/15.2/15.2 |
| bllser1 | 49 | 12 | 13 | 74 | 66.2/16.2/17.6 |
| bltant2 | 177 | 24 | 29 | 230 | 77.0/10.4/12.6 |
| blttro1 | 634 | 133 | 141 | 908 | 69.8/14.6/15.5 |
| blucou1 | 42 | 30 | 26 | 98 | 42.9/30.6/26.5 |
| blujay | 6,847 | 1,479 | 1,650 | 9,976 | 68.6/14.8/16.5 |
| blutit | 596 | 125 | 120 | 841 | 70.9/14.9/14.3 |
| bluvan3 | 202 | 43 | 42 | 287 | 70.4/15.0/14.6 |
| bncfly | 51 | 23 | 2 | 76 | 67.1/30.3/2.6 |
| bnhcow | 247 | 52 | 51 | 350 | 70.6/14.9/14.6 |
| bobfly1 | 217 | 32 | 36 | 285 | 76.1/11.2/12.6 |
| borowl | 318 | 71 | 69 | 458 | 69.4/15.5/15.1 |
| brambl | 290 | 56 | 51 | 397 | 73.0/14.1/12.8 |
| brbrol1 | 742 | 160 | 163 | 1,065 | 69.7/15.0/15.3 |
| brdowl | 82 | 5 | 0 | 87 | 94.3/5.7/0.0 |
| brebul1 | 58 | 19 | 7 | 84 | 69.0/22.6/8.3 |
| brncac1 | 58 | 16 | 5 | 79 | 73.4/20.3/6.3 |
| brncre | 458 | 101 | 111 | 670 | 68.4/15.1/16.6 |
| brohon1 | 383 | 86 | 86 | 555 | 69.0/15.5/15.5 |
| brutin1 | 91 | 18 | 18 | 127 | 71.7/14.2/14.2 |
| bsbeye1 | 198 | 49 | 43 | 290 | 68.3/16.9/14.8 |
| btywar | 199 | 53 | 38 | 290 | 68.6/18.3/13.1 |
| bubgro2 | 1,066 | 230 | 221 | 1,517 | 70.3/15.2/14.6 |
| bubwre1 | 3,045 | 654 | 669 | 4,368 | 69.7/15.0/15.3 |
| bucmot4 | 1,501 | 319 | 328 | 2,148 | 69.9/14.9/15.3 |
| bucnig | 30 | 9 | 0 | 39 | 76.9/23.1/0.0 |
| buffal1 | 148 | 27 | 41 | 216 | 68.5/12.5/19.0 |
| bufpar | 110 | 23 | 29 | 162 | 67.9/14.2/17.9 |
| buhvir | 220 | 44 | 39 | 303 | 72.6/14.5/12.9 |
| bunibi1 | 47 | 8 | 11 | 66 | 71.2/12.1/16.7 |
| butsal1 | 579 | 122 | 136 | 837 | 69.2/14.6/16.2 |
| butwoo1 | 1,750 | 381 | 381 | 2,512 | 69.7/15.2/15.2 |
| buwwar | 195 | 43 | 41 | 279 | 69.9/15.4/14.7 |
| calqua | 89 | 19 | 20 | 128 | 69.5/14.8/15.6 |
| cangoo | 7,420 | 1,562 | 2,130 | 11,112 | 66.8/14.1/19.2 |
| carcro1 | 286 | 68 | 59 | 413 | 69.2/16.5/14.3 |
| casvir | 213 | 52 | 46 | 311 | 68.5/16.7/14.8 |
| cedwax | 958 | 204 | 246 | 1,408 | 68.0/14.5/17.5 |
| chacha1 | 85 | 15 | 13 | 113 | 75.2/13.3/11.5 |
| chavan2 | 395 | 82 | 79 | 556 | 71.0/14.7/14.2 |
| chivir1 | 278 | 72 | 60 | 410 | 67.8/17.6/14.6 |
| chobla1 | 85 | 6 | 0 | 91 | 93.4/6.6/0.0 |
| chswar | 501 | 109 | 111 | 721 | 69.5/15.1/15.4 |
| chwfog1 | 139 | 32 | 39 | 210 | 66.2/15.2/18.6 |
| cintin1 | 1,458 | 304 | 306 | 2,068 | 70.5/14.7/14.8 |
| cintyr1 | 108 | 18 | 40 | 166 | 65.1/10.8/24.1 |
| citspa1 | 2,843 | 615 | 603 | 4,061 | 70.0/15.1/14.8 |
| cittro1 | 842 | 180 | 180 | 1,202 | 70.0/15.0/15.0 |
| citwoo1 | 649 | 133 | 145 | 927 | 70.0/14.3/15.6 |
| clanut | 709 | 151 | 149 | 1,009 | 70.3/15.0/14.8 |
| clcrob | 554 | 118 | 118 | 790 | 70.1/14.9/14.9 |
| coatit2 | 651 | 142 | 144 | 937 | 69.5/15.2/15.4 |
| cobtan1 | 75 | 15 | 16 | 106 | 70.8/14.2/15.1 |
| coffal1 | 115 | 16 | 26 | 157 | 73.2/10.2/16.6 |
| cogdov | 237 | 50 | 50 | 337 | 70.3/14.8/14.8 |
| coltro1 | 479 | 95 | 110 | 684 | 70.0/13.9/16.1 |
| combuz1 | 58 | 9 | 5 | 72 | 80.6/12.5/6.9 |
| comcha | 5,570 | 1,200 | 1,153 | 7,923 | 70.3/15.1/14.6 |
| comchi1 | 1,187 | 249 | 250 | 1,686 | 70.4/14.8/14.8 |
| comcra | 37 | 0 | 13 | 50 | 74.0/0.0/26.0 |
| comcuc | 482 | 112 | 96 | 690 | 69.9/16.2/13.9 |
| comgra | 2,423 | 510 | 532 | 3,465 | 69.9/14.7/15.4 |
| comhom1 | 46 | 1 | 23 | 70 | 65.7/1.4/32.9 |
| comjer1 | 3,481 | 757 | 763 | 5,001 | 69.6/15.1/15.3 |
| commyn | 77 | 16 | 20 | 113 | 68.1/14.2/17.7 |
| comnew1 | 1,944 | 404 | 404 | 2,752 | 70.6/14.7/14.7 |
| comnig1 | 224 | 45 | 46 | 315 | 71.1/14.3/14.6 |
| compot1 | 23 | 2 | 0 | 25 | 92.0/8.0/0.0 |
| comrav | 829 | 173 | 169 | 1,171 | 70.8/14.8/14.4 |
| comred2 | 535 | 115 | 114 | 764 | 70.0/15.1/14.9 |
| comros | 136 | 29 | 31 | 196 | 69.4/14.8/15.8 |
| comsan | 29 | 5 | 11 | 45 | 64.4/11.1/24.4 |
| comsni | 55 | 26 | 4 | 85 | 64.7/30.6/4.7 |
| comswi | 104 | 23 | 21 | 148 | 70.3/15.5/14.2 |
| comyel | 3,990 | 864 | 908 | 5,762 | 69.2/15.0/15.8 |
| coqcou1 | 471 | 104 | 98 | 673 | 70.0/15.5/14.6 |
| corplo | 77 | 12 | 0 | 89 | 86.5/13.5/0.0 |
| cowpar1 | 231 | 64 | 61 | 356 | 64.9/18.0/17.1 |
| cowpig1 | 753 | 157 | 169 | 1,079 | 69.8/14.6/15.7 |
| crbthr1 | 116 | 37 | 23 | 176 | 65.9/21.0/13.1 |
| crecou1 | 660 | 144 | 143 | 947 | 69.7/15.2/15.1 |
| credro1 | 2,261 | 496 | 490 | 3,247 | 69.6/15.3/15.1 |
| cregal1 | 86 | 15 | 14 | 115 | 74.8/13.0/12.2 |
| crehor1 | 59 | 15 | 10 | 84 | 70.2/17.9/11.9 |
| cretit2 | 236 | 53 | 51 | 340 | 69.4/15.6/15.0 |
| crfgle1 | 149 | 29 | 29 | 207 | 72.0/14.0/14.0 |
| criros2 | 41 | 16 | 11 | 68 | 60.3/23.5/16.2 |
| croslf1 | 107 | 24 | 24 | 155 | 69.0/15.5/15.5 |
| crywar1 | 32 | 0 | 8 | 40 | 80.0/0.0/20.0 |
| cuckoo1 | 1,084 | 226 | 231 | 1,541 | 70.3/14.7/15.0 |
| daejun | 801 | 157 | 166 | 1,124 | 71.3/14.0/14.8 |
| darnew1 | 35 | 21 | 2 | 58 | 60.3/36.2/3.4 |
| darwar1 | 74 | 23 | 14 | 111 | 66.7/20.7/12.6 |
| dowwoo | 1,051 | 222 | 328 | 1,601 | 65.6/13.9/20.5 |
| ducatt1 | 92 | 32 | 16 | 140 | 65.7/22.9/11.4 |
| ducfly | 174 | 44 | 33 | 251 | 69.3/17.5/13.1 |
| ducgre1 | 1,310 | 308 | 364 | 1,982 | 66.1/15.5/18.4 |
| dulgua1 | 34 | 16 | 4 | 54 | 63.0/29.6/7.4 |
| dunlin | 68 | 19 | 17 | 104 | 65.4/18.3/16.3 |
| dunnoc1 | 637 | 134 | 130 | 901 | 70.7/14.9/14.4 |
| dusfly | 2,775 | 583 | 602 | 3,960 | 70.1/14.7/15.2 |
| dutant2 | 728 | 182 | 161 | 1,071 | 68.0/17.0/15.0 |
| eardov1 | 84 | 26 | 20 | 130 | 64.6/20.0/15.4 |
| easkin | 842 | 183 | 178 | 1,203 | 70.0/15.2/14.8 |
| easpho | 2,081 | 463 | 472 | 3,016 | 69.0/15.4/15.6 |
| easros1 | 94 | 22 | 24 | 140 | 67.1/15.7/17.1 |
| eastow | 1,249 | 272 | 275 | 1,796 | 69.5/15.1/15.3 |
| eawpew | 6,408 | 1,370 | 1,434 | 9,212 | 69.6/14.9/15.6 |
| eaywag1 | 26 | 0 | 3 | 29 | 89.7/0.0/10.3 |
| elepai | 219 | 49 | 40 | 308 | 71.1/15.9/13.0 |
| elewoo1 | 119 | 29 | 32 | 180 | 66.1/16.1/17.8 |
| ercfra | 5,269 | 1,162 | 1,282 | 7,713 | 68.3/15.1/16.6 |
| ettwoo1 | 75 | 15 | 17 | 107 | 70.1/14.0/15.9 |
| eubeat1 | 163 | 38 | 31 | 232 | 70.3/16.4/13.4 |
| eucdov | 217 | 47 | 40 | 304 | 71.4/15.5/13.2 |
| eugori2 | 44 | 0 | 8 | 52 | 84.6/0.0/15.4 |
| eulfly1 | 39 | 4 | 2 | 45 | 86.7/8.9/4.4 |
| eupfly1 | 592 | 129 | 129 | 850 | 69.6/15.2/15.2 |
| eupowl1 | 281 | 63 | 56 | 400 | 70.2/15.8/14.0 |
| eurbla | 2,063 | 439 | 440 | 2,942 | 70.1/14.9/15.0 |
| eurbul | 265 | 53 | 47 | 365 | 72.6/14.5/12.9 |
| eurcur | 90 | 17 | 14 | 121 | 74.4/14.0/11.6 |
| eurgol | 161 | 32 | 40 | 233 | 69.1/13.7/17.2 |
| eurgre1 | 236 | 50 | 52 | 338 | 69.8/14.8/15.4 |
| eurjac | 74 | 12 | 8 | 94 | 78.7/12.8/8.5 |
| eurjay1 | 191 | 40 | 37 | 268 | 71.3/14.9/13.8 |
| eurmag1 | 84 | 17 | 16 | 117 | 71.8/14.5/13.7 |
| eurnut2 | 236 | 57 | 46 | 339 | 69.6/16.8/13.6 |
| eurnut3 | 110 | 24 | 25 | 159 | 69.2/15.1/15.7 |
| eurrob1 | 1,984 | 421 | 438 | 2,843 | 69.8/14.8/15.4 |
| eursco1 | 43 | 12 | 0 | 55 | 78.2/21.8/0.0 |
| eurser1 | 92 | 17 | 17 | 126 | 73.0/13.5/13.5 |
| eursis | 1,220 | 272 | 232 | 1,724 | 70.8/15.8/13.5 |
| eurspa1 | 93 | 20 | 20 | 133 | 69.9/15.0/15.0 |
| eursta | 278 | 64 | 74 | 416 | 66.8/15.4/17.8 |
| eurtre1 | 696 | 130 | 150 | 976 | 71.3/13.3/15.4 |
| eurwoo | 200 | 36 | 41 | 277 | 72.2/13.0/14.8 |
| eutspa | 70 | 6 | 10 | 86 | 81.4/7.0/11.6 |
| fasant1 | 563 | 149 | 124 | 836 | 67.3/17.8/14.8 |
| fatcuc1 | 28 | 6 | 7 | 41 | 68.3/14.6/17.1 |
| fepowl | 491 | 104 | 112 | 707 | 69.4/14.7/15.8 |
| fieldf | 406 | 84 | 83 | 573 | 70.9/14.7/14.5 |
| firecr1 | 132 | 30 | 29 | 191 | 69.1/15.7/15.2 |
| forfod1 | 32 | 26 | 14 | 72 | 44.4/36.1/19.4 |
| forrot2 | 351 | 72 | 72 | 495 | 70.9/14.5/14.5 |
| foxspa | 2,345 | 483 | 489 | 3,317 | 70.7/14.6/14.7 |
| fragos2 | 45 | 0 | 13 | 58 | 77.6/0.0/22.4 |
| galah | 34 | 9 | 2 | 45 | 75.6/20.0/4.4 |
| garwar1 | 243 | 51 | 53 | 347 | 70.0/14.7/15.3 |
| gcrfin | 1,889 | 411 | 372 | 2,672 | 70.7/15.4/13.9 |
| gcrwar | 62 | 9 | 8 | 79 | 78.5/11.4/10.1 |
| giacou1 | 235 | 51 | 52 | 338 | 69.5/15.1/15.4 |
| gilbar1 | 63 | 31 | 14 | 108 | 58.3/28.7/13.0 |
| gnttow | 461 | 98 | 103 | 662 | 69.6/14.8/15.6 |
| gobsal1 | 368 | 84 | 91 | 543 | 67.8/15.5/16.8 |
| gockin | 7,536 | 1,584 | 1,600 | 10,720 | 70.3/14.8/14.9 |
| gocspa1 | 272 | 61 | 44 | 377 | 72.1/16.2/11.7 |
| gocwoo1 | 26 | 0 | 9 | 35 | 74.3/0.0/25.7 |
| goeant1 | 778 | 162 | 151 | 1,091 | 71.3/14.8/13.8 |
| gofwoo | 1,568 | 368 | 330 | 2,266 | 69.2/16.2/14.6 |
| gogwoo1 | 31 | 7 | 0 | 38 | 81.6/18.4/0.0 |
| goldcr1 | 1,090 | 247 | 231 | 1,568 | 69.5/15.8/14.7 |
| goreup1 | 46 | 11 | 13 | 70 | 65.7/15.7/18.6 |
| gowcac1 | 45 | 5 | 2 | 52 | 86.5/9.6/3.8 |
| gragoo | 101 | 17 | 21 | 139 | 72.7/12.2/15.1 |
| grasal3 | 359 | 75 | 72 | 506 | 70.9/14.8/14.2 |
| grbwoo3 | 45 | 17 | 18 | 80 | 56.2/21.2/22.5 |
| grcfly | 2,524 | 548 | 574 | 3,646 | 69.2/15.0/15.7 |
| greant1 | 375 | 81 | 90 | 546 | 68.7/14.8/16.5 |
| greibi1 | 97 | 52 | 12 | 161 | 60.2/32.3/7.5 |
| grejer1 | 45 | 10 | 13 | 68 | 66.2/14.7/19.1 |
| grekis | 1,280 | 268 | 285 | 1,833 | 69.8/14.6/15.5 |
| gretit1 | 1,431 | 322 | 316 | 2,069 | 69.2/15.6/15.3 |
| grewhi1 | 69 | 2 | 10 | 81 | 85.2/2.5/12.3 |
| grfdov1 | 2,478 | 535 | 579 | 3,592 | 69.0/14.9/16.1 |
| grnsan | 38 | 10 | 7 | 55 | 69.1/18.2/12.7 |
| grswoo | 532 | 113 | 127 | 772 | 68.9/14.6/16.5 |
| grtgra | 1,937 | 410 | 416 | 2,763 | 70.1/14.8/15.1 |
| grwtyr1 | 161 | 26 | 35 | 222 | 72.5/11.7/15.8 |
| gryant1 | 179 | 36 | 43 | 258 | 69.4/14.0/16.7 |
| gryant2 | 1,426 | 327 | 331 | 2,084 | 68.4/15.7/15.9 |
| grybut1 | 36 | 14 | 14 | 64 | 56.2/21.9/21.9 |
| grycat | 10,137 | 2,182 | 2,351 | 14,670 | 69.1/14.9/16.0 |
| gryfan1 | 43 | 2 | 0 | 45 | 95.6/4.4/0.0 |
| gryger1 | 306 | 67 | 66 | 439 | 69.7/15.3/15.0 |
| gryhaw2 | 123 | 27 | 32 | 182 | 67.6/14.8/17.6 |
| grywag | 76 | 2 | 7 | 85 | 89.4/2.4/8.2 |
| gyctyr2 | 26 | 3 | 6 | 35 | 74.3/8.6/17.1 |
| gyfwoo1 | 56 | 13 | 27 | 96 | 58.3/13.5/28.1 |
| gyhlov1 | 473 | 99 | 98 | 670 | 70.6/14.8/14.6 |
| haiwoo | 373 | 77 | 83 | 533 | 70.0/14.4/15.6 |
| hauthr1 | 12,374 | 2,843 | 2,845 | 18,062 | 68.5/15.7/15.8 |
| hawama | 10,616 | 2,157 | 2,251 | 15,024 | 70.7/14.4/15.0 |
| hawcre | 897 | 230 | 194 | 1,321 | 67.9/17.4/14.7 |
| hawfin | 87 | 9 | 2 | 98 | 88.8/9.2/2.0 |
| hawhaw | 254 | 51 | 54 | 359 | 70.8/14.2/15.0 |
| hawpet1 | 790 | 188 | 193 | 1,171 | 67.5/16.1/16.5 |
| hazgro1 | 56 | 7 | 3 | 66 | 84.8/10.6/4.5 |
| helgui | 112 | 24 | 24 | 160 | 70.0/15.0/15.0 |
| helvan1 | 32 | 17 | 0 | 49 | 65.3/34.7/0.0 |
| hengos1 | 47 | 15 | 0 | 62 | 75.8/24.2/0.0 |
| herthr | 6,186 | 1,392 | 1,356 | 8,934 | 69.2/15.6/15.2 |
| herwar | 1,248 | 271 | 270 | 1,789 | 69.8/15.1/15.1 |
| hobvan1 | 354 | 79 | 78 | 511 | 69.3/15.5/15.3 |
| hoocro1 | 209 | 47 | 44 | 300 | 69.7/15.7/14.7 |
| horscr1 | 259 | 52 | 54 | 365 | 71.0/14.2/14.8 |
| houfin | 5,044 | 1,112 | 997 | 7,153 | 70.5/15.5/13.9 |
| houspa | 488 | 110 | 106 | 704 | 69.3/15.6/15.1 |
| houwre | 281 | 57 | 58 | 396 | 71.0/14.4/14.6 |
| hutvir | 91 | 25 | 28 | 144 | 63.2/17.4/19.4 |
| iiwi | 8,695 | 1,847 | 1,800 | 12,342 | 70.5/15.0/14.6 |
| incdov | 1,042 | 212 | 216 | 1,470 | 70.9/14.4/14.7 |
| jabwar | 422 | 96 | 61 | 579 | 72.9/16.6/10.5 |
| lafvan1 | 127 | 25 | 23 | 175 | 72.6/14.3/13.1 |
| lalbru1 | 24 | 17 | 14 | 55 | 43.6/30.9/25.5 |
| laplon | 78 | 19 | 13 | 110 | 70.9/17.3/11.8 |
| larela1 | 19 | 5 | 16 | 40 | 47.5/12.5/40.0 |
| latdov1 | 40 | 7 | 3 | 50 | 80.0/14.0/6.0 |
| laukoo1 | 88 | 19 | 19 | 126 | 69.8/15.1/15.1 |
| leswhi4 | 104 | 23 | 25 | 152 | 68.4/15.1/16.4 |
| litnig1 | 59 | 0 | 16 | 75 | 78.7/0.0/21.3 |
| litrot1 | 132 | 28 | 28 | 188 | 70.2/14.9/14.9 |
| littin1 | 2,077 | 436 | 437 | 2,950 | 70.4/14.8/14.8 |
| lobber1 | 636 | 138 | 144 | 918 | 69.3/15.0/15.7 |
| lobwoo1 | 518 | 117 | 109 | 744 | 69.6/15.7/14.7 |
| loeowl | 97 | 19 | 21 | 137 | 70.8/13.9/15.3 |
| lotjae | 402 | 78 | 92 | 572 | 70.3/13.6/16.1 |
| lottit1 | 134 | 23 | 27 | 184 | 72.8/12.5/14.7 |
| lowant1 | 461 | 92 | 92 | 645 | 71.5/14.3/14.3 |
| ltgrol1 | 27 | 2 | 12 | 41 | 65.9/4.9/29.3 |
| mabeat1 | 774 | 177 | 166 | 1,117 | 69.3/15.8/14.9 |
| macwar | 1,511 | 322 | 334 | 2,167 | 69.7/14.9/15.4 |
| madbul1 | 3,166 | 676 | 663 | 4,505 | 70.3/15.0/14.7 |
| madbuz1 | 206 | 48 | 48 | 302 | 68.2/15.9/15.9 |
| madcis2 | 97 | 24 | 19 | 140 | 69.3/17.1/13.6 |
| madcou1 | 755 | 161 | 157 | 1,073 | 70.4/15.0/14.6 |
| madcuc1 | 1,326 | 276 | 278 | 1,880 | 70.5/14.7/14.8 |
| madhoo1 | 421 | 87 | 88 | 596 | 70.6/14.6/14.8 |
| madibi1 | 108 | 30 | 22 | 160 | 67.5/18.8/13.8 |
| madnig1 | 730 | 149 | 161 | 1,040 | 70.2/14.3/15.5 |
| madsco1 | 792 | 166 | 171 | 1,129 | 70.2/14.7/15.1 |
| madspa1 | 36 | 23 | 0 | 59 | 61.0/39.0/0.0 |
| madsta1 | 97 | 18 | 16 | 131 | 74.0/13.7/12.2 |
| madsun1 | 487 | 101 | 97 | 685 | 71.1/14.7/14.2 |
| madwag1 | 94 | 20 | 16 | 130 | 72.3/15.4/12.3 |
| madwhe1 | 467 | 99 | 101 | 667 | 70.0/14.8/15.1 |
| malbrw1 | 224 | 50 | 49 | 323 | 69.3/15.5/15.2 |
| mallar3 | 448 | 87 | 94 | 629 | 71.2/13.8/14.9 |
| mamrob1 | 1,897 | 414 | 418 | 2,729 | 69.5/15.2/15.3 |
| mapfly1 | 940 | 193 | 201 | 1,334 | 70.5/14.5/15.1 |
| mapkin1 | 56 | 13 | 20 | 89 | 62.9/14.6/22.5 |
| marowl2 | 39 | 13 | 3 | 55 | 70.9/23.6/5.5 |
| martit2 | 196 | 34 | 36 | 266 | 73.7/12.8/13.5 |
| maseag1 | 37 | 5 | 2 | 44 | 84.1/11.4/4.5 |
| masgna1 | 70 | 22 | 17 | 109 | 64.2/20.2/15.6 |
| maslap1 | 57 | 8 | 20 | 85 | 67.1/9.4/23.5 |
| matdov1 | 347 | 78 | 77 | 502 | 69.1/15.5/15.3 |
| mccfin1 | 111 | 39 | 26 | 176 | 63.1/22.2/14.8 |
| meapar | 1,430 | 316 | 287 | 2,033 | 70.3/15.5/14.1 |
| meapip1 | 237 | 51 | 47 | 335 | 70.7/15.2/14.0 |
| melbla1 | 226 | 45 | 49 | 320 | 70.6/14.1/15.3 |
| melthr | 1,209 | 226 | 283 | 1,718 | 70.4/13.2/16.5 |
| mewgul | 41 | 5 | 12 | 58 | 70.7/8.6/20.7 |
| misthr1 | 201 | 44 | 42 | 287 | 70.0/15.3/14.6 |
| mitpar | 45 | 0 | 11 | 56 | 80.4/0.0/19.6 |
| mleowl1 | 81 | 18 | 18 | 117 | 69.2/15.4/15.4 |
| moctyr2 | 20 | 7 | 2 | 29 | 69.0/24.1/6.9 |
| monpar | 1,654 | 336 | 365 | 2,355 | 70.2/14.3/15.5 |
| morepo2 | 421 | 86 | 93 | 600 | 70.2/14.3/15.5 |
| mouchi | 7,066 | 1,598 | 1,537 | 10,201 | 69.3/15.7/15.1 |
| moudov | 272 | 56 | 61 | 389 | 69.9/14.4/15.7 |
| mouqua | 581 | 111 | 119 | 811 | 71.6/13.7/14.7 |
| nabwoo1 | 77 | 19 | 15 | 111 | 69.4/17.1/13.5 |
| namdov1 | 170 | 38 | 35 | 243 | 70.0/15.6/14.4 |
| narfly2 | 31 | 0 | 6 | 37 | 83.8/0.0/16.2 |
| naswar | 147 | 38 | 29 | 214 | 68.7/17.8/13.6 |
| nehhon2 | 63 | 3 | 9 | 75 | 84.0/4.0/12.0 |
| nelwea1 | 80 | 19 | 16 | 115 | 69.6/16.5/13.9 |
| nezbel1 | 28 | 3 | 13 | 44 | 63.6/6.8/29.5 |
| nezfan1 | 538 | 120 | 118 | 776 | 69.3/15.5/15.2 |
| noimin1 | 93 | 20 | 22 | 135 | 68.9/14.8/16.3 |
| norcar | 5,115 | 1,512 | 2,921 | 9,548 | 53.6/15.8/30.6 |
| norfli | 2,030 | 430 | 442 | 2,902 | 70.0/14.8/15.2 |
| norwat | 391 | 82 | 82 | 555 | 70.5/14.8/14.8 |
| norwhe | 101 | 23 | 22 | 146 | 69.2/15.8/15.1 |
| nutfly1 | 26 | 18 | 42 | 86 | 30.2/20.9/48.8 |
| olispa | 92 | 3 | 4 | 99 | 92.9/3.0/4.0 |
| oliwoo1 | 154 | 23 | 23 | 200 | 77.0/11.5/11.5 |
| omao | 2,812 | 580 | 643 | 4,035 | 69.7/14.4/15.9 |
| orbbun1 | 962 | 210 | 204 | 1,376 | 69.9/15.3/14.8 |
| orcwar | 3,246 | 695 | 692 | 4,633 | 70.1/15.0/14.9 |
| orfpar | 1,156 | 239 | 244 | 1,639 | 70.5/14.6/14.9 |
| ovenbi1 | 6,435 | 1,378 | 1,646 | 9,459 | 68.0/14.6/17.4 |
| pabspi1 | 57 | 2 | 15 | 74 | 77.0/2.7/20.3 |
| paltan1 | 39 | 8 | 6 | 53 | 73.6/15.1/11.3 |
| partan1 | 453 | 105 | 102 | 660 | 68.6/15.9/15.5 |
| pasfly | 858 | 190 | 188 | 1,236 | 69.4/15.4/15.2 |
| picpig2 | 211 | 57 | 44 | 312 | 67.6/18.3/14.1 |
| piecro1 | 151 | 31 | 30 | 212 | 71.2/14.6/14.2 |
| pifgoo | 77 | 14 | 17 | 108 | 71.3/13.0/15.7 |
| pigdov1 | 245 | 41 | 47 | 333 | 73.6/12.3/14.1 |
| pilwoo | 419 | 89 | 94 | 602 | 69.6/14.8/15.6 |
| pingro | 21 | 6 | 0 | 27 | 77.8/22.2/0.0 |
| pirfly1 | 3,764 | 877 | 800 | 5,441 | 69.2/16.1/14.7 |
| plcjay1 | 92 | 20 | 22 | 134 | 68.7/14.9/16.4 |
| plgrol1 | 39 | 4 | 12 | 55 | 70.9/7.3/21.8 |
| pluant1 | 1,082 | 226 | 234 | 1,542 | 70.2/14.7/15.2 |
| pluibi1 | 40 | 17 | 9 | 66 | 60.6/25.8/13.6 |
| plupig2 | 1,394 | 318 | 301 | 2,013 | 69.2/15.8/15.0 |
| plwant1 | 464 | 104 | 100 | 668 | 69.5/15.6/15.0 |
| polpar1 | 88 | 22 | 19 | 129 | 68.2/17.1/14.7 |
| purfin | 468 | 90 | 97 | 655 | 71.5/13.7/14.8 |
| purjay1 | 38 | 10 | 0 | 48 | 79.2/20.8/0.0 |
| puteup1 | 202 | 33 | 37 | 272 | 74.3/12.1/13.6 |
| putfru1 | 498 | 107 | 102 | 707 | 70.4/15.1/14.4 |
| pygant1 | 298 | 63 | 66 | 427 | 69.8/14.8/15.5 |
| rabeat1 | 70 | 15 | 16 | 101 | 69.3/14.9/15.8 |
| railor5 | 261 | 55 | 57 | 373 | 70.0/14.7/15.3 |
| rebcou1 | 27 | 8 | 17 | 52 | 51.9/15.4/32.7 |
| rebfly | 149 | 33 | 30 | 212 | 70.3/15.6/14.2 |
| reblei | 6,100 | 1,247 | 1,333 | 8,680 | 70.3/14.4/15.4 |
| rebmac2 | 110 | 28 | 20 | 158 | 69.6/17.7/12.7 |
| rebnut | 2,276 | 476 | 477 | 3,229 | 70.5/14.7/14.8 |
| rebwoo | 1,660 | 352 | 396 | 2,408 | 68.9/14.6/16.4 |
| redcro | 438 | 90 | 103 | 631 | 69.4/14.3/16.3 |
| redfod1 | 782 | 157 | 164 | 1,103 | 70.9/14.2/14.9 |
| redjun | 192 | 40 | 40 | 272 | 70.6/14.7/14.7 |
| redpol1 | 541 | 118 | 106 | 765 | 70.7/15.4/13.9 |
| redwat1 | 46 | 24 | 27 | 97 | 47.4/24.7/27.8 |
| redwin | 844 | 181 | 188 | 1,213 | 69.6/14.9/15.5 |
| reebun | 111 | 23 | 24 | 158 | 70.3/14.6/15.2 |
| reevir1 | 10,482 | 2,240 | 2,335 | 15,057 | 69.6/14.9/15.5 |
| retloo | 251 | 53 | 58 | 362 | 69.3/14.6/16.0 |
| retvan1 | 1,001 | 205 | 215 | 1,421 | 70.4/14.4/15.1 |
| rewbla | 8,472 | 1,813 | 1,945 | 12,230 | 69.3/14.8/15.9 |
| rinant2 | 122 | 27 | 26 | 175 | 69.7/15.4/14.9 |
| rinouz1 | 214 | 47 | 43 | 304 | 70.4/15.5/14.1 |
| rinphe1 | 22 | 11 | 11 | 44 | 50.0/25.0/25.0 |
| rinwoo1 | 83 | 17 | 19 | 119 | 69.7/14.3/16.0 |
| roahaw | 49 | 2 | 0 | 51 | 96.1/3.9/0.0 |
| rocpta1 | 92 | 22 | 19 | 133 | 69.2/16.5/14.3 |
| rocwre | 1,498 | 319 | 326 | 2,143 | 69.9/14.9/15.2 |
| rtbcoc1 | 130 | 32 | 27 | 189 | 68.8/16.9/14.3 |
| ruboro1 | 1,050 | 219 | 216 | 1,485 | 70.7/14.7/14.5 |
| rubpep1 | 80 | 12 | 2 | 94 | 85.1/12.8/2.1 |
| rubthr1 | 263 | 57 | 57 | 377 | 69.8/15.1/15.1 |
| rucspa1 | 290 | 61 | 62 | 413 | 70.2/14.8/15.0 |
| rudpig | 539 | 135 | 112 | 786 | 68.6/17.2/14.2 |
| rudtur | 26 | 5 | 4 | 35 | 74.3/14.3/11.4 |
| rufant3 | 842 | 178 | 176 | 1,196 | 70.4/14.9/14.7 |
| rufhor2 | 101 | 19 | 17 | 137 | 73.7/13.9/12.4 |
| rufnig1 | 157 | 41 | 35 | 233 | 67.4/17.6/15.0 |
| rufvan1 | 472 | 112 | 99 | 683 | 69.1/16.4/14.5 |
| rufwhi1 | 47 | 12 | 18 | 77 | 61.0/15.6/23.4 |
| ruqdov | 181 | 32 | 43 | 256 | 70.7/12.5/16.8 |
| sackin1 | 137 | 29 | 34 | 200 | 68.5/14.5/17.0 |
| saffin | 354 | 87 | 80 | 521 | 67.9/16.7/15.4 |
| sakwea1 | 381 | 80 | 86 | 547 | 69.7/14.6/15.7 |
| sander | 30 | 4 | 3 | 37 | 81.1/10.8/8.1 |
| sarwar1 | 70 | 16 | 15 | 101 | 69.3/15.8/14.9 |
| saytan1 | 91 | 19 | 18 | 128 | 71.1/14.8/14.1 |
| scatan | 1,809 | 393 | 396 | 2,598 | 69.6/15.1/15.2 |
| schasi1 | 73 | 15 | 15 | 103 | 70.9/14.6/14.6 |
| schpar1 | 76 | 15 | 14 | 105 | 72.4/14.3/13.3 |
| screup1 | 375 | 81 | 79 | 535 | 70.1/15.1/14.8 |
| scrpih1 | 2,215 | 469 | 458 | 3,142 | 70.5/14.9/14.6 |
| sedwar1 | 61 | 18 | 10 | 89 | 68.5/20.2/11.2 |
| shbcuc1 | 69 | 6 | 8 | 83 | 83.1/7.2/9.6 |
| sheowl | 35 | 2 | 6 | 43 | 81.4/4.7/14.0 |
| shttre1 | 53 | 13 | 14 | 80 | 66.2/16.2/17.5 |
| sibvan1 | 410 | 81 | 81 | 572 | 71.7/14.2/14.2 |
| silver3 | 341 | 72 | 73 | 486 | 70.2/14.8/15.0 |
| sinhon1 | 75 | 15 | 15 | 105 | 71.4/14.3/14.3 |
| skylar | 7,542 | 1,604 | 1,624 | 10,770 | 70.0/14.9/15.1 |
| slathr2 | 302 | 64 | 66 | 432 | 69.9/14.8/15.3 |
| slbblc1 | 137 | 28 | 28 | 193 | 71.0/14.5/14.5 |
| slgrol1 | 36 | 4 | 2 | 42 | 85.7/9.5/4.8 |
| smbela1 | 98 | 21 | 28 | 147 | 66.7/14.3/19.0 |
| snobun | 50 | 11 | 27 | 88 | 56.8/12.5/30.7 |
| snogoo | 274 | 58 | 63 | 395 | 69.4/14.7/15.9 |
| sobcac1 | 386 | 92 | 80 | 558 | 69.2/16.5/14.3 |
| sobtyr1 | 44 | 18 | 19 | 81 | 54.3/22.2/23.5 |
| sofspi1 | 32 | 10 | 2 | 44 | 72.7/22.7/4.5 |
| sonspa | 3,956 | 851 | 936 | 5,743 | 68.9/14.8/16.3 |
| sonthr1 | 1,906 | 399 | 416 | 2,721 | 70.0/14.7/15.3 |
| souboo8 | 76 | 15 | 16 | 107 | 71.0/14.0/15.0 |
| soulap1 | 35 | 8 | 0 | 43 | 81.4/18.6/0.0 |
| souscr1 | 60 | 0 | 4 | 64 | 93.8/0.0/6.2 |
| sousun2 | 3,462 | 711 | 766 | 4,939 | 70.1/14.4/15.5 |
| spbpuf1 | 29 | 8 | 0 | 37 | 78.4/21.6/0.0 |
| spigua1 | 167 | 41 | 36 | 244 | 68.4/16.8/14.8 |
| splfai1 | 44 | 0 | 7 | 51 | 86.3/0.0/13.7 |
| spodov | 95 | 22 | 22 | 139 | 68.3/15.8/15.8 |
| spofly1 | 476 | 116 | 95 | 687 | 69.3/16.9/13.8 |
| spopar1 | 29 | 2 | 0 | 31 | 93.5/6.5/0.0 |
| spotow | 328 | 69 | 69 | 466 | 70.4/14.8/14.8 |
| spwant2 | 1,262 | 281 | 277 | 1,820 | 69.3/15.4/15.2 |
| spwpig3 | 188 | 46 | 44 | 278 | 67.6/16.5/15.8 |
| stbori | 1,068 | 208 | 220 | 1,496 | 71.4/13.9/14.7 |
| stcspi2 | 81 | 18 | 12 | 111 | 73.0/16.2/10.8 |
| stejay | 1,259 | 258 | 252 | 1,769 | 71.2/14.6/14.2 |
| sthspa1 | 607 | 127 | 133 | 867 | 70.0/14.6/15.3 |
| stodov1 | 54 | 6 | 16 | 76 | 71.1/7.9/21.1 |
| strcuc1 | 303 | 53 | 0 | 356 | 85.1/14.9/0.0 |
| strfly1 | 115 | 22 | 23 | 160 | 71.9/13.8/14.4 |
| strwoo2 | 537 | 125 | 116 | 778 | 69.0/16.1/14.9 |
| stswar1 | 25 | 0 | 14 | 39 | 64.1/0.0/35.9 |
| sttjer1 | 429 | 86 | 94 | 609 | 70.4/14.1/15.4 |
| subbrw1 | 81 | 16 | 17 | 114 | 71.1/14.0/14.9 |
| suifly1 | 89 | 21 | 19 | 129 | 69.0/16.3/14.7 |
| sunasi1 | 25 | 10 | 2 | 37 | 67.6/27.0/5.4 |
| swaspa | 1,366 | 262 | 255 | 1,883 | 72.5/13.9/13.5 |
| swathr | 128 | 29 | 36 | 193 | 66.3/15.0/18.7 |
| tabsco1 | 165 | 36 | 37 | 238 | 69.3/15.1/15.5 |
| tawowl1 | 349 | 72 | 74 | 495 | 70.5/14.5/14.9 |
| thelar1 | 53 | 17 | 10 | 80 | 66.2/21.2/12.5 |
| thlwre1 | 3,974 | 857 | 876 | 5,707 | 69.6/15.0/15.3 |
| towwar | 93 | 25 | 19 | 137 | 67.9/18.2/13.9 |
| trepip | 971 | 206 | 206 | 1,383 | 70.2/14.9/14.9 |
| trokin | 41 | 15 | 3 | 59 | 69.5/25.4/5.1 |
| tropar | 116 | 26 | 23 | 165 | 70.3/15.8/13.9 |
| trsowl | 85 | 17 | 18 | 120 | 70.8/14.2/15.0 |
| tuftit | 5,366 | 1,146 | 1,203 | 7,715 | 69.6/14.9/15.6 |
| tui1 | 641 | 129 | 133 | 903 | 71.0/14.3/14.7 |
| twbwar1 | 44 | 0 | 3 | 47 | 93.6/0.0/6.4 |
| tylvan1 | 63 | 17 | 16 | 96 | 65.6/17.7/16.7 |
| ultgro1 | 19 | 13 | 6 | 38 | 50.0/34.2/15.8 |
| undtin1 | 1,297 | 277 | 276 | 1,850 | 70.1/15.0/14.9 |
| varfly | 29 | 0 | 3 | 32 | 90.6/0.0/9.4 |
| vartit1 | 24 | 15 | 2 | 41 | 58.5/36.6/4.9 |
| vaspar1 | 1,905 | 406 | 408 | 2,719 | 70.1/14.9/15.0 |
| veery | 3,940 | 845 | 844 | 5,629 | 70.0/15.0/15.0 |
| velasi1 | 97 | 19 | 20 | 136 | 71.3/14.0/14.7 |
| viotro3 | 465 | 90 | 88 | 643 | 72.3/14.0/13.7 |
| warfly1 | 76 | 14 | 14 | 104 | 73.1/13.5/13.5 |
| warwhe1 | 3,904 | 859 | 866 | 5,629 | 69.4/15.3/15.4 |
| watpip1 | 444 | 90 | 91 | 625 | 71.0/14.4/14.6 |
| webowl1 | 75 | 6 | 16 | 97 | 77.3/6.2/16.5 |
| webwar1 | 55 | 22 | 5 | 82 | 67.1/26.8/6.1 |
| weebil1 | 53 | 0 | 26 | 79 | 67.1/0.0/32.9 |
| wemcha1 | 1,177 | 251 | 244 | 1,672 | 70.4/15.0/14.6 |
| wescap1 | 274 | 60 | 61 | 395 | 69.4/15.2/15.4 |
| wespuf1 | 72 | 15 | 16 | 103 | 69.9/14.6/15.5 |
| westan | 2,506 | 545 | 524 | 3,575 | 70.1/15.2/14.7 |
| wfwduc1 | 51 | 16 | 0 | 67 | 76.1/23.9/0.0 |
| whbmes2 | 77 | 0 | 16 | 93 | 82.8/0.0/17.2 |
| whbnut | 1,310 | 284 | 302 | 1,896 | 69.1/15.0/15.9 |
| whbowl1 | 199 | 42 | 42 | 283 | 70.3/14.8/14.8 |
| whbtot1 | 118 | 23 | 29 | 170 | 69.4/13.5/17.1 |
| whbwoo1 | 73 | 15 | 18 | 106 | 68.9/14.2/17.0 |
| whcspa | 7,175 | 1,681 | 1,490 | 10,346 | 69.4/16.2/14.4 |
| whhvan1 | 466 | 99 | 101 | 666 | 70.0/14.9/15.2 |
| whiwag | 85 | 18 | 24 | 127 | 66.9/14.2/18.9 |
| whnrob1 | 512 | 117 | 117 | 746 | 68.6/15.7/15.7 |
| whoswa | 51 | 17 | 12 | 80 | 63.7/21.2/15.0 |
| whrsir1 | 120 | 27 | 26 | 173 | 69.4/15.6/15.0 |
| whsbul1 | 41 | 12 | 0 | 53 | 77.4/22.6/0.0 |
| whtdov | 645 | 134 | 136 | 915 | 70.5/14.6/14.9 |
| whtoxy1 | 31 | 2 | 3 | 36 | 86.1/5.6/8.3 |
| whtrai1 | 70 | 18 | 16 | 104 | 67.3/17.3/15.4 |
| whtspa | 148 | 33 | 28 | 209 | 70.8/15.8/13.4 |
| whttou1 | 1,727 | 374 | 358 | 2,459 | 70.2/15.2/14.6 |
| whwbec1 | 1,288 | 277 | 246 | 1,811 | 71.1/15.3/13.6 |
| wibpip1 | 293 | 68 | 67 | 428 | 68.5/15.9/15.7 |
| wilpta | 58 | 15 | 0 | 73 | 79.5/20.5/0.0 |
| wiltit1 | 325 | 65 | 83 | 473 | 68.7/13.7/17.5 |
| wiltur | 77 | 19 | 27 | 123 | 62.6/15.4/22.0 |
| winwre4 | 1,720 | 370 | 361 | 2,451 | 70.2/15.1/14.7 |
| wlswar | 203 | 37 | 46 | 286 | 71.0/12.9/16.1 |
| wlwwar | 2,759 | 598 | 596 | 3,953 | 69.8/15.1/15.1 |
| wooduc | 216 | 49 | 67 | 332 | 65.1/14.8/20.2 |
| woothr | 7,470 | 1,583 | 1,656 | 10,709 | 69.8/14.8/15.5 |
| woowar | 83 | 18 | 18 | 119 | 69.7/15.1/15.1 |
| wtmjay1 | 2,005 | 428 | 425 | 2,858 | 70.2/15.0/14.9 |
| yebcho1 | 343 | 68 | 68 | 479 | 71.6/14.2/14.2 |
| yebfly3 | 85 | 16 | 19 | 120 | 70.8/13.3/15.8 |
| yebsap | 631 | 146 | 184 | 961 | 65.7/15.2/19.1 |
| yecpar | 21 | 0 | 4 | 25 | 84.0/0.0/16.0 |
| yefcan | 242 | 57 | 52 | 351 | 68.9/16.2/14.8 |
| yellow2 | 274 | 57 | 56 | 387 | 70.8/14.7/14.5 |
| yelwar | 580 | 126 | 125 | 831 | 69.8/15.2/15.0 |
| yemfly1 | 219 | 48 | 51 | 318 | 68.9/15.1/16.0 |
| yeofly1 | 80 | 13 | 17 | 110 | 72.7/11.8/15.5 |
| yercac1 | 96 | 15 | 9 | 120 | 80.0/12.5/7.5 |
| yerwar | 2,228 | 453 | 438 | 3,119 | 71.4/14.5/14.0 |
| yetvir | 493 | 99 | 104 | 696 | 70.8/14.2/14.9 |
| yewcac1 | 179 | 38 | 39 | 256 | 69.9/14.8/15.2 |
| acowoo | 60 | 0 | 0 | 60 | Train-only |
| amered | 7 | 0 | 0 | 7 | Train-only |
| astgna1 | 42 | 0 | 0 | 42 | Train-only |
| batman1 | 11 | 0 | 0 | 11 | Train-only |
| batpig1 | 28 | 0 | 0 | 28 | Train-only |
| bcnher | 17 | 0 | 0 | 17 | Train-only |
| bewwre | 4 | 0 | 0 | 4 | Train-only |
| bkbwar | 48 | 0 | 0 | 48 | Train-only |
| blacar1 | 31 | 0 | 0 | 31 | Train-only |
| blbgra1 | 46 | 0 | 0 | 46 | Train-only |
| blctro1 | 50 | 0 | 0 | 50 | Train-only |
| blgdov1 | 5 | 0 | 0 | 5 | Train-only |
| blhpar1 | 86 | 0 | 0 | 86 | Train-only |
| blkfra | 6 | 0 | 0 | 6 | Train-only |
| boboli | 19 | 0 | 0 | 19 | Train-only |
| brebla | 2 | 0 | 0 | 2 | Train-only |
| brratt1 | 64 | 0 | 0 | 64 | Train-only |
| btfgle1 | 2 | 0 | 0 | 2 | Train-only |
| btnwar | 17 | 0 | 0 | 17 | Train-only |
| casfin | 83 | 0 | 0 | 83 | Train-only |
| chbchi | 73 | 0 | 0 | 73 | Train-only |
| chukar | 86 | 0 | 0 | 86 | Train-only |
| cinmou1 | 89 | 0 | 0 | 89 | Train-only |
| comwax | 15 | 0 | 0 | 15 | Train-only |
| coohaw | 71 | 0 | 0 | 71 | Train-only |
| daured1 | 43 | 0 | 0 | 43 | Train-only |
| duhpar | 18 | 0 | 0 | 18 | Train-only |
| easblu | 20 | 0 | 0 | 20 | Train-only |
| euroys1 | 20 | 0 | 0 | 20 | Train-only |
| evegro | 32 | 0 | 0 | 32 | Train-only |
| forela1 | 47 | 0 | 0 | 47 | Train-only |
| garkin1 | 3 | 0 | 0 | 3 | Train-only |
| gnbtro1 | 24 | 0 | 0 | 24 | Train-only |
| gramou1 | 80 | 0 | 0 | 80 | Train-only |
| grbher3 | 20 | 0 | 0 | 20 | Train-only |
| grcfly1 | 8 | 0 | 0 | 8 | Train-only |
| gretin1 | 46 | 0 | 0 | 46 | Train-only |
| gycfly1 | 6 | 0 | 0 | 6 | Train-only |
| gycwor1 | 82 | 0 | 0 | 82 | Train-only |
| hamfly | 4 | 0 | 0 | 4 | Train-only |
| hawgoo | 3 | 0 | 0 | 3 | Train-only |
| hoowar | 43 | 0 | 0 | 43 | Train-only |
| kalphe | 17 | 0 | 0 | 17 | Train-only |
| killde | 96 | 0 | 0 | 96 | Train-only |
| lazbun | 22 | 0 | 0 | 22 | Train-only |
| letbar1 | 73 | 0 | 0 | 73 | Train-only |
| linspa | 29 | 0 | 0 | 29 | Train-only |
| litwoo2 | 11 | 0 | 0 | 11 | Train-only |
| moublu | 65 | 0 | 0 | 65 | Train-only |
| muswre2 | 23 | 0 | 0 | 23 | Train-only |
| olioro1 | 36 | 0 | 0 | 36 | Train-only |
| olsfly | 34 | 0 | 0 | 34 | Train-only |
| palila | 37 | 0 | 0 | 37 | Train-only |
| pavpig2 | 91 | 0 | 0 | 91 | Train-only |
| pinsis | 15 | 0 | 0 | 15 | Train-only |
| plbwoo1 | 26 | 0 | 0 | 26 | Train-only |
| pltant1 | 57 | 0 | 0 | 57 | Train-only |
| rcatan1 | 4 | 0 | 0 | 4 | Train-only |
| renwoo1 | 71 | 0 | 0 | 71 | Train-only |
| ribgul | 29 | 0 | 0 | 29 | Train-only |
| rinkin1 | 12 | 0 | 0 | 12 | Train-only |
| robgro | 33 | 0 | 0 | 33 | Train-only |
| royfly1 | 2 | 0 | 0 | 2 | Train-only |
| rucant2 | 13 | 0 | 0 | 13 | Train-only |
| ruckin | 19 | 0 | 0 | 19 | Train-only |
| ruftof1 | 8 | 0 | 0 | 8 | Train-only |
| rusbla | 85 | 0 | 0 | 85 | Train-only |
| scapig2 | 15 | 0 | 0 | 15 | Train-only |
| scbwoo5 | 21 | 0 | 0 | 21 | Train-only |
| solsan | 29 | 0 | 0 | 29 | Train-only |
| specha3 | 38 | 0 | 0 | 38 | Train-only |
| sposan | 58 | 0 | 0 | 58 | Train-only |
| squcuc1 | 15 | 0 | 0 | 15 | Train-only |
| stbwoo2 | 73 | 0 | 0 | 73 | Train-only |
| strxen1 | 3 | 0 | 0 | 3 | Train-only |
| stwqua1 | 27 | 0 | 0 | 27 | Train-only |
| sumtan | 22 | 0 | 0 | 22 | Train-only |
| tacpyt1 | 58 | 0 | 0 | 58 | Train-only |
| toctou1 | 42 | 0 | 0 | 42 | Train-only |
| towsol | 63 | 0 | 0 | 63 | Train-only |
| treswa | 14 | 0 | 0 | 14 | Train-only |
| tunswa | 20 | 0 | 0 | 20 | Train-only |
| varant1 | 68 | 0 | 0 | 68 | Train-only |
| vesspa | 64 | 0 | 0 | 64 | Train-only |
| warvir | 125 | 0 | 0 | 125 | Train-only |
| wewpew | 2 | 0 | 0 | 2 | Train-only |
| whcspa1 | 63 | 0 | 0 | 63 | Train-only |
| whfant2 | 34 | 0 | 0 | 34 | Train-only |
| whhwoo | 28 | 0 | 0 | 28 | Train-only |
| whltyr1 | 21 | 0 | 0 | 21 | Train-only |
| whtwoo2 | 45 | 0 | 0 | 45 | Train-only |
| wilsap | 6 | 0 | 0 | 6 | Train-only |
| woolar1 | 78 | 0 | 0 | 78 | Train-only |
| yectyr1 | 2 | 0 | 0 | 2 | Train-only |
| yetwoo2 | 7 | 0 | 0 | 7 | Train-only |

---

## References

<a id="ref-gupta"></a>
**[7]** Gupta, A., Dollár, P., & Girshick, R. (2019). "LVIS: A dataset for large vocabulary instance segmentation." Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 5356–5364.

<a id="ref-hinton"></a>
**[10]** Hinton, G., Vinyals, O., & Dean, J. (2015). "Distilling the knowledge in a neural network." arXiv preprint arXiv:1503.02531.

<a id="ref-lwf"></a>
**[17]** Li, Z., & Hoiem, D. (2018). "Learning without forgetting." *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 40(12):2935–2947.

<a id="ref-coco"></a>
**[18]** Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). "Microsoft COCO: Common objects in context." Computer Vision – ECCV 2014, 740–755.

<a id="ref-mixup"></a>
**[36]** Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). "mixup: Beyond empirical risk minimization." International Conference on Learning Representations (ICLR).
