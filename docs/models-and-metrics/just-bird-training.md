# Just-Bird Training

How the [Just-Bird models](just-bird.md) were trained: how their call labels were made and why each step is there, the detector and its training, and the boxes per split. [Just-Bird Label Refinement](just-bird-label-refinement.md) explains how the training labels were made.

---

## Training Recipe

Just-Bird-S and Just-Bird-N are trained in two parts:

1. **Labels.** Most datasets box whole songs. YOLO11s teachers turned these boxes into call boxes. This part was worked out for the YOLO11s model of BirdBox 2.2.2, and its labels are the same.
2. **Detector.** DEIM-D-FINE-S and DEIM-D-FINE-N are trained on these labels ([Detector](#detector)).

The label recipe was worked out on the Southern Sierra Nevada hold-out. Every model in this part was trained without Southern Sierra Nevada and tested on its full recordings, as in [Performance on an Unseen Site](just-bird.md#performance-on-an-unseen-site). The labels of the released models repeat the last step with Southern Sierra Nevada added.

```mermaid
flowchart TD
  coco["YOLO11s<br/>COCO weights"]
  hawaii["Human labels, per call<br/>Hawai'i"]
  bouts["Human labels, per song<br/>Northeastern US,<br/>Western US, Amazon Basin,<br/>Bird-Sounds-Global"]
  t1["Teacher 1<br/>trained on Hawai'i only"]
  r1["Round-1 call labels"]
  t2["Teacher 2<br/>a call teacher<br/>on all bout sets"]
  r2["Round-2 call labels<br/>looser rule for<br/>call-sized boxes,<br/>nested boxes dropped"]
  ssn["Human labels, per call<br/>Southern Sierra Nevada"]
  final["Just-Bird-S, Just-Bird-N<br/>DEIM-D-FINE, 8 epochs"]
  dcoco["DEIM-D-FINE<br/>COCO weights"]
  coco --> t1
  hawaii --> t1
  t1 -- "where" --> r1
  bouts --> r1
  r1 --> t2
  hawaii --> t2
  coco --> t2
  t2 -- "where" --> r2
  bouts --> r2
  r2 --> final
  hawaii --> final
  ssn --> final
  dcoco --> final
```

A teacher says where the calls are, inside the labels people drew per song. The next model learns from the call labels made this way. The teacher's scores are not distilled into the next model, so there are no dotted arrows. Each model starts from COCO weights: the teachers from those of YOLO11s, Just-Bird-S and Just-Bird-N from those of DEIM-D-FINE.

On the Just-Bird pages, labels per song are called bout labels.

### Splitting Bouts into Calls

Trained on the human labels of all datasets, the model learns the bout style and draws boxes of several seconds on a new site. It then scores lower there than a model trained on Hawai'i alone (see the first two bars [below](#each-step-on-the-unseen-site)). The bout labels are therefore replaced by call labels before the final training. A teacher model looks for calls inside each human box, and the call boxes it finds replace the box:

- **Round 1** uses a teacher trained on Hawai'i only, which never saw a bout box.
- **Round 2** uses a teacher trained on Hawai'i and the round-1 labels of the four bout-labelled datasets. It replaces the original human boxes again.
- **There is no round 3.** Round 2 already tied round 1 on the unseen site ([Why There Is No Third Round](just-bird-label-refinement.md#why-there-is-no-third-round)).

This is self-training: a teacher model labels the data and a student model is trained on these labels, also called pseudo-labels [[16]](#ref-lee). Training one model on the outputs of another is best known from knowledge distillation [[10]](#ref-hinton), where the two are now commonly called teacher and student. Making the student of one round the teacher of the next follows Noisy Student training, where each new student learns from the labels of the previous one and ends up better than its teacher [[35]](#ref-xie). Students with the same architecture as their teacher can likewise outperform it [[5]](#ref-furlanello). Unlike these methods, the teacher here does not label free data: it only places call boxes inside the boxes a human drew.

<img src="../../img/metrics/just_bird_label_example.png#only-light" width="1000" alt="A Northeastern US clip with one human bout box, nine call boxes from round 1, eleven from round 2, and five after nested boxes are dropped">
<img src="../../img/metrics/just_bird_label_example_dark.png#only-dark" width="1000" alt="A Northeastern US clip with one human bout box, nine call boxes from round 1, eleven from round 2, and five after nested boxes are dropped">

Round 2 often draws a phrase box and the syllable boxes inside it. The nested boxes are dropped before training ([Nested Boxes](just-bird-label-refinement.md#nested-boxes-in-the-refined-labels)).

[Just-Bird Label Refinement](just-bird-label-refinement.md) explains the rule, what each round changes, and which boxes and clips are discarded.

### Each Step on the Unseen Site

All bars are YOLO11s models, the detector the label recipe was worked out with.

<img src="../../img/metrics/just_bird_recipe_steps.png#only-light" width="1000" alt="F1 at IoU 0.5 on the full Southern Sierra Nevada recordings for each step of the recipe">
<img src="../../img/metrics/just_bird_recipe_steps_dark.png#only-dark" width="1000" alt="F1 at IoU 0.5 on the full Southern Sierra Nevada recordings for each step of the recipe">

- **More data needs better labels.** Adding the bout-labelled datasets with their human labels lowers F1 from 0.280 to 0.124. With the teacher's call labels, the same data raises it to 0.381–0.385.
- **Round 2** ties round 1 on full recordings at the threshold chosen on Hawai'i val (0.383 against 0.381). The round-1 model was trained on only a quarter of the data, so this is not a like-for-like comparison. Round 2 is kept because it discards less data and scores higher on 3 s clips (F1 0.368 against 0.343 at IoU 0.5, both trained on a quarter of the data). Its threshold also transfers: the one chosen on Hawai'i val loses almost nothing on the new site (0.383 against the best 0.384). Round 1 loses more (0.381 against 0.393). So at each round's best threshold, round 1 scores higher (0.393 against 0.384).
- **The November recipe** adds the [looser rule](just-bird-label-refinement.md#the-looser-rule-for-call-sized-boxes) and [drops nested boxes](just-bird-label-refinement.md#nested-boxes-in-the-refined-labels) from the round-2 labels. It trains the teachers and the model on [log-floor spectrograms](../how-it-works/spectrogram.md#stage-5-log-floor-normalization). At IoU 0.5 it ties the October recipe (0.385 against 0.383). At IoU 0.75 it gains (0.127 against 0.116 at the best threshold, see [Performance on an Unseen Site](just-bird.md#performance-on-an-unseen-site)).
- **The March 2026 recipe** trained on the human labels for up to 100 epochs, with early stopping and augmentation from a hyperparameter search.

All bars use window fusion as BirdBox runs it, with the phrase gap off, and the threshold chosen on Hawai'i val.

### Training Curves of the Rounds

<img src="../../img/metrics/just_bird_rounds_train.png#only-light" width="1000" alt="Hawai'i validation mAP per epoch for teacher 1, teacher 2 and the YOLO11s model trained on the round-2 labels">
<img src="../../img/metrics/just_bird_rounds_train_dark.png#only-dark" width="1000" alt="Hawai'i validation mAP per epoch for teacher 1, teacher 2 and the YOLO11s model trained on the round-2 labels">

Teacher 1 was trained for up to 100 epochs with early stopping (patience 20). Training stopped after epoch 50 and kept epoch 30 (mAP50 0.675). Teacher 2 and the YOLO11s model trained on the round-2 labels (the final recipe of BirdBox 2.2.2) run a fixed 10-epoch schedule that decays fully and keep the last epoch. On Hawai'i val the three end within about 0.05 mAP50 of each other (0.63–0.67). Only the unseen site separates them. A 30-epoch YOLO11s run did not score higher on the unseen site than the 10-epoch run, and early stopping on Hawai'i val cannot see that: when the test data comes from other domains, validation data from the training domains is only a stand-in for the test domain [[6]](#ref-gulrajani).

---

## Detector

Just-Bird-S and Just-Bird-N are DEIM-D-FINE detectors [[37]](#ref-huang) [[38]](#ref-peng): detection transformers in the line of DETR [[40]](#ref-carion) and RT-DETR [[39]](#ref-zhao), which predict a fixed set of 300 boxes per image. [How It Works](../how-it-works/overview.md) describes them. They replace YOLO11s, which they beat on recordings from sites that no model was trained on, see [Model and Performance](just-bird.md).

**Recipe.** Both sizes start from DEIM's COCO weights of their size and train on the labels above with the same settings:

- **8 epochs, batch 32**, mixed precision. AdamW with learning rate 0.0004 (backbone 0.0002) and weight decay 0.0001. After 2000 warm-up iterations, the learning rate stays flat until epoch 4, decays along a cosine to half of it by epoch 6 and stays there.
- **Mixup** [[36]](#ref-mixup) with probability 0.3, off for the last 2 epochs.
- **No other augmentation.** DEIM's COCO recipe flips, zooms, crops, changes colours and uses mosaic and several image sizes. None of them is used here: the axes of a spectrogram are time and frequency, a flip or a zoom changes what a call looks like, and the colours encode the level.
- **No early stopping.** The schedule is fixed, as for YOLO11s.

**Checkpoint.** DEIM keeps the epoch with the best validation mAP50-95 on the Hawai'i and Southern Sierra Nevada val clips; for both models it was the last one. Each size was trained more than once, and the run with the best F1 at IoU 0.5 on the full Hawai'i validation recordings was shipped, a rule fixed before the runs: for Just-Bird-S the first of five runs (four of 8 epochs, one of 12; F1 0.621 against 0.616 to 0.619), for Just-Bird-N the third of three runs (0.568 against 0.563 and 0.567). One S run and one N run were trained again with the released code to check that the recipe reproduces; both landed within the expected range on every test set.

The recipe was chosen in BirdBox-Train [#54](https://github.com/birdnet-team/BirdBox-Train/pull/54), which compared detectors on the same labels. The training code is in BirdBox-Train's `training_and_validation/dfine`.

### Training Results

The figure shows the validation mAP and the training loss after each epoch of the two shipped runs. The validation set is the Hawai'i and Southern Sierra Nevada val clips, the two datasets with call-level labels. The drop in training loss at epoch 7 is where mixup is switched off.

<img src="../../img/metrics/just_bird_train.png#only-light" width="1000" alt="Validation mAP50 and mAP50-95 and training loss per epoch for Just-Bird-S and Just-Bird-N">
<img src="../../img/metrics/just_bird_train_dark.png#only-dark" width="1000" alt="Validation mAP50 and mAP50-95 and training loss per epoch for Just-Bird-S and Just-Bird-N">

The mAP here is computed per 3 s clip, the F1 scores on [Model and Performance](just-bird.md) on full recordings after window fusion.

---

## Data Splits

Each dataset was split once into train, val and test, about 70/15/15 (see [Dataset Splits](overview.md#dataset-splits)). Just-Bird does not use these splits as they are. It has no test split and only a small validation set:

- **No test split.** A test split from the same recordings only measures in-domain performance. Just-Bird was measured on a site it never saw instead (see [Performance on an Unseen Site](just-bird.md#performance-on-an-unseen-site)), so the test splits of all datasets are used for training.
- **Validation on call labels only.** Only the val splits of Hawai'i and Southern Sierra Nevada, the two datasets labelled per call, are used for validation. Bout-labelled val splits would reward loose boxes. Validation follows the training and picks the checkpoint (see [Detector](#detector)). With over 600,000 training boxes, 2.6% for validation is still 16,755 boxes in 9,702 images.
- **Three val splits are left out.** The val splits of Northeastern US, Western US and Amazon Basin are used neither for training nor for validation. The Western US one served as unseen data to check the [phrase gap](../how-it-works/overview.md#phrase-gap) and the confidence threshold of the released model.
- **Bird-Sounds-Global** is used in full for training, all three of its splits.

Boxes per dataset, counted per 3 s training image. Consecutive images overlap by 50%, so most calls are counted twice. For the four refined datasets these are the call boxes after [label refinement](just-bird-label-refinement.md), without the discarded clips.

| Dataset | Labels | Splits used for training | Train | Val | Not used |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Hawai'i | human, per call | train, test | 75,635 | 13,237 | – |
| Southern Sierra Nevada | human, per call | train, test | 19,716 | 3,518 | – |
| Northeastern US | refined | train, test | 242,613 | – | 49,175 |
| Western US | refined | train, test | 55,685 | – | 9,569 |
| Amazon Basin | refined | train, test | 40,719 | – | 7,011 |
| Bird-Sounds-Global | refined | train, val, test | 183,278 | – | – |
| **All** | | | **617,646** | **16,755** | **65,755** |
| **Share of train + val** | | | **97.4%** | **2.6%** | |

---

## References

<a id="ref-furlanello"></a>
**[5]** Furlanello, T., Lipton, Z. C., Tschannen, M., Itti, L., & Anandkumar, A. (2018). "Born again neural networks." Proceedings of the 35th International Conference on Machine Learning (ICML), PMLR 80:1607–1616.

<a id="ref-gulrajani"></a>
**[6]** Gulrajani, I., & Lopez-Paz, D. (2021). "In search of lost domain generalization." International Conference on Learning Representations (ICLR).

<a id="ref-hinton"></a>
**[10]** Hinton, G., Vinyals, O., & Dean, J. (2015). "Distilling the knowledge in a neural network." arXiv preprint arXiv:1503.02531.

<a id="ref-lee"></a>
**[16]** Lee, D.-H. (2013). "Pseudo-Label: The simple and efficient semi-supervised learning method for deep neural networks." ICML 2013 Workshop on Challenges in Representation Learning.

<a id="ref-xie"></a>
**[35]** Xie, Q., Luong, M.-T., Hovy, E., & Le, Q. V. (2020). "Self-training with Noisy Student improves ImageNet classification." Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). https://doi.org/10.1109/CVPR42600.2020.01070

<a id="ref-mixup"></a>
**[36]** Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). "mixup: Beyond empirical risk minimization." International Conference on Learning Representations (ICLR).

<a id="ref-huang"></a>
**[37]** Huang, S., Lu, Z., Cun, X., Yu, Y., Zhou, X., & Shen, X. (2025). "DEIM: DETR with Improved Matching for Fast Convergence." Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). [https://github.com/Intellindust-AI-Lab/DEIM](https://github.com/Intellindust-AI-Lab/DEIM){ target="_blank" rel="noopener noreferrer" }

<a id="ref-peng"></a>
**[38]** Peng, Y., Li, H., Wu, P., Zhang, Y., Sun, X., & Wu, F. (2025). "D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement." International Conference on Learning Representations (ICLR).

<a id="ref-zhao"></a>
**[39]** Zhao, Y., Lv, W., Xu, S., Wei, J., Wang, G., Dang, Q., Liu, Y., & Chen, J. (2024). "DETRs Beat YOLOs on Real-time Object Detection." Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 16965–16974.

<a id="ref-carion"></a>
**[40]** Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A., & Zagoruyko, S. (2020). "End-to-End Object Detection with Transformers." Computer Vision – ECCV 2020, 213–229.
