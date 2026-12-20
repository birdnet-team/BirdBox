# Models and Metrics

This chapter describes the available models, gives insight into the underlying dataset splits and demonstrates their performance based on individual evaluation and testsets with various metrics.

BirdBox's models come in several formats: `.pt2` (PyTorch, `torch.export`), `.onnx`, `.tflite` and a standalone `.onnx` graph.
Trained models for this task can be found on the [TUC-Cloud](https://tuc.cloud/index.php/s/ET4KE4LdSaysSSL){ target="_blank" rel="noopener noreferrer" }.
Alternatively, you can train your own model on a custom dataset by using the code available in the [BirdBox-Train](https://github.com/birdnet-team/BirdBox-Train){ target="_blank" rel="noopener noreferrer" } repository.

!!! info "Restricted Access"
    BirdBox-Train is currently only accessible to members of the BirdNET-Team.

To run benchmarks with a model of your choice and a custom dataset see [CLI Reference](../cli/workflows.md).

!!! tip "Recommended model"
    [Just-Bird](just-bird.md) is BirdBox's model and the default in the [Demo](../demo.md) and the pipeline scripts. It detects bird vocalizations with a single `bird` class. For species, combine its boxes with BirdNET, see [Species from BirdNET](just-bird-species-from-birdnet.md).

!!! info "Birds-With-Labels"
    Birds-With-Labels, the species model, was removed in BirdBox 2.3.0. It stays usable with `pip install birdbox==2.2.2` and the models of the [v2.2.2 release](https://github.com/birdnet-team/BirdBox/releases/tag/v2.2.2){ target="_blank" rel="noopener noreferrer" }. A successor that names the boxes with BirdNET is proposed in [BirdBox #120](https://github.com/birdnet-team/BirdBox/issues/120){ target="_blank" rel="noopener noreferrer" }.

---

## Available Models and Respective Datasets { #available-models }

The available models are trained with datasets from Zenodo.org.
The utilized datasets are:

- [Southwestern Amazon Basin](https://doi.org/10.5281/zenodo.7079124){ target="_blank" rel="noopener noreferrer" }
- [Island of Hawai'i](https://doi.org/10.5281/zenodo.7078499){ target="_blank" rel="noopener noreferrer" }
- [Northeastern United States](https://doi.org/10.5281/zenodo.7079380){ target="_blank" rel="noopener noreferrer" }
- [Southern Sierra Nevada mountain range](https://doi.org/10.5281/zenodo.7525805){ target="_blank" rel="noopener noreferrer" }
- [Western United States](https://doi.org/10.5281/zenodo.7050014){ target="_blank" rel="noopener noreferrer" }

[Just-Bird](just-bird.md), with a single `bird` class, is trained on all five datasets and on Bird-Sounds-Global, annotated soundscapes from xeno-canto.

---

## Dataset Splits

Each dataset is split once into a training, a validation and a test split. The split aims at 70% training, 15% validation and 15% test data for every species.
The counted quantity is the number of labels within a split, not the number of files.
For example, a file with five aldfly annotations is counted as five, not one.

Just-Bird uses these splits as follows:

| | Just-Bird |
| :--- | :--- |
| Training | train and test splits of all datasets, and the val split of Bird-Sounds-Global |
| Validation | val splits of Hawai'i and Southern Sierra Nevada only (labelled per call) |
| Test | none: tested on a site it never saw, with a model trained without that site |
| Train/val/test share of the boxes | 97.4/2.6/0 |

Just-Bird is measured on an unseen site, so the test splits are more useful as training data. It validates on call labels only, and with over 600,000 training boxes a small validation set is enough. Bird-Sounds-Global has its own split, by recording rather than by species.
See [Just-Bird Data Splits](just-bird-training.md#data-splits) for the counts.

### Limitations

There exist multiple reasons why the 70/15/15 split of each dataset is not trivial:

1. consecutive three-second clips overlap by half, so neighbouring clips share audio and must not end up in different splits
2. temporally adjacent recordings may record the same bird with the same background noise twice [[27]](#ref-roberts)
3. single three-second clips often contain multiple annotations from different species

The first and second problem can be solved by **dividing** the soundscape recordings **into one-minute chunks** before any data is split.
Three-second clips with overlap are then only generated within these one-minute files.
The resulting three-second clips can then only be sorted into the same dataset split.
Therefore, no direct overlap between splits is possible and the problem of temporal data leakage is mitigated.

However, combined with the third problem, this limits the capabilities of the dataset-splitter.
From now on, only one minute chunks can be sorted into a distinct split.

### Rare Species

Yet some rare species only occur in one or two minutes of the original audio.
This makes it impossible to split them into three datasets.

Synthetic data could help here: the rare vocalizations could be cut out and inserted into several different background noises, and the new data could then be split. This was not done.

Instead, every species with **fewer than 100 annotations** counts as **rare**.
The splits that Just-Bird uses fold rare species into the class `unknown` before splitting, so their boxes are split like all others. For Just-Bird every box is a `bird` anyway.

### Clipping

Within each dataset, the amount of labels of a species has been reduced if it exceeded **10,000**. Bird-Sounds-Global was not clipped.
However, this **limit** is **soft** because we can only discard or keep entire three second clips.
If a spectrogram contains a species which should be clipped, but also a rare one, the entire spectrogram is kept.
Thus adding another annotation above 10,000.

### Increase of Annotation Amount

Additionally, the amount of annotations in the dataset exceed the amount of original annotations by far due to two reasons:

- 50% overlap leads to label duplicates within the same dataset-split
- 3 second clips cut long annotations (e.g. 3 minutes) into multiple small ones

This behavior is intended. See [How it works](../how-it-works/overview.md).

---

## ID to Species Mapping Compatibility

Because BirdBox is capable of running different models for the detection, it has to manage multiple different id to species mappings.
The possible mappings are defined in `SPECIES_MAPPING` in [src/config.py](https://github.com/birdnet-team/BirdBox/blob/main/src/config.py){ target="_blank" rel="noopener noreferrer" }.
Those mappings directly refer to the conf.yaml used to train the corresponding model.

The class-id decoding depends on the selected mapping.
This mapping is set like this:

- CLI: pass explicit `--species-mapping` ([details](../data/audio-and-model.md#species-mapping))
- Python API: `BirdCallDetector` takes the mapping as its required `species_mapping` argument
- `onnx_export.py` without `--species-mapping`: mapping is inferred from the model file name (`get_species_mapping_for_model()` in [src/config.py](https://github.com/birdnet-team/BirdBox/blob/main/src/config.py){ target="_blank" rel="noopener noreferrer" })

!!! danger "Mapping/Model Mismatch"
    If the species mapping does not match the selected model, the species labels in the output will be silently invalid. Always pass the `--species-mapping` value that corresponds to the model you are running.

---

## References

<a id="ref-roberts"></a>
**[27]** Roberts, D. R., et al. (2017). "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure." *Ecography*, 40(8):913–929.
