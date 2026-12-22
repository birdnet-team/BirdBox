# Adding Models to the Demo

The model menu lists the models in `docs/models/manifest.json`. The first one is the default. The [instant sliders](demo-detection.md#instant-sliders) need the graph's per-window boxes (`raw_all`) and a JavaScript port of its merge: `docs/javascripts/demo/fusion.js` for window fusion (`fusion`, the export's default for Just-Bird) and `docs/javascripts/demo/songs.js` for song reconstruction (`reconstruct`, for a model exported with `--merge reconstruct`). The Just-Bird frequency gate (`--merge reconstruct` with Just-Bird) has no port. The demo skips such entries.

1. Export the model.

    === "Linux / macOS"
        ```bash
        python src/inference/onnx_export.py \
            --pt-model models/Just-Bird-N_fp32.pt2 \
            --output-path docs/models/Just-Bird-N_fp16.onnx \
            --precision fp16
        ```

    === "Windows (PowerShell)"
        ```powershell
        python src/inference/onnx_export.py `
            --pt-model models/Just-Bird-N_fp32.pt2 `
            --output-path docs/models/Just-Bird-N_fp16.onnx `
            --precision fp16
        ```

    === "Windows (CMD)"
        ```cmd
        python src/inference/onnx_export.py ^
            --pt-model models/Just-Bird-N_fp32.pt2 ^
            --output-path docs/models/Just-Bird-N_fp16.onnx ^
            --precision fp16
        ```

    The `.pt2` file is the `torch.export` program of a release (`Just-Bird-N_fp32.pt2`), or one exported the same way by BirdBox-Train. Without `--pt-model`, the export takes `models/Just-Bird-N_fp32.pt2`. The TorchScript `.pt` of BirdBox 2.3.0 still works with PyTorch 2.15 or older. The export runs with every PyTorch version BirdBox supports, 2.7 to 2.16: from the `.pt2`, PyTorch 2.7.1 and 2.16.0 write the same graph to the byte ([#127](https://github.com/birdnet-team/BirdBox/issues/127)).

    `--precision fp16` stores the network weights in fp16, which halves the file (Just-Bird-N: 9.5 MB instead of 16.9 MB). The computation, the feature extraction and the merge stay in fp32. On the 77 Powdermill recordings, the fp16 graph reproduced the detections of `detect_birds.py` with the fp16 `.onnx` network up to one in 15,901 (F1 equal to within 0.0001), see [Model Types](../models-and-metrics/just-bird-model-types.md#accuracy-of-each-file). The export prints the merge it baked in (`Merge (baked in)`, set with `--merge`) and the suggested defaults (`Default conf` and `Default song_gap`, set with `--conf` and `--song-gap`; without `--conf`, the model's own threshold from its `.pt2` file). It also stores them in the ONNX metadata. With window fusion, `Default song_gap` is the phrase gap.

2. Place the `.onnx` file under `docs/models/` if the export path was elsewhere. The [standalone models](../installation.md#standalone-onnx-model) for download are copies of these files, so upload the new file there as well.

3. Add an entry to `docs/models/manifest.json`, first in the list if the demo should start with it.

    ```json
    {
      "models": [
        {
          "file": "Just-Bird-N_fp16.onnx",
          "label": "Just-Bird-N",
          "merge_method": "fusion",
          "conf": 0.42,
          "phrase_gap": 0.05,
          "species_mapping": "Just-Bird",
          "names": { "0": "bird" }
        }
      ]
    }
    ```

    | Field | Meaning |
    | :--- | :--- |
    | `file` | The ONNX file, relative to `docs/models/` |
    | `label` | Name in the model menu |
    | `merge_method` | `fusion` or `reconstruct`, as printed by the export. Other entries are skipped. |
    | `conf` | Where the confidence slider starts: usually the printed `Default conf` (0.42 for Just-Bird-N). |
    | `phrase_gap` | `fusion` only: where the phrase gap slider starts, the printed `Default song_gap`, which is the phrase gap here (0.05 for Just-Bird) |
    | `song_gap` | `reconstruct` only: where the song gap slider starts, the printed `Default song_gap` (0.1) |
    | `species_mapping` | Written to `model_config` of the exported JSON |
    | `names` | eBird codes by class index, for the table and the exports (ONNX Runtime Web does not expose ONNX metadata) |
    | `common_names` | Optional: common names by class index, shown in the table instead of the codes |

    For a species model, `names` and `common_names` come from `id_to_ebird` and `ebird_to_name` of its mapping in `src/config.py`. With more than one class, the table gets a species column.

4. Check that the demo's merge still matches the graph. The tests need [Node.js](https://nodejs.org){ target="_blank" rel="noopener noreferrer" } 22, the version the CI uses.

    ```bash
    cd tests/js && npm install
    node demo_merge_parity.mjs ../../docs/models/Just-Bird-N_fp16.onnx
    ```

    The script compares `fusion.js` or `songs.js`, whichever the manifest entry's `merge_method` names, with the graph's own merged boxes, before they get a species, for 48 slider settings (32 for song reconstruction) on `tests/test.wav` and fails on any difference. The network runs once. Each setting then runs only the graph's merge (`mergeGraph` in `onnx-graph.js`), so the check takes one to three minutes. Run it after exporting a new model or changing a merge in `src/inference/onnx_export.py`.

    The other demo tests in `tests/js` check the chunked and streamed runs, the boxes while recording and which boxes are dashed. They run in parallel processes, each on one ONNX Runtime thread like the demo, so the rows are the browser's:

    - **`npm test`:** every test on the manifest's first model, the demo's default. On the other models it runs the tests of their merge and one chunked run, because the models share all other code. About 4 minutes on a 20-core machine.
    - **`npm run test:all`:** every test on every model, for a new or newly exported model. About 10 minutes.
    - **`npm run test:serial`:** the tests one after another.

    The memory a machine has free decides how many processes run at once, at about 2 GB each, and `--jobs=N` sets that number. The `demo tests` workflow runs the tests on pull requests that change the demo, its models or these tests, and every test on every model when `docs/models` changes.

5. Preview the demo. Install the docs tools with `pip install -r requirements-docs.txt`, run `mkdocs serve` from the repository root and pick the new model in the menu.
