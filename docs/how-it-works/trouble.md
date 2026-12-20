# Troubleshooting

This section provides information for typical mistakes one can make when interacting with BirdBox.

## No Detections

If BirdBox returns an empty results file, the most common cause is a model/mapping mismatch or a threshold that is set too high for exploratory work.

- With your own model file, verify that `--species-mapping` matches it. BirdBox's models carry their mapping.
- A YOLO11 model of BirdBox 2.2.2 and earlier (`Just-Bird_fp32.pt`) does not load in 2.3.0; use `pip install birdbox==2.2.2` for it.
- The TorchScript file of BirdBox 2.3.0 (`Just-Bird-N_fp32.pt`) does not load with PyTorch 2.16 or newer, which removed TorchScript. Use the `.pt2` file (`--model Just-Bird-N` downloads it), or PyTorch 2.15 or older for the `.pt`.
- Lower the confidence threshold for exploratory runs. Each model has its own default (see [Just-Bird](../models-and-metrics/just-bird.md#thresholds)). Try `--conf 0.1`, or `--conf 0.001` to capture every raw hit.
- Check audio format and quality. WAV and FLAC outperform lossy formats such as MP3 and OGG for faint or distant calls. In a study of avian recordings, MP3 compression reduced the detections of human listeners and automated recognisers [[20]](#ref-macphail).
- Confirm that the audio file actually covers the time ranges recorded in your labels when running an evaluation.

!!! tip "Quick sanity check"
    Run BirdBox on a short clip you know contains a loud, clear call. If that also returns nothing, the issue is almost certainly the model/mapping pair, not the audio.

## Too Many False Positives

False positives usually indicate that the confidence threshold is too permissive or that overlapping detections are being merged incorrectly.

- Increase `--conf` to raise the detection bar. Even a small step above the default, for example 0.1, can cut noise significantly.
- Tune `--nms-iou` to control how aggressively duplicate bounding boxes within a window are suppressed. Lower values suppress more.
- Run `confusion_matrix_analysis.py` and inspect the background row and column to distinguish species confusion from generic noise hits.

## Boxes Too Long or Too Short

Box length depends on the merge (see [Merging the Windows](overview.md#merging-the-windows)) and should match how your labels are drawn.

Just-Bird uses window fusion by default:

- **The model boxes single syllables, but your labels box phrases or songs:** raise `--phrase-gap` (default 0.05 s, try 0.1 to 0.5) so nearby syllables in the same band are joined.
- **The model joins calls that your labels keep apart:** pass `--phrase-gap 0` for one box per call.
- **With `--merge reconstruct`, unrelated calls end up in one long song box:** reduce `--song-gap` (default 0.1 s). Raise it to join songs across longer pauses.

## Recording in the Demo Is Silent

The [Demo](../demo.md) warns while recording when no sound arrives from the microphone for 1.5 s, and shows the input level under the timer. If the warning appears, check that the microphone is not muted, turned all the way down, or blocked for the browser in the system settings.

## Memory or Runtime Issues

Large audio collections can put pressure on RAM or stretch runtimes. Process smarter before scaling up hardware.

- Reduce parallelism by lowering `--num-workers` for inference and F-beta analysis.
- Process subsets of files and merge the resulting reports afterwards rather than running everything in one pass.
- Prefer GPU-backed runs for large jobs when a compatible device is available.

!!! warning "Avoid redundant inference"
    Generate the raw detections JSON once using `--no-merge`. Re-running full inference just to experiment with confidence thresholds wastes significant time on large datasets.

## Filename Mismatch in Evaluation

Evaluation tools match audio files against labels using the **normalized stem**, which is the base filename with the extension stripped. If stems do not match, the file is silently skipped.

| Audio file | Label file | Result |
| :--- | :--- | :--- |
| `recording_01.wav` | `recording_01.flac` | Match |
| `siteA_recording_01.wav` | `recording_01.flac` | No match |

!!! tip "How to fix a mismatch"
    Inspect both the `filename` fields in your detection CSV or JSON and the filenames in your labels CSV. Unify the base names in one of the two sources, then re-run metrics.

---

## References

<a id="ref-macphail"></a>
**[20]** MacPhail, A. G., Yip, D. A., Knight, E. C., Hedley, R., Knaggs, M., Shonfield, J., Upham-Mills, E., & Bayne, E. M. (2024). "Audio data compression affects acoustic indices and reduces detections of birds by human listening and automated recognisers." *Bioacoustics*, 33(1):74–90.
