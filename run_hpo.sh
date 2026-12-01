#!/bin/bash
# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
#
# Advanced / optional: search merge hyperparameters (phrase_gap, nms_iou)
# on a frozen model. Everyday detect + evaluate is run_pipeline.sh
# (or .bat / .ps1). Skip unless you have labels and want to retune merge.

# Exit immediately if a command fails
set -e

# Run from the repository root, wherever the script is called from.
cd "$(dirname "$0")"

# Optional: activate local virtual environment if present.
# If .venv does not exist, the script uses the current Python on PATH.
if [ -f ".venv/bin/activate" ]; then
    echo "Activating .venv"
    # shellcheck source=/dev/null
    source ".venv/bin/activate"
fi


#### select the dataset on which inference shall be performed #####
# Each dataset is a folder datasets/<name>/ with the audio in soundscape_data/
# and the labels in annotations.csv. Step 10 of BirdBox-Train's run_pipeline.sh
# writes a test split in this layout to dataset_conversion/chopped_testset/<name>/.
# DATASET_NAME="Birds-With-Labels_testset"
# DATASET_NAME="Western-US"
# DATASET_NAME="Hawaii_testset"
DATASET_NAME="Northeastern-US_testset"


#### raw detections for Option A: the OUTPUT_PATH of run_pipeline.sh #####
RAW_DETECTIONS_PATH="results/Just-Bird"
# RAW_DETECTIONS_PATH="results/Birds-With-Labels"


#### select model #####
MODEL_PATH="models/Just-Bird_fp32.pt"
# MODEL_PATH="models/Birds-With-Labels_fp32.pt"


#### select the species mapping (according to dataset and model) #####
SPECIES_MAPPING="Just-Bird"
# SPECIES_MAPPING="Birds-With-Labels"


#### toggle single class mode (true for Just-Bird) #####
USE_SINGLE_CLS=true
# USE_SINGLE_CLS=false


#### select output path #####
OUTPUT_PATH="results/Just-Bird/hyperopt_merge"


#### merge-parameter grid #####
# Both models merge with window fusion, so the gap searched is phrase_gap.
PHRASE_GAPS=(0.0 0.025 0.05 0.1 0.2)
NMS_IOUS=(0.5 0.6 0.7 0.8)

IOU_THRESHOLD=0.25
BETA=1.0
DETECT_CONF=0.001
DETECT_WORKERS=18
FBETA_WORKERS=9


#########################################################################
# Choose exactly one of the two options below (they are alternatives,
# not sequential steps). Detect + single F-beta stay in run_pipeline.sh.
# Freeze these merge params while training (BirdBox-Train/run_hpo.sh).
#
# Runtime: Option A reuses one raw_detections.json (no new detect).
# Option B re-runs detect_birds --no-merge once per NMS_IOUS value,
# which dominates wall time. Prefer A unless you need to search nms_iou.
#########################################################################


SINGLE_CLS_FLAG=()
if [ "${USE_SINGLE_CLS}" = true ]; then
    SINGLE_CLS_FLAG+=(--single-cls)
fi


### only enable one of the two ###
# Option A (cheap): sweep phrase_gap only. Reuses the existing
# detect_birds --no-merge dump (RAW_DETECTIONS_PATH/raw_detections.json).
# Does not run detection again. nms_iou is whatever that dump was built with.
echo "Option A: sweeping phrase_gap on existing raw detections (no new detect)..."
python src/evaluation/hyperopt_merge.py \
    --raw-detections "${RAW_DETECTIONS_PATH}" \
    --labels "datasets/${DATASET_NAME}/annotations.csv" \
    --output-path "${OUTPUT_PATH}" \
    --phrase-gaps "${PHRASE_GAPS[@]}" \
    --iou-threshold "${IOU_THRESHOLD}" \
    --beta "${BETA}" \
    --num-workers "${FBETA_WORKERS}" \
    --no-plot \
    "${SINGLE_CLS_FLAG[@]}"

# Option B (expensive): sweep nms_iou and phrase_gap.
# nms_iou is applied inside YOLO, so detect_birds --no-merge runs once per
# NMS_IOUS value (len(NMS_IOUS) full inference passes), then phrase_gap is
# swept on each dump. Comment Option A if you enable this.
# echo "Option B: re-running detect once per nms_iou, then sweeping phrase_gap..."
# python src/evaluation/hyperopt_merge.py \
#     --model "${MODEL_PATH}" \
#     --audio "datasets/${DATASET_NAME}/soundscape_data" \
#     --species-mapping "${SPECIES_MAPPING}" \
#     --labels "datasets/${DATASET_NAME}/annotations.csv" \
#     --output-path "${OUTPUT_PATH}" \
#     --nms-ious "${NMS_IOUS[@]}" \
#     --phrase-gaps "${PHRASE_GAPS[@]}" \
#     --detect-conf "${DETECT_CONF}" \
#     --detect-workers "${DETECT_WORKERS}" \
#     --iou-threshold "${IOU_THRESHOLD}" \
#     --beta "${BETA}" \
#     --num-workers "${FBETA_WORKERS}" \
#     --no-plot \
#     "${SINGLE_CLS_FLAG[@]}"
# ### only enable one of the two ###


echo
echo "All tasks completed!"
echo "Merge HPO summary is in ${OUTPUT_PATH}/summary.csv"
