@echo off
REM SPDX-FileCopyrightText: 2026 BirdNET-Team
REM SPDX-License-Identifier: MIT
REM Default BirdBox workflow: detect birds and evaluate against labels.
REM Same as run_pipeline.sh / run_pipeline.ps1. Pick your shell.
REM Skip run_hpo.sh unless you need the advanced merge-parameter search.

setlocal EnableExtensions

REM Run from the repository root, wherever the script is called from.
REM endlocal restores the caller's folder when the script ends.
cd /d "%~dp0"

REM Optional: activate local virtual environment if present.
REM If .venv is missing, script uses python from PATH.
if exist ".venv\Scripts\activate.bat" (
    echo Activating .venv
    call ".venv\Scripts\activate.bat"
    if errorlevel 1 goto :fail
)


REM #### select the dataset on which inference shall be performed #####
REM Just-Bird trained on the train and test splits of every regional dataset,
REM so its scores on these test sets are in-domain.
REM Each dataset is a folder datasets\<name>\ with the audio in soundscape_data\
REM and the labels in annotations.csv. Step 10 of BirdBox-Train's run_pipeline.sh
REM writes a test split in this layout to dataset_conversion/chopped_testset/<name>/.
REM set "DATASET_NAME=Birds-With-Labels_testset"
REM set "DATASET_NAME=Western-US"
REM set "DATASET_NAME=Hawaii_testset"
set "DATASET_NAME=Northeastern-US_testset"


REM #### audio folder and labels inside datasets\%DATASET_NAME% #####
set "AUDIO_DIR=datasets\%DATASET_NAME%\soundscape_data"
set "LABELS_CSV=datasets\%DATASET_NAME%\annotations.csv"


REM #### select model #####
set "MODEL_PATH=models\Just-Bird_fp32.pt"
REM set "MODEL_PATH=models\Birds-With-Labels_fp32.pt"


REM #### select the species mapping (according to dataset and model) #####
set "SPECIES_MAPPING=Just-Bird"
REM set "SPECIES_MAPPING=Birds-With-Labels"


REM #### toggle single class mode (true for Just-Bird) #####
set "USE_SINGLE_CLS=true"
REM set "USE_SINGLE_CLS=false"


REM #### select output path #####
set "OUTPUT_PATH=results\Just-Bird"
REM set "OUTPUT_PATH=results\Birds-With-Labels"


REM #########################################################################
REM # The most important parameters are already set via the script variables.
REM # But details like IoU threshold,
REM # merge settings, etc. can be changed below this heading.
REM # To skip entire steps (for instance the confusion matrix),
REM # comment out the respective lines.
REM #########################################################################


set "SINGLE_CLS_FLAG="
if /I "%USE_SINGLE_CLS%"=="true" set "SINGLE_CLS_FLAG=--single-cls"

REM Merge settings for steps 2 and 3. Empty keeps the model's defaults:
REM window fusion with a 0.05 s phrase gap for Just-Bird and Birds-With-Labels.
set "MERGE_FLAGS="
REM set "MERGE_FLAGS=--phrase-gap 0"    window fusion: one box per call
REM set "MERGE_FLAGS=--phrase-gap 0.3"  window fusion: longer phrase boxes
REM set "MERGE_FLAGS=--merge reconstruct --song-gap 0.2"  song merge: join songs across longer pauses

REM Step 1: Run inference with low confidence and
REM --no-merge to get raw (unmerged) detections.
REM This matches the filter-then-merge policy when
REM later filtering at each confidence threshold.
echo Running inference (raw detections, no merge)...
python src\inference\detect_birds.py ^
    --audio "%AUDIO_DIR%" ^
    --model "%MODEL_PATH%" ^
    --species-mapping "%SPECIES_MAPPING%" ^
    --output-path "%OUTPUT_PATH%" ^
    --output-format json-with-algorithm-metadata ^
    --conf 0.001 ^
    --no-merge ^
    --nms-iou 0.8 ^
    --num-workers 4
if errorlevel 1 goto :fail


REM Step 2: F-beta analysis on raw detections:
REM at each confidence threshold we filter then merge.
echo Running F-beta score analysis (filter-then-merge per threshold)...
python src\evaluation\f_beta_score_analysis.py ^
    --raw-detections "%OUTPUT_PATH%" ^
    --labels "%LABELS_CSV%" ^
    --output-path "%OUTPUT_PATH%\f_1.0_score_analysis" ^
    --beta 1.0 ^
    --iou-threshold 0.25 ^
    %MERGE_FLAGS% ^
    --num-workers 8 ^
    %SINGLE_CLS_FLAG%
if errorlevel 1 goto :fail


REM Step 3: From raw detections, filter at the model's default confidence
REM (0.15 for Just-Bird, 0.21 for Birds-With-Labels, add --conf to change it) and merge.
echo Filtering raw detections at the model's default confidence and merging for confusion matrix...
python src\evaluation\filter_and_merge_detections.py ^
    --raw-detections "%OUTPUT_PATH%" ^
    --output-path "%OUTPUT_PATH%" ^
    --output-format all ^
    %MERGE_FLAGS%
if errorlevel 1 goto :fail


REM Step 4: Run confusion matrix analysis.
echo Running confusion matrix analysis...
python src\evaluation\confusion_matrix_analysis.py ^
    --detections "%OUTPUT_PATH%" ^
    --labels "%LABELS_CSV%" ^
    --output-path "%OUTPUT_PATH%\confusion_matrix_analysis" ^
    --iou-threshold 0.25 ^
    %SINGLE_CLS_FLAG%
if errorlevel 1 goto :fail


REM Step 5: Examine results in results\ directory
echo.
echo All tasks completed!
echo Results can now be examined in the %OUTPUT_PATH% directory.
exit /b 0

:fail
echo.
echo Pipeline failed. See the error above.
exit /b 1
