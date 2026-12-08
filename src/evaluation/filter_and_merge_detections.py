#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 BirdNET-Team
# SPDX-License-Identifier: MIT
"""
Filter raw bird call detections by confidence and merge them with the model's merge method.

Expects raw (unmerged) JSON from detect_birds --no-merge. Filters at --conf,
merges with the detector's merge (merge_detections: window fusion for Just-Bird
and Birds-With-Labels, the --song-gap song merge otherwise), and saves the result—equivalent to
running detect_birds at that confidence without re-running inference.

Usage:
    python src/evaluation/filter_and_merge_detections.py --output-path results/merged_detections --conf 0.25
    python src/evaluation/filter_and_merge_detections.py --output-path results/merged --conf 0.25 --song-gap 0.1 --output-format all
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import List, Dict, Optional
import csv

# Installed (pip install birdbox), this module is part of the package `birdbox` and uses
# package imports. Run from the repository or imported with src/ on sys.path, it puts
# src/ on sys.path for the top-level imports, as before.
_IN_BIRDBOX_PACKAGE = (__package__ or "").split(".")[0] == "birdbox"
if _IN_BIRDBOX_PACKAGE:
    from ..inference.detect_birds import (
        describe_merge_settings,
        file_ends_from_raw,
        merge_detections,
        resolve_conf,
        resolve_merge_settings,
    )
    from ..inference.utils.output_paths import (
        DEFAULT_RESULTS_DIR,
        format_output_path,
        ensure_output_directory,
        is_default_results_path,
        resolve_format_path,
        resolve_raw_detections_json,
        resolve_results_directory,
    )
    from ..inference.utils.raven_export import save_raven_tables
    from ..inference.utils.xeno_canto_export import build_xeno_canto_json
    from .. import config
else:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from inference.detect_birds import (
        describe_merge_settings,
        file_ends_from_raw,
        merge_detections,
        resolve_conf,
        resolve_merge_settings,
    )
    from inference.utils.output_paths import (
        DEFAULT_RESULTS_DIR,
        format_output_path,
        ensure_output_directory,
        is_default_results_path,
        resolve_format_path,
        resolve_raw_detections_json,
        resolve_results_directory,
    )
    from inference.utils.raven_export import save_raven_tables
    from inference.utils.xeno_canto_export import build_xeno_canto_json
    import config


class DetectionFilter:
    """
    Load raw detections and filter-by-confidence then merge (filter-then-merge).
    Used by F-beta analysis and other evaluation tools.
    """

    def __init__(self, use_max_confidence: bool = True):
        """
        Initialize the detection filter.
        For raw detections we always filter by 'confidence'; use_max_confidence
        is kept for API compatibility with FBetaScoreAnalyzer.
        """
        self.use_max_confidence = use_max_confidence
        self.confidence_field = 'max_confidence' if use_max_confidence else 'avg_confidence'

    def load_detections(self, input_path: str) -> Dict:
        """
        Load detections from JSON file (raw unmerged from detect_birds --no-merge).

        Expects optional 'model_config' with e.g. 'model' (path to model), 'song_gap_threshold';
        these are preserved when saving filtered output.

        Args:
            input_path: Path to the detections JSON file

        Returns:
            Dictionary containing detection data
        """
        print(f"\nLoading detections from: {input_path}")

        with open(input_path, 'r') as f:
            data = json.load(f)

        detections = data.get('detections', [])
        # "????" and "unknown" are the same class. Other tools may write "????".
        for det in detections:
            if 'species' in det:
                det['species'] = config.normalize_species_code(det['species'])
            for alt in det.get('alternatives') or []:
                if 'species' in alt:
                    alt['species'] = config.normalize_species_code(alt['species'])
        print(f"Loaded {len(detections)} total detections")

        if detections:
            confidences = [d.get('confidence', 0) for d in detections]
            print(f"Confidence range: {min(confidences):.3f} - {max(confidences):.3f}")
            print(f"Mean confidence: {sum(confidences)/len(confidences):.3f}")

        return data

    def filter_detections(
        self,
        data: Dict,
        conf_threshold: float,
        song_gap: float = None,
        freq_iou_threshold: float = None,
        merge_method: str = None,
        phrase_gap: float = None,
    ) -> List[Dict]:
        """
        Filter raw detections by confidence then merge (merge_detections).
        Returns merged segments.

        Args:
            data: Dictionary with 'detections' (raw list) and optional 'model_config'
                (may contain 'model', 'song_gap_threshold', etc.).
            conf_threshold: Confidence threshold for filtering
            song_gap: 'reconstruct' only. Max gap (seconds) to merge; default from
                model_config or 0.1
            freq_iou_threshold: 'reconstruct' with Just-Bird only. Frequency IoU
                gate. None resolves from the JSON species mapping.
            merge_method: 'fusion' or 'reconstruct'; None uses the JSON value or
                the species-mapping default (fusion for both models).
            phrase_gap: Fusion only; None uses the JSON value, then the mapping
                default (0.05 s for both models).

        Returns:
            List of merged detections
        """
        raw_list = data.get('detections', [])
        settings = resolve_merge_settings(
            data.get('model_config', {}), song_gap, freq_iou_threshold, merge_method, phrase_gap
        )
        filtered_raw = [d for d in raw_list if d.get('confidence', 0) >= conf_threshold]
        merged = merge_detections(filtered_raw, **settings, file_end=file_ends_from_raw(raw_list))
        if 'audio_file' in data:
            audio_file = Path(data['audio_file']).name
            for det in merged:
                if 'filename' not in det:
                    det['filename'] = audio_file
        return merged

    def save_filtered_json(self, data: Dict, filtered_detections: List[Dict], output_path: str, conf_threshold: float, song_gap: float, merge_settings: Dict = None):
        """Save filtered-and-merged detections to JSON. Preserves model_config (e.g. 'model' path, song_gap_threshold)."""
        # The recording(s) as the raw JSON names them: audio_file for one, audio_files for several
        recordings = ({'audio_file': data['audio_file']} if 'audio_file' in data else
                      {'audio_files': data.get('audio_files', []), 'file_count': data.get('file_count', 0)})
        filtered_data = {
            **recordings,
            'model_config': data.get('model_config', {}),
            'filtering_config': {
                'confidence_threshold': conf_threshold,
                'song_gap_threshold': song_gap,
                **(merge_settings or {}),
            },
            'detection_count': len(filtered_detections),
            'original_detection_count': len(data.get('detections', [])),
            'detections': filtered_detections
        }
        with open(output_path, 'w') as f:
            json.dump(filtered_data, f, indent=2)
        print(f"Saved filtered detections to JSON: {output_path}")

    def save_filtered_csv(self, filtered_detections: List[Dict], output_path: str):
        """Save filtered detections to CSV (same format as annotations.csv)."""
        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Filename', 'Start Time (s)', 'End Time (s)', 'Low Freq (Hz)', 'High Freq (Hz)', 'Species eBird Code'])
            for det in filtered_detections:
                filename = det.get('filename', 'unknown')
                writer.writerow([
                    filename,
                    f"{det['time_start']:.1f}",
                    f"{det['time_end']:.1f}",
                    round(det['freq_low_hz']),
                    round(det['freq_high_hz']),
                    det['species']
                ])
        print(f"Saved filtered detections to CSV: {output_path}")

    def save_filtered_xc_json(self, data: Dict, filtered_detections: List[Dict], output_path: str):
        """Save filtered detections to Xeno-Canto Annota-JSON."""
        model_config = data.get('model_config', {})
        species_mapping_name = model_config.get('species_mapping')
        species_mappings = None

        if species_mapping_name:
            try:
                species_mappings = config.get_species_mapping(species_mapping_name)
            except Exception:
                # Keep exporter robust for legacy files missing/using unknown mapping names.
                species_mappings = None

        audio_path = data.get('audio_file')
        xc_json_data = build_xeno_canto_json(
            filtered_detections,
            audio_path=audio_path,
            species_mappings=species_mappings,
            set_name="BirdBox filtered and merged detection results",
        )

        with open(output_path, 'w') as f:
            json.dump(xc_json_data, f, indent=2)
        print(f"Saved filtered detections to Xeno-Canto Annota-JSON: {output_path}")

    def save_filtered_raven_txt(self, filtered_detections: List[Dict], output_path: str,
                                multi_file: Optional[bool] = None):
        """
        Save filtered detections as Raven Selection Tables (.txt, tab-separated).

        Single-file input writes one table to output_path. A multi-file input is
        written as one table per recording into a raven/ directory next to
        output_path, as detect_birds does. multi_file None decides from the
        detections (multi-file if any carries a filename); save_results passes
        it from the raw JSON (audio_file vs audio_files).
        """
        written = save_raven_tables(
            filtered_detections,
            single_file_path=Path(output_path),
            multi_file_dir=Path(output_path).parent / 'raven',
            multi_file=multi_file,
        )
        if written.is_dir():
            print(f"Saved filtered detections to Raven Selection Tables in: {written}")
        else:
            print(f"Saved filtered detections to Raven Selection Table: {written}")

    def save_results(self, data: Dict, filtered_detections: List[Dict], output_path: str, conf_threshold: float, song_gap: float, output_formats: List[str] = None, merge_settings: Dict = None):
        """Save filtered detections in the specified format(s). Creates the output directory."""
        if output_formats is None:
            output_formats = ['json-with-algorithm-metadata', 'simplified-csv']
        use_all = 'all' in output_formats
        Path(output_path).mkdir(parents=True, exist_ok=True)
        if use_all or 'json-with-algorithm-metadata' in output_formats:
            self.save_filtered_json(
                data,
                filtered_detections,
                str(format_output_path(output_path, 'json-with-algorithm-metadata')),
                conf_threshold,
                song_gap,
                merge_settings,
            )
        if use_all or 'simplified-csv' in output_formats:
            self.save_filtered_csv(
                filtered_detections,
                str(format_output_path(output_path, 'simplified-csv')),
            )
        if use_all or 'xeno-canto-annota-json' in output_formats:
            self.save_filtered_xc_json(
                data,
                filtered_detections,
                str(format_output_path(output_path, 'xeno-canto-annota-json')),
            )
        if use_all or 'raven-selection-table' in output_formats:
            self.save_filtered_raven_txt(
                filtered_detections,
                str(format_output_path(output_path, 'raven-selection-table')),
                multi_file='audio_file' not in data,
            )

    def print_summary(self, data: Dict, filtered_detections: List[Dict], conf_threshold: float):
        """Print a summary of filtering results."""
        original_detections = data.get('detections', [])
        print(f"\n{'='*80}")
        print("FILTERING SUMMARY")
        print(f"{'='*80}")
        print(f"Confidence threshold: {conf_threshold}")
        print(f"Original detections: {len(original_detections)}")
        print(f"Merged detections: {len(filtered_detections)}")
        if len(original_detections) > 0:
            filtered_count = sum(1 for d in original_detections if d.get('confidence', 0) >= conf_threshold)
            print(f"Detections after filter (before merge): {filtered_count}")
        if len(filtered_detections) == 0:
            print("\nNo detections remain after filtering.")
            return
        species_counts = {}
        for det in filtered_detections:
            species = det['species']
            species_counts.setdefault(species, []).append(det)
        print(f"\nSpecies detected: {len(species_counts)}")
        is_reconstructed = 'detections_merged' in filtered_detections[0] if filtered_detections else False
        print()
        for species, dets in sorted(species_counts.items()):
            print(f"{species}: {len(dets)} {'merged detections' if is_reconstructed else 'detections'}")
            confidences = [det[self.confidence_field] for det in dets]
            avg_conf = sum(confidences) / len(confidences)
            min_conf = min(confidences)
            max_conf = max(confidences)
            print(f"  Confidence stats: avg={avg_conf:.3f}, min={min_conf:.3f}, max={max_conf:.3f}")
            for det in dets[:3]:
                duration = det['time_end'] - det['time_start']
                confidence = det[self.confidence_field]
                if is_reconstructed:
                    print(f"    {det['time_start']:6.2f}s - {det['time_end']:6.2f}s "
                          f"({duration:5.2f}s duration, {det.get('detections_merged', 0):2d} raw boxes merged, conf: {confidence:.3f})")
                else:
                    print(f"    {det['time_start']:6.2f}s - {det['time_end']:6.2f}s (confidence: {confidence:.3f})")
            if len(dets) > 3:
                print(f"    ... and {len(dets) - 3} more")
            print()


def main():
    parser = argparse.ArgumentParser(
        description="Filter raw bird call detections by confidence and merge them",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/evaluation/filter_and_merge_detections.py --output-path results/merged --conf 0.25
  python src/evaluation/filter_and_merge_detections.py --output-path results/merged --conf 0.25 --output-format xeno-canto-annota-json
  python src/evaluation/filter_and_merge_detections.py --output-path results/merged --conf 0.25 --output-format raven-selection-table
  python src/evaluation/filter_and_merge_detections.py --output-path results/merged --conf 0.25 --song-gap 0.1 --output-format all
  python src/evaluation/filter_and_merge_detections.py --output-path results/merged --conf 0.25 --output-format json-with-algorithm-metadata simplified-csv
        """
    )

    parser.add_argument(
        '--raw-detections', 
        type=str, 
        default=DEFAULT_RESULTS_DIR,
        help=(
            'Raw detections JSON file or results directory from detect_birds --no-merge '
            f'(default: {DEFAULT_RESULTS_DIR} → raw_detections.json; follows results/.active_run)'
        )
    )

    parser.add_argument(
        '--output-path', 
        type=str, 
        default=DEFAULT_RESULTS_DIR,
        help=(
            f'Output directory for result files (default: {DEFAULT_RESULTS_DIR}; '
            'follows results/.active_run when using the default path).'
        )
    )

    parser.add_argument(
        '--conf', 
        type=float, 
        default=None,
        help=(
            'Confidence threshold for filtering (0.0-1.0). Default: 0.15 for Just-Bird, '
            '0.21 for Birds-With-Labels (species_mapping in the JSON model_config)'
        )
    )

    parser.add_argument(
        '--song-gap', 
        type=float, 
        default=None, 
        help='Max gap (seconds) to merge detections; default from JSON model_config or 0.1'
    )

    parser.add_argument(
        '--freq-iou',
        type=float,
        default=None,
        help=(
            'Just-Bird only. Minimum frequency IoU required to merge two bird '
            'detections into one song. Omit to use the JSON value or 0.6. '
            'Pass a negative value for the time-only merger. '
            'Ignored for every other species mapping.'
        ),
    )

    parser.add_argument(
        '--merge',
        choices=['auto', 'fusion', 'reconstruct'],
        default='auto',
        help=(
            'fusion (window ownership + weighted box fusion) or reconstruct (song merge '
            'with --song-gap / --freq-iou). auto (default): the JSON value, else fusion '
            'for Just-Bird and Birds-With-Labels, reconstruct otherwise.'
        ),
    )

    parser.add_argument(
        '--phrase-gap',
        type=float,
        default=None,
        metavar='SECONDS',
        help=('Fusion only. Join same-band boxes closer than SECONDS into one phrase box; 0 = off. '
              'Default: JSON value, then 0.05 for Just-Bird and Birds-With-Labels, 0 otherwise.'),
    )

    parser.add_argument(
        '--output-format',
        nargs='+',
        choices=[
            'json-with-algorithm-metadata',
            'simplified-csv',
            'xeno-canto-annota-json',
            'raven-selection-table',
            'all'
        ],
        default=['json-with-algorithm-metadata', 'simplified-csv'],
        help='One or more output formats (space-separated): json-with-algorithm-metadata, simplified-csv, xeno-canto-annota-json, raven-selection-table, or all'
    )

    args = parser.parse_args()
    raw_path = args.raw_detections
    if is_default_results_path(raw_path):
        raw_path = resolve_results_directory(raw_path)
    args.raw_detections = str(resolve_raw_detections_json(raw_path))

    if is_default_results_path(args.output_path):
        args.output_path = resolve_results_directory(args.output_path)

    if not Path(args.raw_detections).exists():
        print(f"Error: Raw detections file not found: {args.raw_detections}", file=sys.stderr)
        sys.exit(1)
    if args.conf is not None and not (0.0 <= args.conf <= 1.0):
        print(f"Error: Confidence threshold must be between 0.0 and 1.0, got: {args.conf}", file=sys.stderr)
        sys.exit(1)
    if not ensure_output_directory(args.output_path):
        sys.exit(1)

    filter_obj = DetectionFilter(use_max_confidence=True)
    data = filter_obj.load_detections(args.raw_detections)
    raw_list = data.get('detections', [])
    model_config = data.get('model_config', {})
    args.conf = resolve_conf(model_config.get('species_mapping'), args.conf)
    settings = resolve_merge_settings(model_config, args.song_gap, args.freq_iou, args.merge, args.phrase_gap)
    song_gap = settings['song_gap_threshold']

    filtered_raw = [d for d in raw_list if d.get('confidence', 0) >= args.conf]
    merged = merge_detections(filtered_raw, **settings, file_end=file_ends_from_raw(raw_list))
    if 'audio_file' in data:
        audio_file = Path(data['audio_file']).name
        for det in merged:
            if 'filename' not in det:
                det['filename'] = audio_file
    print(f"Filtered at conf>={args.conf}, merged ({describe_merge_settings(settings)}) -> {len(merged)} detections")

    filter_obj.save_results(data, merged, args.output_path, args.conf, song_gap, args.output_format, merge_settings=settings)
    filter_obj.print_summary(data, merged, args.conf)

    print("\n" + "="*80)
    print("FILTERING COMPLETED SUCCESSFULLY")
    print("="*80)


if __name__ == '__main__':
    main()
