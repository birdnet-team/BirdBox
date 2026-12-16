# SPDX-FileCopyrightText: 2025-2026 BirdNET-Team
# SPDX-License-Identifier: MIT
#################################################################################################################
### This file contains the configuration for the inference as well as for the evaluation of the detections.   ###
### All species mappings are defined as static data structures - no runtime mutations.                        ###
#################################################################################################################

import os
from typing import Dict, Optional
from pathlib import Path

# Global constants (same for all datasets)
HEIGHT_AND_WIDTH_IN_PIXELS: int = 256
CLIP_LENGTH: int = 3
FEATURE_SEGMENT_SECONDS: int = 60  # seconds per feature segment, a compute chunk that bounds the memory


def _floor_window_seconds() -> Optional[float]:
    """
    The noise floor: each clip's floor is taken over this many seconds of audio up to the
    clip's end (the rolling floor, 60 s by default; no audio after the clip enters it).
    The environment variable BIRDBOX_FLOOR_WINDOW overrides it, so spawned workers see it
    too: a number of seconds, or "segment" for the floor over each clip's whole 60 s
    segment, which is deprecated and will be removed in the next release (None here).
    """
    value = os.environ.get("BIRDBOX_FLOOR_WINDOW", "").strip()
    if not value:
        return 60.0
    if value.lower() == "segment":
        return None
    seconds = float(value)
    if seconds <= 0:
        raise ValueError(f"BIRDBOX_FLOOR_WINDOW must be a positive number of seconds or 'segment', not {value!r}")
    return seconds


FLOOR_WINDOW_SECONDS: Optional[float] = _floor_window_seconds()
SEGMENT_FLOOR_DEPRECATION = (
    "The 60 s segment floor (BIRDBOX_FLOOR_WINDOW=segment) is deprecated and will be removed in "
    "the next release. BirdBox's models run on the rolling floor, the default."
)

# The species code for calls whose species is unknown. Annotation files write it
# as "????", which the evaluation reads as this code.
UNKNOWN_SPECIES = "unknown"
ANNOTATION_SPECIES_ALIASES = {"????": UNKNOWN_SPECIES}


def normalize_species_code(code):
    """Species code of an annotation as BirdBox names it ("????" becomes "unknown")."""
    return ANNOTATION_SPECIES_ALIASES.get(code, code)


# Species mapping configurations - all defined as static dictionaries
SPECIES_MAPPING = {
    'Just-Bird': {
        'abbreviation': 'BIRD',
        'id_to_ebird': {
            0: "bird",
        },
        'ebird_to_name': {
            "bird": "Bird_Bird",
        },
        'bird_colors': {
            0: (255, 215, 0),  # Gold
        }
    }
}


def get_species_mapping_for_model(model_path: str) -> str:
    """
    Map model filename to its corresponding species mapping name.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        Species mapping name ('Just-Bird')
        
    Raises:
        ValueError: If model name doesn't match any known species mapping
    """
    model_name = Path(model_path).stem.lower().replace('_', '-')
    
    model_name_to_species_mapping = {
        'just-bird': 'Just-Bird',
    }

    for key, display_name in model_name_to_species_mapping.items():
        if key in model_name:
            return display_name

    # If we can't determine, show available options
    raise ValueError(
        f"Cannot determine species mapping for model: {Path(model_path).name}\n"
        f"Model name should contain one of: {', '.join(sorted(model_name_to_species_mapping.keys()))}"
    )


def get_species_mapping(species_mapping_name: str) -> Dict:
    """
    Get configuration for a specific species mapping.
    
    This function provides a clean interface to access species mapping configurations
    without mutating global state. All species mappings are defined as static data in SPECIES_MAPPING.
    
    Args:
        species_mapping_name: Name of the species mapping ('Just-Bird')
        
    Returns:
        Dictionary containing:
            - 'id_to_ebird': Mapping from class IDs to eBird species codes
            - 'ebird_to_name': Mapping from eBird codes to full bird names
            - 'bird_colors': Mapping from class IDs to RGB color tuples
            - 'abbreviation': Species mapping abbreviation
            - 'clip_length': CLIP_LENGTH constant
            - 'height_width': HEIGHT_AND_WIDTH_IN_PIXELS constant
            - 'feature_segment_seconds': FEATURE_SEGMENT_SECONDS constant
            
    Raises:
        ValueError: If species mapping name is invalid
    """
    if species_mapping_name not in SPECIES_MAPPING:
        valid_mappings = ', '.join(sorted(SPECIES_MAPPING.keys()))
        raise ValueError(
            f"Invalid species mapping name: {species_mapping_name}\n"
            f"Available species mappings: {valid_mappings}"
        )
    
    mapping_data = SPECIES_MAPPING[species_mapping_name]
    
    return {
        'id_to_ebird': mapping_data['id_to_ebird'].copy(),
        'ebird_to_name': mapping_data['ebird_to_name'].copy(),
        'bird_colors': mapping_data['bird_colors'].copy(),
        'abbreviation': mapping_data['abbreviation'],
        'clip_length': CLIP_LENGTH,
        'height_width': HEIGHT_AND_WIDTH_IN_PIXELS,
        'feature_segment_seconds': FEATURE_SEGMENT_SECONDS
    }
