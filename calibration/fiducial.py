"""Resolve user-facing tag-family names to existing OpenCV dictionaries."""
import json
import math
from pathlib import Path

import cv2

MARKER_CONFIG = Path(__file__).with_name("handeye-marker.json")


def resolve_dictionary(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Marker dictionary/family must be a nonempty string")
    aliases = {"TAG36H11": "DICT_APRILTAG_36h11",
               "APRILTAG36H11": "DICT_APRILTAG_36h11",
               "DICT_APRILTAG_36H11": "DICT_APRILTAG_36h11"}
    canonical = aliases.get(name.strip().upper(), name.strip())
    if not canonical.startswith("DICT_") or not hasattr(cv2.aruco, canonical):
        raise ValueError(f"Unknown marker dictionary: {name}")
    try:
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, canonical))
    except (cv2.error, TypeError) as exc:
        raise ValueError(f"Unsupported marker dictionary: {name}") from exc
    return canonical, dictionary


def marker_selection(dictionary_name=None, marker_id=None):
    config = json.loads(MARKER_CONFIG.read_text())
    canonical, dictionary = resolve_dictionary(dictionary_name or config["dictionary"])
    selected_id = config["marker_id"] if marker_id is None else marker_id
    if not isinstance(selected_id, int) or not 0 <= selected_id < len(dictionary.bytesList):
        raise ValueError("Marker ID outside selected dictionary")
    return canonical, selected_id, dictionary


def marker_length_m(dictionary_name=None, marker_id=None, supplied_length=None):
    """Use measured scale only for its configured target; explicit sizes override."""
    canonical, selected_id, _ = marker_selection(dictionary_name, marker_id)
    config = json.loads(MARKER_CONFIG.read_text())
    configured_name, _ = resolve_dictionary(config["dictionary"])
    length = supplied_length
    if length is None:
        if (canonical, selected_id) != (configured_name, config["marker_id"]):
            raise ValueError("Different marker selected: supply its measured --marker-length-m")
        length = config.get("measured_black_square_edge_m")
    if length is None:
        raise ValueError("Supply the measured --marker-length-m (black edge excluding white margin)")
    length = float(length)
    if not math.isfinite(length) or not 0 < length < .3:
        raise ValueError("Marker black edge must be finite and between 0 and 0.3 meters")
    return length
