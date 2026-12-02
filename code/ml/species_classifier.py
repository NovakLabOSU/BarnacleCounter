"""
Species classification for detected barnacle masks.

Each species in settings.json may have an optional "appearance_hsv" dict
(separate from "dot_color_hsv" used for annotation dot import) that describes
the HSV range of the actual barnacle pixels in the plate photographs.

If appearance_hsv is not configured the classifier returns species_uncertain=True
for all detections — the user resolves them in the Review UI.

As users confirm uncertain barnacles, the HSV ranges can be calibrated and
saved back to settings.json for automatic classification on future images.
"""
import math
from typing import Optional

import cv2
import numpy as np


def _mean_hsv_in_mask(img_bgr: np.ndarray, mask_contour: np.ndarray) -> Optional[tuple]:
    """Return mean (H, S, V) of pixels inside the contour, or None if mask is empty."""
    h, w = img_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [mask_contour.astype(np.int32)], 255)
    if mask.sum() == 0:
        return None
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    masked = cv2.bitwise_and(img_hsv, img_hsv, mask=mask)
    # Only average over non-zero pixels (inside mask)
    pixels = img_hsv[mask > 0]
    if len(pixels) == 0:
        return None
    return tuple(pixels.mean(axis=0).tolist())  # (H, S, V)


def _in_hsv_range(h: float, s: float, v: float, hsv_range: dict,
                  wrap_range: Optional[dict] = None) -> bool:
    """Test whether (H,S,V) falls inside the given HSV range."""
    def in_range(h_, s_, v_, rng):
        return (rng["h_min"] <= h_ <= rng["h_max"] and
                rng["s_min"] <= s_ <= rng["s_max"] and
                rng["v_min"] <= v_ <= rng["v_max"])
    if in_range(h, s, v, hsv_range):
        return True
    if wrap_range and in_range(h, s, v, wrap_range):
        return True
    return False


def classify_barnacle(
    img_bgr: np.ndarray,
    mask_contour: np.ndarray,
    species_list: list,
) -> tuple[Optional[int], bool, float]:
    """
    Classify a detected barnacle mask against configured species.

    Uses "appearance_hsv" per species (separate from annotation dot colors).
    If no species has appearance_hsv configured, returns uncertain immediately.

    Returns:
        (species_id, species_uncertain, confidence)
        species_id: int id of matched species, or None if uncertain
        species_uncertain: True if classification is ambiguous or unconfigured
        confidence: 1.0 if unambiguous match, 0.5 if ambiguous, 0.0 if no config
    """
    # Only consider active, non-undifferentiated species that have appearance HSV
    classifiable = [
        sp for sp in species_list
        if sp.get("active") and not sp.get("is_undifferentiated")
        and sp.get("appearance_hsv") is not None
    ]
    if not classifiable:
        return None, True, 0.0

    mean_hsv = _mean_hsv_in_mask(img_bgr, mask_contour)
    if mean_hsv is None:
        return None, True, 0.0

    h, s, v = mean_hsv
    matched = []
    for sp in classifiable:
        if _in_hsv_range(h, s, v, sp["appearance_hsv"], sp.get("appearance_hsv_wrap")):
            matched.append(sp["id"])

    if len(matched) == 1:
        return matched[0], False, 1.0
    if len(matched) == 0:
        return None, True, 0.0   # outside all ranges
    # Multiple matches — ambiguous
    return None, True, 0.5


def suggest_species(
    img_bgr: np.ndarray,
    mask_contour: np.ndarray,
    species_list: list,
) -> list[dict]:
    """
    Return up to 2 most likely species candidates for the uncertain-confirmation UI.

    Scores each active species by how close the mask's mean HSV is to its
    appearance_hsv midpoint (Euclidean distance in HSV space, normalised).
    Falls back to dot_color_hsv midpoint if appearance_hsv is absent.

    Returns list of dicts: [{species_id, species_name, score}, ...]
    sorted best-first.
    """
    mean_hsv = _mean_hsv_in_mask(img_bgr, mask_contour)
    if mean_hsv is None:
        return []

    h, s, v = mean_hsv
    candidates = []
    for sp in species_list:
        if not sp.get("active") or sp.get("is_undifferentiated"):
            continue
        rng = sp.get("appearance_hsv") or sp.get("dot_color_hsv")
        if rng is None:
            continue
        # Midpoint of configured range
        h_mid = (rng["h_min"] + rng["h_max"]) / 2
        s_mid = (rng["s_min"] + rng["s_max"]) / 2
        v_mid = (rng["v_min"] + rng["v_max"]) / 2
        # Normalised Euclidean distance (H scaled to [0,1], S/V already 0-255)
        dist = math.sqrt(((h - h_mid) / 180) ** 2 +
                         ((s - s_mid) / 255) ** 2 +
                         ((v - v_mid) / 255) ** 2)
        score = max(0.0, 1.0 - dist)
        candidates.append({"species_id": sp["id"], "species_name": sp["name"], "score": score})

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:2]
