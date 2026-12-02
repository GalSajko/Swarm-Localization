"""Distinctiveness of codebook features: the Lowe ratio an agent can expect when it photographs a feature.

Every codebook feature is photographed DISTINCTIVENESS_PHOTOS times with the simulated drone camera (search_agent.take_photo, the photos of the
agents), each time from a view center at a random offset from the feature, so that the feature lies anywhere in the inner part of the view. In each
photo the keypoints within SAME_FEATURE_PIXELS of the feature's map position are matched against the codebook. The photo counts as a match if one of
them has the feature as its nearest codebook descriptor; its Lowe ratio is then that keypoint's ratio, otherwise (the feature is not detected, or it
matches another codebook feature) the ratio counts as 1. The feature's expected Lowe ratio is the median over the photos, and its match rate the share
of photos that match. The leader of the initial localization sends its neighbors to the features with the lowest expected ratio
(initial_localization.py).
"""

import numpy as np

import constants
from search_agent import take_photo, VIEW_WIDTH, VIEW_HEIGHT

DISTINCTIVENESS_SEED = 0
DISTINCTIVENESS_PHOTOS = 8
# A photo keypoint is the feature if its map position lies within this distance (map pixels) of the feature (as in feature_repeatability.py).
SAME_FEATURE_PIXELS = 2.5
# The feature lies at least this many pixels inside the view, so that SIFT can describe it.
VIEW_BORDER_PIXELS = 10

def calculate_distinctiveness(terrain_map, number_of_photos = None):
    """Expected Lowe ratio and match rate of every codebook feature in the agents' photos.

    Args:
        terrain_map (map_matching.TerrainMap): Terrain codebook and image.
        number_of_photos (int, optional): Photos per feature. Defaults to DISTINCTIVENESS_PHOTOS.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: Expected Lowe ratios (N,) and match rates (N,) of the codebook features.
    """
    number_of_photos = DISTINCTIVENESS_PHOTOS if number_of_photos is None else number_of_photos
    np.random.seed(DISTINCTIVENESS_SEED)
    random_generator = np.random.default_rng(DISTINCTIVENESS_SEED)
    number_of_features = len(terrain_map.keypoints_xy)
    max_offset = np.array([VIEW_WIDTH / 2, VIEW_HEIGHT / 2]) - VIEW_BORDER_PIXELS
    ratios = np.ones((number_of_features, number_of_photos))
    matches = np.zeros((number_of_features, number_of_photos), dtype = bool)

    for feature_index, feature_xy in enumerate(terrain_map.keypoints_xy):
        offsets = random_generator.uniform(-max_offset, max_offset, (number_of_photos, 2))
        near_descriptors, near_photos = [], []
        for photo_index, offset in enumerate(offsets):
            photo = take_photo(terrain_map.image, feature_xy + offset)
            if len(photo["map_xy"]) == 0:
                continue
            near = np.linalg.norm(photo["map_xy"] - feature_xy, axis = 1) <= SAME_FEATURE_PIXELS
            near_descriptors.append(photo["descriptors"][near])
            near_photos.append(np.full(near.sum(), photo_index))
        if near_descriptors:
            near_photos = np.concatenate(near_photos)
            if len(near_photos):
                lowe_ratios, nearest = terrain_map.match_descriptors(np.concatenate(near_descriptors))
                is_match = nearest == feature_index
                np.minimum.at(ratios[feature_index], near_photos[is_match], lowe_ratios[is_match])
                matches[feature_index, near_photos[is_match]] = True
        if (feature_index + 1) % 5000 == 0 or feature_index + 1 == number_of_features:
            print(f"Distinctiveness of {feature_index + 1}/{number_of_features} features of terrain '{terrain_map.terrain_name}'.", flush = True)

    return np.median(ratios, axis = 1), matches.mean(axis = 1)
