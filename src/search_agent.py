"""One agent of the initial localization at A: photos, a leader's fix and suggestions, a follower's check of its suggestion (the steps and the movement of
the whole swarm are calculated by initial_localization.run_search).

Positions are map pixel coordinates (x, y). An agent never uses them to localize itself: its own position estimate is the map position of a matched
feature minus the feature's pixel offset in its photo (become_leader, check_target). Relative positions between agents within communication range are
measured directly; the simulation takes them from the true positions. The simulation uses true positions also to take photos and to emulate flying.
"""

import cv2
import numpy as np

import constants
import utils
from image_augmentation import degrade_drone_photo

VIEW_WIDTH, VIEW_HEIGHT = (int(value) for value in constants.AGENT_SIZE)
VIEW_CENTER = np.array([VIEW_WIDTH / 2, VIEW_HEIGHT / 2])

# Roles of an agent in the initial localization (initial_localization.py).
SEARCHING = "searching"    # flocks and checks the strongest feature of every photo against the Lowe rule, or takes a suggestion of a leader in range
LEADER = "leader"          # hovers at its estimate and publishes suggestions: distinctive codebook features for its neighbors to check
FOLLOWER = "follower"      # flies to the suggestion it took and checks whether its photo shows it
RELAY = "relay"            # hovers because it is the only link between parts of the swarm and no suggestion keeps it in range of all of them

def take_photo(image, center):
    """Take a degraded photo centered at a map position and detect its features.

    The view is kept inside the image. The photo has the random differences between the satellite map and a drone camera
    (image_augmentation.degrade_drone_photo).

    Args:
        image (numpy.ndarray): Grayscale terrain image.
        center (numpy.ndarray): Requested view center (x, y) in map pixels.

    Returns:
        dict: 'view_center' (map position of the view center), 'pixel_xy' (keypoint positions in the photo), 'map_xy' (true map positions of the
            keypoints, known only to the simulation), 'responses' and 'descriptors' (RootSIFT). The keypoint arrays are empty if no feature was
            detected.
    """
    x0 = min(max(round(center[0] - VIEW_WIDTH / 2), 0), image.shape[1] - VIEW_WIDTH)
    y0 = min(max(round(center[1] - VIEW_HEIGHT / 2), 0), image.shape[0] - VIEW_HEIGHT)
    photo, photo_to_map = degrade_drone_photo(image, x0, y0, (VIEW_WIDTH, VIEW_HEIGHT))
    keypoints, descriptors = constants.SIFT_EXTRACTOR.detectAndCompute(photo, None)
    view_center = np.array([x0 + VIEW_WIDTH / 2, y0 + VIEW_HEIGHT / 2])

    if descriptors is None or len(keypoints) == 0:
        return {
            "view_center": view_center,
            "pixel_xy": np.zeros((0, 2)),
            "map_xy": np.zeros((0, 2)),
            "responses": np.zeros(0),
            "descriptors": np.zeros((0, 128), dtype = np.float32),
        }

    pixel_xy = np.array([keypoint.pt for keypoint in keypoints], dtype = np.float64)
    # OpenCV keypoints have pixel centers at integer positions, the homography at integer + 0.5.
    map_xy = cv2.perspectiveTransform((pixel_xy + 0.5)[None], photo_to_map)[0] - 0.5
    return {
        "view_center": view_center,
        "pixel_xy": pixel_xy,
        "map_xy": map_xy,
        "responses": np.array([keypoint.response for keypoint in keypoints], dtype = np.float64),
        "descriptors": utils.root_sift(descriptors),
    }

class SearchAgent:
    """Agent of the initial localization. Its role is SEARCHING, LEADER, FOLLOWER or RELAY (see initial_localization.py)."""

    def __init__(self, agent_id, position, heading):
        """Initialize the agent where it is dropped.

        Args:
            agent_id (int): Index of the agent.
            position (numpy.ndarray): True drop position (x, y) in map pixels (simulation only).
            heading (numpy.ndarray): Initial unit heading vector.
        """
        self.agent_id = agent_id
        self.position = np.array(position, dtype = np.float64)
        self.heading = np.array(heading, dtype = np.float64)
        self.speed = constants.AGENT_SPEED
        # True positions after every step (simulation only, for the visualization).
        self.track = [self.position.copy()]
        self.role = SEARCHING
        # The agent's own position estimate and the map position of its feature (simulation only, for the visualization).
        self.estimate = None
        self.feature_xy = None
        # A leader is confirmed when enough of its followers found their suggestions; a follower that found its suggestion leads confirmed.
        # is_unconfirmed marks a leader accepted without confirmation (a swarm of one agent, or at the time limit).
        self.is_confirmed = False
        self.is_unconfirmed = False
        # The id of the leader whose own fix the agent's estimate descends from: itself for a leader by its own fix, its leader's origin for a follower
        # that found its suggestion, the source's origin for a derived estimate. A pending leader compares its fix only with confirmed neighbors of
        # another origin, whose estimates are independent of it.
        self.origin = None
        # A leader's own fix (codebook feature and Lowe ratio; None for a leader that was a follower), and the fixes it rejected.
        self.fix_index = None
        self.lowe_ratio = None
        self.rejected_fixes = set()
        # A leader's published suggestions (codebook features), the ones it published before, and the results of its followers.
        self.suggestions = []
        self.used_suggestions = set()
        self.confirmations = 0
        self.failures = 0
        # A follower's leader, the suggestion it took, when it took it and its remaining photos at the suggestion.
        self.leader = None
        self.target = None
        self.target_xy = None
        self.target_time = None
        self.photos_left = 0
        # When a relay started to hover as a relay (None for other roles).
        self.relay_since = None
        # A confirmed leader's value in the average consensus (initial_localization.run_consensus); is_derived is True if its estimate comes from a
        # neighbor's at the time limit instead of its own feature.
        self.consensus_value = None
        self.is_derived = False
        self.stop_time = None

    @property
    def is_moving(self):
        """Searching agents and followers that have not reached their suggestion move; the others (leaders, relays, checking followers) hover."""
        return self.role == SEARCHING or (self.role == FOLLOWER and self.photos_left == 0)

    def predicted_position(self):
        """Where the agent will hover, as its neighbors know it: a follower at its suggestion (its position plus its remaining way, which it
        reports), every other agent where it is now."""
        if self.role == FOLLOWER:
            return self.position + (self.target_xy - self.believed_position())
        return self.position.copy()

    def capture(self, image):
        """Take a photo at the current position and return its strongest feature (highest SIFT response), or None if no feature was detected."""
        photo = take_photo(image, self.position)
        if len(photo["responses"]) == 0:
            return None
        strongest = int(np.argmax(photo["responses"]))
        return {
            "descriptor": photo["descriptors"][strongest],
            "map_xy": photo["map_xy"][strongest],
            # Where the feature is in the photo, taken as map pixels from the photo center.
            "offset": photo["pixel_xy"][strongest] - VIEW_CENTER,
        }

    def become_leader(self, feature, codebook_index, terrain_map, lowe_ratio, time):
        """Stop at a fix: the agent's position estimate is the map position of the matched codebook feature minus the feature's pixel offset. The
        leader is not confirmed yet."""
        self.role = LEADER
        self.estimate = terrain_map.keypoints_xy[codebook_index] - feature["offset"]
        self.feature_xy = feature["map_xy"]
        self.fix_index = codebook_index
        self.origin = self.agent_id
        self.lowe_ratio = lowe_ratio
        self.stop_time = time

    def follow(self, leader, target, terrain_map, time):
        """Take a suggestion of a leader in range: fly to the codebook feature and check it."""
        self.role = FOLLOWER
        self.leader = leader
        self.target = target
        self.target_xy = terrain_map.keypoints_xy[target]
        self.target_time = time
        self.photos_left = 0

    def believed_position(self):
        """A follower's position in the frame of its leader: the leader's estimate plus their relative position (measured directly)."""
        return self.leader.estimate + (self.position - self.leader.position)

    def check_target(self, terrain_map):
        """Take a photo and look for the suggestion: a photo feature within constants.MATCHING_RADIUS of the suggestion's expected place in the photo
        whose nearest codebook descriptor is the suggestion. If it is found, the agent's position estimate is the suggestion's map position minus the
        feature's pixel offset.

        Returns:
            bool: True if the suggestion was found.
        """
        self.photos_left -= 1
        photo = take_photo(terrain_map.image, self.position)
        if len(photo["responses"]) == 0:
            return False
        expected_pixel = VIEW_CENTER + self.target_xy - self.believed_position()
        near = np.flatnonzero(np.linalg.norm(photo["pixel_xy"] - expected_pixel, axis = 1) <= constants.MATCHING_RADIUS)
        if len(near) == 0:
            return False
        _, nearest = terrain_map.match_descriptors(photo["descriptors"][near])
        found = near[nearest == self.target]
        if len(found) == 0:
            return False
        closest = found[np.argmin(np.linalg.norm(photo["pixel_xy"][found] - expected_pixel, axis = 1))]
        self.estimate = self.target_xy - (photo["pixel_xy"][closest] - VIEW_CENTER)
        self.feature_xy = photo["map_xy"][closest]
        return True

    def become_relay(self, time):
        """Hover as a relay: the agent is the only link between parts of the swarm and no suggestion keeps it in range of all of them."""
        if self.role != RELAY:
            self.role = RELAY
            self.relay_since = time

    def lead_provisional(self, time, origin):
        """A follower that found its suggestion while its root (the leader whose own fix its estimate descends from) is still pending: it leads its own
        neighbors (publishes suggestions), but its estimate joins the consensus only when the root is confirmed, and is dropped if the root is
        demoted (initial_localization.confirm_chain, demote_chain)."""
        self.origin = origin
        self.relay_since = None
        self.role = LEADER
        self.is_confirmed = False
        self.leader = None
        self.target = None
        self.target_xy = None
        self.photos_left = 0
        self.stop_time = time

    def lead_confirmed(self, time, origin):
        """A follower that found its suggestion (or an agent that derived its estimate from a neighbor) leads its own neighbors as a confirmed leader
        and joins the consensus. origin: see SearchAgent.origin."""
        self.origin = origin
        self.relay_since = None
        self.role = LEADER
        self.is_confirmed = True
        self.consensus_value = self.estimate.copy()
        self.leader = None
        self.target = None
        self.target_xy = None
        self.photos_left = 0
        self.stop_time = time

    def release(self, reject_fix = True):
        """Search again: a demoted leader, or a follower whose suggestion was not found or not reached, or whose leader was demoted. A demoted leader
        remembers its fix and does not accept it again (reject_fix False: a pending leader that nobody can check gives its fix up without rejecting
        it)."""
        if self.role == LEADER and self.fix_index is not None and reject_fix:
            self.rejected_fixes.add(self.fix_index)
        self.role = SEARCHING
        self.origin = None
        self.estimate = None
        self.feature_xy = None
        self.fix_index = None
        self.lowe_ratio = None
        self.suggestions = []
        self.used_suggestions = set()
        self.confirmations = 0
        self.failures = 0
        self.leader = None
        self.target = None
        self.target_xy = None
        self.target_time = None
        self.photos_left = 0
        self.relay_since = None
        self.stop_time = None
