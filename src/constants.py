import numpy as np
import cv2

SIFT_EXTRACTOR = cv2.SIFT_create()

NUMBER_OF_AGENTS = 25

ORIGINAL_IMAGES_DIR = "data/original_images"
CODEBOOKS_DIR = "codebooks"
FCM_CENTERS_PATH = f"{CODEBOOKS_DIR}/fcm_centers.npz"

# Number of fuzzy c-means clusters.
NUMBER_OF_CLUSTERS = 64
# Fuzzifier used to train the fuzzy c-means centers. Changing it requires retraining (prepare_image_dataset.py --train).
TRAINING_FUZZIFIER = 1.1
# Fuzzifier used to calculate memberships of map features and of features detected by agents. Changing it only requires recalculating the
# memberships (prepare_image_dataset.py --membership_m). It is softer than the training fuzzifier on purpose: soft
# memberships keep a feature's distances to all centers, so the overlap ranks the true map feature first far more often (72% against 29% with 1.1),
# and with the high CANDIDATE_OVERLAP_THRESHOLD the candidate sets are small and still contain the true feature (docs/fcm_patterns.md, results).
MEMBERSHIP_FUZZIFIER = 1.5

# Selection of map features for the codebook. The whole map is degraded NUMBER_OF_DEGRADED_COPIES times like an agent's photo, and every map
# feature gets a repeat count (in how many copies it is found again). A window of the agent's view size then slides over the map with a step of
# 1/WINDOW_STEPS of its size, and in every window the feature with the highest repeat count wins (ties broken by the highest SIFT response). The
# codebook keeps the features that win at least one window.
NUMBER_OF_DEGRADED_COPIES = 6
WINDOW_STEPS = 5

TERRAIN_IMAGE_NAMES = {
    "city": "city_bw.png",
    "desert": "desert_bw.png",
    "mountains": "mountains_bw.png",
    "rural": "rural_bw.png",
}
TERRAIN_NAMES = tuple(TERRAIN_IMAGE_NAMES.keys())

# Height 100 m, 82 deg diagonal FOV, 4:3 aspect ratio.
AGENT_SIZE = np.array([79, 63])
METERS_PER_PIXEL = 2.0

# Online stage: grid search movement of the main branch. The search area is a near-square grid of cells, one per agent, centered on the drop
# point. A cell is half a tile of the TILE_GRID_SIZE tile grid. Each agent sweeps its cell in lanes LANE_SPACING_FACTOR view sizes apart.
TILE_GRID_SIZE = (20, 20)
LANE_SPACING_FACTOR = 0.8
# Pixels per simulation second (17 m/s), seconds between photos, and the time limit of the search.
AGENT_SPEED = 8.5
CAPTURE_PERIOD = 0.5
MAX_SEARCH_TIME = 400.0

# Online stage: stop rule of the search. In every photo the agent takes its strongest feature (highest SIFT response) and stops if the Lowe ratio of its
# descriptor against the map descriptors (nearest / second nearest distance) is below LOWE_RATIO_THRESHOLD. The same threshold marks a reliable fix
# (fix check of the flight).
LOWE_RATIO_THRESHOLD = 0.7
# Lowe ratio below which an agent is informed in the flight (swarm_flight.fly). It is higher than LOWE_RATIO_THRESHOLD: about a third
# of these agents have a wrong descriptor match of their own, but the pattern vote of the informed agents with the candidates of MEMBERSHIP_FUZZIFIER and
# CANDIDATE_OVERLAP_THRESHOLD stays right and gives an estimate about twice as often as with 0.7 (docs/fcm_patterns.md, results). LOWE_RATIO_THRESHOLD
# stays for the stop rule of the search and the fix check, which use the agents' own matches.
FLIGHT_LOWE_RATIO_THRESHOLD = 0.9

# Online stage: pattern vote. Map features whose fuzzy overlap with an agent feature exceeds CANDIDATE_OVERLAP_THRESHOLD are its candidates (0.89
# with MEMBERSHIP_FUZZIFIER 1.5: about 170 candidates per feature; the threshold has to change with the fuzzifier, because softer memberships make every
# overlap larger). Votes
# of different agents agree if they lie within MATCHING_RADIUS pixels. An agent's position is its feature's map position minus the feature's pixel
# offset in its photo, which is wrong by a median of 2.4 px (90th percentile 4.9 px, maximum 9.6 px) because the scale, rotation and tilt of the photo
# are unknown, so the radius has to be wider than the error of two agents.
CANDIDATE_OVERLAP_THRESHOLD = 0.89
MATCHING_RADIUS = 8.0

# Online stage: communication, as on the main branch. Agents communicate only with the agents in the cells up to COMMUNICATION_RING_RANGE rings
# around their own search cell (1: the up to 8 surrounding cells). Each agent's neighborhood (itself and its neighbors) votes as a subgroup.
COMMUNICATION_RING_RANGE = 1

# Flight: two agents communicate if they are within COMMUNICATION_RANGE_METERS (swarm_placement.py), and no two agents should be closer than
# MIN_AGENT_DISTANCE_METERS, the diagonal of an agent's view, so that no two views overlap (separation).
COMMUNICATION_RANGE_METERS = 500.0
MIN_AGENT_DISTANCE_METERS = float(np.hypot(*AGENT_SIZE)) * METERS_PER_PIXEL

# Default swarm size in the flight (the option --swarm_size of swarm_flight.py changes it).
NUMBER_OF_AGENTS_ON_PATH = 9

# Online stage: flight from A to B (swarm_flight.py). At A the swarm localizes itself with the search and vote of swarm_simulation.py
# (Lowe stop rule), starts the flight where the search left the agents (only the starting arrangement; the swarm may change its shape) and flies towards B. The flight is simulated in steps of FLIGHT_TIME_STEP seconds. The
# agents make an observation every FLIGHT_PHOTO_PERIOD seconds (1 Hz; a longer period, e.g. 4 s, shows the steps between observations): every agent takes a photo, and every agent
# with a qualifying feature (lowest Lowe ratio below FLIGHT_LOWE_RATIO_THRESHOLD; all of them, without a limit) and, if its ratio is below LOWE_RATIO_THRESHOLD, a plausible fix (see FIX_JUMP_SPEED_METERS_PER_SECOND)
# is informed and matches its pattern. An agent whose processing (feature selection, and pattern matching if it is informed) is not finished at the
# next observation is busy and skips its photo (see FEATURE_SELECTION_SECONDS). An estimate needs at least
# MIN_INFORMED_AGENTS informed agents (4; a smaller swarm needs all its agents) and MIN_AGREEING_AGENTS agents that agree within MATCHING_RADIUS pixels (3; a smaller swarm needs all its agents). The swarm is steered like a flock: every
# agent has its own heading and aligns it with the mean heading of itself and its neighbors (agents within the communication range) in every step. Only
# the informed agents know where they are: in the step of its observation, each turns its heading towards the unit vector from the estimated
# center of its subpattern (the informed agents of the vote) to B with a weight that grows with the number of informed agents of the observation (see FULL_WEIGHT_PARTICIPANTS), and keeps the
# rest of the heading that it gets by aligning with its neighbors; the others follow their neighbors. An informed agent also wants a speed that slows down
# towards B, which enters its speed with the weight FLOCK_GOAL_WEIGHT. An agent whose neighbors' mean position is farther than
# COHESION_DISTANCE_METERS moves towards it (COHESION_GAIN, per second), so that the swarm stays within communication range, and an agent moves away
# from neighbors closer than MIN_AGENT_DISTANCE_METERS (SEPARATION_GAIN, per second), so that views do not overlap. There is no prescribed shape. An agent's speed is at most MAX_SPEED_FACTOR times AGENT_SPEED. The swarm stops when the
# latest estimate of its center is within STOP_RADIUS_METERS of B. The swarm flies at AGENT_SPEED, and the simulation disturbs the flight with a constant
# wind and a random velocity noise of every agent that the swarm does not know about.
FLIGHT_TIME_STEP = 1.0
FLIGHT_PHOTO_PERIOD = 1.0
# Modeled processing time of an agent in an observation of the flight. Every agent that takes a photo spends FEATURE_SELECTION_SECONDS on it (photo, SIFT and
# matching all its features against the codebook to select the most certain one); an informed agent of a pattern match also spends
# PATTERN_MATCHING_SECONDS (memberships, candidates and the vote). Both are the largest times measured on the development machine (Apple silicon, one
# thread; 2026-11-27): feature selection 3-10 ms per photo (city has the most features), pattern matching 4-9 ms for 4-9 informed agents.
# PROCESSING_SLOWDOWN scales them to the agent's onboard computer. An agent whose processing is not finished at the next observation is busy: it skips
# that photo (and every further one until it is finished). With the defaults processing takes about 20 ms, so no agent is ever busy. The estimate is
# used in the step of its observation (a processing delay of the result is not modeled), and communication time is ignored.
FEATURE_SELECTION_SECONDS = 0.010
PATTERN_MATCHING_SECONDS = 0.010
PROCESSING_SLOWDOWN = 1.0
MIN_INFORMED_AGENTS = 4
MIN_AGREEING_AGENTS = 3
FLOCK_GOAL_WEIGHT = 3.0
# The more agents have a qualifying feature in an observation (are informed), the more reliable the pattern match is. An informed agent turns its heading
# towards its goal with the weight w(n) = arctan(WEIGHT_STEEPNESS * (n - 1)) / arctan(WEIGHT_STEEPNESS * (FULL_WEIGHT_PARTICIPANTS - 1)), where n is the number
# of informed agents (at least MIN_INFORMED_AGENTS), and keeps the share 1 - w of the heading that it would get by aligning with its neighbors. The weight
# grows fastest for few agents, flattens for many, and is 1 (steering directly to the goal) when FULL_WEIGHT_PARTICIPANTS agents are informed.
FULL_WEIGHT_PARTICIPANTS = 9
WEIGHT_STEEPNESS = 2.0
COHESION_DISTANCE_METERS = 350.0
COHESION_GAIN = 0.2
SEPARATION_GAIN = 0.5
# An informed agent wants to fly at most at the distance of the estimated subpattern center from B divided by this time, so that the swarm slows down towards B and does not
# overshoot it between two estimates. The agents align their speeds like their headings.
APPROACH_TIME_SECONDS = 30.0
# ... but not slower than this share of AGENT_SPEED, which has to stay above the strongest wind (6 m/s against at most 3 m/s; AGENT_SPEED is 17 m/s).
MIN_APPROACH_SPEED_FACTOR = 0.35
MAX_SPEED_FACTOR = 1.3
# Plausibility of an agent's fix (its descriptor match minus the feature's pixel offset): it is compared with the agent's last accepted fix (its
# position from the initial localization before its first accepted fix). If the two lie farther apart than the agent can fly in the time between them
# (FIX_JUMP_SPEED_METERS_PER_SECOND, above the fastest ground speed: MAX_SPEED_FACTOR * AGENT_SPEED = 22 m/s plus wind) plus FIX_JUMP_MARGIN_METERS for the
# errors of the two fixes, the new fix is rejected and the agent is not informed in that observation. Comparing with the last accepted fix (not simply
# the previous one) keeps a wrong match that repeats in consecutive photos out. So that a wrong reference cannot block an agent, FIX_RECOVERY_FIXES
# consecutive rejected fixes that are plausible with respect to each other are accepted and become the new reference.
FIX_JUMP_SPEED_METERS_PER_SECOND = 30.0
FIX_JUMP_MARGIN_METERS = 40.0
FIX_RECOVERY_FIXES = 3
PATH_MARGIN_METERS = 1500.0
# A and B are drawn at random inside the map (keeping PATH_MARGIN_METERS from its border) and must be at least MIN_PATH_DISTANCE_METERS apart.
MIN_PATH_DISTANCE_METERS = 5000.0
STOP_RADIUS_METERS = 75.0
# A flight counts as arrived if the swarm stopped and its true center is within this distance of B.
ARRIVAL_TOLERANCE_METERS = 100.0
# Every flight has its own constant wind: a uniformly random direction and a speed drawn uniformly from WIND_SPEED_RANGE_METERS_PER_SECOND (it must stay
# below the slowest approach speed, MIN_APPROACH_SPEED_FACTOR * AGENT_SPEED = 6 m/s, so that the swarm can still reach B against it).
WIND_SPEED_RANGE_METERS_PER_SECOND = (0.0, 3.0)
VELOCITY_NOISE_METERS_PER_SECOND = 1.0
# A flight that takes MAX_FLIGHT_TIME_FACTOR times the nominal duration of the path is stopped as failed.
MAX_FLIGHT_TIME_FACTOR = 3.0
FLIGHT_RESULTS_DIR = "results/fcm_patterns"

# Evaluation: an agent's position estimate is correct if it lies within this many meters of its true position.
CORRECT_POSITION_TOLERANCE = 10.0
FCM_RESULTS_DIR = "results/fcm_patterns"
