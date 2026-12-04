import sys
import numpy as np
import cv2

SIFT_EXTRACTOR = cv2.SIFT_create()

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

# Lab demo mode: running a script with --lab_demo replaces the terrains with the small lab image and the agent's view with LAB_DEMO_AGENT_SIZE. It is
# read from the command line here, because the view size is used by many modules at import time.
LAB_DEMO_MODE = "--lab_demo" in sys.argv[1:]
LAB_DEMO_AGENT_SIZE = np.array([50, 50])

TERRAIN_IMAGE_NAMES = {"lab_demo": "lab_demo_bw.png"} if LAB_DEMO_MODE else {
    "city": "city_bw.png",
    "desert": "desert_bw.png",
    "mountains": "mountains_bw.png",
    "rural": "rural_bw.png",
}
TERRAIN_NAMES = tuple(TERRAIN_IMAGE_NAMES.keys())

# Height 100 m, 82 deg diagonal FOV, 4:3 aspect ratio.
AGENT_SIZE = LAB_DEMO_AGENT_SIZE if LAB_DEMO_MODE else np.array([79, 63])
# Lab demo: the image (1357 x 1085 px) covers 4.2 x 3.4 m, 0.0031 m per pixel. Every length below given in meters is stated for the terrain
# scale (2 m per pixel) and multiplied by LENGTH_SCALE, so in lab demo mode it covers the same number of pixels as on the terrains (the communication range
# is 250 px, the agent speed AGENT_SPEED is in pixels per second anyway).
LAB_DEMO_METERS_PER_PIXEL = 0.0031
TERRAIN_METERS_PER_PIXEL = 2.0
METERS_PER_PIXEL = LAB_DEMO_METERS_PER_PIXEL if LAB_DEMO_MODE else TERRAIN_METERS_PER_PIXEL
LENGTH_SCALE = METERS_PER_PIXEL / TERRAIN_METERS_PER_PIXEL

# Online stage: initial localization at A (initial_localization.py). The agents are dropped as a random group around the drop point: uniformly inside a
# disc of DROP_RADIUS_METERS (for NUMBER_OF_AGENTS_ON_PATH agents; the radius grows with the square root of the swarm size, so that the density stays
# the same), no two closer than MIN_AGENT_DISTANCE_METERS and with a connected communication graph, each with a random heading. The searching agents
# flock without a goal (alignment, cohesion and separation, flocking.py; the velocity noise of the flight, no wind), one step of CAPTURE_PERIOD seconds
# per photo, until one of them becomes a leader (stop rule below). A leader publishes NUMBER_OF_SUGGESTIONS suggestions: the most distinctive unused
# codebook features (feature_distinctiveness.py) within its communication range minus TARGET_ARRIVAL_METERS and the error of two fixes
# (initial_localization.TARGET_RADIUS_PIXELS), so that a follower checking a suggestion is still the leader's neighbor. A searching agent with leaders
# in range takes the closest suggestion, flies there (steering directly towards it by its position relative to the leader) and, once it is within
# TARGET_ARRIVAL_METERS, hovers and takes up to CONFIRMATION_PHOTOS photos to find it; a suggestion not reached within FOLLOW_TIME_LIMIT_SECONDS is
# given up without counting as a failure. A follower that finds its suggestion leads its own neighbors, provisionally while the root of its chain (the
# leader whose own fix its estimate descends from) is pending. Every found or failed check in a chain counts for its root: LEADER_CONFIRMATIONS found
# checks confirm the root with its chain (all other agents, if the swarm is smaller), as many failed ones demote them; a chain with a confirmed
# neighbor of another chain is decided at once by comparing their estimates with their relative position (within twice MATCHING_RADIUS). The confirmed
# leaders average their estimates every CONSENSUS_PERIOD seconds until all neighbors' values are within CONSENSUS_TOLERANCE_METERS for
# CONSENSUS_DONE_CYCLES consecutive iterations. At MAX_SEARCH_TIME the agents without an own estimate take one from a neighbor.
DROP_RADIUS_METERS = 450.0 * LENGTH_SCALE
# Pixels per simulation second (17 m/s), seconds between photos, and the time limit of the search.
AGENT_SPEED = 8.5
CAPTURE_PERIOD = 0.5
MAX_SEARCH_TIME = 400.0
NUMBER_OF_SUGGESTIONS = 8
LEADER_CONFIRMATIONS = 2
CONFIRMATION_PHOTOS = 3
TARGET_ARRIVAL_METERS = 30.0 * LENGTH_SCALE
FOLLOW_TIME_LIMIT_SECONDS = 120.0
CONSENSUS_PERIOD = 0.1
CONSENSUS_TOLERANCE_METERS = 1.0 * LENGTH_SCALE
CONSENSUS_DONE_CYCLES = 3
# Connectivity rule (initial_localization.keeps_connectivity): an agent that is the only link between parts of its two-hop neighborhood claims only a
# suggestion that lies within the communication range minus CONNECTIVITY_MARGIN_METERS of an agent of every part (the margin covers the arrival
# distance of the agent and of the followers it counts on).
CONNECTIVITY_MARGIN_METERS = 60.0 * LENGTH_SCALE
# A relay (an agent that holds a link and may not take any suggestion) that has waited this long takes its estimate from a confirmed neighbor (its
# estimate plus their relative position) and stays where it is.
RELAY_WAIT_SECONDS = 20.0
# A follower on its way to its suggestion switches to a suggestion of a leader in range that is closer by at least this distance
# (initial_localization.claim_suggestions); the old leader gets its suggestion back.
FOLLOWER_SWITCH_GAIN_METERS = 100.0 * LENGTH_SCALE
# Termination: the agents flood whether they are done; agents that never hear that all are done (parts that cannot reach each other) end
# TERMINATION_TIMEOUT_SECONDS after MAX_SEARCH_TIME.
TERMINATION_TIMEOUT_SECONDS = 30.0
# Evaluation only: an estimate farther than this from the true position is wrong (also the minimum error of an injected wrong fix, see
# initial_localization.run_search).
WRONG_FIX_METERS = 100.0 * LENGTH_SCALE

# Online stage: stop rule of the search. In every photo a searching agent takes its strongest feature (highest SIFT response) and becomes a leader if the
# Lowe ratio of its descriptor against the map descriptors (nearest / second nearest distance) is below LOWE_RATIO_THRESHOLD. The same threshold marks a
# reliable fix (fix check of the flight).
LOWE_RATIO_THRESHOLD = 0.7
# Lowe ratio below which an agent is informed in the flight (swarm_flight.fly). It is higher than LOWE_RATIO_THRESHOLD: about a third
# of these agents have a wrong descriptor match of their own, but the pattern vote of the informed agents with the candidates of MEMBERSHIP_FUZZIFIER and
# CANDIDATE_OVERLAP_THRESHOLD stays right and gives an estimate about twice as often as with 0.7 (docs/fcm_patterns.md, results). LOWE_RATIO_THRESHOLD
# stays for the stop rule of the search and the fix check, which use the agents' own matches.
# In the lab demo it is 1.0 (every agent with a feature is informed, the vote filters): the lab codebook is small and weakly distinctive, so few agents are
# below 0.9, and with 1.0 the flights arrive about twice as often at the same accurate estimates (60 flights, vote thresholds unchanged).
FLIGHT_LOWE_RATIO_THRESHOLD = 1.0 if LAB_DEMO_MODE else 0.9

# Online stage: pattern vote. Map features whose fuzzy overlap with an agent feature exceeds CANDIDATE_OVERLAP_THRESHOLD are its candidates (0.89
# with MEMBERSHIP_FUZZIFIER 1.5: about 170 candidates per feature; the threshold has to change with the fuzzifier, because softer memberships make every
# overlap larger). Votes
# of different agents agree if they lie within MATCHING_RADIUS pixels. An agent's position is its feature's map position minus the feature's pixel
# offset in its photo, which is wrong by a median of 2.4 px (90th percentile 4.9 px, maximum 9.6 px) because the scale, rotation and tilt of the photo
# are unknown, so the radius has to be wider than the error of two agents. The initial localization uses the same radius for a follower's check of its
# suggestion (around the suggestion's expected place in the photo) and twice the radius as the margin for the error of two fixes in the target radius of
# the suggestions.
CANDIDATE_OVERLAP_THRESHOLD = 0.89
MATCHING_RADIUS = 8.0

# Online stage: communication. Two agents communicate, and measure their relative position, if they are within COMMUNICATION_RANGE_METERS
# (swarm_placement.py). No two agents should be closer than MIN_AGENT_DISTANCE_METERS (separation, a safety distance; also the minimum distance at the
# drop and between the suggestions of the initial localization). It is much smaller than an agent's view (158 x 126 m), so views can overlap. In the lab demo it is 0.2 m (65 px, more than the 50 px view).
COMMUNICATION_RANGE_METERS = 500.0 * LENGTH_SCALE
MIN_AGENT_DISTANCE_METERS = 0.2 if LAB_DEMO_MODE else 15.0

# Default swarm size in the flight (the option --swarm_size of swarm_flight.py changes it) and the swarm size of the drop radius.
NUMBER_OF_AGENTS_ON_PATH = 9

# Online stage: flight from A to B (swarm_flight.py). At A the swarm localizes itself with the leaders, followers and consensus of
# initial_localization.py, starts the flight where the search left the agents (only the starting arrangement; the swarm may change its shape) and flies towards B. The flight is simulated in steps of FLIGHT_TIME_STEP seconds. The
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
# from neighbors closer than MIN_AGENT_DISTANCE_METERS (SEPARATION_GAIN, per second). There is no prescribed shape. An agent's speed is at most MAX_SPEED_FACTOR times AGENT_SPEED. The swarm stops when the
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
COHESION_DISTANCE_METERS = 350.0 * LENGTH_SCALE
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
FIX_JUMP_SPEED_METERS_PER_SECOND = 30.0 * LENGTH_SCALE
FIX_JUMP_MARGIN_METERS = 40.0 * LENGTH_SCALE
FIX_RECOVERY_FIXES = 3
# A and B keep PATH_MARGIN_METERS from the map border, at least the swarm's drop radius plus PATH_DROP_BORDER_PIXELS (swarm_flight.plan_path). The lab
# image is small, so its flights use smaller values.
PATH_MARGIN_METERS = 250.0 * METERS_PER_PIXEL if LAB_DEMO_MODE else 1500.0
PATH_DROP_BORDER_PIXELS = 50.0 if LAB_DEMO_MODE else 200.0
# A and B are drawn at random inside the map and must be at least MIN_PATH_DISTANCE_METERS apart (600 px in the lab demo).
MIN_PATH_DISTANCE_METERS = 600.0 * METERS_PER_PIXEL if LAB_DEMO_MODE else 5000.0
STOP_RADIUS_METERS = 75.0 * LENGTH_SCALE
# A flight counts as arrived if the swarm stopped and its true center is within this distance of B.
ARRIVAL_TOLERANCE_METERS = 100.0 * LENGTH_SCALE
# Every flight has its own constant wind: a uniformly random direction and a speed drawn uniformly from WIND_SPEED_RANGE_METERS_PER_SECOND (it must stay
# below the slowest approach speed, MIN_APPROACH_SPEED_FACTOR * AGENT_SPEED = 6 m/s, so that the swarm can still reach B against it).
WIND_SPEED_RANGE_METERS_PER_SECOND = (0.0, 3.0 * LENGTH_SCALE)
VELOCITY_NOISE_METERS_PER_SECOND = 1.0 * LENGTH_SCALE
# A flight that takes MAX_FLIGHT_TIME_FACTOR times the nominal duration of the path is stopped as failed.
MAX_FLIGHT_TIME_FACTOR = 3.0
FLIGHT_RESULTS_DIR = "results/fcm_patterns"

