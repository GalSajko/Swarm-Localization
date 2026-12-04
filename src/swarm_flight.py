"""Simulate the flight of a swarm from A to B, guided only by its observations. The swarm starts where its initial localization left the agents and has no fixed shape during the flight. Run from the project's root directory.

Each trial:
1. A random straight path from A to B is planned.
2. At A the swarm localizes itself (initial_localization.py): the agents are dropped as a random group and search by flocking without a goal; an
   agent with a distinctive feature becomes a leader and suggests distinctive map features within its range, its neighbors check them, an agent that
   finds its suggestion leads its own neighbors, and the confirmed leaders average their position estimates into the estimate of the swarm center. The swarm flies towards B from where the agents hover at the end.
3. During the flight the agents make an observation every FLIGHT_PHOTO_PERIOD seconds (1 Hz by default): every agent takes a photo and selects its most certain feature (lowest
   Lowe ratio against the codebook). Every agent whose ratio is below FLIGHT_LOWE_RATIO_THRESHOLD (no limit on their number) is informed, if its fix (its own descriptor match minus the feature's
   pixel offset) lies within the distance it can have flown since its previous fix (see constants.FIX_JUMP_SPEED_METERS_PER_SECOND); only reliable fixes
   (ratio below LOWE_RATIO_THRESHOLD) are checked. The informed agents match their pattern with the fuzzy vote of
   pattern_voting.py, using their positions relative to each other (measured directly). Their position follows from the map position of the feature
   and its pixel offset in the photo. An agent whose modeled processing time (feature selection, plus pattern matching if informed; see
   constants.FEATURE_SELECTION_SECONDS) reaches past the next observation is busy and skips that photo; with the default times nobody is busy.
4. The swarm is steered like a flock, using only these observations. Every agent keeps its own heading and aligns it with the mean heading of itself
   and its neighbors. The informed agents (the subpattern of the vote), which know where they are, estimate the center of their subpattern only (not of
   the whole swarm) and turn their heading towards B from it; the others follow their neighbors, so the subpattern's decision spreads through the
   flock. The search positions are only the starting arrangement: cohesion keeps the agents within communication range and separation keeps them at a safety distance,
   but the swarm may take any shape. The swarm stops when the center of the subpattern of the latest accepted vote is estimated within
   STOP_RADIUS_METERS of B; the flight has arrived if the true center of these agents is then within ARRIVAL_TOLERANCE_METERS of B.

A, B and the wind (direction and speed) are random for every flight and follow from the flight's seed. The flight is disturbed by this constant wind and a velocity noise that the swarm does not know about. Results go to
'results/fcm_patterns/<experiment_name>/flight_summary.csv' (one row per trial) and optionally 'flight_steps.csv' (one row per step).
"""

import os

# The trials run in parallel processes, so every process uses one thread for matrix products. This must be set before numpy is imported.
for _thread_variable in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_thread_variable, "1")

import argparse
import multiprocessing
import time

import cv2
import numpy as np

import constants
import flocking
import initial_localization
import pattern_voting
import swarm_placement
import utils
from map_matching import TerrainMap
from search_agent import take_photo, VIEW_HEIGHT, VIEW_WIDTH, SEARCHING, LEADER, FOLLOWER

FLIGHT_SUMMARY_HEADER = [
    "experiment_name", "trial_index", "terrain", "seed", "observations", "swarm_size", "path_length_m",
    "initial_localization_ok", "initial_error_m", "initial_localization_time_s", "initial_leaders", "initial_demoted_leaders",
    "initial_unconfirmed", "initial_wrong_leaders", "initial_wrong_removed", "initial_false_checks", "initial_missed_checks", "initial_wrong_estimates",
    "arrived", "flight_time_s", "nominal_flight_time_s", "final_error_to_b_m", "max_cross_track_error_m", "mean_cross_track_error_m",
    "steps", "observation_steps", "steps_with_estimate", "estimate_error_median_m", "estimate_error_p90_m", "wrong_estimates_over_100m", "mean_informed_agents",
    "longest_time_without_estimate_s", "median_position_estimate_error_m", "min_agent_distance_m", "median_swarm_radius_m", "max_swarm_radius_m", "disconnected_steps",
    "rejected_fixes", "wind_speed_m_s", "wind_direction_deg", "final_swarm_center_error_to_b_m",
]
FLIGHT_STEP_HEADER = [
    "experiment_name", "trial_index", "terrain", "step", "time_s", "true_x", "true_y", "estimated_x", "estimated_y", "position_estimate_error_m",
    "new_estimate_error_m", "informed_agents", "has_estimate",
]

#region PATH
def draw_wind(random_generator):
    """The constant wind of a flight (map pixels per second): uniformly random direction and speed from constants.WIND_SPEED_RANGE_METERS_PER_SECOND."""
    angle = random_generator.uniform(0.0, 2.0 * np.pi)
    speed = random_generator.uniform(*constants.WIND_SPEED_RANGE_METERS_PER_SECOND)
    return speed / constants.METERS_PER_PIXEL * np.array([np.cos(angle), np.sin(angle)])

def plan_path(map_shape, random_generator, swarm_size = None):
    """Random start A and finish B inside the map, at least constants.MIN_PATH_DISTANCE_METERS apart.

    A and B are drawn uniformly (independently) from the map area that keeps constants.PATH_MARGIN_METERS from the map border (more for a swarm whose
    drop disc around A is larger than that). A pair that is closer than the minimum distance is drawn again.

    Returns:
        numpy.ndarray: A and B (2, 2) in map pixels.
    """
    map_height, map_width = map_shape
    number_of_agents = constants.NUMBER_OF_AGENTS_ON_PATH if swarm_size is None else swarm_size
    margin = max(constants.PATH_MARGIN_METERS / constants.METERS_PER_PIXEL, swarm_placement.calculate_drop_radius(number_of_agents) + constants.PATH_DROP_BORDER_PIXELS)
    minimum_distance = constants.MIN_PATH_DISTANCE_METERS / constants.METERS_PER_PIXEL
    low, high = np.array([margin, margin]), np.array([map_width - margin, map_height - margin])
    while True:
        start = random_generator.uniform(low, high)
        end = random_generator.uniform(low, high)
        if np.linalg.norm(end - start) >= minimum_distance:
            return np.array([start, end])

#endregion

#region FLIGHT
def capture_feature(terrain_map, position, threshold = None):
    """Take a photo and select its most certain feature (lowest Lowe ratio against the codebook).

    Args:
        threshold (float, optional): The feature qualifies if its Lowe ratio is below the threshold. Defaults to constants.LOWE_RATIO_THRESHOLD.

    Returns:
        dict or None: 'score' (the Lowe ratio), 'passes' (the feature qualifies), 'descriptor', 'offset' (pixel offset of the feature from the photo
            center, taken as map pixels) and 'fix' (the agent's own position estimate: the map position of the feature's nearest codebook descriptor
            minus the offset), or None if the photo has no feature.
    """
    photo = take_photo(terrain_map.image, position)
    if len(photo["responses"]) == 0:
        return None
    lowe_ratios, nearest = terrain_map.match_descriptors(photo["descriptors"])
    best = int(np.argmin(lowe_ratios))
    score = float(lowe_ratios[best])
    nearest_index = int(nearest[best])
    passes = score < (constants.LOWE_RATIO_THRESHOLD if threshold is None else threshold)
    offset = photo["pixel_xy"][best] - np.array([VIEW_WIDTH / 2, VIEW_HEIGHT / 2])
    return {"score": score, "passes": passes, "descriptor": photo["descriptors"][best], "offset": offset,
            "fix": terrain_map.keypoints_xy[nearest_index] - offset}

def is_plausible_fix(fix, previous_fix, elapsed_seconds):
    """Whether a fix lies within the distance the agent can fly since its previous fix (see constants.FIX_JUMP_SPEED_METERS_PER_SECOND).

    Args:
        fix (numpy.ndarray): The new fix in map pixels.
        previous_fix (numpy.ndarray or None): The agent's previous fix in map pixels (None: nothing to compare with, the fix is plausible).
        elapsed_seconds (float): Time since the previous fix.
    """
    if previous_fix is None:
        return True
    allowed = (constants.FIX_JUMP_SPEED_METERS_PER_SECOND * elapsed_seconds + constants.FIX_JUMP_MARGIN_METERS) / constants.METERS_PER_PIXEL
    return bool(np.linalg.norm(np.asarray(fix) - np.asarray(previous_fix)) <= allowed)

class FixChecker:
    """One agent's check of its fixes against the distance it can fly (see constants.FIX_JUMP_SPEED_METERS_PER_SECOND)."""

    def __init__(self, initial_position, initial_time = 0.0):
        """Start with the agent's position from the initial localization as its reference (None: an agent without an estimate accepts its first
        qualifying fix)."""
        self.reference = None if initial_position is None else np.array(initial_position, dtype = np.float64)
        self.reference_time = initial_time
        self.chain, self.chain_time, self.chain_length = None, None, 0

    def check(self, fix, time):
        """Whether to accept a qualifying fix made at the given time (seconds); updates the reference and the chain of rejected fixes."""
        if is_plausible_fix(fix, self.reference, time - self.reference_time):
            accepted = True
        else:
            # Consecutive rejected fixes that agree with each other: after FIX_RECOVERY_FIXES of them the reference itself is taken to be wrong.
            consistent = self.chain is not None and is_plausible_fix(fix, self.chain, time - self.chain_time)
            self.chain_length = self.chain_length + 1 if consistent else 1
            self.chain, self.chain_time = np.array(fix, dtype = np.float64), time
            accepted = self.chain_length >= constants.FIX_RECOVERY_FIXES
        if accepted:
            self.reference, self.reference_time = np.array(fix, dtype = np.float64), time
            self.chain, self.chain_time, self.chain_length = None, None, 0
        return accepted

def estimate_reference_position(terrain_map, informed, positions):
    """Match the pattern of the informed agents and return the estimated position of the reference agent (the most certain informed agent).

    Args:
        informed (list[tuple[int, dict]]): Agent index and selected feature of every informed agent.
        positions (numpy.ndarray): Agent positions (N, 2). Only differences between agents are used (relative positions measured directly between
            the agents; exact in the simulation).

    Returns:
        tuple[numpy.ndarray or None, int]: Estimated position of the reference agent in map pixels (None if the vote has no answer) and the number
            of agreeing agents.
    """
    reference_id = informed[0][0]
    # The agent's position is its feature's position minus the feature's offset, so the feature votes with the agent's relative position plus the offset.
    relative_positions = np.array([positions[agent_id] - positions[reference_id] + feature["offset"] for agent_id, feature in informed])
    memberships = np.stack([terrain_map.calculate_memberships(feature["descriptor"]) for _, feature in informed])
    candidates = [terrain_map.find_candidates(agent_memberships) for agent_memberships in memberships]
    result = pattern_voting.vote(relative_positions, memberships, terrain_map, candidates = candidates)
    if result["reference_position"] is None:
        return None, 0
    return result["reference_position"], len(result["agreeing_agents"])

def calculate_goal_weight(number_of_informed):
    """Weight of the goal direction in the heading of an informed agent, from the number of informed agents of the observation.

    The more agents have a qualifying feature, the more reliable the pattern match. The weight is arctan(k (n - 1)) / arctan(k (N - 1)) with the
    steepness k = constants.WEIGHT_STEEPNESS and N = constants.FULL_WEIGHT_PARTICIPANTS: it grows the most for few agents, flattens for many, and is 1
    when N agents are informed.
    """
    steepness = constants.WEIGHT_STEEPNESS
    full = max(constants.FULL_WEIGHT_PARTICIPANTS - 1, 1)
    return float(min(1.0, np.arctan(steepness * max(number_of_informed - 1, 0)) / np.arctan(steepness * full)))

def calculate_swarm_structure(positions):
    """Largest distance (meters) of an agent from the swarm center, smallest distance (meters) between two agents (nan for one agent), and whether the
    communication graph is connected."""
    radius = float(np.linalg.norm(positions - positions.mean(axis = 0), axis = 1).max() * constants.METERS_PER_PIXEL)
    if len(positions) < 2:
        return radius, float("nan"), True
    distances = np.linalg.norm(positions[:, None] - positions[None], axis = 2) + np.diag(np.full(len(positions), np.inf))
    return radius, float(distances.min() * constants.METERS_PER_PIXEL), bool(swarm_placement.is_connected(swarm_placement.calculate_adjacency(positions)))

def fly(terrain_map, path, start_positions, start_estimates, center_estimates, random_generator, use_observations = True, lowe_threshold = None):
    """Fly the swarm from A to B like a flock. A generator that yields the state of the swarm after every step.

    A swarm of one agent localizes itself exactly like a larger swarm (memberships, candidates, pattern vote) with itself as the only participant, so
    its estimate is its highest-overlap candidate; it steers directly (weight 1) towards B, because it has no neighbors to align with.

    Args:
        path (numpy.ndarray): A and B (2, 2) in map pixels.
        start_positions (numpy.ndarray): True agent positions at the start (N, 2), where the initial localization left them (simulation only).
        start_estimates (list): Every agent's own position estimate from the initial localization (None for an agent without one); the reference of
            its fix check.
        center_estimates (list): Every agent's consensus value from the initial localization, its estimate of the center of the agents with an
            estimate (None for an agent without one); each agent heads from it towards B, an agent without one in the mean direction of the others.
        random_generator (numpy.random.Generator): Random generator of the wind and the velocity noise.
        use_observations (bool, optional): False flies without any observation during the flight, as a reference: no agent is informed, so all
            agents keep their initial heading towards B, and the swarm stops after the nominal duration of the path. Defaults to True.
        lowe_threshold (float, optional): Lowe ratio below which an agent is informed. Defaults to constants.FLIGHT_LOWE_RATIO_THRESHOLD.

    Yields:
        dict: 'step', 'time', 'true_center' (mean agent position), 'estimated_center' (the latest estimate: of the center of the agents with an estimate after the initial
            localization, then of the center of the subpattern of the latest accepted vote), 'estimate_members' (the agents of that estimate),
            'estimate_true_center' (their true mean position now, simulation only), 'positions' and
            'headings' (true agent positions during the step and unit heading vectors), 'informed' (indices of the informed agents of this step; empty
            between observations), 'last_informed' (those of the last observation), 'observation' (True in the steps with an observation),
            'new_estimate_error' (meters, None if no estimate was made in this step), 'has_estimate', 'seconds_since_estimate',
            'rejected' (agents of this step whose qualifying fix was implausible), 'rejected_fixes' (their number so far in the flight),
            'seconds_to_next_observation' and 'finished'.
    """
    positions = np.array(start_positions, dtype = np.float64)
    number_of_agents = len(positions)
    lowe_threshold = constants.FLIGHT_LOWE_RATIO_THRESHOLD if lowe_threshold is None else lowe_threshold
    minimum_informed = min(constants.MIN_INFORMED_AGENTS, number_of_agents)
    minimum_agreeing = min(constants.MIN_AGREEING_AGENTS, number_of_agents)
    step_duration = constants.FLIGHT_TIME_STEP
    steps_per_observation = max(1, int(round(constants.FLIGHT_PHOTO_PERIOD / step_duration)))
    speed = constants.AGENT_SPEED
    end = path[1]
    wind = draw_wind(random_generator)
    velocity_noise = constants.VELOCITY_NOISE_METERS_PER_SECOND / constants.METERS_PER_PIXEL
    nominal_duration = float(np.linalg.norm(end - path[0])) / speed
    max_steps = int(np.ceil(constants.MAX_FLIGHT_TIME_FACTOR * nominal_duration / step_duration)) + 60
    stop_radius = constants.STOP_RADIUS_METERS / constants.METERS_PER_PIXEL

    has_estimate = [center is not None for center in center_estimates]
    # The latest estimate (stop rule and evaluation): at the start the center of the agents with an estimate, the mean of their consensus values.
    estimated_center = np.mean([center for center in center_estimates if center is not None], axis = 0)
    directions = [None if center is None else (end - center) / max(float(np.linalg.norm(end - center)), 1e-9) for center in center_estimates]
    mean_direction = np.mean([direction for direction in directions if direction is not None], axis = 0)
    mean_direction /= max(float(np.linalg.norm(mean_direction)), 1e-9)
    headings = np.array([mean_direction if direction is None else direction for direction in directions])
    speeds = np.full(number_of_agents, speed)
    # Time at which every agent finishes its processing (feature selection and pattern matching); it is busy at an observation before that time.
    busy_until = np.zeros(number_of_agents)
    last_informed = []
    # Agents whose center the latest estimate is: the agents with an estimate after the initial localization, then the subpattern of the latest vote.
    estimate_members = [agent_id for agent_id in range(number_of_agents) if has_estimate[agent_id]]
    steps_since_estimate = 0
    # Every agent's fix checker: its last accepted fix and its time (before its first accepted fix, its own estimate from the initial localization),
    # and the chain of its latest consecutive rejected fixes that agree with each other.
    fix_checkers = [FixChecker(estimate) for estimate in start_estimates]
    rejected_fixes = 0

    for step in range(max_steps):
        # Observation (every FLIGHT_PHOTO_PERIOD seconds): every agent that is not busy takes a photo and selects a feature; the best ones are informed.
        is_observation = use_observations and step % steps_per_observation == 0
        informed, goals, goal_distances, goal_speeds, goal_weights, new_estimate_error = [], {}, {}, {}, {}, None
        rejected = []
        if is_observation:
            certain = []
            now = step * step_duration
            for agent_id in range(number_of_agents):
                if now < busy_until[agent_id] - 1e-9:
                    continue  # still processing an earlier observation: no photo
                busy_until[agent_id] = now + constants.FEATURE_SELECTION_SECONDS * constants.PROCESSING_SLOWDOWN
                feature = capture_feature(terrain_map, positions[agent_id], lowe_threshold)
                if feature is None or not feature["passes"]:
                    continue
                # A reliable fix (Lowe ratio below LOWE_RATIO_THRESHOLD, right in 98-100%) that jumped farther from the agent's last accepted fix than
                # the agent can fly is rejected. Fixes of agents between LOWE_RATIO_THRESHOLD and the flight's threshold are wrong in about a third of the
                # cases, so they are neither checked nor used as a reference: these agents are informed, and the vote has to outvote their wrong features.
                reliable = feature["score"] < constants.LOWE_RATIO_THRESHOLD
                if not reliable or fix_checkers[agent_id].check(feature["fix"], now):
                    certain.append((feature["score"], agent_id, feature))
                else:
                    rejected.append(agent_id)
            rejected_fixes += len(rejected)
            certain.sort(key = lambda item: item[0])
            informed = [(agent_id, feature) for _, agent_id, feature in certain]  # All agents with a qualifying feature, the most certain first.
            if len(informed) >= minimum_informed:
                for agent_id, _ in informed:  # the informed agents match their pattern after selecting their features (a single agent alone)
                    busy_until[agent_id] += constants.PATTERN_MATCHING_SECONDS * constants.PROCESSING_SLOWDOWN
                reference_position, agreeing = estimate_reference_position(terrain_map, informed, positions)
                if reference_position is not None and agreeing >= minimum_agreeing:
                    # The subpattern (the informed agents) estimates only its own center: the reference position plus the mean offset of the informed
                    # agents from the reference (relative positions within the subpattern, measured directly). The other agents are not part of it.
                    reference_id = informed[0][0]
                    member_ids = [agent_id for agent_id, _ in informed]
                    subpattern_center = positions[member_ids].mean(axis = 0)  # true center, simulation only
                    estimated_center = reference_position + (subpattern_center - positions[reference_id])
                    estimate_members = member_ids
                    new_estimate_error = float(np.linalg.norm(estimated_center - subpattern_center) * constants.METERS_PER_PIXEL)
                    # The informed agents steer towards B: the goal direction is from the estimated center of their subpattern to B, the same for all of
                    # them, and the others follow them by alignment. The more agents participate in the observation, the more reliable the match, and
                    # the more strongly the informed agents turn.
                    goal_weight = calculate_goal_weight(len(informed)) if number_of_agents > 1 else 1.0
                    to_goal = end - estimated_center
                    goal_distance = float(np.linalg.norm(to_goal))
                    for agent_id, _ in informed:
                        goal_weights[agent_id] = goal_weight
                        goal_distances[agent_id] = goal_distance
                        goals[agent_id] = to_goal / max(goal_distance, 1e-9)
                        goal_speeds[agent_id] = min(speed, max(goal_distance / constants.APPROACH_TIME_SECONDS, constants.MIN_APPROACH_SPEED_FACTOR * speed))
        steps_since_estimate = 0 if new_estimate_error is not None else steps_since_estimate + 1
        if is_observation:
            last_informed = [agent_id for agent_id, _ in informed]

        if use_observations:
            finished = bool(np.linalg.norm(end - estimated_center) < stop_radius)
        else:
            finished = (step + 1) * step_duration >= nominal_duration
        yield {
            "step": step, "time": (step + 1) * step_duration, "true_center": positions.mean(axis = 0), "estimated_center": estimated_center.copy(),
            "estimate_members": list(estimate_members), "estimate_true_center": positions[estimate_members].mean(axis = 0), "positions": positions.copy(), "headings": headings.copy(), "informed": [agent_id for agent_id, _ in informed],
            "new_estimate_error": new_estimate_error, "has_estimate": new_estimate_error is not None,
            "seconds_since_estimate": steps_since_estimate * step_duration, "finished": finished,
            "observation": is_observation, "last_informed": list(last_informed), "rejected": rejected, "rejected_fixes": rejected_fixes,
            "seconds_to_next_observation": (steps_per_observation - step % steps_per_observation) * step_duration,
            "wind": wind.copy(),  # simulation only (the swarm does not know it), for the display
        }
        if finished:
            return

        adjacency = swarm_placement.calculate_adjacency(positions)
        positions, headings, speeds = flocking.flock(positions, headings, speeds, goals, goal_speeds, goal_weights, adjacency, random_generator, wind, velocity_noise, step_duration)

def calculate_cross_track_error(point, start, end):
    """Distance of a point from the segment start-end."""
    segment = end - start
    fraction = np.clip(np.dot(point - start, segment) / np.dot(segment, segment), 0.0, 1.0)
    return float(np.linalg.norm(point - (start + fraction * segment)))

def calculate_longest_gap(has_estimate, step_duration):
    """Longest time (s) without a new estimate, counting from the start of the flight."""
    longest = current = 0
    for flag in has_estimate:
        current = 0 if flag else current + 1
        longest = max(longest, current)
    return longest * step_duration
#endregion

#region TRIALS
def run_flight_trial(terrain_map, seed, use_observations = True, record_steps = False, lowe_threshold = None, swarm_size = None, initial_options = None):
    """Run one trial.

    Args:
        initial_options (dict, optional): Degradation of the single-agent fixes of the initial localization and the reference without checks
            ('leader_lowe_threshold', 'wrong_fix_rate', 'confirm', 'false_check_rate', 'missed_check_rate'; initial_localization.run_search).

    Returns:
        tuple[list, list[list]]: Trial summary row (without experiment name, trial index and terrain) and step rows (without experiment name, trial
            index and terrain; empty unless record_steps is True).
    """
    random_generator = np.random.default_rng(seed)
    np.random.seed(seed)
    swarm_size = constants.NUMBER_OF_AGENTS_ON_PATH if swarm_size is None else swarm_size
    path = plan_path(terrain_map.map_shape, random_generator, swarm_size)
    start, end = path
    path_length = float(np.linalg.norm(end - start))

    initial = initial_localization.localize_at_start(terrain_map, start, random_generator, swarm_size, **(initial_options or {}))
    initial_ok = initial["estimated_center"] is not None
    initial_error = float(np.linalg.norm(initial["estimated_center"] - initial["true_center"]) * constants.METERS_PER_PIXEL) if initial_ok else np.nan
    row_start = [seed, use_observations, swarm_size, path_length * constants.METERS_PER_PIXEL, initial_ok, initial_error,
                 initial["duration"], initial["leaders"], initial["demoted"], initial["unconfirmed"], initial["wrong_leaders"], initial["wrong_removed"],
                 initial["false_checks"], initial["missed_checks"], initial["wrong_estimates"]]
    if not initial_ok:
        return row_start + [False] + [np.nan] * 22, []

    states = list(fly(terrain_map, path, initial["positions"], initial["estimates"], initial["center_estimates"], random_generator, use_observations,
                      lowe_threshold))
    final = states[-1]
    # The swarm estimates the center of the subpattern of its latest vote and stops on it, so arrival is judged by the true center of those agents. The
    # distance of the whole swarm's center from B is reported as well.
    estimate_true_center = lambda state: state["estimate_true_center"]
    final_error = float(np.linalg.norm(estimate_true_center(final) - end) * constants.METERS_PER_PIXEL)
    final_swarm_error = float(np.linalg.norm(final["true_center"] - end) * constants.METERS_PER_PIXEL)
    arrived = final["finished"] and final_error < constants.ARRIVAL_TOLERANCE_METERS
    cross_track = [calculate_cross_track_error(state["true_center"], start, end) * constants.METERS_PER_PIXEL for state in states]
    estimate_errors = np.array([state["new_estimate_error"] for state in states if state["has_estimate"]])
    position_errors = [np.linalg.norm(state["estimated_center"] - estimate_true_center(state)) * constants.METERS_PER_PIXEL for state in states]
    structure = [calculate_swarm_structure(state["positions"]) for state in states]
    radii = np.array([item[0] for item in structure])
    closest = np.array([item[1] for item in structure])
    summary = row_start + [
        arrived, final["time"], path_length / constants.AGENT_SPEED, final_error, max(cross_track), float(np.mean(cross_track)),
        len(states), sum(state["observation"] for state in states), len(estimate_errors),
        float(np.median(estimate_errors)) if len(estimate_errors) else np.nan,
        float(np.percentile(estimate_errors, 90)) if len(estimate_errors) else np.nan,
        int(np.sum(estimate_errors > 100.0)), float(np.mean([len(state["informed"]) for state in states if state["observation"]])) if use_observations else float("nan"),
        calculate_longest_gap([state["has_estimate"] for state in states], constants.FLIGHT_TIME_STEP), float(np.median(position_errors)),
        float(np.nanmin(closest)) if np.isfinite(closest).any() else float("nan"), float(np.median(radii)), float(radii.max()),
        int(sum(not item[2] for item in structure)), final["rejected_fixes"],
        float(np.linalg.norm(final["wind"]) * constants.METERS_PER_PIXEL), float(np.degrees(np.arctan2(final["wind"][1], final["wind"][0])) % 360.0),
        final_swarm_error,
    ]
    step_rows = []
    if record_steps:
        step_rows = [
            [state["step"], state["time"], *state["true_center"], *state["estimated_center"],
             np.linalg.norm(state["estimated_center"] - estimate_true_center(state)) * constants.METERS_PER_PIXEL, state["new_estimate_error"],
             " ".join(map(str, state["informed"])), state["has_estimate"]]
            for state in states
        ]
    return summary, step_rows

# Map and settings of the experiment running in the worker processes. They are set before the workers are forked, so that the workers share the memory
# of the map with the main process instead of copying it.
_shared_experiment = {}

def _run_shared_trial(trial_index):
    experiment = _shared_experiment
    return run_flight_trial(experiment["terrain_map"], experiment["seed"] + trial_index, experiment["use_observations"], experiment["record_steps"],
                            experiment["lowe_threshold"], experiment["swarm_size"], experiment["initial_options"])

def run_flight_experiment(experiment_name, terrains, trials, seed, workers = 1, use_observations = True, record_steps = False,
                          lowe_threshold = None, swarm_size = None, initial_options = None):
    """Run all trials of an experiment and append the results to its csv files (initial_options: see run_flight_trial)."""
    output_dir = os.path.join(constants.FLIGHT_RESULTS_DIR, experiment_name)
    summary_path = os.path.join(output_dir, "flight_summary.csv")
    steps_path = os.path.join(output_dir, "flight_steps.csv")
    workers = max(1, min(workers, trials))

    for terrain_name in terrains:
        terrain_map = TerrainMap(terrain_name)
        start_time = time.time()
        _shared_experiment.update(terrain_map = terrain_map, seed = seed, use_observations = use_observations, record_steps = record_steps,
                                  lowe_threshold = lowe_threshold, swarm_size = swarm_size, initial_options = initial_options)
        if workers > 1:
            pool = multiprocessing.get_context("fork").Pool(workers, initializer = lambda: cv2.setNumThreads(1))
            trial_results = pool.imap(_run_shared_trial, range(trials))
        else:
            pool = None
            trial_results = map(_run_shared_trial, range(trials))
        summaries = []
        try:
            for trial_index, (summary, step_rows) in enumerate(trial_results):
                summaries.append(summary)
                utils.write_results_to_csv(summary_path, [experiment_name, trial_index, terrain_name] + summary, FLIGHT_SUMMARY_HEADER)
                for step_row in step_rows:
                    utils.write_results_to_csv(steps_path, [experiment_name, trial_index, terrain_name] + step_row, FLIGHT_STEP_HEADER)
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
        _shared_experiment.clear()

        column = {name: index - 3 for index, name in enumerate(FLIGHT_SUMMARY_HEADER)}
        arrived = np.array([row[column["arrived"]] for row in summaries], dtype = bool)
        final_error = np.array([row[column["final_error_to_b_m"]] for row in summaries], dtype = np.float64)
        cross_track = np.array([row[column["max_cross_track_error_m"]] for row in summaries], dtype = np.float64)
        print(
            f"{terrain_name}: {trials} flights in {time.time() - start_time:.0f} s. Arrived at B in {100 * arrived.mean():.0f}%, error at B median "
            f"{np.nanmedian(final_error):.0f} m (max {np.nanmax(final_error):.0f} m), largest distance from the path median {np.nanmedian(cross_track):.0f} m "
            f"(max {np.nanmax(cross_track):.0f} m).",
            flush = True,
        )
#endregion

#region VISUALIZATION
class FlightView:
    """Live view of a flight on the map, drawn with OpenCV."""

    MAX_WIDTH = 1500
    ESTIMATE_COLOR = (0, 165, 255)
    # A cross is drawn bold in the first NEW_STEPS steps after its estimate, and then thin and fading until it disappears after FADE_STEPS steps.
    NEW_STEPS = 3
    NEW_MARKER_SIZE = 54
    OLD_MARKER_SIZE = 10
    FADE_STEPS = 90

    # Every agent has its own color (agent_color); its role in the initial localization is the letter after its id: searching, pending leader,
    # confirmed leader, follower, estimate derived at the time limit.
    ROLE_LETTERS = {"searching": "S", "pending": "P", "provisional": "V", "confirmed": "L", "follower": "F", "relay": "R", "derived": "D"}
    TRUE_COLOR = (0, 255, 0)
    CONSENSUS_COLOR = (255, 0, 255)

    # The view of the initial localization is zoomed in on the area the search covered (with this margin in map pixels) and fits into
    # MAX_WIDTH x MAX_START_HEIGHT.
    START_MARGIN = 150.0
    MAX_START_HEIGHT = 900

    def __init__(self, terrain_map, path, search_points, is_start = False):
        """Prepare the map crop: around the path and the search area for the flight, or zoomed in on the search area for the initial localization (the whole image in lab demo mode).

        Args:
            terrain_map (map_matching.TerrainMap): Terrain of the flight.
            path (numpy.ndarray): A and B (2, 2) in map pixels.
            search_points (numpy.ndarray): All positions of the agents during the initial localization (M, 2), which the view must contain.
            is_start (bool, optional): View of the initial localization (draw_search, draw_start_result) instead of the flight (draw). Defaults to False.
        """
        height, width = terrain_map.map_shape
        search_points = np.asarray(search_points, dtype = np.float64)
        search_low, search_high = search_points.min(axis = 0), search_points.max(axis = 0)
        if constants.LAB_DEMO_MODE:
            # The lab image is small: both views show all of it, without zooming in.
            low, high = np.zeros(2), np.array([width, height], dtype = np.float64)
            self.scale = min(1.0, self.MAX_WIDTH / width, self.MAX_START_HEIGHT / height)
        elif is_start:
            low = np.maximum(search_low - self.START_MARGIN, 0.0)
            high = np.minimum(search_high + self.START_MARGIN, [width, height])
            self.scale = min(self.MAX_WIDTH / (high[0] - low[0]), self.MAX_START_HEIGHT / (high[1] - low[1]))
        else:
            margin = 700.0
            low = np.maximum(np.minimum(path.min(axis = 0) - margin, search_low), 0.0)
            high = np.minimum(np.maximum(path.max(axis = 0) + margin, search_high), [width, height])
            self.scale = min(1.0, self.MAX_WIDTH / (high[0] - low[0]))
        self.origin = low
        crop = terrain_map.image[int(low[1]) : int(high[1]), int(low[0]) : int(high[0])]
        interpolation = cv2.INTER_AREA if self.scale < 1.0 else cv2.INTER_LINEAR
        self.background = cv2.cvtColor(cv2.resize(crop, None, fx = self.scale, fy = self.scale, interpolation = interpolation), cv2.COLOR_GRAY2BGR)
        self.path = path
        self.terrain_map = terrain_map
        self.true_track = []
        # Every new estimate is drawn as a cross, wrong or not, and fades away with time. Estimates are not connected, because a new estimate replaces
        # the previous one and can land anywhere on the map. Pairs of (estimate, step of the estimate).
        self.estimates = []

    def draw_range(self, image, center, color):
        """Draw the communication range around an agent as a thin circle in the agent's color, half transparent."""
        layer = image.copy()
        radius = int(round(constants.COMMUNICATION_RANGE_METERS / constants.METERS_PER_PIXEL * self.scale))
        cv2.circle(layer, center, radius, color, 1, cv2.LINE_AA)
        cv2.addWeighted(layer, 0.5, image, 0.5, 0.0, dst = image)

    @staticmethod
    def agent_color(agent_id, number_of_agents):
        """The agent's own color (BGR): hues spread evenly over the color circle, the same in the initial localization and the flight."""
        hue = int(round(180.0 * agent_id / max(1, number_of_agents))) % 180
        return tuple(int(value) for value in cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])

    def draw_label(self, image, center, text, color):
        """Write a short label next to an agent, in its color with a dark outline."""
        position = (center[0] + 7, center[1] - 7)
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    def to_view(self, point):
        return tuple(int(round(value)) for value in (np.asarray(point) - self.origin) * self.scale)

    def draw_path(self, image):
        """Draw the line from A to B and both points."""
        cv2.line(image, self.to_view(self.path[0]), self.to_view(self.path[1]), (255, 255, 255), 1, cv2.LINE_AA)
        for point, label in ((self.path[0], "A"), (self.path[1], "B")):
            cv2.circle(image, self.to_view(point), 7, (255, 255, 255), 2)
            cv2.putText(image, label, (self.to_view(point)[0] + 9, self.to_view(point)[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    @staticmethod
    def snapshot_search(agents, terrain_map):
        """State of every agent after a step of the initial localization, for drawing it later (draw_search_agents)."""
        def place(leader, codebook_xy):
            # Where a suggestion of a leader lies: its map position moved by the leader's error (true position minus estimate).
            return codebook_xy + leader.position - leader.estimate
        snapshot = []
        for agent in agents:
            if agent.is_derived:
                kind = "derived"
            elif agent.role == LEADER:
                kind = "confirmed" if agent.is_confirmed else "pending" if agent.fix_index is not None else "provisional"
            else:
                kind = agent.role
            snapshot.append({
                "track_length": len(agent.track), "kind": kind, "position": agent.position.copy(),
                "target_place": place(agent.leader, agent.target_xy) if agent.role == FOLLOWER else None,
                "leader_id": agent.leader.agent_id if agent.role == FOLLOWER else None,
                "suggestion_places": [] if agent.role != LEADER or agent.is_derived else [
                    place(agent, terrain_map.keypoints_xy[suggestion]) for suggestion in agent.suggestions],
                "feature_xy": None if agent.feature_xy is None else agent.feature_xy.copy(),
                "consensus_value": None if agent.consensus_value is None else agent.consensus_value.copy(),
            })
        return snapshot

    def draw_search_agents(self, image, agents, snapshot):
        """Draw every agent as in the snapshot, in its own color: its track so far, its view (bold for a confirmed leader), its id and role letter
        (ROLE_LETTERS), the feature of its estimate (diamond), a leader's open suggestions (small circles) and a follower's line to the place of its
        suggestion (circle in the color of the suggesting leader)."""
        half_view = (np.array([VIEW_WIDTH, VIEW_HEIGHT]) * self.scale / 2).astype(int)
        colors = [self.agent_color(agent_id, len(agents)) for agent_id in range(len(agents))]
        for agent_id, (agent, state) in enumerate(zip(agents, snapshot)):
            color = colors[agent_id]
            track = agent.track[: state["track_length"]]
            if len(track) > 1:
                cv2.polylines(image, [np.array([self.to_view(point) for point in track], dtype = np.int32)], False, color, 1, cv2.LINE_AA)
            center = self.to_view(state["position"])
            cv2.rectangle(image, (center[0] - half_view[0], center[1] - half_view[1]), (center[0] + half_view[0], center[1] + half_view[1]), color,
                          2 if state["kind"] == "confirmed" else 1)
            cv2.circle(image, center, 4, color, -1)
            self.draw_range(image, center, color)
            self.draw_label(image, center, f"{agent_id} {self.ROLE_LETTERS[state['kind']]}", color)
            for suggestion in state["suggestion_places"]:
                cv2.circle(image, self.to_view(suggestion), 5, color, 2, cv2.LINE_AA)
            if state["target_place"] is not None:
                cv2.line(image, center, self.to_view(state["target_place"]), color, 1, cv2.LINE_AA)
                cv2.circle(image, self.to_view(state["target_place"]), 7, colors[state["leader_id"]], 2, cv2.LINE_AA)
            if state["feature_xy"] is not None and state["kind"] != "derived":
                cv2.drawMarker(image, self.to_view(state["feature_xy"]), color, cv2.MARKER_DIAMOND, 10, 2)
            if state["consensus_value"] is not None:
                cv2.drawMarker(image, self.to_view(state["consensus_value"]), self.CONSENSUS_COLOR, cv2.MARKER_TILTED_CROSS, 8, 1)

    def draw_text(self, image, lines):
        for index, line in enumerate(lines):
            cv2.putText(image, line, (12, 24 + 22 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(image, line, (12, 24 + 22 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    def draw_search(self, agents, snapshot, terrain_name, step):
        """Draw one step of the initial localization (its snapshot, see snapshot_search) and return the image."""
        image = self.background.copy()
        self.draw_path(image)
        self.draw_search_agents(image, agents, snapshot)
        counts = {kind: sum(state["kind"] == kind for state in snapshot) for kind in ("searching", "pending", "provisional", "follower", "confirmed", "relay")}
        self.draw_text(image, [
            f"{terrain_name}   initial localization at A   t = {step * constants.CAPTURE_PERIOD:.1f} s",
            f"searching: {counts['searching']}  leaders: {counts['pending']} pending, {counts['provisional']} provisional, {counts['confirmed']} confirmed"
            f"  followers: {counts['follower']}"
            f"  relays: {counts['relay']}",
            "own color per agent; label: id and role (S searching, P pending leader, V provisional,",
            "L confirmed leader with bold view, F follower, R relay, D derived)",
            "small circles: open suggestions in the leader's color",
            "line: follower -> its suggestion, diamond: feature of the estimate",
            "magenta x: consensus values, thin circles: communication range",
        ])
        return image

    def draw_start_result(self, initial, terrain_name):
        """Draw the result of the initial localization (the agents, their consensus values and the estimated swarm center) and return the image."""
        image = self.background.copy()
        self.draw_path(image)
        self.draw_search_agents(image, initial["search_agents"], self.snapshot_search(initial["search_agents"], self.terrain_map))
        if initial["true_center"] is not None:
            cv2.circle(image, self.to_view(initial["true_center"]), 9, self.TRUE_COLOR, 2, cv2.LINE_AA)
        if initial["estimated_center"] is None:
            summary = "no agent has an estimate: the swarm could not localize itself"
        else:
            cv2.drawMarker(image, self.to_view(initial["estimated_center"]), self.ESTIMATE_COLOR, cv2.MARKER_CROSS, self.NEW_MARKER_SIZE, 3)
            error = np.linalg.norm(initial["estimated_center"] - initial["true_center"]) * constants.METERS_PER_PIXEL
            summary = (f"swarm center error {error:.1f} m after {initial['duration']:.1f} s"
                       + ("; UNCONFIRMED" if initial["unconfirmed"] else "") + ("; time limit reached" if initial["timed_out"] else ""))
        self.draw_text(image, [
            f"{terrain_name}   initial localization at A: result",
            summary,
            f"{initial['leaders']} leaders by their own fix, {initial['demoted']} demoted",
            f"wrong fixes (> {constants.WRONG_FIX_METERS:.0f} m, simulation only): {initial['wrong_leaders']} made, {initial['wrong_removed']} removed, "
            f"{initial['wrong_estimates']} agents end wrong",
            f"injected check faults: {initial['false_checks']} false, {initial['missed_checks']} missed",
            "bold orange: estimated swarm center (consensus)",
            "green circle: true center",
            "any key starts the flight, q quits",
        ])
        return image

    def draw_estimates(self, image, step):
        """Draw the crosses of the estimates: bold when new, then thin and fading. Returns the image with the crosses blended in."""
        self.estimates = [(point, created) for point, created in self.estimates if step - created < self.FADE_STEPS]
        layer = np.zeros(image.shape[:2], dtype = np.uint8)
        for point, created in self.estimates:  # Oldest first, so that new crosses are drawn over old ones.
            marker = self.to_view(point)
            if 0 <= marker[0] < image.shape[1] and 0 <= marker[1] < image.shape[0]:
                age = step - created
                is_new = age < self.NEW_STEPS
                cv2.drawMarker(layer, marker, int(round(255 * (1.0 - age / self.FADE_STEPS))), cv2.MARKER_CROSS, self.NEW_MARKER_SIZE if is_new else self.OLD_MARKER_SIZE, 3 if is_new else 1)
        if not layer.any():
            return image
        weight = layer.astype(np.float32)[..., None] / 255.0
        return (image * (1.0 - weight) + np.array(self.ESTIMATE_COLOR, dtype = np.float32) * weight).astype(np.uint8)

    def draw(self, state, terrain_name, initial_error, show_formation = True):
        """Draw the current state on a copy of the map crop and return the image."""
        image = self.background.copy()
        self.true_track.append(state["true_center"])
        if state["has_estimate"]:
            self.estimates.append((state["estimated_center"], state["step"]))
        self.draw_path(image)
        if len(self.true_track) > 1:
            cv2.polylines(image, [np.array([self.to_view(point) for point in self.true_track], dtype = np.int32)], False, (0, 255, 0), 2, cv2.LINE_AA)
        image = self.draw_estimates(image, state["step"])
        if show_formation:
            half_view = (np.array([VIEW_WIDTH, VIEW_HEIGHT]) * self.scale / 2).astype(int)
            for agent_id, position in enumerate(state["positions"]):
                center = self.to_view(position)
                color = self.agent_color(agent_id, len(state["positions"]))
                is_informed = agent_id in state["last_informed"]
                cv2.rectangle(image, (center[0] - half_view[0], center[1] - half_view[1]), (center[0] + half_view[0], center[1] + half_view[1]),
                              color, 2 if is_informed else 1)
                cv2.circle(image, center, 4, color, -1)
                self.draw_range(image, center, color)
                cv2.arrowedLine(image, center, self.to_view(position + state["headings"][agent_id] * 100.0), color, 2 if is_informed else 1, tipLength = 0.3)
        error = np.linalg.norm(state["estimated_center"] - state["estimate_true_center"]) * constants.METERS_PER_PIXEL
        latest = self.to_view(state["estimated_center"])
        is_outside = not (0 <= latest[0] < image.shape[1] and 0 <= latest[1] < image.shape[0])
        lines = [
            f"{terrain_name}   t = {state['time']:.0f} s   {'OBSERVATION' if state['observation'] else 'next observation in ' + format(state['seconds_to_next_observation'], '.0f') + ' s'}   "
            f"last estimate {state['seconds_since_estimate']:.0f} s ago   informed agents of the last observation: {state['last_informed']}",
            f"position estimate error: {error:.0f} m" + (" (the estimate is outside the view)" if is_outside else "") + f"   initial localization error: {initial_error:.1f} m",
            "green: true track of the swarm center, orange crosses: estimates of the center of each vote's subpattern (new ones bold, older ones fade)",
            "every agent in its own color, bold view and arrow: informed in the last observation, arrows: headings, thin circles: communication range",
        ]
        self.draw_text(image, lines)
        if "wind" in state:
            self.draw_wind(image, state["wind"])
        return image

    def draw_wind(self, image, wind):
        """Draw the wind direction as an arrow in a dial in the bottom right corner, with its speed (the wind blows the way the arrow points)."""
        radius = 42
        center = (image.shape[1] - radius - 18, image.shape[0] - radius - 34)
        cv2.circle(image, center, radius, (40, 40, 40), -1, cv2.LINE_AA)
        cv2.circle(image, center, radius, (255, 255, 255), 1, cv2.LINE_AA)
        speed = float(np.linalg.norm(wind))
        if speed > 1e-9:
            direction = wind / speed
            tail = (int(round(center[0] - direction[0] * radius * 0.75)), int(round(center[1] - direction[1] * radius * 0.75)))
            head = (int(round(center[0] + direction[0] * radius * 0.75)), int(round(center[1] + direction[1] * radius * 0.75)))
            cv2.arrowedLine(image, tail, head, (255, 255, 255), 3, cv2.LINE_AA, tipLength = 0.35)
        label = f"wind {speed * constants.METERS_PER_PIXEL:.1f} m/s"
        (width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        position = (min(center[0] - width // 2, image.shape[1] - width - 8), center[1] + radius + 22)
        cv2.putText(image, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

def visualize_flight(terrain_name, seed, speedup, use_observations, save_image = None, lowe_threshold = None, swarm_size = None, initial_options = None):
    """Show one flight live in an OpenCV window and optionally save the last frame.

    The window first shows the initial localization at A: a replay of its steps (q skips it, space pauses), then its result (any key starts the flight,
    q quits). Then the flight (q quits, space pauses). The initial localization is recorded first and then replayed, because the view has to contain
    the whole area the agents cover.
    """
    terrain_map = TerrainMap(terrain_name)
    random_generator = np.random.default_rng(seed)
    np.random.seed(seed)
    path = plan_path(terrain_map.map_shape, random_generator, swarm_size)
    print(f"{terrain_name}, seed {seed}: A {np.round(path[0] * constants.METERS_PER_PIXEL)} m, B {np.round(path[1] * constants.METERS_PER_PIXEL)} m. "
          "Localizing at A...", flush = True)
    snapshots = []
    initial = initial_localization.localize_at_start(terrain_map, path[0], random_generator, swarm_size,
                                                     lambda agents: snapshots.append(FlightView.snapshot_search(agents, terrain_map)),
                                                     **(initial_options or {}))
    agents = initial["search_agents"]
    search_points = np.concatenate([np.array(agent.track) for agent in agents] + [initial["positions"]])
    start_view = FlightView(terrain_map, path, search_points, is_start = True)
    view = FlightView(terrain_map, path, search_points)
    window = f"swarm flight - {terrain_name}"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    search_delay = max(1, int(1000 * constants.CAPTURE_PERIOD / speedup))
    for step, snapshot in enumerate(snapshots, start = 1):
        cv2.imshow(window, start_view.draw_search(agents, snapshot, terrain_name, step))
        key = cv2.waitKey(search_delay) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            while cv2.waitKey(50) & 0xFF != ord(" "):
                pass

    cv2.imshow(window, start_view.draw_start_result(initial, terrain_name))
    if initial["estimated_center"] is None:
        print("The swarm could not localize itself at the start. Press any key in the window to close it.", flush = True)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return
    initial_error = np.linalg.norm(initial["estimated_center"] - initial["true_center"]) * constants.METERS_PER_PIXEL
    print(f"Initial localization error {initial_error:.1f} m after {initial['duration']:.0f} s. Press any key in the window to start the flight.",
          flush = True)
    if cv2.waitKey(0) & 0xFF == ord("q"):
        cv2.destroyAllWindows()
        return
    delay = max(1, int(1000 * constants.FLIGHT_TIME_STEP / speedup))
    image, state = None, None
    for state in fly(terrain_map, path, initial["positions"], initial["estimates"], initial["center_estimates"], random_generator, use_observations,
                     lowe_threshold):
        image = view.draw(state, terrain_name, initial_error)
        cv2.imshow(window, image)
        key = cv2.waitKey(delay) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            while cv2.waitKey(50) & 0xFF != ord(" "):
                pass
    if image is not None and save_image:
        cv2.imwrite(save_image, image)
    if image is not None:
        end_error = np.linalg.norm(state["estimate_true_center"] - path[1]) * constants.METERS_PER_PIXEL
        swarm_error = np.linalg.norm(state["true_center"] - path[1]) * constants.METERS_PER_PIXEL
        print(f"Flight finished after {state['time']:.0f} s: the agents of the last estimate are {end_error:.0f} m from B, the swarm center {swarm_error:.0f} m. "
              "Press any key in the window to close it.", flush = True)
        cv2.waitKey(0)
    cv2.destroyAllWindows()
#endregion

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Simulate the flight of a swarm from A to B, guided by its observations. Run from the project's root directory.")
    parser.add_argument("--experiment_name", default = "flight", help = f"Results go to {constants.FLIGHT_RESULTS_DIR}/<experiment_name>/ (default 'flight').")
    parser.add_argument("--terrains", nargs = "+", choices = constants.TERRAIN_NAMES, default = list(constants.TERRAIN_NAMES), help = "Terrains to simulate (default all).")
    parser.add_argument("--lab_demo", action = "store_true", help = "Lab demo: simulate the lab image (the only terrain) with a 50 x 50 px agent view instead of the terrains. Needs the lab codebook from prepare_image_dataset.py --lab_demo.")
    sensing = parser.add_mutually_exclusive_group()
    sensing.add_argument("--assume_position", action = "store_true", help = "Run the algorithm that assumes that agents know the relative position (distance and direction) of their neighbors. This is the current algorithm and the default.")
    sensing.add_argument("--assume_distance", action = "store_true", help = "Run the algorithm that assumes that agents know only their distances to their neighbors. Not implemented yet.")
    parser.add_argument("--trials", type = int, default = 20, help = "Flights per terrain (default 20).")
    parser.add_argument("--seed", type = int, default = 0, help = "Seed of the first flight; flight i uses seed + i (default 0).")
    parser.add_argument("--workers", type = int, default = 1, help = "Worker processes that run flights in parallel (default 1). The results do not depend on it.")
    parser.add_argument("--swarm_size", type = int, default = constants.NUMBER_OF_AGENTS_ON_PATH, help = f"Number of agents (default {constants.NUMBER_OF_AGENTS_ON_PATH}). Any size of 1 or more: the agents are dropped as a random group around A (the drop disc grows with the square root of the size), search by flocking, start the flight where the search left them and may take any shape during the flight, and a swarm of 1 localizes itself exactly like a larger swarm (memberships, candidates, pattern vote) with itself as the only participant.")
    parser.add_argument("--flight_lowe_threshold", type = float, default = constants.FLIGHT_LOWE_RATIO_THRESHOLD, help = f"Flight to B: Lowe ratio below which an agent is informed (default {constants.FLIGHT_LOWE_RATIO_THRESHOLD}).")
    parser.add_argument("--initial_lowe_threshold", type = float, default = constants.LOWE_RATIO_THRESHOLD, help = f"Initial localization: Lowe ratio below which a searching agent becomes a leader (default {constants.LOWE_RATIO_THRESHOLD}); higher values make the single-agent fixes less reliable.")
    parser.add_argument("--wrong_fix_rate", type = float, default = 0.0, help = "Initial localization: probability that a new leader's fix is replaced by a wrong one, at least 100 m off (default 0).")
    parser.add_argument("--false_check_rate", type = float, default = 0.0, help = "Initial localization: probability that a follower's check reports its suggestion found where its photo does not show it (default 0).")
    parser.add_argument("--missed_check_rate", type = float, default = 0.0, help = "Initial localization: probability that a follower's check reports its suggestion not found, whatever its photos show (default 0).")
    parser.add_argument("--no_confirmation", action = "store_true", help = "Initial localization reference: every agent searches until its own fix and uses it without checks by its neighbors.")
    parser.add_argument("--no_observations", action = "store_true", help = "Reference: no observation during the flight; the swarm keeps its initial heading towards B for the nominal duration.")
    parser.add_argument("--log_steps", action = "store_true", help = "Also write flight_steps.csv, one row per step.")
    parser.add_argument("--visualize", action = "store_true", help = "Show one flight live in a window (the first terrain and the seed), starting with the initial localization at A, instead of running an experiment.")
    parser.add_argument("--speedup", type = float, default = 5.0, help = "Playback speed of --visualize relative to real time (default 5: 0.2 s per step of 1 s).")
    parser.add_argument("--save_image", default = None, help = "With --visualize: save the last frame to this png file.")
    arguments = parser.parse_args()
    if arguments.assume_distance:
        parser.error("--assume_distance is not implemented yet.")
    if arguments.swarm_size < 1:
        parser.error("--swarm_size must be at least 1.")
    for name in ("wrong_fix_rate", "false_check_rate", "missed_check_rate"):
        if not 0.0 <= getattr(arguments, name) <= 1.0:
            parser.error(f"--{name} must be between 0 and 1.")
    if arguments.false_check_rate + arguments.missed_check_rate > 1.0:
        parser.error("--false_check_rate and --missed_check_rate must not add up to more than 1.")
    initial_options = {"leader_lowe_threshold": arguments.initial_lowe_threshold, "wrong_fix_rate": arguments.wrong_fix_rate,
                       "confirm": not arguments.no_confirmation, "false_check_rate": arguments.false_check_rate,
                       "missed_check_rate": arguments.missed_check_rate}

    if arguments.visualize:
        visualize_flight(arguments.terrains[0], arguments.seed, arguments.speedup, not arguments.no_observations, arguments.save_image,
                         arguments.flight_lowe_threshold, arguments.swarm_size, initial_options)
    else:
        run_flight_experiment(arguments.experiment_name, arguments.terrains, arguments.trials, arguments.seed, arguments.workers,
                              not arguments.no_observations, arguments.log_steps, arguments.flight_lowe_threshold,
                              arguments.swarm_size, initial_options)
