"""Simulate the online stage of fuzzy pattern localization. Run from the project's root directory.

Each trial:
1. A search area of one cell per agent is centered on a random drop point (grid search of the main branch).
2. Every agent sweeps its cell and takes a photo every CAPTURE_PERIOD seconds. It stops when the Lowe ratio of the strongest feature of a photo
   (highest SIFT response) is below LOWE_RATIO_THRESHOLD. An agent that does not stop within MAX_SEARCH_TIME uses the feature with the lowest ratio
   it has seen.
3. Every agent stays where its selected feature was seen. Its own position estimate is the map position of the map feature its descriptor matched
   minus the feature's pixel offset in its photo.
4. The agents vote with the fuzzy memberships of their features and their relative positions (pattern_voting.py). Every agent's final position
   estimate is the vote's answer shifted by its relative position.
5. Decentralized variant: the neighborhood of every agent (itself and its neighbors on the search-cell grid, calculate_neighborhoods) votes on
   its own, with only its own members.

Results are appended to 'results/fcm_patterns/<experiment_name>/trial_summary.csv' (one row per trial), 'agent_final_states.csv' (one row per
agent) and 'subgroup_results.csv' (one row per neighborhood). Errors are distances between the estimated and the true current positions of the
agents, in meters.
"""

import argparse
import multiprocessing
import os
import time

# The trials run in parallel processes, so every process uses one thread for matrix products. This must be set before numpy is imported.
for _thread_variable in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_thread_variable, "1")

import cv2
import numpy as np

import constants
import pattern_voting
import utils
from map_matching import TerrainMap
from search_agent import SearchAgent

TRIAL_SUMMARY_HEADER = [
    "experiment_name", "trial_index", "terrain", "number_of_agents", "stop_threshold", "seed",
    "swarm_correct", "correct_agent_share", "median_agent_error_meters", "max_agent_error_meters", "mean_position_error_meters",
    "own_match_correct_share", "voting_agents", "agreeing_agents", "fallback_agents", "agents_without_feature",
    "first_decided_time", "half_decided_time", "all_decided_time", "timeout_reached",
]
AGENT_STATE_HEADER = [
    "experiment_name", "trial_index", "terrain", "agent_id", "stop_time", "decision_time", "fallback", "stop_response", "stop_lowe_ratio",
    "true_x", "true_y", "own_estimate_x", "own_estimate_y", "own_error_meters", "final_estimate_x", "final_estimate_y", "final_error_meters",
    "agrees_with_swarm",
]
SUBGROUP_HEADER = [
    "experiment_name", "trial_index", "terrain", "center_agent_id", "members", "voting_members", "agreeing_members",
    "subgroup_correct", "correct_member_share", "median_member_error_meters", "center_agent_correct", "own_match_correct_share",
    "decision_time",
]

def calculate_grid_shape(count, allow_any_count = False):
    """Choose a near-square grid of cells for the given number of agents (an even number or a perfect square), like the main branch.

    Args:
        allow_any_count (bool, optional): For any other number of agents, use the smallest near-square grid that has at least one cell per agent (some cells
            stay empty) instead of raising an error. Defaults to False.
    """
    is_perfect_square = int(np.sqrt(count)) ** 2 == count
    if count % 2 != 0 and not is_perfect_square:
        if not allow_any_count:
            raise ValueError("Grid search requires an even number of agents or a perfect square swarm size.")
        columns = int(np.ceil(np.sqrt(count)))
        return int(np.ceil(count / columns)), columns
    factor_pairs = [(rows, count // rows) for rows in range(1, int(np.sqrt(count)) + 1) if count % rows == 0]
    return min(factor_pairs, key = lambda pair: (abs(pair[1] - pair[0]), pair[0]))

def calculate_search_area_size(map_shape, number_of_agents, allow_any_count = False):
    """Width and height (map pixels) of the search area of the given number of agents (one cell per agent, see calculate_search_cells)."""
    map_height, map_width = map_shape
    rows, columns = calculate_grid_shape(number_of_agents, allow_any_count)
    return columns * map_width / constants.TILE_GRID_SIZE[0] / 2, rows * map_height / constants.TILE_GRID_SIZE[1] / 2

def calculate_search_cells(map_shape, number_of_agents, random_generator, drop_point = None, allow_any_count = False):
    """Center a search area of one cell per agent on a drop point. By default the drop point is random and keeps the whole area inside the map.

    Args:
        drop_point (numpy.ndarray, optional): Drop point (x, y) in map pixels. Defaults to a random one.
        allow_any_count (bool, optional): Allow any swarm size (see calculate_grid_shape); only the first number_of_agents cells are returned.

    Returns:
        tuple[list[tuple[float, float, float, float]], numpy.ndarray]: Cell bounds (min x, max x, min y, max y) and the drop point.
    """
    map_height, map_width = map_shape
    rows, columns = calculate_grid_shape(number_of_agents, allow_any_count)
    area_width, area_height = calculate_search_area_size(map_shape, number_of_agents, allow_any_count)
    cell_width, cell_height = area_width / columns, area_height / rows
    if drop_point is None:
        drop_point = np.array([
            random_generator.uniform(area_width / 2, map_width - area_width / 2),
            random_generator.uniform(area_height / 2, map_height - area_height / 2),
        ])
    min_x, min_y = drop_point[0] - area_width / 2, drop_point[1] - area_height / 2
    cells = [
        (min_x + column * cell_width, min_x + (column + 1) * cell_width, min_y + row * cell_height, min_y + (row + 1) * cell_height)
        for row in range(rows)
        for column in range(columns)
    ]
    return cells[:number_of_agents], drop_point

def calculate_neighborhoods(number_of_agents, ring_range = None, allow_any_count = False):
    """Neighborhood of every agent on the search-cell grid, like the fixed neighbors of the main branch.

    Args:
        number_of_agents (int): Swarm size; agent i searches cell i of calculate_search_cells (row-major).
        ring_range (int, optional): Number of cell rings around the agent's cell. Defaults to constants.COMMUNICATION_RING_RANGE.
        allow_any_count (bool, optional): Allow any swarm size (see calculate_grid_shape); cells without an agent are skipped.

    Returns:
        list[list[int]]: For every agent, the agent itself followed by its neighbors in ascending order.
    """
    ring_range = constants.COMMUNICATION_RING_RANGE if ring_range is None else ring_range
    rows, columns = calculate_grid_shape(number_of_agents, allow_any_count)
    neighborhoods = []
    for agent_id in range(number_of_agents):
        row, column = divmod(agent_id, columns)
        neighbors = [
            neighbor_row * columns + neighbor_column
            for neighbor_row in range(max(0, row - ring_range), min(rows, row + ring_range + 1))
            for neighbor_column in range(max(0, column - ring_range), min(columns, column + ring_range + 1))
            if (neighbor_row, neighbor_column) != (row, column) and neighbor_row * columns + neighbor_column < number_of_agents
        ]
        neighborhoods.append([agent_id] + neighbors)
    return neighborhoods

def vote_in_group(group_agents, terrain_map):
    """Vote with the given agents only. The first agent is the reference.

    Relative positions between the agents are measured directly; here they are exact. Every agent's feature lies at its position plus the
    feature's offset in its photo, so a candidate map feature votes for the reference position candidate - offset - relative position.

    Returns:
        tuple[dict, dict]: The vote result ('reference_position' is the estimated position of the first agent) and the final position estimate of
            every agent of the group by agent id (empty if no agent has a candidate).
    """
    reference_position = group_agents[0].true_position
    agent_offsets = np.array([agent.true_position - reference_position for agent in group_agents])
    feature_offsets = np.array([agent.feature_offset for agent in group_agents])
    result = pattern_voting.vote(
        agent_offsets + feature_offsets, np.stack([agent.memberships for agent in group_agents]), terrain_map,
        candidates = [agent.candidates for agent in group_agents],
    )
    if result["reference_position"] is None:
        return result, {}
    return result, {agent.agent_id: result["reference_position"] + offset for agent, offset in zip(group_agents, agent_offsets)}

def run_search(agents, terrain_map, on_step = None):
    """Let all agents search in synchronized photo steps until every agent has stopped.

    Args:
        on_step (callable, optional): Called with the agents after every photo step (used by the visualization).
    """
    while any(agent.is_searching for agent in agents):
        searching = [agent for agent in agents if agent.is_searching]
        captures = [(agent, agent.capture(terrain_map.image)) for agent in searching]
        detected = [(agent, feature) for agent, feature in captures if feature is not None]

        if detected:
            lowe_ratios, nearest_indices = terrain_map.match_descriptors(np.stack([feature["descriptor"] for _, feature in detected]))
            for (_, feature), lowe_ratio, nearest_index in zip(detected, lowe_ratios, nearest_indices):
                feature["lowe_ratio"], feature["nearest_index"] = float(lowe_ratio), int(nearest_index)

        for agent, feature in detected:
            agent.consider(feature)
        for agent in searching:
            if agent.is_searching:
                agent.advance()
        if on_step is not None:
            on_step(agents)

def decision_times(agents):
    """First, half (ceil(n / 2)-th) and last decision time of the agents, like the main branch."""
    times = np.sort([agent.decision_time if agent.decision_time is not None else agent.stop_time for agent in agents])
    return float(times[0]), float(times[int(np.ceil(len(times) / 2)) - 1]), float(times[-1])

def run_trial(terrain_map, number_of_agents, stop_threshold, seed):
    """Run one trial.

    Returns:
        tuple[list, list[list]]: Trial summary row (without experiment name and trial index) and agent rows (without experiment name, trial index
            and terrain).
    """
    random_generator = np.random.default_rng(seed)
    np.random.seed(seed)
    cells, _ = calculate_search_cells(terrain_map.map_shape, number_of_agents, random_generator)
    agents = [
        SearchAgent(agent_id, cell, random_generator.choice(["horizontal", "vertical"]), stop_threshold)
        for agent_id, cell in enumerate(cells)
    ]

    run_search(agents, terrain_map)
    voting_agents = [agent for agent in agents if agent.observe(terrain_map)]

    # Vote of the whole swarm (centralized reference).
    final_estimates = {}
    agreeing = np.zeros(0, dtype = np.int64)
    if voting_agents:
        result, final_estimates = vote_in_group(voting_agents, terrain_map)
        if final_estimates:
            agreeing = result["agreeing_agents"]

    subgroup_rows = run_subgroup_votes(agents, terrain_map)

    agent_rows = []
    final_errors, own_errors = [], []
    for index, agent in enumerate(agents):
        own_error = final_error = np.nan
        if agent.true_position is not None:
            own_error = float(np.linalg.norm(agent.own_estimate - agent.true_position) * constants.METERS_PER_PIXEL)
            own_errors.append(own_error)
        final_estimate = final_estimates.get(agent.agent_id)
        if final_estimate is not None:
            final_error = float(np.linalg.norm(final_estimate - agent.true_position) * constants.METERS_PER_PIXEL)
        final_errors.append(final_error)
        voting_index = next((position for position, voting_agent in enumerate(voting_agents) if voting_agent is agent), None)
        agent_rows.append([
            agent.agent_id,
            agent.stop_time,
            agent.decision_time,
            agent.is_fallback,
            None if agent.selected is None else agent.selected["response"],
            None if agent.selected is None else agent.selected["lowe_ratio"],
            *(agent.true_position if agent.true_position is not None else (None, None)),
            *(agent.own_estimate if agent.own_estimate is not None else (None, None)),
            own_error,
            *(final_estimate if final_estimate is not None else (None, None)),
            final_error,
            voting_index is not None and voting_index in agreeing,
        ])

    final_errors = np.array(final_errors, dtype = np.float64)
    tolerance = constants.CORRECT_POSITION_TOLERANCE
    is_correct = final_errors < tolerance  # NaN (no estimate) counts as incorrect
    true_positions = np.array([agent.true_position for agent in voting_agents]) if voting_agents else np.zeros((0, 2))
    estimates = np.array([final_estimates[agent.agent_id] for agent in voting_agents if agent.agent_id in final_estimates])
    mean_position_error = (
        float(np.linalg.norm(estimates.mean(axis = 0) - true_positions.mean(axis = 0)) * constants.METERS_PER_PIXEL)
        if len(estimates) == len(voting_agents) and len(estimates) else np.nan
    )
    first_time, half_time, all_time = decision_times(agents)

    summary = [
        number_of_agents, stop_threshold, seed,
        bool(is_correct.all()), float(is_correct.mean()),
        float(np.nanmedian(final_errors)) if np.isfinite(final_errors).any() else np.nan,
        float(np.nanmax(final_errors)) if np.isfinite(final_errors).any() else np.nan,
        mean_position_error,
        float(np.mean(np.array(own_errors) < tolerance)) if own_errors else np.nan,
        len(voting_agents), len(agreeing),
        sum(agent.is_fallback for agent in agents), len(agents) - len(voting_agents),
        first_time, half_time, all_time, any(agent.is_fallback for agent in agents),
    ]
    return summary, agent_rows, subgroup_rows

def run_subgroup_votes(agents, terrain_map):
    """Let the neighborhood of every agent vote on its own, with only its own members.

    A subgroup is correct if every member has an estimate within CORRECT_POSITION_TOLERANCE (members without a feature have none). Its decision
    time is the last decision time of its members.

    Returns:
        list[list]: One row per subgroup (see SUBGROUP_HEADER, without experiment name, trial index and terrain).
    """
    tolerance = constants.CORRECT_POSITION_TOLERANCE
    rows = []
    for center_id, member_ids in enumerate(calculate_neighborhoods(len(agents))):
        members = [agents[member_id] for member_id in member_ids]
        voting_members = [agent for agent in members if agent.memberships is not None]
        estimates = {}
        agreeing_members = 0
        if voting_members:
            result, estimates = vote_in_group(voting_members, terrain_map)
            agreeing_members = len(result["agreeing_agents"])
        errors = np.array([
            np.linalg.norm(estimates[agent.agent_id] - agent.true_position) * constants.METERS_PER_PIXEL if agent.agent_id in estimates else np.nan
            for agent in members
        ])
        own_errors = [
            np.linalg.norm(agent.own_estimate - agent.true_position) * constants.METERS_PER_PIXEL for agent in voting_members
        ]
        times = [agent.decision_time if agent.decision_time is not None else agent.stop_time for agent in members]
        rows.append([
            center_id, len(members), len(voting_members), agreeing_members,
            bool((errors < tolerance).all()), float(np.mean(errors < tolerance)),
            float(np.nanmedian(errors)) if np.isfinite(errors).any() else np.nan,
            bool(errors[0] < tolerance),
            float(np.mean(np.array(own_errors) < tolerance)) if own_errors else np.nan,
            float(max(times)),
        ])
    return rows

# Map and settings of the experiment running in the worker processes. They are set before the workers are forked, so that the workers share the
# memory of the map with the main process instead of copying it.
_shared_experiment = {}

def _run_shared_trial(trial_index):
    """Run one trial of the experiment shared with the forked worker processes."""
    experiment = _shared_experiment
    return run_trial(experiment["terrain_map"], experiment["number_of_agents"], experiment["stop_threshold"],
                     experiment["seed"] + trial_index)

def _initialize_worker():
    # OpenCV uses one thread per worker, because the cores are used by the workers themselves.
    cv2.setNumThreads(1)

def run_experiment(experiment_name, terrains, number_of_agents, trials, stop_threshold, seed, workers = 1):
    """Run all trials of an experiment and append the results to its csv files.

    Trials are independent and seeded by their index, so the results do not depend on the number of workers.

    Args:
        workers (int, optional): Number of worker processes that run trials in parallel. They are forked after the terrain is loaded and share its
            memory. 1 runs the trials one after another in this process. Defaults to 1.
    """
    output_dir = os.path.join(constants.FCM_RESULTS_DIR, experiment_name)
    summary_path = os.path.join(output_dir, "trial_summary.csv")
    agent_path = os.path.join(output_dir, "agent_final_states.csv")
    subgroup_path = os.path.join(output_dir, "subgroup_results.csv")
    workers = max(1, min(workers, trials))

    for terrain_name in terrains:
        terrain_map = TerrainMap(terrain_name)
        start_time = time.time()
        summaries, subgroup_correct = [], []
        _shared_experiment.update(terrain_map = terrain_map, number_of_agents = number_of_agents,
                                  stop_threshold = stop_threshold, seed = seed)
        if workers > 1:
            pool = multiprocessing.get_context("fork").Pool(workers, initializer = _initialize_worker)
            trial_results = pool.imap(_run_shared_trial, range(trials))  # Results arrive in trial order.
        else:
            pool = None
            trial_results = map(_run_shared_trial, range(trials))
        try:
            for trial_index, (summary, agent_rows, subgroup_rows) in enumerate(trial_results):
                summaries.append(summary)
                utils.write_results_to_csv(summary_path, [experiment_name, trial_index, terrain_name] + summary, TRIAL_SUMMARY_HEADER)
                for agent_row in agent_rows:
                    utils.write_results_to_csv(agent_path, [experiment_name, trial_index, terrain_name] + agent_row, AGENT_STATE_HEADER)
                for subgroup_row in subgroup_rows:
                    utils.write_results_to_csv(subgroup_path, [experiment_name, trial_index, terrain_name] + subgroup_row, SUBGROUP_HEADER)
                    subgroup_correct.append(subgroup_row[4])
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
        _shared_experiment.clear()

        correct = np.mean([summary[3] for summary in summaries])
        median_error = np.nanmedian([summary[5] for summary in summaries])
        half_time = np.median([summary[14] for summary in summaries])
        all_time = np.median([summary[15] for summary in summaries])
        print(
            f"{terrain_name}: {trials} trials with {number_of_agents} agents in {time.time() - start_time:.0f} s. Swarm correct in {100 * correct:.0f}% "
            f"of trials, median agent error {median_error:.1f} m, half of the agents decided after {half_time:.1f} s, all after {all_time:.1f} s. "
            f"Neighborhood subgroups correct: {100 * np.mean(subgroup_correct):.0f}%.",
            flush = True,
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Simulate fuzzy pattern localization of a swarm. Run from the project's root directory.")
    parser.add_argument("--experiment_name", default = "default", help = f"Results go to {constants.FCM_RESULTS_DIR}/<experiment_name>/ (default 'default').")
    parser.add_argument("--terrains", nargs = "+", choices = constants.TERRAIN_NAMES, default = list(constants.TERRAIN_NAMES), help = "Terrains to simulate (default all).")
    parser.add_argument("--number_of_agents", type = int, default = constants.NUMBER_OF_AGENTS, help = f"Swarm size, an even number or a perfect square (default {constants.NUMBER_OF_AGENTS}).")
    parser.add_argument("--trials", type = int, default = 100, help = "Trials per terrain (default 100).")
    parser.add_argument("--stop_threshold", type = float, default = constants.LOWE_RATIO_THRESHOLD, help = f"Lowe ratio below which a searching agent stops (default {constants.LOWE_RATIO_THRESHOLD}).")
    parser.add_argument("--seed", type = int, default = 0, help = "Seed of the first trial; trial i uses seed + i (default 0).")
    parser.add_argument("--workers", type = int, default = max(1, (os.cpu_count() or 2) - 1), help = "Worker processes that run trials in parallel, sharing the terrain in memory (default: number of cores minus one). The results do not depend on it.")
    arguments = parser.parse_args()

    run_experiment(
        arguments.experiment_name,
        arguments.terrains,
        arguments.number_of_agents,
        arguments.trials,
        arguments.stop_threshold,
        arguments.seed,
        arguments.workers,
    )
