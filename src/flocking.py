"""Flocking movement of the agents, used by the initial localization (searching agents without a goal, followers towards their targets) and by the
flight from A to B (informed agents steer towards B).

Three rules act between neighbors (agents within constants.COMMUNICATION_RANGE_METERS): alignment of heading and speed, cohesion towards the
neighbors' mean position when it is farther than constants.COHESION_DISTANCE_METERS, and separation from neighbors closer than
constants.MIN_AGENT_DISTANCE_METERS (a safety distance). There is no prescribed shape of the swarm.
"""

import numpy as np

import constants
import swarm_placement

def flock(positions, headings, speeds, goals, goal_speeds, goal_weights, adjacency, random_generator, wind, velocity_noise, step_duration,
          moving = None):
    """Update the headings and positions of all agents by one step.

    The new heading of an agent with a goal is the weighted sum of its goal direction (weight w) and its alignment heading (weight 1 - w), normalized;
    with w = 1 it is its goal direction, whatever its neighbors' headings are. The new heading of every other agent is the mean heading of itself and its
    moving neighbors (alignment). The speed is aligned in the same way, and an agent with a goal adds its desired speed with the weight
    constants.FLOCK_GOAL_WEIGHT. The velocity is the speed along the heading, plus a cohesion towards the mean position of all neighbors when it is
    farther than constants.COHESION_DISTANCE_METERS, plus a separation from all neighbors that are closer than the minimum distance, limited to
    constants.MAX_SPEED_FACTOR times the cruise speed. The simulation adds the wind and an independent velocity noise of every agent, which the agents
    do not know about.

    Args:
        positions (numpy.ndarray): True agent positions (N, 2).
        headings (numpy.ndarray): Unit heading vectors (N, 2).
        speeds (numpy.ndarray): Speeds of the agents (N,) in pixels per second.
        goals (dict[int, numpy.ndarray]): Unit goal direction of every agent that has one.
        goal_speeds (dict[int, float]): Desired speed of the same agents.
        goal_weights (dict[int, float]): Weight w of the goal direction in the heading of the same agents, from 0 to 1.
        adjacency (numpy.ndarray): Boolean communication graph (N, N).
        wind (numpy.ndarray): Wind velocity (2,) in pixels per second.
        velocity_noise (float): Standard deviation of every agent's velocity noise per axis, in pixels per second.
        step_duration (float): Duration of the step in seconds.
        moving (numpy.ndarray, optional): Boolean mask (N,) of the agents that move. The others (hovering agents of the initial localization)
            keep their position, heading and speed; moving agents do not align with them, but keep cohesion with them and separation from them.
            Defaults to all agents.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: New positions, new unit headings and new speeds.
    """
    number_of_agents = len(positions)
    moving = np.ones(number_of_agents, dtype = bool) if moving is None else np.asarray(moving, dtype = bool)
    aligning = adjacency & moving[None, :]
    alignment = np.array([(headings[i] + headings[aligning[i]].sum(axis = 0)) / (1 + aligning[i].sum()) for i in range(number_of_agents)])
    lengths = np.linalg.norm(alignment, axis = 1, keepdims = True)
    new_headings = np.where(lengths > 1e-9, alignment / np.maximum(lengths, 1e-9), headings)
    for agent_id, goal in goals.items():
        weight = goal_weights[agent_id]
        blended = (1.0 - weight) * alignment[agent_id] + weight * goal  # With weight 1 an agent steers directly towards its goal.
        length = float(np.linalg.norm(blended))
        new_headings[agent_id] = blended / length if length > 1e-9 else goal

    new_speeds = np.array([(speeds[i] + speeds[aligning[i]].sum()) / (1 + aligning[i].sum()) for i in range(number_of_agents)])
    for agent_id in goals:
        new_speeds[agent_id] = (new_speeds[agent_id] + constants.FLOCK_GOAL_WEIGHT * goal_speeds[agent_id]) / (1.0 + constants.FLOCK_GOAL_WEIGHT)
    velocities = new_speeds[:, None] * new_headings
    for agent_id in range(number_of_agents):
        neighbors = np.flatnonzero(adjacency[agent_id])
        if len(neighbors) == 0:
            continue
        # Cohesion: move towards the neighbors' mean position when it is far, so that the agent stays within communication range of them.
        to_neighbors = positions[neighbors].mean(axis = 0) - positions[agent_id]
        distance = float(np.linalg.norm(to_neighbors))
        cohesion_distance = constants.COHESION_DISTANCE_METERS / constants.METERS_PER_PIXEL
        if distance > cohesion_distance:
            velocities[agent_id] += constants.COHESION_GAIN * (distance - cohesion_distance) * to_neighbors / distance
        # Separation: move away from neighbors that are closer than the minimum distance.
        away = positions[agent_id] - positions[neighbors]
        distances = np.linalg.norm(away, axis = 1)
        too_close = distances < swarm_placement.MIN_AGENT_DISTANCE_PIXELS
        if too_close.any():
            velocities[agent_id] += constants.SEPARATION_GAIN * (
                (swarm_placement.MIN_AGENT_DISTANCE_PIXELS - distances[too_close]) / np.maximum(distances[too_close], 1e-9) * away[too_close].T
            ).sum(axis = 1)
    # Agents cannot fly faster than a limit.
    velocity_lengths = np.linalg.norm(velocities, axis = 1, keepdims = True)
    velocities *= np.minimum(1.0, constants.MAX_SPEED_FACTOR * constants.AGENT_SPEED / np.maximum(velocity_lengths, 1e-9))
    new_positions = positions + (velocities + wind + random_generator.normal(0.0, velocity_noise, positions.shape)) * step_duration
    still = ~moving
    new_positions[still], new_headings[still], new_speeds[still] = positions[still], headings[still], speeds[still]
    return new_positions, new_headings, new_speeds
