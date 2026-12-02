"""Placement of a swarm: the random group in which the agents are dropped, the communication graph (two agents can communicate if they are within
constants.COMMUNICATION_RANGE_METERS) and the minimum distance between agents (constants.MIN_AGENT_DISTANCE_METERS, a safety distance)."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import constants

COMMUNICATION_RANGE_PIXELS = constants.COMMUNICATION_RANGE_METERS / constants.METERS_PER_PIXEL
MIN_AGENT_DISTANCE_PIXELS = constants.MIN_AGENT_DISTANCE_METERS / constants.METERS_PER_PIXEL

def calculate_adjacency(positions):
    """Communication graph of agents at the given positions.

    Args:
        positions (numpy.ndarray): Agent positions (N, 2) in map pixels.

    Returns:
        numpy.ndarray: Boolean matrix (N, N), True where two different agents are within the communication range.
    """
    distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis = 2)
    return (distances <= COMMUNICATION_RANGE_PIXELS) & ~np.eye(len(positions), dtype = bool)

def is_connected(adjacency):
    """True if every agent can reach every other agent over the edges of the graph."""
    return connected_components(csr_matrix(adjacency), directed = False)[0] == 1

def calculate_drop_radius(number_of_agents):
    """Radius (map pixels) of the disc in which the agents are dropped: constants.DROP_RADIUS_METERS for constants.NUMBER_OF_AGENTS_ON_PATH agents,
    growing with the square root of the number of agents, so that the density is the same for every swarm size."""
    scale = np.sqrt(number_of_agents / constants.NUMBER_OF_AGENTS_ON_PATH)
    return constants.DROP_RADIUS_METERS * scale / constants.METERS_PER_PIXEL

def calculate_drop_positions(random_generator, drop_point, number_of_agents, max_attempts = 1000):
    """Random positions of the dropped agents around the drop point.

    Every agent is drawn uniformly inside the disc of calculate_drop_radius and kept only if it is at least MIN_AGENT_DISTANCE_PIXELS from every agent
    already placed. A group whose communication graph is not connected, or in which an agent finds no free place, is drawn
    again.

    Returns:
        numpy.ndarray: Agent positions (N, 2) in map pixels.
    """
    radius = calculate_drop_radius(number_of_agents)
    for _ in range(max_attempts):
        positions = []
        for _ in range(number_of_agents):
            for _ in range(200):
                angle = random_generator.uniform(0.0, 2.0 * np.pi)
                distance = radius * np.sqrt(random_generator.uniform())
                candidate = np.asarray(drop_point, dtype = np.float64) + distance * np.array([np.cos(angle), np.sin(angle)])
                if all(np.linalg.norm(candidate - other) >= MIN_AGENT_DISTANCE_PIXELS for other in positions):
                    positions.append(candidate)
                    break
            else:
                break
        if len(positions) == number_of_agents and is_connected(calculate_adjacency(np.array(positions))):
            return np.array(positions)
    raise RuntimeError(f"Could not place {number_of_agents} agents in the drop disc.")
