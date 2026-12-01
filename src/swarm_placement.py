"""Communication graph of a swarm (two agents can communicate if they are within constants.COMMUNICATION_RANGE_METERS) and the minimum distance between
agents (constants.MIN_AGENT_DISTANCE_METERS, so that their views do not overlap)."""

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
