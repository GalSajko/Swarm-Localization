"""Initial localization at A, the first part of the flight from A to B (swarm_flight.py).

Every agent acts only on its own photos, the codebook it carries, and what it hears from and measures to its neighbors (agents within communication
range):

1. Drop: the agents are dropped as a random group around A (swarm_placement.calculate_drop_positions), each with a random heading.
2. Search: the searching agents flock without a goal (flocking.flock) and take a photo every CAPTURE_PERIOD seconds. An agent whose strongest feature
   (highest SIFT response) has a Lowe ratio below LOWE_RATIO_THRESHOLD, and is not one of its rejected fixes, stops and becomes a leader: its fix (the
   matched codebook feature minus the feature's pixel offset) is its position estimate, not yet confirmed.
3. Suggestions: a leader publishes NUMBER_OF_SUGGESTIONS suggestions, the most distinctive codebook features within its target radius (lowest expected
   Lowe ratio, feature_distinctiveness.py; no threshold), at least the minimum agent distance apart and from the hovering agents it measures.
4. Following: a searching agent with leaders in range claims the closest of their suggestions (see the connectivity rule below), flies there by its position relative to the leader
   (measured directly) and checks whether its photo shows the suggested feature at the expected place (SearchAgent.check_target). The target radius is
   the communication range minus the arrival distance and the error of two fixes, so the follower stays the leader's neighbor.
5. Results: a follower that finds its suggestion has its own estimate and becomes a confirmed leader for its neighbors. A leader is confirmed when
   LEADER_CONFIRMATIONS of its followers found their suggestions; when as many did not, it is demoted: it does not accept its fix again, searches,
   and takes suggestions from other leaders in range, and its followers that are still checking search again too. A pending leader that nobody can
   check any more (no searching neighbor, no follower on the way) but that has a confirmed leader in range does the same without rejecting its fix.
6. Consensus: every confirmed leader starts with its own position estimate and averages it with its confirmed neighbors (Metropolis weights) every
   CONSENSUS_PERIOD seconds. The sum of the values does not change, so they converge to the mean of all estimates, the estimated swarm center.
7. Time limit: at MAX_SEARCH_TIME, a pending leader with a confirmed leader among its neighbors gives its fix up, one without accepts it unconfirmed;
   the agents without an estimate then take one from a neighbor (its estimate plus their relative position).
8. End: every agent floods whether it is done; the initial localization ends when every agent has heard that all agents are done (spread_done_states).

Connectivity rule: a searching agent or relay that is the only link between parts of its two-hop neighborhood (find_link_components) claims only a
suggestion that keeps it in range of every part (keeps_connectivity), and claims are made one at a time within two hops (claim_suggestions). If no
suggestion qualifies, it hovers as a relay.

To test how much the checks of the followers matter, the single-agent fixes can be degraded (run_search): a higher Lowe threshold for leaders
(leader_lowe_threshold; the matcher itself is then more often wrong), or injected wrong fixes (wrong_fix_rate: with this probability a new leader's
fix uses a random codebook feature that puts it at least constants.WRONG_FIX_METERS from its true position). confirm = False is the reference without
checks: every agent searches until its own fix and uses it unchecked, and the consensus averages all of them. The simulation counts the wrong fixes
(farther than WRONG_FIX_METERS from the true position), how many of them were removed again, and the agents that end with a wrong estimate.
"""

import numpy as np

import constants
import flocking
import swarm_placement
from search_agent import SearchAgent, SEARCHING, LEADER, FOLLOWER, RELAY

COMMUNICATION_RANGE_PIXELS = constants.COMMUNICATION_RANGE_METERS / constants.METERS_PER_PIXEL
# Suggestions lie within this distance of the leader's estimate: a follower hovers within the arrival distance of its suggestion, and the suggestion's
# true place is off by the error of the leader's fix, so the follower stays within communication range of the leader.
TARGET_RADIUS_PIXELS = COMMUNICATION_RANGE_PIXELS - constants.TARGET_ARRIVAL_METERS / constants.METERS_PER_PIXEL - 2.0 * constants.MATCHING_RADIUS

def create_search_agents(number_of_agents, random_generator, drop_point):
    """Drop the agents as a random group around the drop point (swarm_placement.calculate_drop_positions), each with a random heading.

    Returns:
        list[SearchAgent]: The agents.
    """
    positions = swarm_placement.calculate_drop_positions(random_generator, drop_point, number_of_agents)
    angles = random_generator.uniform(0.0, 2.0 * np.pi, number_of_agents)
    return [
        SearchAgent(agent_id, position, np.array([np.cos(angle), np.sin(angle)]))
        for agent_id, (position, angle) in enumerate(zip(positions, angles))
    ]

def are_neighbors(first, second):
    """Whether two agents are within communication range (they communicate and measure their relative position)."""
    return bool(np.linalg.norm(first.position - second.position) <= COMMUNICATION_RANGE_PIXELS)

def rank_targets(terrain_map, center):
    """Codebook features within TARGET_RADIUS_PIXELS of a position, the most distinctive first (lowest expected Lowe ratio, then highest match rate)."""
    within = np.flatnonzero(np.sum((terrain_map.keypoints_xy - center) ** 2, axis = 1) <= TARGET_RADIUS_PIXELS ** 2)
    return within[np.lexsort((-terrain_map.match_rates[within], terrain_map.expected_lowe_ratios[within]))]

def publish_suggestions(leader, agents, terrain_map):
    """Fill the leader's list up to constants.NUMBER_OF_SUGGESTIONS with its most distinctive unused codebook features that lie, in its frame (its
    estimate plus relative positions), at least the minimum agent distance away from every hovering neighbor, from its followers' suggestions and from
    each other."""
    if len(leader.suggestions) >= constants.NUMBER_OF_SUGGESTIONS:
        return
    occupied = [leader.estimate + (agent.position - leader.position) for agent in agents if not agent.is_moving and are_neighbors(leader, agent)]
    occupied += [agent.target_xy for agent in agents if agent.role == FOLLOWER and agent.leader is leader]
    occupied += [terrain_map.keypoints_xy[suggestion] for suggestion in leader.suggestions]
    for target in rank_targets(terrain_map, leader.estimate):
        target = int(target)
        if target in leader.used_suggestions:
            continue
        place = terrain_map.keypoints_xy[target]
        if all(np.linalg.norm(point - place) >= swarm_placement.MIN_AGENT_DISTANCE_PIXELS for point in occupied):
            leader.suggestions.append(target)
            leader.used_suggestions.add(target)
            occupied.append(place)
            if len(leader.suggestions) >= constants.NUMBER_OF_SUGGESTIONS:
                return

def suggestion_place(leader, suggestion, terrain_map):
    """Where a suggestion lies for the agents around the leader: the suggested feature's map position in the leader's frame, i.e. the leader's
    position plus the feature's map position minus the leader's estimate (relative positions, measured directly)."""
    return leader.position + terrain_map.keypoints_xy[suggestion] - leader.estimate

def find_link_components(agent, agents, two_hop):
    """The connectivity rule's view of an agent's two-hop neighborhood: the connected components (communication range, at the agents' predicted
    positions, SearchAgent.predicted_position) of the agents within two hops without the agent itself, keeping those that contain one of its
    neighbors. More than one component means that only this agent connects them (a local cut vertex).

    Returns:
        list[list[tuple[SearchAgent, numpy.ndarray]]]: The components, as lists of agents and their predicted positions.
    """
    others = [agents[other_id] for other_id in np.flatnonzero(two_hop[agent.agent_id]) if other_id != agent.agent_id]
    if not others:
        return []
    places = np.array([other.predicted_position() for other in others])
    links = np.linalg.norm(places[:, None] - places[None], axis = 2) <= COMMUNICATION_RANGE_PIXELS
    is_neighbor = np.linalg.norm(places - agent.position, axis = 1) <= COMMUNICATION_RANGE_PIXELS
    visited = np.zeros(len(others), dtype = bool)
    components = []
    for start in range(len(others)):
        if visited[start]:
            continue
        visited[start] = True
        stack, members = [start], []
        while stack:
            index = stack.pop()
            members.append(index)
            for other in np.flatnonzero(links[index] & ~visited):
                visited[other] = True
                stack.append(other)
        if is_neighbor[members].any():
            components.append([(others[index], places[index]) for index in members])
    return components

def keeps_connectivity(agent, place, components):
    """The connectivity rule: an agent may move to a place if for every component of its two-hop neighborhood that it connects
    (find_link_components) one agent of that component is within communication range of it now and within range minus
    constants.CONNECTIVITY_MARGIN_METERS of the place. A range disc is convex, so the agent then stays in range of that agent on its straight way."""
    if len(components) <= 1:
        return True
    end_range = COMMUNICATION_RANGE_PIXELS - constants.CONNECTIVITY_MARGIN_METERS / constants.METERS_PER_PIXEL
    return all(any(np.linalg.norm(agent.position - where) <= COMMUNICATION_RANGE_PIXELS and np.linalg.norm(place - where) <= end_range
                   for _, where in component) for component in components)

def claim_suggestions(agents, terrain_map, time, adjacency):
    """Searching agents and relays with leaders in range claim suggestions.

    1. Claims are made one at a time in a two-hop neighborhood: of the agents that want to claim (they have a leader with suggestions in range), only
       one whose id is the lowest among them within two hops claims in this step; the others wait for the next step. So no two agents claim the same
       suggestion or count on each other as a link in the same step.
    2. The claiming agent takes the closest suggestion (the distance it has to fly) that keeps the connectivity (keeps_connectivity). The leader
       acknowledges it, and the suggestion leaves its list.
    3. If no suggestion keeps the connectivity, the agent hovers as a relay and tries again in the next step. A relay that no longer connects
       anything searches again. A relay that has waited RELAY_WAIT_SECONDS takes its estimate from a confirmed neighbor (its estimate plus their
       relative position) and stays where it is as a derived leader.

    Only agents that have a suggestion they may take compete for the turn, so a relay without one does not block its neighbors.
    """
    two_hop = adjacency | ((adjacency.astype(np.int64) @ adjacency.astype(np.int64)) > 0)
    for agent in agents:
        if agent.role == RELAY and len(find_link_components(agent, agents, two_hop)) <= 1:
            agent.role, agent.relay_since = SEARCHING, None
    allowed_offers = {}
    for agent in agents:
        if agent.role not in (SEARCHING, RELAY):
            continue
        offers = [(leader, suggestion) for leader in agents if leader.role == LEADER and adjacency[agent.agent_id, leader.agent_id]
                  for suggestion in leader.suggestions]
        if not offers:
            continue
        components = find_link_components(agent, agents, two_hop)
        allowed = [(leader, suggestion) for leader, suggestion in offers
                   if keeps_connectivity(agent, suggestion_place(leader, suggestion, terrain_map), components)]
        if allowed:
            allowed_offers[agent.agent_id] = allowed
        else:
            agent.become_relay(time)
    for agent_id, allowed in allowed_offers.items():
        if any(other_id < agent_id and two_hop[agent_id, other_id] for other_id in allowed_offers):
            continue
        agent = agents[agent_id]
        leader, suggestion = min(allowed, key = lambda offer: np.linalg.norm(suggestion_place(*offer, terrain_map) - agent.position))
        leader.suggestions.remove(suggestion)
        agent.relay_since = None
        agent.follow(leader, suggestion, terrain_map, time)
    for agent in agents:
        if agent.role != RELAY or time - agent.relay_since < constants.RELAY_WAIT_SECONDS:
            continue
        sources = [other for other in agents if other.role == LEADER and other.is_confirmed and adjacency[agent.agent_id, other.agent_id]]
        if sources:
            source = min(sources, key = lambda other: np.linalg.norm(other.position - agent.position))
            agent.estimate = source.estimate + (agent.position - source.position)
            agent.lead_confirmed(time)
            agent.is_derived = True

def is_wrong(agent):
    """Whether an agent's estimate is farther than constants.WRONG_FIX_METERS from its true position (simulation only, for the evaluation)."""
    return bool(np.linalg.norm(agent.estimate - agent.position) * constants.METERS_PER_PIXEL > constants.WRONG_FIX_METERS)

def decide(agents, required, counts):
    """Confirm the pending leaders that enough of their followers confirmed, and demote those with as many failures (their followers that are still
    on their way or checking search again). A pending leader that nobody can check (no searching neighbor and no follower of its own on the way; a relay
    does not count, because it holds a link and may not be able to leave) but
    that has a confirmed leader in range gives its fix up without rejecting it and takes suggestions like a searching agent. counts['wrong_removed']
    counts the wrong fixes that are given up (simulation only)."""
    for leader in agents:
        if leader.role != LEADER or leader.is_confirmed:
            continue
        followers = [agent for agent in agents if agent.role == FOLLOWER and agent.leader is leader]
        if leader.confirmations >= required:
            leader.is_confirmed = True
            leader.is_unconfirmed = required == 0
            leader.consensus_value = leader.estimate.copy()
        elif leader.failures >= required:
            for follower in followers:
                follower.release()
            counts["wrong_removed"] += is_wrong(leader)
            leader.release()
        elif not followers and not any(agent.role == SEARCHING and are_neighbors(agent, leader) for agent in agents) and any(
                agent.role == LEADER and agent.is_confirmed and are_neighbors(agent, leader) for agent in agents):
            counts["wrong_removed"] += is_wrong(leader)
            leader.release(reject_fix = False)

def run_consensus(agents, done_counts):
    """One iteration of the average consensus of the confirmed leaders with their confirmed neighbors (Metropolis weights).

    x_i <- x_i + sum_j w_ij (x_j - x_i) with w_ij = 1 / (1 + max(d_i, d_j)), where d is the number of confirmed neighbors. The weights are symmetric, so
    the sum of the values does not change and every connected group converges to the mean of its members' estimates. An agent counts its consecutive
    iterations in which all its confirmed neighbors' values are within constants.CONSENSUS_TOLERANCE_METERS of its own (done_counts, by agent id).
    """
    members = [agent for agent in agents if agent.consensus_value is not None]
    if not members:
        return
    adjacency = swarm_placement.calculate_adjacency(np.array([agent.position for agent in members]))
    degrees = adjacency.sum(axis = 1)
    weights = adjacency / (1.0 + np.maximum(degrees[:, None], degrees[None, :]))
    values = np.array([agent.consensus_value for agent in members])
    differences = values[None, :, :] - values[:, None, :]
    new_values = values + (weights[:, :, None] * differences).sum(axis = 1)
    tolerance = constants.CONSENSUS_TOLERANCE_METERS / constants.METERS_PER_PIXEL
    gaps = np.where(adjacency, np.linalg.norm(differences, axis = 2), 0.0).max(axis = 1, initial = 0.0)
    for agent, value, gap in zip(members, new_values, gaps):
        agent.consensus_value = value
        done_counts[agent.agent_id] = done_counts.get(agent.agent_id, 0) + 1 if gap < tolerance else 0

def finish_at_time_limit(agents, time):
    """At the time limit, decided locally: a pending leader with a confirmed leader among its neighbors gives its unchecked fix up; one without accepts
    it unconfirmed. Then every agent without an estimate that is connected to an agent with one takes the estimate of a neighbor plus their relative
    position, hop by hop, and joins the consensus."""
    confirmed = [agent for agent in agents if agent.role == LEADER and agent.is_confirmed]
    for agent in agents:
        if agent.role != LEADER or agent.is_confirmed:
            continue
        if any(are_neighbors(agent, other) for other in confirmed):
            agent.release(reject_fix = False)
        else:
            agent.is_confirmed = agent.is_unconfirmed = True
            agent.consensus_value = agent.estimate.copy()
    adjacency = swarm_placement.calculate_adjacency(np.array([agent.position for agent in agents]))
    frontier = [agent for agent in agents if agent.consensus_value is not None]
    while frontier:
        next_frontier = []
        for source in frontier:
            for neighbor_id in np.flatnonzero(adjacency[source.agent_id]):
                neighbor = agents[neighbor_id]
                if neighbor.consensus_value is not None:
                    continue
                neighbor.release()
                neighbor.estimate = source.estimate + (neighbor.position - source.position)
                neighbor.lead_confirmed(time)
                neighbor.is_derived = True
                next_frontier.append(neighbor)
        frontier = next_frontier

def spread_done_states(agents, adjacency, known, tick, timed_out, done_counts):
    """One iteration of the distributed termination. Every agent states whether it is done (it has an estimate and its consensus has converged, or,
    after the time limit, it has none and nothing to wait for) and floods the latest state of every agent it has heard of to its neighbors (one hop per
    iteration; the newer state wins). known[i] maps agent ids to (iteration, done) as agent i knows them."""
    for agent in agents:
        if agent.consensus_value is not None:
            done = done_counts.get(agent.agent_id, 0) >= constants.CONSENSUS_DONE_CYCLES
        else:
            done = timed_out
        known[agent.agent_id][agent.agent_id] = (tick, done)
    previous = [dict(states) for states in known]
    for agent in agents:
        for neighbor_id in np.flatnonzero(adjacency[agent.agent_id]):
            for other_id, state in previous[neighbor_id].items():
                if other_id not in known[agent.agent_id] or state[0] > known[agent.agent_id][other_id][0]:
                    known[agent.agent_id][other_id] = state

def draw_wrong_fix(agent, feature, terrain_map, fault_generator):
    """An injected wrong fix: a random codebook feature that puts the agent's estimate at least constants.WRONG_FIX_METERS from its true position."""
    minimum = constants.WRONG_FIX_METERS / constants.METERS_PER_PIXEL
    while True:
        codebook_index = int(fault_generator.integers(len(terrain_map.keypoints_xy)))
        if np.linalg.norm(terrain_map.keypoints_xy[codebook_index] - feature["offset"] - agent.position) > minimum:
            return codebook_index

def run_search(agents, terrain_map, random_generator, on_step = None, leader_lowe_threshold = None, wrong_fix_rate = 0.0, confirm = True):
    """Run the initial localization in synchronized steps of constants.CAPTURE_PERIOD seconds until every agent has an estimate and the consensus has
    converged (see the module docstring).

    In every step: the searching agents take a photo (their matches are batched) and may become leaders; the followers at their suggestions check
    them; the leaders are decided; the leaders publish suggestions and the searching agents and relays in their range claim them (claim_suggestions,
    with the connectivity rule); at the time limit the remaining agents derive their estimates; the confirmed leaders run the consensus and the
    termination flood (spread_done_states), CONSENSUS_PERIOD per iteration; then the moving agents (searching agents without a goal, followers towards
    their suggestions) move by one step of flocking.flock, and the others hover.

    The initial localization ends when every agent has heard that all agents are done (the swarm size is known) for as many consecutive iterations as
    there are agents, so that a state that changed has reached everyone; or, if that never happens (agents that cannot reach each other), at
    MAX_SEARCH_TIME plus TERMINATION_TIMEOUT_SECONDS. The simulation ends when every agent has decided to end.

    Args:
        random_generator (numpy.random.Generator): Random generator of the velocity noise and of the injected wrong fixes.
        on_step (callable, optional): Called with the agents after every step (used by the visualization).
        leader_lowe_threshold (float, optional): Lowe ratio below which a searching agent becomes a leader. Defaults to constants.LOWE_RATIO_THRESHOLD.
        wrong_fix_rate (float, optional): Probability that a new leader's fix is replaced by a wrong one (draw_wrong_fix). Defaults to 0.
        confirm (bool, optional): False accepts every fix at once without checks and publishes no suggestions, so every agent searches for its own
            fix. Defaults to True.

    Returns:
        dict: 'duration' (seconds until every agent decided to end), 'leaders' (number of times an agent became a leader by its own fix), 'demoted' (how
            many of them were demoted), 'timed_out' (True if the time limit was reached), 'wrong_leaders' (leader fixes farther than
            WRONG_FIX_METERS from the true position) and 'wrong_removed' (how many of them were given up again).
    """
    leader_lowe_threshold = constants.LOWE_RATIO_THRESHOLD if leader_lowe_threshold is None else leader_lowe_threshold
    # The injected faults have their own random generator, so that the velocity noise is the same with and without them.
    fault_generator = np.random.default_rng(int(random_generator.integers(2 ** 62)))
    counts = {"wrong_leaders": 0, "wrong_removed": 0}
    velocity_noise = constants.VELOCITY_NOISE_METERS_PER_SECOND / constants.METERS_PER_PIXEL
    no_wind = np.zeros(2)
    required = min(constants.LEADER_CONFIRMATIONS, len(agents) - 1) if confirm else 0
    arrival = constants.TARGET_ARRIVAL_METERS / constants.METERS_PER_PIXEL
    iterations_per_step = max(1, int(round(constants.CAPTURE_PERIOD / constants.CONSENSUS_PERIOD)))
    done_counts = {}
    known = [{} for _ in agents]
    ready = np.zeros(len(agents), dtype = int)
    ended = np.zeros(len(agents), dtype = bool)
    tick = 0
    leaders, timed_out = 0, False
    step = 0
    while True:
        time = step * constants.CAPTURE_PERIOD

        # Searching agents: a photo, the Lowe ratio of its strongest feature and possibly a new leader.
        if not timed_out:
            captures = [(agent, agent.capture(terrain_map.image)) for agent in agents if agent.role == SEARCHING]
            captures = [(agent, feature) for agent, feature in captures if feature is not None]
            if captures:
                lowe_ratios, nearest = terrain_map.match_descriptors(np.stack([feature["descriptor"] for _, feature in captures]))
                for (agent, feature), lowe_ratio, codebook_index in zip(captures, lowe_ratios, nearest):
                    if lowe_ratio < leader_lowe_threshold and int(codebook_index) not in agent.rejected_fixes:
                        if fault_generator.random() < wrong_fix_rate:
                            codebook_index = draw_wrong_fix(agent, feature, terrain_map, fault_generator)
                        agent.become_leader(feature, int(codebook_index), terrain_map, float(lowe_ratio), time)
                        leaders += 1
                        counts["wrong_leaders"] += is_wrong(agent)

        # Followers: arrival at the suggestion, its check, or giving up a suggestion that was not reached in time.
        for agent in agents:
            if agent.role != FOLLOWER:
                continue
            if agent.photos_left == 0:
                if np.linalg.norm(agent.target_xy - agent.believed_position()) <= arrival:
                    agent.photos_left = constants.CONFIRMATION_PHOTOS
                elif time - agent.target_time > constants.FOLLOW_TIME_LIMIT_SECONDS:
                    agent.release()
                    continue
            if agent.photos_left > 0:
                leader = agent.leader
                if agent.check_target(terrain_map):
                    leader.confirmations += 1
                    agent.lead_confirmed(time)
                elif agent.photos_left == 0:
                    leader.failures += 1
                    agent.release()

        decide(agents, required, counts)
        if not timed_out and time + constants.CAPTURE_PERIOD > constants.MAX_SEARCH_TIME:
            timed_out = True
            finish_at_time_limit(agents, time)
        if not timed_out and confirm:
            for leader in agents:
                if leader.role == LEADER:
                    publish_suggestions(leader, agents, terrain_map)
            claim_suggestions(agents, terrain_map, time, swarm_placement.calculate_adjacency(np.array([agent.position for agent in agents])))

        adjacency = swarm_placement.calculate_adjacency(np.array([agent.position for agent in agents]))
        for _ in range(iterations_per_step):
            run_consensus(agents, done_counts)
            tick += 1
            spread_done_states(agents, adjacency, known, tick, timed_out, done_counts)
            for agent in agents:
                states = known[agent.agent_id]
                all_done = len(states) == len(agents) and all(done for _, done in states.values())
                ready[agent.agent_id] = ready[agent.agent_id] + 1 if all_done else 0
                if ready[agent.agent_id] >= len(agents) or time >= constants.MAX_SEARCH_TIME + constants.TERMINATION_TIMEOUT_SECONDS:
                    ended[agent.agent_id] = True

        if on_step is not None:
            on_step(agents)
        step += 1
        if ended.all():
            demoted = sum(len(agent.rejected_fixes) for agent in agents)
            return {"duration": step * constants.CAPTURE_PERIOD, "leaders": leaders, "demoted": demoted, "timed_out": timed_out, **counts}

        moving = np.array([agent.is_moving and not timed_out for agent in agents])
        if moving.any():
            goals, goal_speeds, goal_weights = {}, {}, {}
            for agent in agents:
                if agent.role == FOLLOWER and agent.is_moving:
                    to_target = agent.target_xy - agent.believed_position()
                    distance = float(np.linalg.norm(to_target))
                    goals[agent.agent_id] = to_target / max(distance, 1e-9)
                    goal_speeds[agent.agent_id] = min(constants.AGENT_SPEED, distance / constants.CAPTURE_PERIOD)
                    goal_weights[agent.agent_id] = 1.0
            positions = np.array([agent.position for agent in agents])
            headings = np.array([agent.heading for agent in agents])
            speeds = np.array([agent.speed for agent in agents])
            positions, headings, speeds = flocking.flock(
                positions, headings, speeds, goals, goal_speeds, goal_weights, swarm_placement.calculate_adjacency(positions), random_generator,
                no_wind, velocity_noise, constants.CAPTURE_PERIOD, moving,
            )
            for agent, position, heading, speed, is_moving in zip(agents, positions, headings, speeds, moving):
                if is_moving:
                    agent.position, agent.heading, agent.speed = position, heading, float(speed)
        for agent in agents:
            agent.track.append(agent.position.copy())

def localize_at_start(terrain_map, drop_point, random_generator, swarm_size = None, on_search_step = None, leader_lowe_threshold = None,
                      wrong_fix_rate = 0.0, confirm = True):
    """Localize the swarm at A: drop, search, leaders confirmed by their followers, and the average consensus of the confirmed estimates (see the
    module docstring).

    The agents end where they hover after the search; these are their positions at the start of the flight. Every agent with an estimate hands its own
    estimate and its consensus value (its estimate of the center of the agents with an estimate) to the flight.

    Args:
        drop_point (numpy.ndarray): A, where the agents are dropped (x, y) in map pixels.
        swarm_size (int, optional): Number of agents. Defaults to constants.NUMBER_OF_AGENTS_ON_PATH.
        on_search_step (callable, optional): Called with the agents after every step (used by the visualization).
        leader_lowe_threshold, wrong_fix_rate, confirm: Degradation of the single-agent fixes and the reference without checks (run_search).

    Returns:
        dict: 'positions' (true positions of the agents at the end (N, 2), where the flight starts; simulation only), 'estimates' and
            'center_estimates' (every agent's own estimate and consensus value, None for an agent without an estimate), 'estimated_center' (the mean
            of the consensus values, None if no agent has an estimate; for the evaluation and the display), 'true_center' (the true center of the
            agents with an estimate, which it estimates; simulation only), 'duration' (seconds until every agent decided to end), 'search_agents' (the agents), 'leaders' (times an agent became a leader by its own fix), 'demoted' (leaders that
            were demoted), 'timed_out', 'unconfirmed' (True if an estimate rests on a leader accepted without confirmation), 'wrong_leaders' and
            'wrong_removed' (wrong leader fixes and how many were given up again, run_search) and 'wrong_estimates' (agents whose final estimate is
            farther than constants.WRONG_FIX_METERS from their true position; simulation only).
    """
    number_of_agents = constants.NUMBER_OF_AGENTS_ON_PATH if swarm_size is None else swarm_size
    agents = create_search_agents(number_of_agents, random_generator, drop_point)
    search = run_search(agents, terrain_map, random_generator, on_search_step, leader_lowe_threshold, wrong_fix_rate, confirm)
    positions = np.array([agent.position for agent in agents], dtype = np.float64)
    members = [agent for agent in agents if agent.consensus_value is not None]
    estimated_center = true_center = None
    if members:
        estimated_center = np.mean([agent.consensus_value for agent in members], axis = 0)
        true_center = np.mean([agent.position for agent in members], axis = 0)
    return {"positions": positions, "true_center": true_center, "estimated_center": estimated_center, "duration": search["duration"],
            "estimates": [None if agent.consensus_value is None else agent.estimate.copy() for agent in agents],
            "center_estimates": [None if agent.consensus_value is None else agent.consensus_value.copy() for agent in agents],
            "search_agents": agents, "leaders": search["leaders"], "demoted": search["demoted"], "timed_out": search["timed_out"],
            "unconfirmed": any(agent.is_unconfirmed for agent in agents), "wrong_leaders": search["wrong_leaders"],
            "wrong_removed": search["wrong_removed"], "wrong_estimates": sum(agent.estimate is not None and is_wrong(agent) for agent in agents)}
