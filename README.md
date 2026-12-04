# Swarm-Localization

Collective localization of an aerial swarm without GPS, by matching what the agents see against a known satellite map. This branch (`fcm-patterns`) implements **fuzzy feature pattern localization**: every agent contributes one feature of its photo, and the agents match the pattern of their features, with their measured relative positions, against the features of the whole map. The previous approach (VLAD tile classification with Dempster-Shafer fusion) lives on the `main` branch.

This README describes the repository, how the algorithms map to the code, and how to prepare and run everything. The algorithms themselves (codebook, matching, the pattern vote, the flight with its initial localization and the vote mode, parameters, results and open problems) are described in detail in `docs/fcm_patterns.md`. That document is kept locally; `docs/` is not part of the repository.

## What the code does

1. **Map codebook (offline).** RootSIFT features of every terrain map, reduced to the most repeatable feature of every view-sized window, each with a fuzzy c-means membership vector over 64 shared clusters and its distinctiveness (the Lowe ratio an agent can expect when it photographs the feature).
2. **Flight from A to B (simulation).** It has two parts:
   - **initial localization at A:** the agents are dropped as a random group and search by flocking without a goal. An agent whose feature passes the Lowe rule becomes a leader and suggests the most distinctive map features nearby; each neighbor checks the closest suggestion, and one that finds it leads its own neighbors. The confirmed leaders average their position estimates into the estimate of the swarm center;
   - **flight to B (vote mode):** the swarm flies to B as a flock. Every second the agents with usable features match their pattern and steer towards B, and the others follow their neighbors.

## Repository structure

```
src/                     all code (run every script from the repository root)
data/                    input images (git-ignored, see Data files)
  original_images/         grayscale terrain maps <terrain>_bw.png
  training_data/           ims_gray.npy, training images for the cluster centers
codebooks/               prepared map data (git-ignored, made by prepare_image_dataset.py)
results/fcm_patterns/    simulation results, one folder per experiment (git-ignored)
docs/                    local design documents (git-ignored)
requirements.txt         Python dependencies
```

### Modules

All parameters are in `src/constants.py`, with comments that explain them.

| Module | Role | Main contents |
|---|---|---|
| `constants.py` | every parameter of the pipeline and the simulation | |
| `download_dataset.py` | downloads the SpaceNet training images and converts them to `ims_gray.npy` | `convert_to_grayscale_and_save` |
| `prepare_image_dataset.py` | offline codebook preparation (5 steps, see [Prepare the codebooks](#prepare-the-codebooks)) | `train_and_save_centers`, `extract_and_save_map_features`, `calculate_and_save_repeat_counts`, `select_window_features`, `calculate_and_save_distinctiveness`, `prepare_terrain_codebooks` |
| `fuzzy_clustering.py` | fuzzy c-means training and memberships | `fuzzy_c_means`, `calculate_memberships` |
| `feature_repeatability.py` | repeat counts of map features in degraded copies of the map | `calculate_repeat_counts`, `find_repeated_keypoints` |
| `feature_distinctiveness.py` | expected Lowe ratio and match rate of every codebook feature in simulated agent photos | `calculate_distinctiveness` |
| `image_augmentation.py` | image degradations | `degrade_drone_photo` (simulated agent photo), `degrade_whole_image` (repeatability) |
| `utils.py` | RootSIFT conversion, CSV writing | `root_sift`, `write_results_to_csv` |
| `map_matching.py` | the codebook of one terrain as the agents use it | `TerrainMap` (with `expected_lowe_ratios`, `match_rates`): `match_descriptors` (nearest map feature and Lowe ratio), `calculate_memberships`, `find_candidates` (fuzzy overlap) |
| `search_agent.py` | one agent of the initial localization and the photo model | `take_photo`, `SearchAgent` (`capture`, `become_leader`, `follow`, `believed_position`, `predicted_position`, `check_target`, `become_relay`, `lead_provisional`, `lead_confirmed`, `release`) |
| `pattern_voting.py` | the pattern vote | `vote` |
| `initial_localization.py` | initial localization at A: drop, search, leaders and followers, consensus | `localize_at_start`, `run_search`, `rank_targets`, `publish_suggestions`, `claim_suggestions`, `find_link_components`, `keeps_connectivity`, `decide`, `confirm_chain`, `demote_chain`, `compare_with_confirmed_neighbor`, `confirm_agreeing_chains`, `run_consensus`, `spread_done_states`, `finish_at_time_limit` |
| `swarm_placement.py` | drop group and communication graph | `calculate_drop_positions`, `calculate_adjacency`, `is_connected` |
| `flocking.py` | the flocking rules of the search and the flight | `flock` |
| `swarm_flight.py` | flight from A to B, command-line runner, live visualization | `plan_path`, `capture_feature`, `FixChecker`, `estimate_reference_position`, `calculate_goal_weight`, `fly`, `run_flight_trial`, `run_flight_experiment`, `FlightView`, `visualize_flight` |

## How the algorithms are implemented

### Conventions

- **Coordinates** are map pixels (x, y) of the terrain image; 1 pixel is 2 m (`constants.METERS_PER_PIXEL`; 0.0031 m in lab demo mode). An agent's view is 79 x 63 px (`constants.AGENT_SIZE`; 50 x 50 px in lab demo mode).
- **True positions** are known only to the simulation, which uses them to take photos, move the agents and evaluate. Agents get their positions only from feature matches and measured relative positions, never from true positions or odometry.
- **Relative positions** between agents are taken as measured and exact (differences of true positions).
- **Seeds:** flight i of an experiment uses seed + i, so a run can be repeated exactly, and the results do not depend on the number of worker processes. Workers are forked after the terrain is loaded and share it.

### Offline: the codebook

`prepare_image_dataset.py` runs five steps and stores each result in `codebooks/`:

1. `train_and_save_centers` samples RootSIFT descriptors of the training images, initializes 64 centers with k-means and refines them with `fuzzy_clustering.fuzzy_c_means`.
2. `extract_and_save_map_features` runs SIFT on the whole terrain image and stores positions, SIFT metadata and RootSIFT descriptors.
3. `calculate_and_save_repeat_counts` degrades the whole map several times (`image_augmentation.degrade_whole_image`) and counts how often every map feature is found again (`feature_repeatability.calculate_repeat_counts`).
4. `prepare_terrain_codebooks` keeps the winner of every view-sized window (`select_window_features`) and calculates its memberships (`fuzzy_clustering.calculate_memberships`).
5. `calculate_and_save_distinctiveness` photographs every codebook feature 8 times with the simulated drone camera, the feature at a random place in the view (`feature_distinctiveness.calculate_distinctiveness`). A photo matches if a keypoint at the feature's place has the feature as its nearest codebook descriptor. The expected Lowe ratio is the median over the photos (1 for a photo that does not match), the match rate the share of matching photos.

At run time, `map_matching.TerrainMap` loads the codebook, the distinctiveness and the terrain image (the image only to simulate photos).

### Online building blocks

- **Photo:** `search_agent.take_photo` crops the view around a position, degrades it like a drone photo (`image_augmentation.degrade_drone_photo`), runs SIFT and returns keypoint positions, responses and RootSIFT descriptors.
- **Descriptor match:** `TerrainMap.match_descriptors` gives each descriptor its nearest codebook feature and Lowe ratio (chunked matrix products, partial sort).
- **Candidates:** `TerrainMap.calculate_memberships` and `TerrainMap.find_candidates` give the codebook features whose fuzzy overlap with the feature's memberships is above the threshold, with the overlaps as weights.
- **Pattern vote:** `pattern_voting.vote` takes the features' positions relative to a reference agent and their candidates, puts all candidate votes into a k-d tree, scores the places where votes of different agents agree, and returns the reference position and the agreeing agents.

### Flight from A to B

`swarm_flight.run_flight_trial`:

1. `plan_path` draws A and B.
2. `initial_localization.localize_at_start` localizes the swarm at A. `create_search_agents` drops the agents as a random group around A (`swarm_placement.calculate_drop_positions`), each with a random heading, and `run_search` advances all agents in synchronized steps of 0.5 s. In every step:
   - every searching agent takes a photo (`SearchAgent.capture`, its strongest feature); the matches are batched, and an agent whose Lowe ratio is below 0.7 and whose match is not one of its rejected fixes becomes a pending leader (`become_leader`);
   - every follower within 30 m of its suggestion (in its leader's frame, `believed_position`) hovers and checks it with up to 3 photos (`check_target`); a found suggestion makes the follower a leader of its own neighbors, provisional (`lead_provisional`) while the root of its chain (the leader whose own fix its estimate descends from, `SearchAgent.origin`) is pending, confirmed otherwise (`lead_confirmed`); three photos without it are a failure (the follower searches again, `release`); every result in a chain counts for its root;
   - `decide` confirms a pending root with its chain (`confirm_chain`) after 2 found checks and demotes it with its chain (`demote_chain`) after 2 failed ones (they search again, and the root does not accept the same fix again); a chain with a confirmed neighbor of another origin is decided at once (`compare_with_confirmed_neighbor`): confirmed if the difference of their estimates equals their relative position within 32 m, demoted otherwise; two agreeing pending chains that each have a found check confirm each other (`confirm_agreeing_chains`); a root without a chain that nobody can check any more gives its fix up and takes a suggestion;
   - every leader fills its list of 8 suggestions (`publish_suggestions`, from `rank_targets`: the most distinctive unused codebook features within 438 m of its estimate, so that a follower stays within its range, at least the minimum agent distance from hovering neighbors and from each other), and the searching agents and relays in range of a leader claim suggestions (`claim_suggestions`): one claim at a time within two hops (lowest id first, among agents that have a suggestion they may take); the claiming agent takes the closest suggestion that passes the **connectivity rule** (`find_link_components`: the components of its two-hop neighborhood without itself, at the agents' predicted positions, `SearchAgent.predicted_position`; `keeps_connectivity`: if it connects several components, it must stay within range of one agent of each, at the suggestion within range minus 60 m); without such a suggestion it hovers as a relay (`become_relay`), and after 20 s takes its estimate from a confirmed neighbor; a follower still on its way switches to a suggestion of a leader in range that is at least 100 m closer, and its old leader gets the old suggestion back;
   - `run_consensus` runs 5 iterations of the average consensus of the confirmed leaders (Metropolis weights), and after each `spread_done_states` floods whether every agent is done;
   - at the time limit (400 s), decided locally (`finish_at_time_limit`): a pending leader without a confirmed neighbor accepts its fix unconfirmed, and the remaining agents take estimates from their neighbors;
   - `flocking.flock` moves the searching agents without a goal and the followers towards their suggestions; the others hover.

   The search ends when every agent has heard, for 9 consecutive consensus iterations, that all agents are done (the swarm size is known), or 30 s after the time limit. `localize_at_start` returns the agents' positions (where the flight starts), every agent's own estimate and consensus value, their mean (the estimated center of the agents with an estimate, for the evaluation and the display), the duration and the number of leaders and demoted leaders.
3. `fly` is a generator that yields the state of the swarm after every 1 s step. In every observation:
   - `capture_feature` takes a photo and selects its most certain feature (lowest Lowe ratio);
   - `FixChecker.check` rejects fixes that jump farther than the agent can have flown;
   - `estimate_reference_position` runs the vote of the informed agents (memberships, candidates, `pattern_voting.vote`), and `fly` accepts it with enough agreeing agents and computes the center of their subpattern;
   - every informed agent gets the direction from that center to B, the weight `calculate_goal_weight` and a desired approach speed;
   - `flocking.flock` moves all agents (alignment, goal, cohesion, separation, speed limit, wind and velocity noise), with neighbors from `swarm_placement.calculate_adjacency`.

   A modeled processing time (`busy_until` in `fly`) decides whether an agent is still busy at the next observation. The flight stops when the subpattern center estimate is within the stop radius of B.
4. `run_flight_trial` turns the states into a row of `flight_summary.csv`. `visualize_flight` runs the same steps and draws them with `FlightView`.

### A task step by step

The calls of one flight, from the drop at A to the stop at B:

1. **Before the mission.** Every agent has the codebook of the terrain (`TerrainMap`) and the map position of B.
2. **Search at A.** `initial_localization.localize_at_start` drops the agents around A (`create_search_agents`), and `run_search` lets them flock without a goal: every 0.5 s each searching agent takes a photo (`SearchAgent.capture`). The first with a Lowe ratio below 0.7 becomes a leader (`become_leader`).
3. **Suggestions and checks.** The leader publishes the most distinctive codebook features within its range as suggestions (`publish_suggestions`). Each neighbor claims the closest one that keeps the swarm connected (`claim_suggestions`), flies there and checks it (`check_target`); a suggestion closer than the minimum agent distance to a neighbor that is not searching is not claimed (`is_place_free`), and a follower whose suggestion becomes blocked that way gives it up (`is_target_blocked`); a neighbor that is the only link between parts of the swarm and has no such suggestion hovers as a relay. A neighbor that finds its suggestion leads its own neighbors, provisionally while the leader is pending. Two found checks in the leader's chain confirm it and the chain (`decide`), as does an agreeing independent confirmed neighbor; two missed ones demote it with the chain, and they take suggestions from other leaders in range.
4. **Consensus and end.** The confirmed leaders average their position estimates with their confirmed neighbors (`run_consensus`) until all agree; the mean is the estimated swarm center. Every agent floods whether it is done (`spread_done_states`), and the initial localization ends when everyone has heard that all are done.
5. **Departure.** `fly` starts from where the agents hover. Every agent's fix-check reference is its own estimate, and it heads from its own consensus value towards B.
6. **Observation, every second.** `capture_feature` gives every agent that is not busy its most certain feature. An agent with a ratio below 0.9 is informed, and a fix with a ratio below 0.7 must pass `FixChecker.check`.
7. **Pattern vote.** With at least 4 informed agents, `estimate_reference_position` runs `pattern_voting.vote`. With at least 3 agreeing agents, `fly` computes the subpattern center.
8. **Steering.** Each informed agent gets the direction from the subpattern center to B with the weight `calculate_goal_weight(n)`, and `flocking.flock` moves all agents: alignment with the neighbors, cohesion, separation, wind and noise.
9. **Between observations** `flocking.flock` runs without new goals.
10. **Stop.** `fly` ends when the latest subpattern center estimate is within 75 m of B. `run_flight_trial` records whether the true center of those agents is within 100 m of B.

## Setup

Create a virtual environment at `.venv/` and install the dependencies (tested with Python 3.14). `kagglehub` and `joblib` are only needed for `src/download_dataset.py`, so install them separately if you use that script.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

### Data files

`data/` and `codebooks/` are git-ignored, so a fresh clone does not contain them. Get the files below from the project owner and copy them into the repository (`.gitkeep` files are already there):

```
data/
  original_images/
    city_bw.png  desert_bw.png  mountains_bw.png  rural_bw.png   <- grayscale terrain maps
  training_data/
    ims_gray.npy                 <- only needed to train the centers
```

If you do not have `ims_gray.npy`, create it with `.venv/bin/pip install kagglehub joblib` and `.venv/bin/python src/download_dataset.py`. The script downloads the `ims.np` file (about 5 GB, RGBA images) of the Kaggle dataset `sabermalek/spacenetsi` and writes the grayscale array of shape `(1260, 1024, 1024)` to `data/training_data/ims_gray.npy` (`ims_gray.np` is accepted too).

## Prepare the codebooks

```bash
.venv/bin/python src/prepare_image_dataset.py [--train] [--extract] [--repeatability] [--distinctiveness] [--training_m=<m>] [--membership_m=<m>] [--window_steps=<s>] [--lab_demo]
```

All options are listed in [Command-line options](#command-line-options). Steps 1-3 and 5 are slow and only run when their output is missing or when they are forced. Step 4 is fast and always runs. Step 5 takes about 5 minutes per terrain.

| step | output in `codebooks/` | runs when |
|---|---|---|
| 1. Train the centers | `fcm_centers.npz` | file is missing, or `--train` |
| 2. Calculate map features | `map_features_<terrain>.npz` | file is missing, or `--extract` |
| 3. Calculate repeatability | `map_repeatability_<terrain>.npz` | file is missing or does not fit the map features, or `--extract` or `--repeatability` |
| 4. Select features and calculate memberships | `fcm_codebook_<terrain>.npz` | always |
| 5. Calculate distinctiveness | `map_distinctiveness_<terrain>.npz` | file is missing or does not fit the codebook features, or `--distinctiveness` |

- `--training_m` sets the fuzzifier of the center training (default 1.1, `constants.TRAINING_FUZZIFIER`); changing it requires `--train`.
- `--membership_m` sets the fuzzifier of the memberships (default 1.5, `constants.MEMBERSHIP_FUZZIFIER`), and `--window_steps` the window step of the selection (default 5, `constants.WINDOW_STEPS`). Both only repeat step 4.

File contents:

- `fcm_centers.npz`: `centers` `(64, 128)` and `training_fuzzifier`.
- `map_features_<terrain>.npz`: for the N features of the map, `keypoints_xy` `(N, 2)`, `keypoints_meta` `(N, 3)` (SIFT size, angle, response), `descriptors` `(N, 128)` (RootSIFT) and `map_shape` (height, width).
- `map_repeatability_<terrain>.npz`: `repeat_counts` `(N,)` and `number_of_copies`.
- `map_distinctiveness_<terrain>.npz`: for the K codebook features, `expected_lowe_ratios` `(K,)`, `match_rates` `(K,)`, `keypoints_xy` `(K, 2)` (to check that they fit the codebook) and `number_of_photos`.
- `fcm_codebook_<terrain>.npz`, which the online stage needs together with the distinctiveness and the terrain image. For the K kept features: `keypoints_xy` `(K, 2)`, `descriptors` `(K, 128)`, `memberships` `(K, 64)`, `repeat_counts` `(K,)`, plus `centers`, `membership_fuzzifier`, `training_fuzzifier`, `window_steps`, `number_of_degraded_copies` and `map_shape`. A codebook made with an older version of step 4 must be prepared again, which only repeats step 4.

## Fly from A to B

```bash
.venv/bin/python src/swarm_flight.py [--experiment_name=<name>] [--terrains <terrain> ...] [--trials=<t>] [--seed=<s>] [--workers=<w>] [--swarm_size=<n>] [--flight_lowe_threshold=<value>] [--initial_lowe_threshold=<value>] [--wrong_fix_rate=<p>] [--false_check_rate=<p>] [--missed_check_rate=<p>] [--no_confirmation] [--no_observations] [--log_steps] [--lab_demo] [--assume_position | --assume_distance]
.venv/bin/python src/swarm_flight.py --visualize [--terrains <terrain>] [--seed=<s>] [--speedup=<x>] [--save_image=<file.png>] [--swarm_size=<n>] [--flight_lowe_threshold=<value>] [--initial_lowe_threshold=<value>] [--wrong_fix_rate=<p>] [--false_check_rate=<p>] [--missed_check_rate=<p>] [--no_confirmation] [--no_observations] [--lab_demo] [--assume_position | --assume_distance]
```

Defaults: experiment `flight`, all four terrains, 20 flights per terrain, seed 0, 1 worker, 9 agents. A, B and the wind follow from the flight's seed, so the same seed repeats the same flights.

All options are listed in [Command-line options](#command-line-options). The observation period, processing times, flocking gains and all other parameters are in `constants.py`.

### Lab demo

`--lab_demo` (also accepted by `src/prepare_image_dataset.py`, which then prepares only the lab codebook; run it once) replaces the terrains with a lab image:

- the only terrain is `lab_demo` (`data/original_images/lab_demo_bw.png`, 1357 x 1085 px covering 4.2 x 3.4 m, 0.0031 m per pixel, `constants.LAB_DEMO_METERS_PER_PIXEL`);
- the agent's view is 50 x 50 px (`constants.LAB_DEMO_AGENT_SIZE`) and the minimum distance between agents is 0.2 m (65 px);
- every other length in meters is multiplied by `constants.LENGTH_SCALE` (lab scale / terrain scale), so it covers the same number of pixels as on the terrains (for example the communication range is 250 px), and `AGENT_SPEED` stays in pixels per second;
- flights are shorter: A and B are at least 600 px apart (`constants.MIN_PATH_DISTANCE_METERS`) and keep a smaller distance from the border (`constants.PATH_MARGIN_METERS`, `constants.PATH_DROP_BORDER_PIXELS`);
- the in-flight Lowe threshold is 1.0 instead of 0.9 (tuned on 60 lab flights; the other pattern matching thresholds are unchanged, because changing them did not help or made the estimates less accurate);
- the visualization shows the whole image, without zooming in.

Reported distances are in real meters, so they are tiny (the console prints whole meters).

### Visualization

`--visualize` shows one flight (the first terrain given and the seed) live in an OpenCV window:

1. **Initial localization at A** (recorded first, then replayed zoomed in on the area the agents covered; the whole image in lab demo mode): every agent in its own color (the same in the flight) with its track, view, communication range (thin circle, 500 m; 250 px) and a label with its id and role (S searching, P pending leader, V provisional leader, L confirmed leader with a bold view, F follower, R relay, D estimate derived from a neighbor); the leaders' open suggestions as small circles in the leader's color, a line from every follower to its suggestion, the feature of each estimate (diamond) and the consensus values (magenta x). `q` skips the replay, space pauses.
2. **Result:** the agents, the estimated swarm center (bold orange), the true center (green circle), the error, the duration and the number of leaders and demoted leaders. Any key starts the flight, `q` quits.
3. **Flight:** the agents in their own colors with their views, communication ranges (thin circles) and headings (bold: informed in the last observation), the true track of the swarm center (green), an orange cross for every subpattern center estimate (bold when new, then fading), a wind dial, and a header with the time, the time since the last estimate and the estimate's error.

`--speedup` sets the playback speed relative to real time (default 5), `q` quits, space pauses, and `--save_image` saves the last frame.

### Results

`flight_summary.csv` in `results/fcm_patterns/<experiment_name>/` has one row per flight:

- the seed, swarm size, path length, and the error and duration of the initial localization, the number of agents that became leaders by their own fix, how many of them were demoted, whether the estimate rests on an unconfirmed leader, and (simulation only) the wrong leader fixes (more than 100 m off), how many of them were rejected again, how many checks an injected fault changed (false, missed) and how many agents end with a wrong estimate;
- whether the swarm arrived: it stopped, and the true center of the agents of its last subpattern estimate is within 100 m of B (`constants.ARRIVAL_TOLERANCE_METERS`);
- the flight time and the nominal one, the true distance of those agents from B at the end (`final_error_to_b_m`) and that of the whole swarm's center (`final_swarm_center_error_to_b_m`);
- the largest and mean distance from the straight path;
- the number of steps, of observations and of steps with an estimate, the median and 90th percentile estimate error, the estimates wrong by more than 100 m, the mean number of informed agents per observation, the longest time without an estimate and the median error of the position estimate over the flight;
- the smallest distance between two agents, the median and largest swarm radius, and the steps in which the communication graph was not connected;
- the number of fixes rejected as implausible (`rejected_fixes`) and the wind speed and direction.

## Command-line options

Run every script from the repository root. Options that are not listed are not accepted.

### `src/download_dataset.py`

| option | default | meaning |
|---|---|---|
| `--force` | off | Overwrite `data/training_data/ims_gray.npy` if it already exists. |

### `src/prepare_image_dataset.py`

| option | default | meaning |
|---|---|---|
| `--train` | off | Retrain the cluster centers (step 1) even if `codebooks/fcm_centers.npz` exists. |
| `--extract` | off | Recalculate the map features and their repeatability (steps 2 and 3) even if they exist. |
| `--repeatability` | off | Recalculate the repeatability of the map features (step 3) even if it exists. |
| `--distinctiveness` | off | Recalculate the distinctiveness of the codebook features (step 5) even if it exists. |
| `--training_m=<m>` | 1.1 | Fuzzifier of the center training (`constants.TRAINING_FUZZIFIER`). Only used when the centers are trained, so it needs `--train`. |
| `--membership_m=<m>` | 1.5 | Fuzzifier of the memberships of the codebook features (`constants.MEMBERSHIP_FUZZIFIER`). Only repeats step 4. |
| `--window_steps=<s>` | 5 | The selection window of the agent's view size moves by 1/s of its size (`constants.WINDOW_STEPS`). Only repeats step 4. |
| `--lab_demo` | off | Prepare only the lab demo codebook, with windows of the lab demo view (see [Lab demo](#lab-demo)). |

### `src/swarm_flight.py`

Experiment:

| option | default | meaning |
|---|---|---|
| `--experiment_name=<name>` | `flight` | Results go to `results/fcm_patterns/<name>/`. Ignored by `--visualize`. |
| `--terrains <terrain> ...` | all terrains | Terrains to simulate: `city`, `desert`, `mountains`, `rural` (`lab_demo` with `--lab_demo`). `--visualize` uses the first one. |
| `--trials=<t>` | 20 | Flights per terrain. Ignored by `--visualize`. |
| `--seed=<s>` | 0 | Seed of the first flight; flight i uses seed + i. A, B and the wind follow from the seed. |
| `--workers=<w>` | 1 | Worker processes that run flights in parallel. The results do not depend on it. Ignored by `--visualize`. |
| `--swarm_size=<n>` | 9 | Number of agents, any size of 1 or more. The drop disc grows with the square root of the size, and A and B keep more distance from the map border when the disc is wider than the border margin. A swarm of 1 runs the same algorithm as its own only participant. |
| `--log_steps` | off | Also write `flight_steps.csv`, one row per step (true and estimated position, estimate errors, informed agents). Ignored by `--visualize`. |
| `--lab_demo` | off | Simulate the lab image instead of the terrains (see [Lab demo](#lab-demo)). Needs the lab codebook from `prepare_image_dataset.py --lab_demo`. |

Algorithm (the two options exclude each other):

| option | default | meaning |
|---|---|---|
| `--assume_position` | on | Run the current algorithm, which assumes that agents know the relative position (distance and direction) of their neighbors. |
| `--assume_distance` | off | Reserved for an algorithm that assumes only distances between neighbors. Not implemented yet: the script exits with an error. |

Pattern matching:

| option | default | meaning |
|---|---|---|
| `--flight_lowe_threshold=<value>` | 0.9 (1.0 with `--lab_demo`) | Flight to B: Lowe ratio below which an agent is informed (`constants.FLIGHT_LOWE_RATIO_THRESHOLD`). |
| `--initial_lowe_threshold=<value>` | 0.7 | Initial localization: Lowe ratio below which a searching agent becomes a leader (`constants.LOWE_RATIO_THRESHOLD`). Higher values let the single-agent fixes be wrong more often. The fix check of the flight keeps 0.7. |

Tests of the initial localization (they act on the initial localization only):

| option | default | meaning |
|---|---|---|
| `--wrong_fix_rate=<p>` | 0 | Probability that a new leader's fix is replaced by a wrong one, at least 100 m off (`constants.WRONG_FIX_METERS`). |
| `--false_check_rate=<p>` | 0 | Probability that a follower's check reports its suggestion found where its photo does not show it; the follower then takes its believed position in the leader's frame as its estimate. Drawn once per check. |
| `--missed_check_rate=<p>` | 0 | Probability that a follower's check reports its suggestion not found, whatever its photos show. Drawn once per check. `--false_check_rate` and `--missed_check_rate` together must not exceed 1. |
| `--no_confirmation` | off | Reference without checks: every agent searches until its own fix and uses it unchecked. |

References and visualization:

| option | default | meaning |
|---|---|---|
| `--no_observations` | off | Reference without observations during the flight: the swarm keeps its initial heading towards B for the nominal duration. |
| `--visualize` | off | Show one flight live in a window (the first terrain and the seed) instead of running an experiment (see [Visualization](#visualization)). |
| `--speedup=<x>` | 5 | With `--visualize`: playback speed relative to real time. |
| `--save_image=<file.png>` | none | With `--visualize`: save the last frame to this file. |
