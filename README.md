# Swarm-Localization

Collective localization of an aerial swarm without GPS, by matching what the agents see against a known satellite map. This branch (`fcm-patterns`) implements **fuzzy feature pattern localization**: every agent contributes one feature of its photo, and the agents match the pattern of their features, with their measured relative positions, against the features of the whole map. The previous approach (VLAD tile classification with Dempster-Shafer fusion) lives on the `main` branch.

This README describes the repository, how the algorithms map to the code, and how to prepare and run everything. The algorithms themselves (codebook, matching, the pattern vote, the searching swarm, the flight in the vote mode, parameters, results and open problems) are described in detail in `docs/fcm_patterns.md`. That document is kept locally; `docs/` is not part of the repository.

## What the code does

1. **Map codebook (offline).** RootSIFT features of every terrain map, reduced to the most repeatable feature of every view-sized window, each with a fuzzy c-means membership vector over 64 shared clusters.
2. **Localization of a searching swarm (simulation).** Agents sweep their search cells, stop at a distinctive feature, and localize themselves with a pattern vote of the whole swarm and of every agent's neighborhood.
3. **Flight from A to B (simulation, vote mode).** The swarm localizes itself at A in the same way and flies to B as a flock. Every second the agents with usable features match their pattern and steer towards B, and the others follow their neighbors.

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
| `prepare_image_dataset.py` | offline codebook preparation (4 steps, see [Prepare the codebooks](#prepare-the-codebooks)) | `train_and_save_centers`, `extract_and_save_map_features`, `calculate_and_save_repeat_counts`, `select_window_features`, `prepare_terrain_codebooks` |
| `fuzzy_clustering.py` | fuzzy c-means training and memberships | `fuzzy_c_means`, `calculate_memberships` |
| `feature_repeatability.py` | repeat counts of map features in degraded copies of the map | `calculate_repeat_counts`, `find_repeated_keypoints` |
| `image_augmentation.py` | image degradations | `degrade_drone_photo` (simulated agent photo), `degrade_whole_image` (repeatability) |
| `utils.py` | RootSIFT conversion, CSV writing | `root_sift`, `write_results_to_csv` |
| `map_matching.py` | the codebook of one terrain as the agents use it | `TerrainMap`: `match_descriptors` (nearest map feature and Lowe ratio), `calculate_memberships`, `find_candidates` (fuzzy overlap) |
| `search_agent.py` | one searching agent and the photo model | `take_photo`, `calculate_lawnmower_path`, `SearchAgent` (`capture`, `consider`, `advance`, `give_up`, `observe`) |
| `pattern_voting.py` | the pattern vote | `vote` |
| `swarm_simulation.py` | localization of a searching swarm, command-line runner | `calculate_search_cells`, `run_search`, `vote_in_group`, `calculate_neighborhoods`, `run_subgroup_votes`, `run_trial`, `run_experiment` |
| `swarm_placement.py` | communication graph of the flying swarm | `calculate_adjacency`, `is_connected` |
| `swarm_flight.py` | flight from A to B, command-line runner, live visualization | `plan_path`, `localize_at_start`, `capture_feature`, `FixChecker`, `estimate_reference_position`, `calculate_goal_weight`, `flock`, `fly`, `run_flight_trial`, `run_flight_experiment`, `FlightView`, `visualize_flight` |

## How the algorithms are implemented

### Conventions

- **Coordinates** are map pixels (x, y) of the terrain image; 1 pixel is 2 m (`constants.METERS_PER_PIXEL`). An agent's view is 79 x 63 px (`constants.AGENT_SIZE`).
- **True positions** are known only to the simulation, which uses them to take photos, move the agents and evaluate. Agents get their positions only from feature matches and measured relative positions, never from true positions or odometry.
- **Relative positions** between agents are taken as measured and exact (differences of true positions).
- **Seeds:** trial i of an experiment uses seed + i, so a run can be repeated exactly, and the results do not depend on the number of worker processes. Workers are forked after the terrain is loaded and share it.

### Offline: the codebook

`prepare_image_dataset.py` runs four steps and stores each result in `codebooks/`:

1. `train_and_save_centers` samples RootSIFT descriptors of the training images, initializes 64 centers with k-means and refines them with `fuzzy_clustering.fuzzy_c_means`.
2. `extract_and_save_map_features` runs SIFT on the whole terrain image and stores positions, SIFT metadata and RootSIFT descriptors.
3. `calculate_and_save_repeat_counts` degrades the whole map several times (`image_augmentation.degrade_whole_image`) and counts how often every map feature is found again (`feature_repeatability.calculate_repeat_counts`).
4. `prepare_terrain_codebooks` keeps the winner of every view-sized window (`select_window_features`) and calculates its memberships (`fuzzy_clustering.calculate_memberships`).

At run time, `map_matching.TerrainMap` loads the codebook and the terrain image (the image only to simulate photos).

### Online building blocks

- **Photo:** `search_agent.take_photo` crops the view around a position, degrades it like a drone photo (`image_augmentation.degrade_drone_photo`), runs SIFT and returns keypoint positions, responses and RootSIFT descriptors.
- **Descriptor match:** `TerrainMap.match_descriptors` gives each descriptor its nearest codebook feature and Lowe ratio (chunked matrix products, partial sort).
- **Candidates:** `TerrainMap.calculate_memberships` and `TerrainMap.find_candidates` give the codebook features whose fuzzy overlap with the feature's memberships is above the threshold, with the overlaps as weights.
- **Pattern vote:** `pattern_voting.vote` takes the features' positions relative to a reference agent and their candidates, puts all candidate votes into a k-d tree, scores the places where votes of different agents agree, and returns the reference position and the agreeing agents.

### Searching swarm

`swarm_simulation.run_trial`:

1. `calculate_search_cells` builds the grid of search cells around a drop point, and every `SearchAgent` gets a lawnmower path (`calculate_lawnmower_path`).
2. `run_search` advances all agents in synchronized photo steps: `capture` takes the strongest feature of a photo, the matches of all agents are batched, and `consider` stops an agent when the Lowe ratio is below the threshold. `give_up` falls back on the best feature at the time limit.
3. `SearchAgent.observe` computes the agent's fix, memberships and candidates.
4. `vote_in_group` runs the full-swarm vote, and `run_subgroup_votes` the vote of every neighborhood (`calculate_neighborhoods`).

### Flight from A to B

`swarm_flight.run_flight_trial`:

1. `plan_path` draws A and B.
2. `localize_at_start` runs the search of `swarm_simulation` around A and the neighborhood votes, and returns the agents' positions at the end of the search (where the flight starts) and the median estimate of the swarm center.
3. `fly` is a generator that yields the state of the swarm after every 1 s step. In every observation:
   - `capture_feature` takes a photo and selects its most certain feature (lowest Lowe ratio);
   - `FixChecker.check` rejects fixes that jump farther than the agent can have flown;
   - `estimate_reference_position` runs the vote of the informed agents (memberships, candidates, `pattern_voting.vote`), and `fly` accepts it with enough agreeing agents and computes the center of their subpattern;
   - every informed agent gets the direction from that center to B, the weight `calculate_goal_weight` and a desired approach speed;
   - `flock` moves all agents (alignment, goal, cohesion, separation, speed limit, wind and velocity noise), with neighbors from `swarm_placement.calculate_adjacency`.

   A modeled processing time (`busy_until` in `fly`) decides whether an agent is still busy at the next observation. The flight stops when the subpattern center estimate is within the stop radius of B.
4. `run_flight_trial` turns the states into a row of `flight_summary.csv`. `visualize_flight` runs the same steps and draws them with `FlightView`.

### A task step by step

The calls of one flight, from the drop at A to the stop at B:

1. **Before the mission.** Every agent has the codebook of the terrain (`TerrainMap`) and the map position of B.
2. **Search at A.** `localize_at_start` builds the search cells around A, and `swarm_simulation.run_search` sweeps them: every 0.5 s each agent takes a photo (`SearchAgent.capture`), and stops at a feature with a Lowe ratio below 0.7 (`consider`) or gives up after 400 s (`give_up`).
3. **Initial localization.** `SearchAgent.observe` computes every agent's memberships and candidates. `vote_in_group` runs the vote of every agent's neighborhood, and the median of the resulting swarm center estimates is the initial estimate.
4. **Departure.** `fly` starts from the agents' search positions, heading from the estimated center towards B.
5. **Observation, every second.** `capture_feature` gives every agent that is not busy its most certain feature. An agent with a ratio below 0.9 is informed, and a fix with a ratio below 0.7 must pass `FixChecker.check`.
6. **Pattern vote.** With at least 4 informed agents, `estimate_reference_position` runs `pattern_voting.vote`. With at least 3 agreeing agents, `fly` computes the subpattern center.
7. **Steering.** Each informed agent gets the direction from the subpattern center to B with the weight `calculate_goal_weight(n)`, and `flock` moves all agents: alignment with the neighbors, cohesion, separation, wind and noise.
8. **Between observations** `flock` runs without new goals.
9. **Stop.** `fly` ends when the latest subpattern center estimate is within 75 m of B. `run_flight_trial` records whether the true center of those agents is within 100 m of B.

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
.venv/bin/python src/prepare_image_dataset.py [--train] [--extract] [--repeatability] [--training_m=<m>] [--membership_m=<m>] [--window_steps=<s>]
```

The first three steps are slow and only run when their output is missing or when they are forced. The fourth is fast and always runs.

| step | output in `codebooks/` | runs when |
|---|---|---|
| 1. Train the centers | `fcm_centers.npz` | file is missing, or `--train` |
| 2. Calculate map features | `map_features_<terrain>.npz` | file is missing, or `--extract` |
| 3. Calculate repeatability | `map_repeatability_<terrain>.npz` | file is missing or does not fit the map features, or `--extract` or `--repeatability` |
| 4. Select features and calculate memberships | `fcm_codebook_<terrain>.npz` | always |

- `--training_m` sets the fuzzifier of the center training (default 1.1, `constants.TRAINING_FUZZIFIER`); changing it requires `--train`.
- `--membership_m` sets the fuzzifier of the memberships (default 1.5, `constants.MEMBERSHIP_FUZZIFIER`), and `--window_steps` the window step of the selection (default 5, `constants.WINDOW_STEPS`). Both only repeat step 4.

File contents:

- `fcm_centers.npz`: `centers` `(64, 128)` and `training_fuzzifier`.
- `map_features_<terrain>.npz`: for the N features of the map, `keypoints_xy` `(N, 2)`, `keypoints_meta` `(N, 3)` (SIFT size, angle, response), `descriptors` `(N, 128)` (RootSIFT) and `map_shape` (height, width).
- `map_repeatability_<terrain>.npz`: `repeat_counts` `(N,)` and `number_of_copies`.
- `fcm_codebook_<terrain>.npz`, the only file the online stage needs besides the terrain image. For the K kept features: `keypoints_xy` `(K, 2)`, `descriptors` `(K, 128)`, `memberships` `(K, 64)`, `repeat_counts` `(K,)`, plus `centers`, `membership_fuzzifier`, `training_fuzzifier`, `window_steps`, `number_of_degraded_copies` and `map_shape`. A codebook made with an older version of step 4 must be prepared again, which only repeats step 4.

## Run the searching swarm

```bash
.venv/bin/python src/swarm_simulation.py [--experiment_name=<name>] [--terrains <terrain> ...] [--number_of_agents=<n>] [--trials=<t>] [--stop_threshold=<value>] [--seed=<s>] [--workers=<w>]
```

Defaults: experiment `default`, all four terrains, 25 agents (an even number or a perfect square), 100 trials per terrain, stop threshold 0.7 (Lowe ratio), seed 0, workers: number of cores minus one.

Results are appended to `results/fcm_patterns/<experiment_name>/`:

- `trial_summary.csv`: one row per trial. `swarm_correct` is True if every agent's final estimate is within 10 m (`constants.CORRECT_POSITION_TOLERANCE`) of its true position. It also records the median and maximum agent errors, the share of agents whose own match was correct, how many agents voted, agreed, fell back or never detected a feature, the first, half (ceil(n/2)-th) and last decision time of the agents, and whether any agent hit the 400 s limit.
- `agent_final_states.csv`: one row per agent, with its stop and decision time, the response and Lowe ratio of its selected feature, its true position, its own and final estimates with their errors, and whether it agreed with the swarm. The final estimates are those of the full-swarm vote.
- `subgroup_results.csv`: one row per neighborhood subgroup, with its center agent, its size, how many members voted and agreed, whether every member's estimate is within 10 m, the share of members within 10 m, the median member error, whether the center agent is within 10 m, the share of members whose own match was correct, and its decision time.

Errors are distances between estimated and true agent positions, in meters.

## Fly from A to B

```bash
.venv/bin/python src/swarm_flight.py [--experiment_name=<name>] [--terrains <terrain> ...] [--trials=<t>] [--seed=<s>] [--workers=<w>] [--swarm_size=<n>] [--lowe_threshold=<value>] [--no_observations] [--log_steps]
.venv/bin/python src/swarm_flight.py --visualize [--terrains <terrain>] [--seed=<s>] [--speedup=<x>] [--save_image=<file.png>] [--swarm_size=<n>] [--lowe_threshold=<value>] [--no_observations]
```

Defaults: experiment `flight`, all four terrains, 20 flights per terrain, seed 0, 1 worker, 9 agents. A, B and the wind follow from the flight's seed, so the same seed repeats the same flights.

- `--swarm_size` sets the number of agents (any size of 1 or more). The search grid around A then has some empty cells when the size is not even or a perfect square, and A and B keep more distance from the map border when the search area is wider than 1.5 km. A swarm of 1 runs exactly the same algorithm, as its own only participant.
- `--lowe_threshold` sets the Lowe ratio below which an agent is informed (default 0.9, `constants.FLIGHT_LOWE_RATIO_THRESHOLD`).
- `--no_observations` is a reference without observations during the flight: the swarm keeps its initial heading towards B for the nominal duration.
- `--log_steps` also writes `flight_steps.csv`, one row per step (true and estimated position, estimate errors, informed agents).
- The observation period, processing times, flocking gains and all other parameters are in `constants.py`.

### Visualization

`--visualize` shows one flight (the first terrain given and the seed) live in an OpenCV window:

1. **Search at A** (zoomed in on the search area): the search cells, every agent's track and view (light blue while searching, red when stopped at a feature, gray when it gave up) and its selected feature (diamond). `q` skips the animation, space pauses.
2. **Initial localization:** every agent's position estimate from its neighborhood vote (magenta), the swarm center estimates (thin orange), their median (bold orange) and the true center (green circle). Any key starts the flight, `q` quits.
3. **Flight:** the agents with their views and headings (red: informed in the last observation), the true track of the swarm center (green), an orange cross for every subpattern center estimate (bold when new, then fading), a wind dial, and a header with the time, the time since the last estimate and the estimate's error.

`--speedup` sets the playback speed relative to real time (default 5), `q` quits, space pauses, and `--save_image` saves the last frame.

### Results

`flight_summary.csv` in `results/fcm_patterns/<experiment_name>/` has one row per flight:

- the seed, swarm size, path length, and the error and duration of the initial localization;
- whether the swarm arrived: it stopped, and the true center of the agents of its last subpattern estimate is within 100 m of B (`constants.ARRIVAL_TOLERANCE_METERS`);
- the flight time and the nominal one, the true distance of those agents from B at the end (`final_error_to_b_m`) and that of the whole swarm's center (`final_swarm_center_error_to_b_m`);
- the largest and mean distance from the straight path;
- the number of steps, of observations and of steps with an estimate, the median and 90th percentile estimate error, the estimates wrong by more than 100 m, the mean number of informed agents per observation, the longest time without an estimate and the median error of the position estimate over the flight;
- the smallest distance between two agents, the median and largest swarm radius, and the steps in which the communication graph was not connected;
- the number of fixes rejected as implausible (`rejected_fixes`) and the wind speed and direction.
