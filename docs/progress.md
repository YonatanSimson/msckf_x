# Progress

Updated 2027-01-02. Details and reasons: [`mono-msckf-plan.md`](mono-msckf-plan.md).

**Goal (2026-12-30):** equal or better than OpenVINS, then on to stage 4 (pose graph, loop closure). Beating OpenVIO would
be nice but is not needed.

**Goal check passed (2026-12-30),** by a rule fixed before the runs (item 4 below). 51 recordings, 3 varied runs of both
systems. ATE over OpenVINS, geometric mean of medians:

| Dataset | ATE ratio | 90 % interval | Better on | Lost by OpenVINS | Yaw drift, deg per 100 m, ours / OpenVINS | Scale drift, %, ours / OpenVINS |
|---|---:|---:|---:|---:|---:|---:|
| EuRoC | 0.81x | 0.64 to 1.01 | 7 of 11 | 0 | 2.67 / 3.31 | 1.23 / 1.63 |
| TUM-VI | **0.58x** | 0.46 to 0.73 | 10 of 11 | 3 | 2.16 / 4.50 | 0.42 / 0.34 |
| UZH-FPV | 0.92x | 0.75 to 1.12 | 8 of 16 | 0 | 1.81 / 1.52 | 0.78 / 1.02 |
| LaMAria | **0.47x** | 0.32 to 0.69 | 8 of 10 | 0 | 1.15 / 1.86 | 0.78 / 1.42 |

- We lost no recording. TUM-VI and LaMAria are clearly better. EuRoC and UZH-FPV are equal or better: their intervals
  include 1
- **OpenVINS is better on** all six indoor 45 degree flights of UZH-FPV (1.25x to 1.79x) and on V2_03 (1.75x)
- **One correction after the first run:** OpenVINS's config advises another start threshold for TUM-VI room6, which we had
  not set, so it never started there. With it, room6 counts: TUM-VI went from 0.617x (10 recordings) to 0.582x (11)
- Every recording: [`results.md`](results.md#goal-check). The checked setting is now the default: of
  `msckf_run` (50 landmarks, FEJ after 0.5 m, bias sigma 0.1 around zero biases) and of the gates' front end
  (`KEEP_FEATURES` in `python/msckf_gates/common.py`). `--no-fej` also turns the landmarks off
- Studies on recordings without known biases give other numbers than before 2026-12-30: the wider bias sigma changes the
  start (UZH-FPV indoor_45_12: 0.361 to 0.331 m with nothing else changed). Compare new runs with new runs
- `tracker_eval` alone, the C++ library's options and the simulation keep their old defaults

## Results

ATE of msckf_x with 50 landmarks over that of each other system (below 1.0 ours is better). Geometric mean over the
sequences both finished, count in brackets. Ours is the median of 3 varied runs, the others one run. Ours lost none.

| Dataset | OpenVINS | sqrtVINS | OpenVIO | visloc | Ours, default |
|---|---:|---:|---:|---:|---:|
| EuRoC | 0.95x (11) | 0.98x (10) | **1.11x** (11) | **1.04x** (11) | 0.77x (11) |
| TUM-VI | 0.71x (10) | 0.51x (14) | **1.11x** (14) | 0.62x (14) | 0.70x (14) |
| UZH-FPV | 0.85x (16) | 0.70x (6) | 0.68x (16) | 0.85x (16) | 0.83x (16) |
| LaMAria, raw IMU, R_01 to R_03 | 0.60x (3) | 0.67x (2) | 0.70x (3) | 0.57x (3) | 0.94x (3) |
| LaMAria, corrected IMU, R_01 to R_13 | 0.52x (13) | 0.53x (11) | 0.92x (13) | 0.42x (12) | 0.97x (13) |

- **LaMAria R_11 to R_13 should not count here:** their ground truth covers only 13 to 18 of our poses. Without them:
  [`results.md`](results.md).
- Every sequence: `python -m msckf_gates.stage3_full_comparison` (report in `gate_out/stage3_full_comparison/`).
- OpenVINS lost 2 and did not start on 2 TUM-VI sequences. sqrtVINS has no result on 1 EuRoC and 10 UZH-FPV ones.
- Whole-run errors, so a later start is scored over less. OpenVINS starts 6 s after ours on EuRoC and UZH-FPV (median),
  18 to 44 s in the Machine Hall. visloc starts 0.5 to 3 s before ours.
- **On EuRoC ours is level with OpenVINS, not ahead.** Ours is better on 5 of 11. How much OpenVINS changes from run to
  run is not known. (Corrected: the 1.07x given here before came from an MH_04 run that stopped after 113 of 1615 poses.)
- **OpenVIO's lead on TUM-VI depends on the run.** One run gives 1.11x; a review with the median of 5 runs gives 1.00x
  (EuRoC 1.12x). Not yet in the comparison script. With so few sequences neither gap is statistically firm.
- With landmarks an image takes 7 ms (V1_02) to 11 ms (MH_05) on an idle machine.
- On EuRoC ours starts from ground-truth biases as prior and visloc from calibration biases. The others have none. It
  does not matter for ours: from zero biases it is at 0.96x OpenVINS, 0.98x sqrtVINS, 1.11x OpenVIO and 1.04x visloc.
- sqrtVINS lost LaMAria R_01, and R_06 with the corrected IMU. On LaMAria landmarks help some recordings
  and hurt others: R_08 2.03 to 0.85 m, R_12 8.1 to 12.3 m.
- Corrected LaMAria against OpenVIO is close: ours is better on 7 of 13. visloc lost R_10, but beats ours on the two
  longest, R_12 and R_13. Our noise setting there (x2, 1 px) was chosen on the same 13 recordings.
  OpenVINS and sqrtVINS ship no LaMAria config: they ran their EuRoC settings with the datasheet IMU noise.
- "Ours, default" is the default before 2026-12-30: no landmarks, no settled-velocity option and, except on LaMAria, no FEJ.
- The table is without `--settled-travel`, which came later.
- Weak spots with landmarks: V1_03, V2_02 and V2_03 (about 2x OpenVINS) and TUM-VI corridor2 (4x).

**Tracker study, EuRoC (11 sequences).** Median ATE with 50 landmarks over that of the current tracker:

| Tracker | V1_03, V2_02, V2_03 | All 11 |
|---|---:|---:|
| Current (Basalt flow, 0.2 px forward-backward check) | 1.00x | **1.00x** |
| Current with a 1.0 px check | 0.61x | 1.09x |
| Current with a 1.0 px check and a denser grid | 0.63x | 1.19x |
| Our OpenCV KLT | **0.51x** | 1.34x |

Longer tracks help the hard Vicon rooms and hurt the Machine Hall. Over all 41 sequences the 1.0 px check is level (0.99x)
and the KLT is worse (2.17x on TUM-VI with 3 runs lost, 1.40x on UZH-FPV). **Decision: the current tracker stays.**

**Do features get lost or drift?** EuRoC, scored with ground-truth poses (`msckf_gates.stage3_track_quality`):

| Tracker | Lost in view per image, hard Vicon / Machine Hall | Over 3 px off after 10 images, hard Vicon / Machine Hall |
|---|---:|---:|
| Ours (Basalt's; visloc the same) | 37 % / 8.6 % | **11 % / 7 %** |
| Ours with a 1.0 px check | 24 % / 4.5 % | 15 % / 10 % |
| Our OpenCV KLT | **19 % / 2.8 %** | 18 % / 12 % |
| OpenVIO, tracker only | 22 % / 6.3 % | 30 % / 16 % |
| OpenVIO with re-finding | 22 % / 5.6 % | 30 % / 17 % |
| OKVIS2 | 23 % / 14 %, of it 12 / 9 found again | 19 % / 9 % |

Ours drifts least and loses most in fast motion. The 0.2 px forward-backward check drops most of them. OKVIS2 finds more
than half of its lost features again.

**Night walks: a larger patch in noisy dark images (2027-01-02).** 11 px instead of 8, once the median brightness is below 15
of 255 **and** over half of the points are lost per image (averaged over 20 images). It ends above 30, or below 35 % lost. The
default of the gates' front end (`NIGHT_PATCH` in `python/msckf_gates/common.py`). ATE [m] / ARE [deg], geometric means of medians:

| Recordings | Runs each | 8 px | Dark alone | Dark and losing points | OpenVIO |
|---|---:|---:|---:|---:|---:|
| LaMAria sequence_4_10, 4_11 (night, fisheye) | 3 | 9.87 / 6.37 | 4.00 / 3.68 | **3.95 / 3.43** | 2.17 / 2.00 |
| EuRoC MH_04, MH_05 | 9 | **0.17** / 1.07 | 0.23 / **0.95** | **0.17** / 1.07 | |
| TUM-VI room4, slides1, slides2 | 3 | 0.26 / 2.42 | **0.19 / 2.33** | 0.26 / 2.42 | |

- From the study with the tracker inside `msckf_run` (`stage3_refinding`), not committed yet. Dark alone:
  `--dark-loss-above 0 --dark-loss-below 0`
- Identical to 8 px on all runs of MH_04, MH_05, R_05, R_09 and R_12
- The limits were chosen on these recordings, and only two of them are at night
- Limits for other recordings: `python/image_brightness.py` and `python/dark_loss_share.py`

## To do

- [x] Larger patch in noisy dark images: the default since 2027-01-02. The night walks' error falls to 0.4x
  - [x] The full benchmark with it (2027-01-02, one run each): no recording lost. The tracks of 54 of 62 recordings are
    identical to before. On the other 8 (V2_03, slides1 to 3, R_05, R_07, R_09, R_12), same filter on the old and the new
    tracks: ATE 1.00x with the defaults (0.95x to 1.06x), 1.04x without FEJ (slides3 1.43x). R_05, R_09 and R_12 were
    identical in the study above, here their tracks change a little
  - [ ] EuRoC with the defaults is 3.8 % worse than in the benchmark of 2026-12-31 (MH_02 0.08 to 0.13 m). On MH_02 the
    tracks are identical, so it is the filter: the motion states. One run each, repeat with varied runs
- [x] Long-lived landmarks: reviewed, committed (`28a9901`), full benchmark without regressions
- [x] Tracker or filter: OpenVIO's tracks in our filter. The front end causes most of the gap in the hard Vicon rooms
- [x] Tracker study on EuRoC
- [x] Tracker study on TUM-VI and UZH-FPV
- [ ] Find why longer tracks hurt the Machine Hall
- [x] Choose the tracker, one for all datasets: the current one
- [x] Full comparison with OpenVINS, sqrtVINS, OpenVIO and visloc
  - [x] EuRoC, TUM-VI, UZH-FPV
  - [x] Ours on EuRoC also without ground-truth biases
  - [x] LaMAria with raw IMU, 3 recordings
  - [x] LaMAria with corrected IMU, 13 recordings
- [x] Measure lost and drifting features against Basalt, visloc, OKVIS2 and OpenVIO
- [x] Window of 20 images and 150 landmarks: 0.92x on EuRoC, 1.00x on TUM-VI, 0.99x on UZH-FPV, but 43 ms per image on
  MH_05 instead of 11. 11 images and 50 landmarks stay
- [x] Tracker options that lose fewer features (with landmarks), ATE over that of the current tracker: 0.88x on EuRoC,
  0.87x on TUM-VI, 1.05x on UZH-FPV. Level with OpenVIO on the first two
- [x] They are the default since 2026-12-30: rotation and UZH-FPV's 45 degree flights (1.17x) get worse
- [ ] Find why landmarks make the filter overconfident (yaw NEES 0.8 to 4.6 on EuRoC). `--landmark-drift` widens the
  uncertainty but costs accuracy (1.10x)
- [x] Review the tracker study, track quality and comparison code
- [x] Landmarks are the default since 2026-12-30
- [ ] Simulation gate: fails on fast rotation only. Since 2026-12-30 it tests the default setting, and the camera's position
  in the IMU frame against the filter's own claim instead of 1 mm (50 runs of 60 s, NEES of 3 dof, so 3 is right):

  | | Position error, before to now | Position NEES | Camera position NEES |
  |---|---:|---:|---:|
  | Handheld | 4.8 to **2.8 cm** | 3.3 | 2.9 |
  | Fast rotation | 8.0 to **6.5 cm** | **4.2, fails** (6.5 before) | **3.7, fails** (4.4 before) |
  | Survey cart, reported only, EuRoC's camera | 0.39 m | 31.6 | 7.3 |
  | Survey cart, reported only, 1080p fisheye (since 2026-12-31) | **0.05 m** | 7.6 | 3.0 |

- [ ] **The simulated survey cart, before stage 4.** There is no recorded cart data yet, so this is simulation only
  - [x] Start from static initialization, as a real cart at rest (`msckf_sim_eval --static-start`, the gate's cart). Before,
    it started with a drawn velocity error, and that caused the runaway runs. 50 runs, 60 s, about 45 m. "Too sure from":
    when the position NEES leaves its band, after the start (`stage3_sim`, still with EuRoC's camera):

    | Start | Setting | Position RMSE | Median | Worst | Position NEES (3 is right) | Too sure from |
    |---|---|---:|---:|---:|---:|---:|
    | drawn errors | defaults | 38.6 m | 0.50 m | 273 m | 1186 | |
    | static | defaults | 0.39 m | 0.18 m | 1.9 m | 31.6 | 7.5 s |
    | static | landmarks, no FEJ | **0.25 m** | 0.19 m | 0.8 m | 684 | 3.6 s |
    | static | FEJ, no landmarks | 6.9 m | 2.7 m | 20 m | 188 | 13.0 s |
    | static | no FEJ, no landmarks | 0.64 m | 0.42 m | 1.4 m | **3.3** | 30.9 s, slightly |

  - Landmarks and FEJ go wrong at different times, so probably for different reasons. FEJ without landmarks still drifts
    far: 14 of 50 runs end more than 5 m off
  - Landmarks without FEJ are too sure in every scenario (position NEES 26 handheld, 45 fast rotation). With FEJ, once
    settled, handheld is honest (3.3)
  - [x] What the straight does to the biases. At rest the gyro bias is found, but a horizontal accelerometer bias looks
    like a tilt (0.1 m/s² like 0.58 degrees) until the first turn. With the biases nearly known at the start (20 runs):
    FEJ without landmarks 7.5 to 1.7 m, defaults 0.27 to 0.28 m. So the hidden biases explain most of what goes wrong with FEJ
    alone, but not why the defaults are too sure
  - [x] Which landmarks do the harm: **the ones near the direction of travel, which barely move in the image.** 50 runs,
    60 s, all with the defaults otherwise (`stage3_sim_landmarks --lens euroc`, 22 settings; the main ones here):

    | Landmarks | Position RMSE | Worst | Position NEES (3 is right) | Too sure from |
    |---|---:|---:|---:|---:|
    | Defaults (50, the oldest tracks first) | 0.39 m | 1.94 m | 31.6 | 7.5 s |
    | Any 20 | 0.28 m | 0.95 m | 22.5 | 8.2 s |
    | None within 30 degrees of travel | 0.18 m | 0.50 m | 6.5 | 25.1 s |
    | Only those that moved 20 px or more in the window | 0.17 m | 0.36 m | 5.3 | 12.8 s |
    | Only those that moved 40 px or more | 0.82 m | 4.87 m | 19.9 | 19.1 s |
    | The 20 that moved most | 0.17 m | 0.41 m | 5.4 | 13.1 s |
    | The 30 that moved most | 0.16 m | 0.42 m | 7.2 | 13.6 s |
    | Straight travel: no new landmarks within 20 degrees | 0.21 m | 0.68 m | 10.5 | 8.9 s |
    | Straight travel: ignore all features within 20 degrees | 0.16 m | 0.53 m | 10.3 | 13.7 s |
    | Straight travel: ignore all within 30 degrees | 0.21 m | 0.94 m | 6.1 | 25.6 s |
    | **Ignore all within 20 degrees, and the 30 that moved most** | **0.16 m** | **0.35 m** | 6.7 | 23.5 s |

    - It is not that fewer landmarks are held: the 30 degree rule holds 44 on the straight, the defaults 24
    - Movement is counted without the camera's rotation. A fixed limit is risky (40 px), a preference needs none. On real
      recordings a fixed parallax limit was already worse (Dropped, below)
    - 22 settings on the same 50 runs: small differences between the best may be luck
    - Not explained: 10 degrees is worse than the defaults (0.53 m), and the landmarks near the direction of travel look
      honest one by one
    - Not solved: the NEES is still about twice what it should be. With the best setting it builds up after the straight
  - [x] **Straight travel is a third motion state,** next to standing still (zero-velocity update) and any other motion.
    `StraightTravelDetector`: net rotation and speed change over 1 s, from the IMU, with other limits to enter than to
    leave. The direction of travel and the camera model give the circle to ignore. In a 40 s simulated run it held on over
    95 % of the cruising part of the straights and never in the U-turn. Off by default (`msckf_sim_eval --travel-cone`)
  - [x] Driving backwards: features move towards the travel point instead of away from it. No scenario had this. New:
    `msckf_sim_eval --rear-camera`, the same drives seen by a camera that looks back. 50 runs, 60 s
    (`stage3_sim_landmarks --lens euroc --camera rear`):

    | Landmarks | RMSE, forwards / backwards | Worst | Position NEES (3 is right) | Too sure from |
    |---|---:|---:|---:|---:|
    | Defaults | 0.39 / **0.14 m** | 1.94 / 0.35 m | 31.6 / **4.3** | 7.5 / 26.2 s |
    | The 30 that moved most | 0.16 / 0.13 m | 0.42 / 0.34 m | 7.2 / 5.4 | 13.6 / 25.8 s |
    | Ignore all within 20 degrees | 0.16 / 0.13 m | 0.53 / 0.28 m | 10.3 / 4.7 | 13.7 / 26.1 s |
    | Both | 0.16 / 0.13 m | 0.35 / 0.33 m | 6.7 / 6.5 | 23.5 / 25.4 s |

    - **Backwards the defaults are fine,** though more of their landmarks are near the direction of travel. The new settings
      change little there
    - So being near the direction of travel is not the harm in itself. Likely it is joining there: backwards a point joins
      close by, after a large movement, and its depth is known to 0.7 %. Forwards it joins far off with a poor depth, which
      FEJ then freezes. Not shown yet. To test: let a landmark join by how well its depth is known (item 5 below)
  - [x] **With the camera meant for the cart** (150 degrees across, equidistant, 1920 x 1080, 1 px of noise) **the defaults
    are off by 0.06 m instead of 0.39 m.** All of the above used EuRoC's lens (752 x 480, 93 degrees). The scene is thinned
    so both see about as many points (`stage3_sim_landmarks`). 50 runs, 60 s. It is now the camera of the simulated cart:

    | Lens | Landmarks | RMSE, forwards / backwards | Worst | Position NEES (3 is right) | Too sure from |
    |---|---|---:|---:|---:|---:|
    | EuRoC | defaults | 0.39 / 0.14 m | 1.94 / 0.35 m | 31.6 / 4.3 | 7.5 / 26.2 s |
    | Fisheye 752 x 480 | defaults | 0.17 m / not run | 0.66 m | 24.2 | 12.1 s |
    | Fisheye 1080p | defaults | **0.06** / 0.07 m | 0.19 / 0.15 m | 7.7 / 6.8 | 17.1 / 25.4 s |
    | Fisheye 1080p | the 30 that moved most | 0.06 / 0.07 m | 0.18 / 0.23 m | 4.7 / 8.0 | 25.3 / 25.4 s |
    | Fisheye 1080p | ignore all within 20 degrees | **0.04** / 0.06 m | 0.10 / 0.19 m | 6.1 / 6.3 | 25.2 / 25.5 s |
    | Fisheye 1080p | both | 0.07 / 0.06 m | 0.15 / 0.33 m | 6.7 / 5.7 | 25.3 / 25.8 s |
    | 4K, best case | defaults | 0.08 m / not run | 0.50 m | 6.4 | 24.9 s |
    | 4K, best case | ignore all within 20 degrees | 0.04 m / not run | 0.19 m | 4.6 | 25.4 s |

    - The wide view alone more than halves the error, with coarser pixels than EuRoC's. The finer pixels bring the rest
    - The view matters more than the choice of landmarks. Ignoring the 20 degrees still helps forwards, and the filter then
      stays honest on the whole first straight
    - Left: too sure from about 25 s on, around the first turn, in every setting that is honest until then
    - 4K is simulated as 1080p with 0.5 px of noise, so with a tracker as good in 4K pixels. The median halves (0.04 to
      0.02 m with the defaults), but the RMSE does not fall: one run (15) is 0.50 m off,
      the next worst 0.06 m. Run 15 is the worst at 1080p too (0.19 m)
    - The simulated tracker is as good at every pixel. A real fisheye is less sharp at the edge
  - [ ] Our pixel limits (tracker checks, grid, the stop detector's 3 px and 0.7 px) were chosen on images 640 to 752 wide.
    Check them, and the tracker's time, at 1080p and 4K before the first real recording
  - [x] **A whole survey: 0.24 m off after 11 minutes, from a moving start 0.23 m.** New scenario `survey`:
    20 m x 20 m, 21 passes 0.9 to 1.1 m apart, 1 m/s, 0.5 m/s in the turns, at rest only at the start. The turns follow a
    bicycle model (wheelbase 1 m, 45 degrees of steering, IMU 0.5 m before the rear axle: assumed), swing out first, and
    leave the area by 1 m at most. Everything changes smoothly. The defaults, 20 runs, each on its own path
    (`stage3_sim_landmarks --scenario survey --start rest|moving --only defaults --runs 20`, `plot_survey_path`):

    | Start | RMSE at the end | Median | Worst | Position NEES, first straight / whole run (3 is right) | Too sure from |
    |---|---:|---:|---:|---:|---:|
    | At rest | 0.24 m | 0.13 m | 0.61 m | 3.2 / 5.9 | 21.9 s |
    | Moving, 8 s into the drive | 0.23 m | 0.13 m | 0.55 m | 10.9 / 7.4 | the start |

    - Until 2027-01-02 all 20 runs drove one path: 0.19 m (worst 0.34) and 0.14 m (worst 0.26). That said too little about
      other paths. The next two points come from that one path
    - From rest the error is 0.22 m after the first pass, 0.10 m at 60 s, and grows slowly from there. The first turn
      brings the orientation error from 0.9 to 0.1 degrees: it separates the tilt from the accelerometer bias
    - A moving start is too sure at first (position NEES 19 at 20 s) and recovers: 5.4 at 120 s, 3.3 at the end
    - The start makes no difference to the error at the end. From a moving start the filter is too sure already on the
      first straight
    - The scoring puts the start in the simulation's frame. The filter's own origin and heading are arbitrary
  - [x] The start alone, at rest and moving (`stage1b_survey_start --min-window 0.5|1.25`, 100 drives, 700 starts, biases
    off by 0.01 rad/s and 0.1 m/s²). The filter starts on 0.5 s of data at least; 1.25 s was tried:

    | The cart is | Success in 5 s, 0.5 / 1.25 s | Time, median | Speed error, median | Worst | Off by more than 20 % |
    |---|---:|---:|---:|---:|---:|
    | At rest | 100 / 100 % | 0.5 / 1.25 s | 0 / 0 | 0 / 0.02 m/s | 0 / 0 % |
    | On a pass | 95 / 92 % | 1.0 / 1.5 s | 0.055 / 0.034 m/s | 1.03 / 0.38 m/s | 13 / **6 %** |
    | In or near a turn | 95 / 93 % | 1.0 / 1.25 s | 0.037 / 0.025 m/s | 0.24 / 0.26 m/s | 16 / **6 %** |

  - [x] **Figure-8, handheld and on a drone.** Handheld (`stage3_sim`, scenario `figure8`), defaults, 50 runs of 60 s:
    0.040 m RMSE, worst 0.074 m, position NEES 3.2, orientation 3.0. The filter never calls it straight. The new scenario
    `drone`: FPV, fisheye pitched up 45 degrees, take-off from rest, 20 loops of 16 m x 8 m with varying height, landing near
    the start, 222 s (`plot_drone_path`). Only its motion states are checked so far, not its accuracy
  - [x] **The motion states (still, straight, dynamic) are a benchmark:** `stage3_state_machine`. Every true stay of 2 s or
    more must be followed: from 1.2 s after its start to 0.5 s before its end, with gaps of 0.2 s at most.

    | Followed | Still | Straight | Dynamic |
    |---|---:|---:|---:|
    | Simulation, 6 scenarios, 5 runs each, a path per run | 16 of 16 | 43 of 43 | 51 of 51 |
    | EuRoC | 8 of 11 | 4 of 4 | 97 of 97 |
    | UZH-FPV | none | none | 20 of 20 |
    | TUM-VI | none | none | 91 of 91 |
    | LaMAria | none | 1 of 1 | 416 of 416 |

    - No image is called still while the truth moves, on 51 recordings. Since 2027-01-02 this counts every image that
      clearly moves, also in slow bends and straight ahead. Only EuRoC really tests that: UZH-FPV's stops are all
      outside its ground truth, and on TUM-VI and LaMAria the filter never stops
    - UZH-FPV is never called straight (16 flights). After a hard landing the filter must stop within 3 s of the
      last hit, which is read from the IMU file. All 7 that can be judged pass. indoor_forward_6 and indoor_45_13 end
      sooner than that and show no stop: reported, not gated
    - TUM-VI is called straight in its corridors and slides recordings, 1.5 to 4 s at a time (median), 11 s at most. There
      is no ground truth there, but our own path is straight to 1 %
    - All 11 EuRoC stops are entered. Three have a gap of 0.75 to 1 s or end that much early: the drone stays within
      1 to 3 mm but tilts by a few tenths of a degree. The benchmark records these, it does not fail on them
    - The truth counts as still up to 0.3 degrees a second. It was 1.7 at first, which called tilting drones still
    - Simulated with 0.3 px of noise: at the usual 1 px, points at rest jump by the stop detector's limit
  - [x] What the check found, now fixed. ATE over the version before, 3 varied runs each: 0.975x on EuRoC (90 % interval 0.96
    to 0.99), 0.989x on UZH-FPV, 1.000x on TUM-VI and LaMAria:
    - **A hard landing was never seen as a stop** (indoor_forward_7: 16.8 m of drift in the last 8 s). The hit is clipped
      at the sensor's 16 g, the filter believes it moves at 1.6 m/s, and a stop was refused above 0.5 m/s. Now a hit above
      60 m/s² in the last 10 s excuses a fast state, if the estimated speed also jumped by more than 0.3 m/s (every landing:
      0.5 or more). Without the jump, a car that drives on over a pothole could be held as still (`test_landing`). The
      27 EuRoC and UZH-FPV trajectories stay identical. 3 s instead of 10 cuts the stop of indoor_forward_3 short
    - Without any speed limit a device in steady travel past a far scene is held as still: 5.4 m off after 6 s in a
      simulated case, 0.04 m with the limit. The review found this, no recording showed it
    - **Resting was called straight** in 7 places on UZH-FPV. At rest the IMU reads as in steady travel, so a wrong speed
      was enough. Images that rest now rule it out
    - **Stops broke off.** Vibration looked like a departure, and the limit on drift was too tight for staying in a stop
      (1 px, now 2). Vibration is measured in the older half of the window, or a gentle take-off would count as vibration
  - [ ] **Clipped hits:** raise the IMU noise for samples at the sensor's limit (16 g, 2000 degrees a second) and next to
    them. Until the stop the filter claims its speed to 0.02 m/s while it is 1.6 m/s off, so it rejects good points. Test: a
    clipped hard landing, and a bounce after which the drone flies on
  - [x] **Ignoring features on straights is an option for carts and cars** (`--travel-cone 20`), off by default (decided
    2026-12-31): while driving straight, features within 20 degrees of travel, ahead and behind, are ignored. The state itself
    is always detected and reported
    - On recordings no firm gain, 3 varied runs each (`stage3_straight_travel`): ATE 0.99x on EuRoC, 0.96x on LaMAria (90 %
      interval 0.91 to 1.00), 1.00x on UZH-FPV, which never flies straight, and 1.06x on TUM-VI (0.95 to 1.20)
    - Walking, it is a gamble: slides1 gets worse in all 3 runs (0.58 to 1.15 m, straight 20 % of the time), slides3 better
      (0.91 to 0.57 m)
    - On the simulated cart it helps, mostly forwards (`stage3_sim_landmarks`, defaults and "straight state, ignore 20 deg",
      1080p fisheye). All runs of a row drove one path, so this is not comparable with the survey table above:

    | Drive | Runs | RMSE, on / off | Worst | Position NEES (3 is right) | Too sure from |
    |---|---:|---:|---:|---:|---:|
    | Forwards, 60 s | 50 | **0.04** / 0.06 m | 0.10 / 0.19 m | 6.1 / 7.7 | 25.2 / 17.1 s |
    | Backwards, 60 s | 50 | 0.06 / 0.07 m | 0.19 / 0.15 m | 6.3 / 6.8 | 25.5 / 25.4 s |
    | Survey, 485 m | 20 | 0.18 / 0.19 m | 0.33 / 0.34 m | **3.9** / 5.8 | 22.7 / 21.9 s |

  - [ ] Accuracy of the simulated drone
  - [ ] 1.25 s for the first window: test it on the real recordings, where it delays every start
  - [ ] Why the filter gets too sure in the first turn, and after a moving start. Not needed for stage 4: the pose graph
    needs the uncertainty of each step between keyframes. Measure that there
  - [ ] The cart's real wheelbase, steering limit and camera position
  - [ ] The same settings on EuRoC, TUM-VI, UZH-FPV and LaMAria, before any of it becomes a default. Needs the options in
    `msckf_run`. Log how often the state holds and how many features are left
  - [ ] If the state flickers or misses straights there: one Viterbi decision between the three states, where the price of
    a switch is the hysteresis. Live it can only take the best state so far. It must match today's stop detector
  - [ ] Find why FEJ without landmarks is still 3 times worse than neither, also with known biases
- [ ] TUM-VI corridor2 and UZH-FPV indoor_45_9: 3.8x and 2.9x worse than with the old gated setting (one run each). Without
  FEJ and landmarks but with the new tracker and biases, corridor2 is 2.9x worse too, so there it is mostly not the
  landmarks. On indoor_45_9 it mostly is (2.4x in the same benchmark)

**With the candidate tracker** `--settled-travel 0.5` gives 0.865x on EuRoC, 0.883x on TUM-VI and 1.072x on UZH-FPV (ATE
over the current tracker without the wait; 0.877x, 0.873x and 1.048x without the wait). Against the other systems, with
ARE and NEES: [`results.md`](results.md).

**On LaMAria** the wait changes the ATE by less than 1 % (13 recordings with corrected IMU, 3 raw, both trackers). The
candidate tracker is about 5 % worse there with corrected IMU: confirm with `stage3_stored_runs` once LaMAria's dataset
support is in.

**Next, in this order.** One change at a time, each with its own test and benchmark:

1. [x] FEJ and landmarks wait for real motion after a rest (`--settled-travel 0.5`, m; at most 10 s without the
   zero-velocity update). ATE 0.965x on EuRoC (V1_03 0.150 to 0.105 m, the others level on average), 1.009x on UZH-FPV, 0.996x on TUM-VI. The yaw NEES falls
   on all three. The default since 2026-12-30
2. [x] Drift by condition (`scripts/run_conditions.sh`, EuRoC, TUM-VI, UZH-FPV; RMS over stretches all systems have).
   Yaw drift in 20 s, by the share of our features that survive an image, without UZH-FPV's indoor 45 degree flights
   (their camera calibration is off, below):

   | Features that survive | Stretches | msckf_x | OpenVINS | OpenVIO | visloc |
   |---|---:|---:|---:|---:|---:|
   | 60 to 80 % | 22 | 0.80 deg | 1.98 deg | 0.93 deg | 0.94 deg |
   | 80 to 90 % | 42 | 0.66 deg | 1.08 deg | 0.69 deg | 2.04 deg |
   | 90 to 95 % | 24 | 0.34 deg | 0.88 deg | 0.42 deg | 0.43 deg |

   - **Yaw drift grows as features are lost,** about twofold here. Too few stretches (8) under 60 % to tell. With the 45
     degree flights that group shows 2.77 deg, but that is mostly their calibration. No clear trend with the turn rate
   - Scale does not follow it
   - **The claimed yaw drift is too small in every group:** mostly 2 to 3 times (1.5 to 8 in 20 s), easy groups too. So
     the cause is not only the fast turns. Part of it is how it is measured: ground-truth jitter raises the real drift,
     and variance that shrinks counts as no claim
   - Distance to the scene is not measured: the runs do not record it
   - **UZH-FPV's indoor 45 degree flights drift one way,** ours, OpenVIO and visloc alike, OpenVINS not. The published
     image center is the likely cause (`scripts/run_intrinsics_study.sh`). OpenVINS refines the camera while it runs. Our
     filter with the changes it made on the other flights of the rig, ATE over the published camera, medians of 3 runs:

     | Camera | Indoor 45 (6) | Indoor forward (6) | Outdoor forward (3) |
     |---|---:|---:|---:|
     | All of the change | 0.732x | 1.243x | 0.987x |
     | Center only | **0.629x** | **0.934x** | **0.928x** |
     | Opposite change | 1.783x | 1.267x | 1.099x |

     Mean yaw drift per 5 s on indoor 45: +0.87 deg published, +0.20 center only, +2.06 opposite. The forward gains are
     small and may be noise
   - [x] So: refine the image center in the filter (`--image-center-sigma`, px). **Built, stays off by default:** it did not
     keep EuRoC level. `scripts/run_calibration_states.sh`, start sigma 3 px, medians of 3 runs, candidate tracker:

     | Recordings | ATE over a fixed center | Better on | Spread of the center between recordings over its claimed sigma (x, y) |
     |---|---:|---:|---:|
     | UZH-FPV indoor 45 | **0.690x** | 5 of 6 | 2.2, 2.7 |
     | UZH-FPV outdoor forward | 0.886x | 2 of 3 | 1.7, 1.0 |
     | UZH-FPV outdoor 45 | 1.002x | 0 of 1 | - |
     | UZH-FPV indoor forward | 1.039x | 2 of 6 | 4.1, 1.9 |
     | TUM-VI | 0.895x (0.996x without corridor3) | 9 of 14 | 2.3, 2.0 |
     | EuRoC | **1.058x** | 4 of 11 | 5.5, 3.3 |

     - **Indoor 45: the published center is likely off to the right.** All six flights say so with both trackers: -1.2 to
       -3.3 px with the candidate, -1.3 to -5.8 px with the current one (0.771x, 6 of 6). With a fixed center the filter
       turns the camera instead: +0.54 deg about its vertical axis on average, +0.10 with the center free. A roll of about
       -0.5 deg stays, so the center may not be all that is wrong
     - **The published UZH-FPV calibrations differ in quality.** Kalibr's mean camera-IMU reprojection error: 1.0 px indoor
       45, 0.6 indoor forward, 0.4 outdoor 45, 0.2 outdoor forward. Outdoor 45 has its center 9 px (left camera) and 15 px
       (right) from indoor 45's. On indoor forward the filter turns the camera by +0.19 to +0.26 deg on all six flights,
       about the published outdoor forward value (+0.21 deg)
     - **The claimed sigma is too small on real data,** honest in simulation. EuRoC V1_01 and V2_01 end 5.3 and 5.4 px off
       at a claimed 0.3. The estimate is no calibration
     - Ruled out as the cause: the start value (a center moved by 5 px ends at the same place), landmarks, FEJ, white noise,
       and tracks that slide at random (simulated up to 0.2 px per image: 0.6 px off at most). The tracker matters: V1_01
       gives +5.3 px with the candidate and +2.3 with the current one. Likely a tracker error that depends on the motion,
       which may also make the claimed yaw drift too small. Not shown yet
     - The initialization keeps the published center
3. [x] Fast turns: match to the detection image when the features move fast. **Tried and dropped,** the code is not kept.
   EuRoC, over the candidate tracker, medians of 3 runs:

   | Version | Hard Vicon (3) | Machine Hall (5) | All (11) |
   |---|---:|---:|---:|
   | Only for features about to be lost | 0.98x | 1.15x | 1.05x |
   | All features, after an image that moved over 10 px | 0.97x | 1.06x | 1.05x |
   | Over 20 px | 1.07x | 1.11x | 1.09x |
   | Over 30 px | 1.15x | 1.04x | 1.06x |
   | Over 10 px, without the epipolar check there | 0.83x | 1.13x | 1.03x |
   | Over 20 px, without the epipolar check there | 0.99x | 1.08x | 1.04x |

   - **More features survive, but most of the extra ones are wrong.** V2_03, 64 to 76 s: 63 % survive an image when all are
     matched to the detection image, 14 % with the candidate. Against the ground truth, 67 % of their observations (tracks
     of 5 or more) are over 2 px off and 32 % over 5 px, against 7 % and 0 % for the candidate, whose few long tracks are
     mostly from the slower parts. The epipolar check drops about half of the survivors, rightly
   - So survival alone does not judge a tracker. Measure the error against the ground truth with it
   - Position drifts less in the hard Vicon rooms (0.068 against 0.105 m in 5 s, everything matched to the detection image),
     yaw more (0.37 against 0.31 deg)
   - **One ATE per sequence is noisier than the 3 runs show.** The 30 px version changes 4 % of the images of V2_02, and
     its ATE rises by 30 %. Varying the IMU noise does not vary the tracks
4. [x] Goal check: equal to or better than OpenVINS? **Passed,** results at the top. `scripts/run_goal_check.sh`. **The rule, fixed before the runs**
   (`python/msckf_gates/goal_rule.py`):

   - Three runs per recording and system. A run is lost when it fails or diverges, when its position error is over a tenth
     of the path, when it covers less than half of the recording's time, or when it stops more than 5 % of that time before
     the end. A lost run counts as an infinite error
   - Recordings count or not by their ground truth alone: poses at most 0.1 s apart (median) and at 100 images or more.
     This leaves out LaMAria R_11 to R_13
   - We pass on a dataset when we lose no recording (two of three runs) and the geometric mean of our median ATE over
     OpenVINS's is at most 1.0x. Recordings that OpenVINS loses are named and not in the ratio
   - The goal is reached when we pass on EuRoC, TUM-VI, UZH-FPV and LaMAria (corrected IMU, R_01 to R_10)
   - Reported, not in the rule: 90 % interval of the ratio, yaw drift, scale error, scale drift

   One setting of ours everywhere: 50 landmarks, FEJ after 0.5 m, the candidate tracker, image center fixed, IMU biases
   from zero with a sigma of 0.1. IMU and pixel noise are per dataset, as OpenVINS's configs are. Both systems repeat a
   run exactly, so both are varied: IMU noise x0.9 and x1.1, and our detection grid (2 px) or OpenVINS's number of points
   (5 %). What still favors one side: our setting was chosen on the same recordings, partly on EuRoC. OpenVINS skips the
   first 15 to 40 s of the Machine Hall, as its launch file advises, and has no config of its own for LaMAria
5. [ ] Choose landmarks by quality. Today the oldest tracks win. On the simulated cart those that moved most are better
   (0.39 to 0.16 m, above); real recordings next. Spread them over the image, prefer a well-determined
   depth, keep some far ones for the heading. A landmark's first estimate is frozen for FEJ when it is added, at 1 degree
   of parallax or more, so a poor depth stays.
   - [ ] First measure how far depths move after that, against the parallax at the start
   - [ ] Then OpenVIO's depth check (depth uncertainty over depth): add the landmark later, once its depth is good. Until
     then its track updates the window
6. [ ] Eject landmarks whose errors stay much larger than the others'. The chi-square gate rarely fires at 2 px
7. [ ] Gyro prediction in the tracker for fast turns, with the filter's bias. Loosen the backward check only there
8. [ ] Epipolar check that a plane or a pure rotation cannot fool: count how often the 8-point fit is degenerate, then
   the gyro's rotation and 2 points. A homography is the fallback

The goal check passed, so 5 to 8 are not needed before stage 4.

**Ideas to check later:**

- [ ] Before stage 4: the filter claims too little yaw drift (EuRoC 0.33 deg against a real 0.91).
  It starts nearly certain of its yaw, so most of what it claims is drift. Find the cause, do not just inflate it.
  The image center shows the same: start with tracker errors that depend on the motion
- [ ] What the filter claims for its scale drift: from the covariance, no scale state today. Real one: about 1 %
- [ ] Correct the time offset of UZH-FPV's ground truth, for all systems alike (8 to 17 ms indoors)
- [ ] Keyframe-like window: keep some older, well-spaced clones for more baseline at the same size (as visloc does)
- [ ] Lower gyro noise with 1 px: 0.86x on EuRoC in a review, the best of about 18 settings. Needs TUM-VI and UZH-FPV
- [ ] UZH-FPV: why the 45 degree and the forward flights want different gyro noise
- [ ] TUM-VI corridor2 and slides3: worse than OpenVINS and OpenVIO, cause unknown
- [ ] Re-find lost landmarks (needs the filter's prediction in the tracker)
- [ ] Brightness correction in the tracker
- [ ] Huber weights instead of accept or reject

**Dropped:** larger windows, more landmarks, `--landmark-drift`, a looser backward check everywhere, a fixed 5 or 10 degree
parallax for landmarks (1.13x and 1.15x in the review).
