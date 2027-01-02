# Mono MSCKF from scratch — implementation plan

Oct 5, 2026 · Yonatan

## Status

Updated as work progresses. Decisions that changed a section below are recorded in that section.

| Date | Stage | Done | Commit |
| --- | --- | --- | --- |
| 2026-10-10 | 0 | Build skeleton (CMake, FetchContent for Sophus/GoogleTest), conventions tests, four camera models | a05b88b |
| 2026-10-10 | 0 | Basalt cross-check, simulator, RK4 nominal propagation | 2f44cf0 |
| 2026-10-10 | 0 | Evaluation harness (`msckf_eval`) | 3ee5177 |
| 2026-10-10 | 0 | Omni-radtan model (shared radtan code), AprilGrid detector and `calib_reproj` (`msckf_calib`), TUM-VI reprojection gate, `python/` tools. Stage 0 complete | b1883a8 |
| 2026-10-10 | 1a | Static initialization, `static_init_eval`, EuRoC IMU reader; gate scripts (`scripts/`, `python/msckf_gates/`) | 08ffd04 |
| 2026-10-11 | 1 | IMU preintegration (GTSAM cross-check), minimal KLT tracker and its evaluation; Basalt flow adopted (vendored `BasaltFlowTracker`, checked against Basalt); `tracker_compare`; benchmark runner (`scripts/run_benchmarks.sh`, `~/benchmark/<date-time>/`) | 2be8886 |
| 2026-10-11 | 1 | Stage 1 tracker gate on the vendored Basalt flow (FAIL: checkerboard aliasing on TartanAir, room1 > 2 px; deferred), TartanAir gross-error overlay | 7ca7e9d |
| 2026-10-11 | 1b | Dynamic initialization (sqrtVINS paper: feature-less linear solve, refinement with landmarks, keyframes, scale gate), retry pipeline with static and in-place starts; sim car and pushed cart, KITTI raw; `dynamic_init_eval`, `play_init.py`. Stage 1b gate PASS | 3bcae91 |
| 2026-10-11 | 1b | RMSE gate, no-refinement hand-off, triplet scale equations (off), stillness at the 90th percentile | c911ab7 |
| 2026-10-11 | 3 | MSCKF core (`src/filter/`): state, propagation with FEJ, cloning with t_d, feature update (nullspace, chi-square, QR, Joseph), sliding window; shared `geometry/triangulation`; `msckf_sim_eval`, `stage3_sim` gate. Handheld consistent; cart overconfident (see Stage 3 "Progress") | 77ba820 |
| 2026-10-12 | 3 | Review fixes: `stage3_sim` consistency on the share of epochs in the band (≥ 90 %), propagation refuses targets before the state time, nullspace projection in place, shared `maxRayAngleDeg` | 54698d0 |
| 2026-10-12 | 1b | Init review fixes: featureless init refuses < 6 equations, IMU must cover the window, linear hand-off covariance rederived, refinement covariance inverted once | 6d006eb |
| 2026-10-12 | — | Plan: Stage 3 status, benchmark after the review fixes | 8debcea |
| 2026-10-17 | 3 | Anchored inverse depth triangulation; equation audit vs the plan artifact (Stage 3 "Equation audit") | f94d01c |
| 2026-10-17 | 1b | LaMAria R_01–R_03 in the Stage 1b benchmark; triangulation review fixes | d79bf21 |
| 2026-10-17 | 3 | Features linearized in anchored inverse depth, points at infinity kept | 0ad58af |
| 2026-10-17 | 1b, 3 | Review fixes for d79bf21 and 0ad58af (MPS pGT duplicate poses, NaN counts as worse in `benchmark_compare`); LaMAria on `/mnt/c` | 7982490 |
| 2026-10-17 | 3 | Observability check of the linearization (`msckf_observability`, gate `stage3_observability` PASS): FEJ keeps the 4 unobservable directions | c40cf69 |
| 2026-10-17 | 3 | Review fixes: the observability gate uses the filter's own transitions (`Phi_last`), no-FEJ control | 0c04edf |
| 2026-10-17 | 3 | MSCKF on real data (`msckf_run`, gate `stage3_real`: EuRoC MH_01–05, TUM-VI room1, LaMAria R_01–03); max_clones sweep (11 kept); shared `sequences.py` | c9d4771 |
| 2026-10-18 | 3 | Review fixes: IMU feeding for slow IMUs, per-run failures in `stage3_real`, FEJ and no-FEJ both reported (no-FEJ 3–5× better on EuRoC); OpenVINS docs comparison | c40dd0e |
| 2026-10-19 | 3 | FEJ audit (equations and code, read-only): FEJ correct; its cost is the initialization transient frozen into the first clones (Stage 3 "FEJ audit"). Plan moved to `docs/`, equations document corrected (Section 7.9 added). Decision: FEJ off for the first test sweep | — |
| 2026-12-30 | 3 | Goal check against OpenVINS passed, rule fixed before the runs: ATE 0.81x EuRoC, 0.58x TUM-VI, 0.92x UZH-FPV, 0.47x LaMAria, no recording lost (`progress.md`). The setting is now the default (`msckf_run`, the gates' front end). Still open: the simulation gate fails | 99b05cd |
| 2026-12-30 | 3 | Decision: the simulated cart starts from static initialization, not from a drawn velocity error. With the defaults no run runs away any more (worst 273 to 1.9 m). Open: overconfident with landmarks (from 3.6 s) and with FEJ (from 13 s) | — |
| 2026-12-31 | 3 | Decision: the simulated cart sees through a 150 degree equidistant fisheye at 1080p, not EuRoC's camera (0.39 to 0.06 m after 60 s). New `survey` scenario (20 m x 20 m, bicycle model), static and moving starts: 0.19 and 0.14 m after 485 m. Straight travel state and landmark selection rules built, off by default. `stage1b_dynamic_init`'s simulated cart changes camera too, so its older numbers are not comparable. Open: too sure from the first turn on | — |
| 2026-12-31 | later | Decision: the odometry's origin and heading are arbitrary; it is judged by its drift from them only. The true position and heading belong to a multi-map phase, after the pose graph and loop closure of stage 4 | — |
| 2026-12-31 | 3 | Decision: a benchmark checks that the motion state (still, straight, dynamic) follows the truth (`stage3_state_machine`), in simulation and on every recording. Above 0.5 m/s a stop is accepted only after a recent hit: hard landings corrupt the speed. Resting images rule out straight travel. Clipped accelerometer hits get more IMU noise next | — |
| 2026-12-31 | 3 | Decision: ignoring the features near the direction of travel on straights stays off by default; `--travel-cone 20` turns it on for carts and cars. On the simulated survey the filter is more honest with it (position NEES 5.8 to 3.9), but walking (TUM-VI slides1) the ATE doubles | — |
| 2027-01-02 | 3 | Decision: in dark images that lose over half of their points, the tracker uses an 11 px patch instead of 8 (`NIGHT_PATCH`, on by default in the gates). LaMAria's two night walks: 9.87 to 3.95 m. Darkness alone is not enough: MH_04 and MH_05 got a third worse. Full benchmark: ATE 1.00x on the 8 of 62 recordings it touches | — |
| 2027-01-02 | 3 | Review fixes, motion states and survey: a hit excuses a fast state only if the speed also jumped (0.3 m/s), false stops are counted on every clearly moving image, landing times come from the IMU file, "straight" means without turns, every simulated run has its own path. Survey 0.24 m from rest, 0.23 m from a moving start (one path before: 0.19 and 0.14). `stage3_sim`'s gate stays on one path, to stay comparable | — |

### Handover (2026-12-26)

**Session 2026-12-26: the zero-velocity update was the main EuRoC gap.** Details and numbers: Stage 3 "Zero-velocity update: results". EuRoC went from 3.5x to 1.35x OpenVINS's published ATE, with no divergence, and FEJ no longer costs accuracy there. This supersedes, below: "V1_02 fails in the front end" (it was the stop at its start), "FEJ hurts on real data", and the 2026-10-19 sweep table. Next, in order:
1. Initialization from zero biases: fixed for starts at rest (Stage 1b "Cold start"). Open: a cold start in motion, where the gyro bias must come from the images.
2. UZH-FPV: fixed by its IMU noise, not by tracking (Stage 3 "UZH-FPV: the IMU noise"). This supersedes, below, every claim that short tracks cause its divergences. Gyro-aided prediction is shelved until accuracy needs it. Open: recheck the x4 inflation on EuRoC, TUM-VI and LaMAria.
3. (Superseded 2026-12-30: started from static initialization the defaults no longer diverge, `progress.md`.) The simulated cart still diverges, and the zero-velocity update does not fix it.
4. (Superseded 2026-12-30: FEJ with landmarks, once settled, is the default.) FEJ stays off by default: with the start and the noise fixed it is level on EuRoC and worse on UZH-FPV.

#### Previous handover (2026-10-19)

Read this, then the Stage 3 section, before continuing. The latest commit is 20ab076; the staged changes (2026-10-19, below) add the Fisheye624 camera model, the full real-data coverage and the baselines.

**Session 2026-10-19 (user requests, all done unless marked):**
- **FEJ on/off:** both `stage3_sim` and `stage3_real` run every scenario / sequence with and without FEJ. `stage3_real` now gates the no-FEJ run (the user's setting for the first sweep) and reports FEJ; `stage3_sim` gates FEJ as before.
- **Benchmark coverage = everything on disk** (user: "no need to download data we already have"; what is missing may be fetched, and on 2026-10-20 the user chose TUM-VI rooms 3–6, corridor 1–5 and slides 1–3, ~33 GB, `scripts/data/fetch_tumvi.sh`, extracted in the background; the gates skip TUM-VI sequences not on disk yet): EuRoC all 11 (Stage 1b keeps gating on MH_01–05, where it was tuned), TUM-VI room1 and room2 (plus the 12 above once extracted), the 16 UZH-FPV Snapdragon sequences with ground truth (outdoor_45_1 re-extracted on 2026-10-20), LaMAria R_01–R_03 on the pinhole export and on the raw fisheye (user: "I want lamaria on the fisheye"). `python/msckf_gates/sequences.py` holds the lists.
- **Fisheye624** (Project Aria's model) added to the camera models, with the Stage 0 gates and a projectaria_tools cross-check (Stage 0, camera table). `python/lamaria_fisheye_to_euroc.py` exports the SLAM cameras from the VRS; projectaria-tools is a dependency in `python/pyproject.toml`.
- **UZH-FPV converter** `python/uzh_fpv_to_euroc.py`; Kalibr's `timeshift_cam_imu` is read and applied in `msckf_run` (Datasets).
- **Baselines without reading their code:** OpenVINS and sqrtVINS cloned to `~/work/non_commercial/` (the user's clean-room fence), built in a user-space ROS1 (RoboStack) and run as binaries by `stage3_baselines`; published EuRoC numbers in `msckf_gates/baselines.py`. See Stage 3 "Baselines, run as binaries".

**Full sweep (`gate_out/stage3_real`, no FEJ, ATE RMSE after position + yaw alignment):**

| Dataset | Result |
| --- | --- |
| EuRoC MH_01–05 | 2.60 / 0.84 / 0.29 / 0.36 / 0.31 m (unchanged) |
| EuRoC V1_01–03 | 0.13 / **diverged** / 0.13 m |
| EuRoC V2_01–03 | 0.10 / 0.19 / 0.43 m |
| TUM-VI room1, room2 | 0.058 / 0.112 m |
| UZH-FPV (16) | 13 diverge; indoor_forward_3 9.3 m over 278 m, outdoor_forward_1 30.4 m over 230 m, outdoor_forward_3 26.8 m over 677 m, outdoor_45_1 13.2 m over 131 m |
| LaMAria pinhole R_01–03 | 0.19 / 0.91 / 0.30 m |
| LaMAria fisheye R_01–03 | 0.13 / 0.73 / 0.34 m (FEJ: 0.12 / 0.57 / 0.33 m) |
| vs published mono ATE, geometric mean over EuRoC | 6.3× OpenVINS, 6.8× sqrtVINS (100× with FEJ) |
| vs measured mono ATE, geometric mean over the 29 sequences OpenVINS ran | 103× (the 14 divergences dominate; on the sequences we survive, 0.7–3× OpenVINS) |

The gate FAILs on 15 divergences (14 plus outdoor_45_1 at 13.2 m, 10 % of its 131 m). **UZH-FPV and V1_02 fail in the front end, not the filter:** the tracks are plentiful (median 126 per frame) but last 2.8 frames on average (V1_02: 3.7; V1_01: 10.5), too short to triangulate, so the filter runs on 0–16 features and drifts off. More pyramid levels do not help (5 levels: 1.7 frames). This is Stage 2's deferred gyro-aided prediction (the plan's first Stage 2 item), now measurable on 13 sequences. The baselines run on the same data for comparison (OpenVINS mono on EuRoC so far: MH_01 0.079 m, MH_02 0.105 m, MH_03 0.129 m, MH_05 0.478 m, V1_02 0.067 m, V2_01 0.115 m, MH_04 diverged from a 0 s start; the benchmark now skips the launch file's recommended bag starts on the Machine Hall).

**Where things stand:**
- **Stage 0:** complete.
- **Stage 1a (static init):** gate PASS.
- **Stage 1b (dynamic init, sqrtVINS paper):** gate PASS on the retry pipeline, which tries static, then in place, then dynamic.
- **Stage 1 tracker gate:** FAIL, deferred by the user. It fails on repeating-pattern aliasing (checkerboard, AprilGrid) and on large motion without prediction.
- **Stage 3 (MSCKF):** runs on simulation (`stage3_sim`: handheld consistent; fast rotation and cart overconfident with FEJ) and on every real sequence on disk (`stage3_real`, table above; FEJ audited 2026-10-19: equations and code correct, the penalty is the initialization transient, Stage 3 "FEJ audit"; the sweep gates the no-FEJ run, user decision). `stage3_observability` PASS. Baselines measured by `stage3_baselines`.
- **Stage 3 equation audit (2026-10-17):** nine deviations from the plan artifact, listed in Stage 3 "Equation audit"; open ones are the error-state order, the missing ESKF reset Jacobian, non-FEJ extrinsic and bias Jacobians, and short tracks dropped at marginalization. Triangulation now uses anchored inverse depth (user decision, 2026-10-17).
- **Stage 1's full milestone:** the success criterion "VIO ATE over the next 10 s" needs the Stage 3 filter. Init results are judged on the hand-off state until then.
- **Benchmarks:** full run `~/benchmark/2026-10-19_234546` (this session's changes, staged) against the previous runs: 0 regressions, 0 degraded (stage3_real: 15 improved, 353 new metrics from the new sequences and baseline ratios); 201/201 unit tests. FAILs: `stage3_real` (14 divergences, all front-end track length: UZH-FPV ×13, V1_02), `stage3_sim` (known: handheld extrinsic translation 2.7 mm vs 1 mm; fast rotation FEJ NEES in band 88 % / 0.6 % vs 90 %), `stage3_baselines` (reported FAIL only because it had no gated check; it now gates on OpenVINS runs), `stage1_tracker` and `basalt_flow_check` (known, deferred). The follow-up run `~/benchmark/2026-10-20_011648` (`stage3_baselines` + `stage3_real` together, all 16 UZH-FPV sequences) is the one to quote for the measured ratios: 0 regressions; its 73 "degradations" are 70 back-end timings (the two benchmarks shared the CPU) and OpenVINS's own MH_04 result moving between runs (0.156 → 0.043 m; found later: that run stopped after 113 of 1615 poses), which moved our ratio. `stage3_baselines` FAILs there on OpenVINS's three LaMAria runs: its EuRoC template uses the static initializer and LaMAria never rests; the generated config now turns its dynamic initializer on, results in Stage 3 "Baselines".

**The user's working rules** (also in `~/.claude/CLAUDE.md` and the repo's `CLAUDE.md`):
- **Git:** never `git commit` or `git push` (nor amend, rebase, tag or force-push). Stage, then propose a commit message ending with the Co-Authored-By line. The user commits and pushes.
- **Clean room:**
  - Never open GPL code (OpenVINS, VINS-Mono, ORB-SLAM3).
  - sqrtVINS is LGPL, and its code must never be read: **paper only** (arXiv 2510.10346; the HTML version is readable with a web fetch).
  - BSD code (Basalt, GTSAM, COLMAP, OKVIS2-X core) may be read for mechanics.
- **Python:** lint as you go with black, isort, flake8 `--max-line-length 120` and mypy (config in `python/pyproject.toml`). Run Python with `~/.venv/msckf/bin/python`.
- **Scripts:** analyses, downloads and gates are committed scripts in `python/` or `scripts/`; no throwaway scripts. Reuse existing code.
- **Display:** video with OpenCV imshow, images with matplotlib TkAgg or eog. Under WSL, set `DISPLAY=:0`. `python/viz.py`'s `FrameSink` handles windows (click to pause) and falls back to mp4 without a display.
- **Errors:** report and gate error metrics as **RMSE**, not medians; latencies such as time to init may stay medians.
- **Init goal:** sqrtVINS-style init; the user found it the most robust. On a cart driving a boustrophedon it "works the best out of any other option". Deviations from the paper are gaps to close or to justify.
- **Calibrations:** use published calibrations; no re-calibration side quests. Support only the camera models our data uses.
- **Plan:** keep this plan updated at every milestone, with decisions and measured numbers.

**How to run:**
- Build and test: `cmake --build build -j8`, then `cd build && ctest` (175 tests). There is no sudo; dependencies come through FetchContent.
- Gates: `scripts/run_gates.sh`, or a single gate as `python python/msckf_gates/stage1b_dynamic_init.py`, which writes `gate_out/<gate>/report.md`.
- Benchmarks: `scripts/run_benchmarks.sh` (see above).
- Init tools:
  - `build/dynamic_init_eval euroc|sim …` (options in its header comment: `--restart`, `--refine`, `--triplets`, `--sim-pixel-noise`, …).
  - `python python/play_init.py room1 [--cam cam1] [--t0 0]`: plays init attempts with gravity plumb lines and speed.
- Filter tools:
  - `build/msckf_run --euroc DIR --tracks tracks.csv --out DIR …` (real data; options in its header comment: `--bias gt`, `--clones`, `--no-fej`); `stage3_real` runs it on every sequence with the cached Stage 1b tracks.
  - `build/msckf_sim_eval` (Monte Carlo NEES, `stage3_sim`), `build/msckf_observability` (`stage3_observability`).
- Front-end tools:
  - `build/tracker_eval` (modes: tracks, tartanair, …; `--tracker basalt`);
  - `python/play_tracks.py` (TUM-VI, TartanAir gross errors);
  - `python/tracker_compare.py` (AprilGrid truth).
- Basalt pybind (used by `tracker_compare` and `basalt_flow_check`): the build in `~/work/basalt` (uncommitted pybind additions there), built static.

**Key code:**
- Initialization, in `include/msckf/init/` and `src/init/`:
  - `static_init`: Stage 1a.
  - `featureless_init`: the paper's linear solve, keyframes, least-squares covariance, and the optional triplet equations.
  - `init_refinement`: Gauss-Newton with landmarks and the joint covariance.
  - `dynamic_init`: the retry pipeline (static, in place, linear, refinement or linear hand-off, scale gate).
- Filter, in `include/msckf/filter/` and `src/filter/`: `filter_state` (state, clones with first estimates), `propagator` (RK4 mean, FEJ transition), `feature_update` (anchored inverse depth linearization, nullspace, χ², QR, Joseph), `msckf` (the window), `observability`, `sim_run`.
- Real-data sequences shared by the gates: `python/msckf_gates/sequences.py`.
- Front end: `include/msckf/vision/basalt_flow.h` and `src/vision/basalt_flow.cpp`, the vendored Basalt flow (BSD notice).
- Simulator: `src/sim/`, with scenarios handheld, cart (boustrophedon with push surges and stops), fast_rotation and car.

**Priority (user, 2026-10-11):** after the init gates passed, go to Stage 3 (the filter). Prioritize handheld TUM-VI, EuRoC MAV and UZH-FPV; the cart is reported, not gated, until those work. Next for Stage 3, in order:
0. ~~**FEJ hurts on real data**~~ diagnosed 2026-10-19 (Stage 3 "FEJ audit"): the FEJ equations and their wiring are correct; the penalty (fast rotation position NEES 6.5 vs 4.0, cart divergence, EuRoC 3–5× ATE) is created in the first ~5 s of each run while the initial errors are being corrected, frozen into the clones of that period, and kept because global position is unobservable. The mixed linearization point (feature from current clones, poses frozen) is not the cause. **Decision (user, 2026-10-19): FEJ stays implemented but off for the first test sweep.** Later fix, when long GNSS-denied runs need yaw consistency: a per-clone warm-up gate (freeze only clones created after the bias, extrinsic and t_d covariances have converged), or the right-invariant error (item 3). Watch heading error against 3σ on long runs without FEJ.
1. ~~**FEJ observability check**~~ done 2026-10-17 (gate `stage3_observability`, PASS): FEJ keeps exactly the 4 unobservable directions in every scenario, so the higher position NEES with FEJ on fast rotation and the cart does not come from the Jacobians losing the nullspace. Confirmed 2026-10-19: FEJ's linearization error during the initialization transient (Stage 3 "FEJ audit").
2. **MSCKF on real data:** `msckf_run` and gate `stage3_real` done 2026-10-17 (Stage 1b tracks and initialization, then the filter; ATE / RE by `msckf_eval`). TUM-VI room1 8.9 cm and LaMAria R_01–03 0.23–0.74 m ATE are plausible; **EuRoC MH is broken** (MH_03–05 1.0–1.5 m, MH_02 5.8 m, MH_01 15 m: the gate FAILs on MH_01). Next: diagnose EuRoC (still periods need the zero-velocity update, item 3; MH_03–05 have another cause; the filter's 2 px measurement noise gives NIS ≈ 0.03 per row, too pessimistic), then UZH-FPV (converted and in the sweep since 2026-10-19: 13 of 15 sequences diverge because the front end's tracks last ~3 frames, see the sweep table; this is Stage 2's gyro-aided prediction, item 1 below, not a filter problem). See Stage 3 "Progress", "Real data".
3. ~~**Zero-velocity update**~~ done 2026-12-26; the right-invariant variant is open (plan, Stage 3).
4. **Cart consistency** (deprioritized): see Stage 3 "Progress".
5. **Civera-style anchored inverse depth** (user, 2026-10-17): replace (α, β, ρ) = [x/z, y/z, 1/z] with the anchor pose plus a unit bearing (azimuth θ, elevation φ) and inverse distance ρ, as in Civera, Davison & Montiel (T-RO 2008). See Stage 3 "Progress", decision note.

**Earlier next steps (Stage 2 and init), still open:**
1. **Stage 2, gyro-aided prediction** in the vendored flow. The user deferred it in Stage 1; it is now the proposed first Stage 2 item, and the 2026-10-19 sweep makes it the main blocker: mean track length 2.8 frames on UZH-FPV and 3.7 on EuRoC V1_02 (10.5 on V1_01), 13 + 1 divergences. Measure it with the Stage 1 tracker gate (TartanAir gross errors, room1) and by track length and ATE on UZH-FPV and V1_02 in `stage3_real`.
2. **Stage 2, 2-point RANSAC on bearings with the gyro rotation (pipeline step 5).** The user declined bearing RANSAC earlier because the front end lacked the rotation; with gyro prediction it has it. This targets the aliasing tracks.
3. **Hybrid Shi-Tomasi/FAST detector**, for checkerboard X-junctions (deferred by the user).
4. **Zurich Urban MAV integration:** the facts and assessment are under Datasets. The user asked to add it, then paused the integration for this handover.
5. **Init items still open:**
   - cart scale tail (sim cart dynamic scale RMSE 28 %);
   - false in-place starts on decelerating turns (fix: a coherent-translation test);
   - EuRoC V1_01 overconfident;
   - the no-refinement covariance;
   - triplets to re-test on real cart data;
   - KITTI for diagnosis only.
6. **Real cart data**, with the sqrtVINS binary run as a baseline on the same segments. This is the real test of Stage 1 on the target platform.

Stage 0 gate status:

| Gate | Target | Result |
| --- | --- | --- |
| Camera round trip, every pixel | < 1e-6 px | ≤ 2e-12 px, all models |
| Camera Jacobians vs finite differences | < 1e-6 rel. | ≤ 4e-9 |
| Cross-check vs Basalt | < 1e-9 px | ≤ 2.3e-13 px |
| Reprojection on TUM-VI, published calibrations | RMSE after Kalibr's 4σ filter ≤ published RMSE (0.093–0.107 px per model and camera), ≤ 5% corners removed, every radius band ≤ published | pinhole-equi 0.083 / 0.087 px, omni-radtan 0.083 / 0.085 px (cam0 / cam1), 2.9% removed |
| Simulated IMU integration, 60 s | < 1e-6 m, < 1e-8 rad | ≤ 7e-8 m, ≤ 1e-11 rad |

Stage 1 gate status:

| Gate | Target | Result |
| --- | --- | --- |
| 1a static init, simulation: NEES (200 Monte Carlo runs) | tilt, gyro bias and tilt + b_g + b_a inside the 95% band | 1.92 / 2.93 / 7.82 (bands [1.73, 2.29] / [2.67, 3.35] / [7.46, 8.56]) |
| 1a static init, EuRoC MH_01–05: gravity direction | < 1° on every stationary window | max 0.77–0.95° per sequence |
| 1b dynamic init, retry pipeline (sim handheld, EuRoC MH_01–05, TUM-VI room1) | success ≥ 95 % within 5 s, time to init median ≤ 1 s, gravity RMSE < 1°, velocity RMSE < 0.1 m/s, sim velocity NEES in band | **PASS**: 100 / 100 / 100 %, 0.5 s, 0.45 / 0.43 / 0.45°, 0.041 / 0.084 / 0.042 m/s, NEES 3.00 |
| 1 tracker (`stage1_tracker`, vendored Basalt flow) | plan targets (room1 residuals > 2 px < 2 %, TartanAir gross < 2 %) | **FAIL** (deferred: repeating-pattern aliasing, no motion prediction) |

**How to reproduce.** Every gate result above comes from committed scripts, never ad-hoc commands:

- `scripts/data/fetch_tumvi.sh`, `scripts/data/fetch_euroc.sh` and `scripts/data/fetch_lamaria.sh` download, verify and extract the datasets.
- `scripts/run_gates.sh` builds, runs the unit tests and every gate checker (`python/msckf_gates/`, also installed as `gate-<name>` commands). Each gate writes its outputs and `gate_out/<gate>/report.md`, with a PASS/FAIL table and the ungated diagnostics.
- `scripts/run_benchmarks.sh` re-runs everything (unit tests, every gate, `tracker_compare`) into a fresh `~/benchmark/<YYYY-MM-DD_HHMMSS>/<benchmark>/` (root: `-r` or `$MSCKF_BENCHMARK_ROOT`), with a manifest (commit, dirty files) and the uncommitted diff, so every score is traceable to the code that produced it. Each benchmark writes `metrics.json` (value and better direction per metric; gates also their thresholds and pass/fail). `python/benchmark_compare.py` then compares with the previous run and writes `compare.md`: REGRESSION (a gate or check went from pass to fail), DEGRADED / IMPROVED (a metric moved by more than 2 % in its worse / better direction). The script exits non-zero on any failure or degradation.

Data lives in `~/data` ($MSCKF_DATA; overflow `/mnt/c/Users/user/data`, $MSCKF_DATA_LARGE), never in the repo:

- `~/data/tumvi/`: calib-cam1 and room1 (EuRoC format, 512×512), calib-cam8 (bag) and the published Kalibr results.
- `/mnt/c/Users/user/data/euroc/`: Machine Hall MH_01–05 (ASL format), from the ETH Research Collection bundle (record 20.500.11850/690084; the old robotics.ethz.ch links are dead). Also Vicon Room 1 V1_01–03, used only to tune noise (`python/tune_init_noise.py`), never by a gate.
- `~/data/tumvi/`: also calib-imu1–4 (AprilGrid, `tracker_compare`) and room2 (noise tuning only).
- `/mnt/c/Users/user/data/tartanair/`: TartanAir v2 trajectories (AmericanDiner, Office, OldTownFall, OldTownNight, RetroOffice), used by the tracker gate and `play_tracks.py`.
- `/mnt/c/Users/user/data/kitti/`:
  - `raw/`: unsynced "extract" drives 2011_09_26 0005, 0009, 0019, 0035, 0039, from `scripts/data/fetch_kitti_raw.sh`.
  - `euroc/`: converted by `python/kitti_raw_to_euroc.py`.
  - `flow2015/`: KITTI flow 2015.
  - Diagnosis only: see "Who does well on KITTI" in Stage 1b.
- `/mnt/c/Users/user/data/lamaria/training/`: LaMAria (ETH/Meta, ICCV 2025; Project Aria glasses, egocentric, city scale; data CC BY 4.0), the 23 training sequences (~170 GB) in the ASL export, from `scripts/data/fetch_lamaria.sh`; `python/lamaria_to_euroc.py` adds the `mav0/` layout (links to `aria/`, `sensor.yaml` from the pinhole JSON) and `gt_imu.csv`. Facts (2026-10-17):
  - Images are already undistorted to pinhole (~758×572, RGB PNG, 20 Hz, stereo). The IMU is Aria's right IMU at 1 kHz, **raw** (factory calibration not applied): the mean world specific force is 9.61 m/s² on R_01–R_07, 9.79–9.84 on R_08–R_13 and 9.65–9.77 on sequence_*.
  - Body frame = right IMU; the JSON's `T_b_s` is T_imu_cam; JSON and pGT quaternions are x, y, z, w.
  - Two kinds of pseudo ground truth: R_01–R_10 from MPS, world_from_imu at every frame; the control-point sequences (R_11–R_13, sequence_*) world_from_cam0 at keyframes 0.1–1 s apart (verified by gravity: read as world_from_imu, R_11's mean world specific force is (−0.8, −1.1, 1.8) m/s²; as world_from_cam0 all 11 such sequences give (0, 0, g) within 0.15 m/s²). Both worlds are z up. sequence_5_11/12 have control points only.
  - The 63 test sequences (~884 GB) have no ground truth (leaderboard only) and are not downloaded.
  - **Independent review of d79bf21 (2026-10-17):** frame and quaternion conventions, timestamps and noise units confirmed numerically (camera rotation from images vs ground truth: 0.8° median residual under the converter's convention, 12° under w, x, y, z). Fixed: MPS pGT repeats its first pose for 16–18 rows (~0.8 s, while the head turns) and holds a pose for a row or two mid-sequence; the converter now keeps only poses that differ from both neighbours. Re-scored (`~/benchmark/2026-10-17_175711`): retry success 39/44 (89 %), gravity RMSE 2.73°, velocity RMSE 0.293 m/s, scale RMSE 29 %, velocity NEES 6.03 (was 84 %, 3.41°, 0.332 m/s, 31 %, 4.50 on the frozen truth). `benchmark_compare` flagged a metric turning NaN as IMPROVED; NaN now counts as worse. `fetch_lamaria.sh`: files download via `.part`, only a 404 counts as "not on server", extraction leaves a `.extracted` marker, and a missing Content-Length skips the size check instead of failing.
  - Stage 1b reports the three short sequences R_01–R_03 "easy" (145–158 s each, MPS ground truth; user, 2026-10-17, replacing R_01 / R_04_medium / R_08_hard; all ten would add ~20 min of tracking per run) with zero bias and the EuRoC front end, and records their retry metrics (success, time to init, gravity and velocity RMSE) for `benchmark_compare`, ungated. R_01–R_03 (`~/benchmark/2026-10-17_152705`, f94d01c + review fixes): retry success 36/43 (84 %; failures: features 3, scale 2, diverged 1, pairs 1), time to init median 0.50 s (p90 1.25 s), gravity RMSE 3.41°, velocity RMSE 0.332 m/s, scale RMSE 31 %, velocity NEES 4.50; no window of any method is "accurate". First run, on the earlier R_01 / R_04 / R_08 set (`~/benchmark/2026-10-17_130606`, f94d01c): success 80/90 (89 %; failures: pairs 9, scale 1), time to init median 0.62 s, gravity RMSE 6.73°, velocity RMSE 0.746 m/s, window scale RMSE 81 %, velocity NEES 7.85. Far from EuRoC / TUM-VI (0.2–0.3°, 0.03 m/s). Suspects, untested: the uncalibrated IMU (2 % accelerometer scale on R_01–R_07), head-motion dynamics, the pGT's velocity truth (differenced 20 Hz poses).
  - Once `msckf_run` exists (Stage 3), the VIO metric is ATE against the MPS pGT (R_*) and the upstream control-point score and pose recall (`github.com/cvg/lamaria`, MIT code).
  - **Raw fisheye (2026-10-19, user: "I want lamaria on the fisheye"):** `raw/<seq>.vrs` holds the SLAM cameras (`camera-slam-left` = cam0, `camera-slam-right` = cam1, 640×480, 20 Hz, the same capture timestamps as the ASL export) with Aria's Fisheye624 calibration (`aria_calibrations/<seq>.json`, 16 params fx fy cx cy k0–k5 p0 p1 s0–s3, fx = fy; body = right IMU, `imu0` T_b_s identity). `python/lamaria_fisheye_to_euroc.py` (projectaria_tools) exports them to `<seq>/fisheye/mav0/` (PNG per frame, `sensor.yaml` camera_model `fisheye624`, distortion `radtan-thinprism`) and links the IMU and `gt_imu.csv` of the pinhole export; it checks the JSON's cam0 T_b_s against the VRS device calibration (T_imu_device T_device_camera-slam-left) to 1e-6. Exported for R_01–R_03.
- `/mnt/c/Users/user/data/uzh_fpv/`: UZH-FPV drone racing (Delmerico et al., ICRA 2019), the complete v3 text release downloaded by the user's own `uzh_fpv/bash/download_and_extract.sh` (64 zips: Snapdragon Flight and mDAVIS, with and without ground truth, plus the four calibration sets; the first extraction of `outdoor_45_1_snapdragon_with_gt` stopped after 1011 of 4369 files, a /mnt/c write hiccup rather than a bad zip, and was redone on 2026-10-20). Facts (2026-10-19):
  - Snapdragon: two 640×480 global-shutter fisheye cameras at 30 Hz (`left_images.txt`, `img/image_0_N.png`; right `image_1_N.png`), Kalibr `pinhole-equidistant` calibration and `timeshift_cam_imu` ≈ −15 ms per sensor group (indoor_forward, indoor_45, outdoor_forward, outdoor_45), IMU at 500 Hz (`imu.txt`), noise densities in the group's `imu.yaml`.
  - Ground truth (`groundtruth.txt`, `t tx ty tz qx qy qz qw`, at the IMU rate): the Leica MS60 laser tracker's prism position fused with the IMU in a batch estimate; the paper states it is the pose of each sensor's own IMU frame with the prism lever arm estimated. Verified by gravity: the mean world specific force under it is (0, 0, 9.8–9.9) m/s² on every converted sequence. Ground truth starts 10–20 s after the recording (the drone on the ground). Public for 16 Snapdragon sequences: indoor_forward 3, 5, 6, 7, 9, 10; indoor_45 2, 4, 9, 12, 13, 14; outdoor_forward 1, 3, 5; outdoor_45 1. The others are competition sequences.
  - `python/uzh_fpv_to_euroc.py` lays out `mav0/` (links to `img/`, `sensor.yaml` with the camchain's intrinsics, `T_BS` = T_cam_imu⁻¹ and the time shift, `imu0/data.csv`) and `gt_imu.csv` next to each sequence. `msckf_run` applies `timeshift_cam_imu` to the camera clock before initialization; t_d then estimates the remainder.
- `/mnt/c/Users/user/data/rosbags/`: ROS1 bags written by `python/euroc_to_rosbag.py` from the EuRoC layouts (mono cam0 + IMU, the baseline systems' topic names), for `stage3_baselines`; ~0.8 GB per EuRoC sequence.
- `/mnt/c/Users/user/data/zurich_mav/`: the Zurich Urban MAV dataset (AGZ, Majdik et al., IJRR 2017). The user downloaded it with their own script, `zurich_mav/bash/download_and_extract.sh`; it is not yet integrated (see Datasets).

## Scope and rules

Build a monocular camera + IMU MSCKF in C++17, clean-room from papers only, in gated stages: initialization, front end, back end. No stage starts until the previous one passes its metric gate on both simulation and real data.

**Primary sources (math only, no code):**

- OpenVINS documentation and its ICRA 2020 paper (Geneva et al.): propagation, FEJ, MSCKF update, calibration Jacobians.
- Li & Mourikis, MSCKF 2.0 (IJRR 2013): closed-form transition matrix, observability, FEJ.
- Geneva & Huang, OpenVINS state-initialization report, and the sqrtVINS paper (Peng, Chen, Huang): static and dynamic initialization.
- Usenko et al., Double Sphere camera model (3DV 2018), and Kannala & Brandt (PAMI 2006) for camera models.
- Trawny & Roumeliotis, indirect Kalman filter report: reference for the JPL error-state algebra being translated.

**License (user decision, 2026-10-20): GPL-3.0** (`LICENSE`, `THIRD_PARTY.md`). Nothing linked requires it (every dependency is permissive; OpenVINS and sqrtVINS are only run as separate binaries); it is the user's choice to keep derivatives open. The clean-room rule stays, so the implementation remains ours to relicense.

**Clean-room rule:** GPL code (OpenVINS, VINS-Mono, ORB-SLAM3) is never opened while implementing. Permissively licensed libraries (Basalt, GTSAM, COLMAP, OpenSfM) may be read for mechanics: data structures, numerical tricks, test patterns.

Local reference checkouts in `~/work`, licenses checked: `gtsam` (simplified BSD; pinned at a74146dbe, built test-only by `scripts/deps/build_gtsam.sh`), `basalt` (BSD-3), `OKVIS2-X` (BSD-3 core; its `external/` and `supereight2` keep their own licenses, checked per file before reading), `kalibr` (BSD-3, except `ethz_apriltag2`, which is not read). Papers: Forster et al., on-manifold preintegration (arXiv 1512.02363v3).

**Out of scope for v1:** SLAM features kept in the state, and the square-root filter form. Loop closure (Stage 4) and GNSS (Stage 5) come only after VIO passes its gates; until then, the system runs fully GNSS-denied.

## Conventions: Hamilton, body-to-global, right perturbation

Decision: Hamilton quaternions, store the body-to-global rotation R_GI, and perturb on the right (body frame). Every tool in the stack (Eigen, Sophus, GTSAM, Ceres, Basalt, COLMAP) is Hamilton, so conversions vanish at every library boundary. The right perturbation makes δθ exactly the same body-frame quantity as JPL's δq ⊗ q̂, so the papers' Jacobians carry over with one substitution.

$$
R_{GI} = \hat R_{GI}\,\mathrm{Exp}(\delta\theta) \quad\Longleftrightarrow\quad \bar q_{JPL} = \delta\bar q \otimes \hat{\bar q}_{JPL}, \qquad R_{GI} = C({}^I_G\bar q)^\top
$$

| Quantity | JPL papers (OpenVINS, MSCKF 2.0) | This implementation |
| --- | --- | --- |
| Attitude state | ⁱ_G q̄, matrix C maps G → I | R_GI (Sophus SO3), maps I → G |
| Attitude error | q̄ = δq̄ ⊗ q̂, δθ in I | R = R̂ Exp(δθ), δθ in I (same vector) |
| Any C(q̂) in a Jacobian | C | R̂_GIᵀ |
| Any C(q̂)ᵀ in a Jacobian | Cᵀ | R̂_GI |
| Extrinsic | ᶜ_I q̄, ⁱp_C | R_IC, p_IC (camera pose in IMU frame) |
| Clone | camera or IMU pose | IMU pose (R_GI, p_GI) at image time |
| Composition | ᶜ_A q̄ = ᶜ_B q̄ ⊗ ᴮ_A q̄ | q_AC = q_AB ⊗ q_BC |

Fixed conventions: gravity g = [0, 0, −9.81] m/s² in G (z up), accelerometer measures specific force aₘ = R_GIᵀ(a − g) + b_a + n_a, time offset t_imu = t_cam + t_d, all units SI.

Pitfall to test for on day one: Eigen's Quaternion constructor takes (w, x, y, z) but stores (x, y, z, w). One unit test round-trips every rotation through quaternion, matrix and Exp/Log.

**Hamilton reference:** Solà, "Quaternion kinematics for the error-state Kalman filter" (2017), uses exactly this convention (local-to-global, right perturbation, world-frame additive v and p errors). Use it line by line for the IMU and ESKF math, including the reset Jacobian (its Section 6.3). Use Mourikis and MSCKF 2.0 only for the multi-state parts (clones, nullspace projection, FEJ).

**Error-state order:** [δθ, δb_g, δv, δb_a, δp], as in the MSCKF papers, so F and Φ blocks line up with the paper. Solà orders [δp, δv, δθ, δa_b, δω_b], so permute when reading his matrices. (Not yet followed by the code: see Stage 3 "Equation audit".)

## Stage 0: camera models, simulator, evaluation tooling

Stage 0 builds what every later metric depends on: one camera interface, a simulator with ground truth for consistency tests, and a fixed evaluation harness. Expect about 2 weeks.

### Camera model interface

Every model implements the same four operations, all in double precision:

1. `project(p_c)`: pixel, plus a validity flag.
2. `project` Jacobians: with respect to the 3D point (2×3) and the intrinsics (2×n), the latter for optional online intrinsic calibration.
3. `unproject(uv)`: a unit bearing vector, never a point on the z = 1 plane, so rays beyond 90° stay representable.
4. `valid(uv)` and `valid(p_c)`: the model's own validity region, used to mask detection and reject projections.

The back end and triangulation work on unit bearings and pixel residuals only. They never assume a pinhole, which is what makes the >180° lens work without special cases.

| Model | Use | Parameters | Unproject | Notes |
| --- | --- | --- | --- | --- |
| Pinhole + Brown-Conrady (radtan) | Narrow lenses, EuRoC | fx fy cx cy k1 k2 p1 p2 (k3) | Iterative, Gauss-Newton | Invalid behind the camera; distortion diverges near 90° |
| Kannala-Brandt (KB4, equidistant) | Wide fisheye up to ~195° | fx fy cx cy k1–k4 | Newton on θ | Angle-based polynomial, handles θ > 90° |
| Double Sphere (DS) | Fisheye beyond 180° | fx fy cx cy ξ α | Closed form | Cheap both ways; explicit validity condition |
| Extended Unified (EUCM) | Optional, wide fisheye | fx fy cx cy α β | Closed form | Same interface; useful as cross-check |
| Aria Fisheye624 (added 2026-10-19) | LaMAria's raw SLAM cameras (Project Aria), user request | fx fy cx cy k0–k5 p0 p1 s0–s3 | Newton on the tangential/thin-prism map, then on θ | Equidistant polynomial of degree 13, then tangential and thin-prism terms on the radially distorted coordinates; defined for θ < 90°. Cross-checked against projectaria_tools (Apache 2.0) through a committed fixture (`python/aria_fisheye_fixture.py`, `tests/data/fisheye624_aria.csv`): < 1e-9 px and bearing |
| Unified + radtan (Mei, Kalibr omni-radtan) | Fisheye beyond 180° | fx fy cx cy ξ k1 k2 p1 p2 | Newton on radtan, then closed-form lift | TUM-VI publishes it; radtan code shared with pinhole-radtan |

Double Sphere projection, per Usenko et al. (3DV 2018), with the point p = (x, y, z):

$$
d_1 = \sqrt{x^2+y^2+z^2},\quad d_2 = \sqrt{x^2+y^2+(\xi d_1 + z)^2},\quad u = f_x\frac{x}{\alpha d_2 + (1-\alpha)(\xi d_1 + z)} + c_x
$$

The same denominator applies to v. The validity condition on z and the closed-form unprojection are taken from the paper and checked against Basalt's BSD camera-model implementation as a reference.

Radtan validity (decided in implementation): the valid region is the disk where the 2D distortion Jacobian's determinant stays positive along every azimuth, shrunk by 1%. Radial monotonicity alone isn't enough with tangential terms: a test found two rays projecting to the same pixel inside it. Basalt's radtan8 unprojects some pixels that its own projection then rejects; ours is self-consistent.

**Stage 0 camera metrics (all must pass):**

- Round trip unproject → project over every pixel inside the valid region: max error < 1e-6 px, including rays past 90° for KB4 and DS.
- Analytic Jacobians vs central finite differences on 10⁵ random valid points: max relative error < 1e-6.
- Cross-check against Basalt's camera models on the same parameters and points: < 1e-9 px difference.
- Reprojection error on the TUM-VI calibration sequence with TUM-VI's published calibrations held fixed (`pinhole-equi` → KB4, `omni-radtan` → unified + radtan), board pose fitted per image: after Kalibr's corner outlier rule, RMSE ≤ 0.105 px with ≤ 5% of corners removed, and no radial trend in the inlier RMSE. This checks the models and the Kalibr parameter mapping on real data; a wrong model or mapping is off by pixels, not hundredths.
  - Reference: TUM-VI's published camera-IMU result is mean 0.094 px, std 0.047 px of the error norm after Kalibr's outlier removal, so RMSE = √(0.094² + 0.047²) ≈ 0.105 px. Our setting is easier (free pose per image instead of poses tied to the IMU trajectory) and the sequence differs, so we expect to land at or below it, not on it.
  - Kalibr's outlier rule (`kalibr_calibrate_cameras`, BSD-3): drop a corner when either residual component exceeds 4σ of that component over all corners; refit and repeat. Applied in `calib_reproj` (converges in 2–4 rounds).
  - Changed during implementation: the gate was "RMS within 5% of the published value, for the KB4 and DS calibrations". TUM-VI publishes `pinhole-equi` and `omni-radtan`, not DS, and its only published error is the camera-IMU run's, so an exact reference would need a Kalibr re-run. That was dropped as out of proportion: the Basalt cross-check already proves the implementations (DS and EUCM included), and this gate only has to show the published calibrations work through our code. Omni-radtan was added as a model so both published calibrations can be used. An interim version used the median (0.085 px), but that compared our unfiltered median with Kalibr's filtered mean; RMSE on the same filtering is the right comparison.
  - Result (calib-cam1, all 435 frames, ~14,600 corners per camera): all corners RMSE 0.34 px (a 3% tail); after the 4σ rule, cam0 RMSE 0.083 px for both models (mean 0.075, median 0.071, std 0.037), cam1 0.087 / 0.085 px. Outliers grow toward the image edge (1% within 100 px of the center, 9% beyond 230 px) identically for both models, while the inlier RMSE stays 0.08–0.09 px at every radius: noisier edge corners (blur, small foreshortened tags), not model error.
  - Tool: `tools/calib_reproj` (C++, `msckf_calib` library) reads a Kalibr camchain and target yaml and writes `frames.csv` and `corners.csv` for plotting from `python/`.
  - Target: AprilGrid 6×6, tag 0.088 m, spacing 0.3. Detector: AprilRobotics apriltag 3.4.2 (BSD-2) with tag36h11 re-described for Kalibr's 2-bit black border (width_at_border 10, data bits shifted by one), then Kalibr's `cornerSubPix` (2×2 window, 1.5 px² displacement limit, 4 px border, ≥ 4 tags).
  - apriltag fits quads to thresholded blob outlines. On an AprilGrid each tag's outer border meets the corner squares at X-junctions, so the blob is not a quad: 2/36 tags per frame. A 2×2 grayscale dilation before detection opens the junctions and keeps the ~2.5 px bits decodable: 32–36/36. Corners are refined on the original image.
  - Kalibr's own detector, `ethz_apriltag2`, is Kaess's C++ port of the original AprilTags (gradient edges → segments → quads) and handles the 2-bit border natively. Its package.xml says BSD, but the sources carry no headers and the upstream Kaess library is LGPL-2.1, so under the clean-room rule its sources are not read.

### Simulator

A simulator with exact ground truth is the only way to measure consistency (NEES), so it's built before the filter.

- **Trajectory:** a C² cubic B-spline on SE(3) through random or scripted control poses, giving analytic angular velocity and acceleration at any time.
  - Implemented as a split SO(3) × R³ cumulative uniform cubic B-spline: exact world acceleration for the IMU model, with closed-form body angular velocity and acceleration. The curve approximates its control poses rather than passing through them.
- **IMU:** 200–400 Hz, white noise plus bias random walk with configurable densities, matching the IMU's datasheet or Allan variance.
- **Landmarks:** points on walls and a ground plane; the ground plane matters because the cart sees mostly ground.
- **Camera:** any of the models above, 1 px pixel noise, optional time offset and rolling-shutter off for v1.
- **Scenarios:** handheld (rich excitation), cart (slow, planar, long constant-velocity runs, stops), and fast rotation.

Simulator gate: noiseless IMU integrated over 60 s matches the spline to < 1e-6 m and < 1e-8 rad. This validates both the simulator and the future propagation code.

- The gate uses exact IMU readings at RK4's midpoints, from the continuous-time model. Fast rotation (peak 6.3 rad/s) runs the gate at 800 Hz: at 400 Hz it lands at 1.07e-6 m, purely from RK4 step size. A separate test confirms 4th-order convergence (error ratio 16.0 per halving of the step) in every scenario.
- Noted for Stage 3: with discrete samples only, linearly interpolated midpoints cost 5 mm (handheld) to 15 cm (fast rotation) over 60 s noiseless. That's far below IMU noise, but it's the propagation floor.

**User's simulator plan (2026-10-18, `C:/Users/user/Downloads/vio_simulator_plan.md`), compared with `src/sim/`:**

| Simulator plan item | Here | Gap |
| --- | --- | --- |
| Analytic 3D Lissajous path (figure-8 preset, 1:2:3 with wobble) in a figure frame F, constant R_WF tilts it | Spline scenarios only (handheld, cart, fast_rotation, car) | New scenario. Fits the spline interface if sampled into control poses, but then it is no longer exact: better a `Trajectory` interface with an analytic implementation |
| Attitude R_FI = R_head · R_off (off / planar / 3D tangent heading, sinusoidal offsets) | Per-scenario attitude in control poses | With the Lissajous scenario |
| Time warp: static start, smootherstep ramp, optional ramp-down to a final stand-still | Cart has stops; no static start anywhere | Missing; needed for static-init and ZUPT tests (Stage 3 item 3) |
| White noise σ/√dt, bias random walk σ√dt | Same | None |
| Turn-on biases drawn per run (seeded) | `gyro_bias0` / `acc_bias0` fixed in the config | Missing |
| Bias models: Gauss-Markov, deterministic drift, walk exaggeration factor | Random walk only | Missing (model-mismatch tests) |
| Allan variance check of the noise generator (and of real IMU logs) | None | Missing; also gives filter noise for real IMUs (the ×4 inflation is tuned, not measured) |
| Seeded independent sub-streams per noise source | One `mt19937_64` per run; the landmark seed is drawn after the IMU loop, so changing IMU rate or duration reshuffles the map | Missing |
| Landmarks by ray-casting from the camera whenever fewer than N are visible | Ground, walls, ceiling, street corridor | Missing; trajectory-agnostic, keeps the feature count constant |
| Pinhole first, fisheye later; 1 px noise; persistent ids | EuRoC radtan; any model fits; 1 px; ids | None |
| CSV outputs (`imu.csv`, `features.csv`, `groundtruth.csv`, `config.yaml`) | In memory (`SimData`), consumed by the tools directly | Missing; only needed if data leaves the C++ tools |
| Dead-reckoning and reprojection checks | Dead-reckoning gate (< 1e-6 m over 60 s) | Reprojection check missing (trivial) |
| Init scenarios: static start, moving start, tilted figure, low excitation, pure rotation, window length | Stage 1b gate on handheld, cart, car; window length swept | Tilted figure, low excitation and pure rotation missing |
| Phase 2: cumulative cubic B-spline on SE(3) from recorded ground truth (EuRoC, TUM-VI) | Split SO(3) × R³ cumulative cubic B-spline from synthetic control poses | Recorded-trajectory input missing; the split form is kept (exact world acceleration for the IMU, which the SE(3) form couples to rotation) |
| Later: time offset, extrinsics, outlier tracks, fisheye | t_d and extrinsics simulated and estimated | Outlier tracks missing |

Conflicts with this plan, kept as decided here: **Hamilton quaternions, not JPL** (Conventions); the simulator stays **C++ in `msckf`** (the filter, gates and NEES tools use `SimData` directly; a Python copy would duplicate the camera models). Order: (1) seeded sub-streams and turn-on biases; (2) time warp with static start, (3) the analytic Lissajous scenario with R_WF, (4) Allan variance tool, (5) ray-cast landmarks, (6) spline from recorded ground truth, (7) the init scenarios, bias-mismatch models, outliers, the ramp-down to a final stand-still.

**Done 2026-10-19 (items 1–3, plus export and viewer):**
- **Random streams:** one `mt19937_64` per source (gyro noise, accelerometer noise, gyro and accelerometer bias walks, turn-on biases, landmarks, pixel noise), each seeded by `seed_seq{seed, source}`. Tests: changing landmark density leaves the IMU bit-identical, changing the IMU rate leaves the map identical, same seed gives identical output. Every simulated number in the gates changes with this (new draws, same statistics). Two unit tests sat on their seeds: the propagation Monte Carlo NEES landed at 16.35 (band [14.25, 15.77]) with seeds 100–299; six disjoint 200-seed sets average 15.07 (expected 15), so it moved to seeds 700–899. The exact-observation update test now picks the nearest landmark seen in all five clones (was the last id, now a far one).
- **Turn-on biases:** `SimConfig::gyro_turn_on_sigma` / `acc_turn_on_sigma`, drawn per run and added to `gyro_bias0` / `acc_bias0`. On for `figure8` only (0.01 rad/s, 0.05 m/s²); the other scenarios keep zero so their gates do not move for this reason. `dynamic_init_eval sim` now gives the initializer the true biases at t0 (it used `gyro_bias0`, wrong once biases walk or are drawn).
- **Trajectory interface:** `Trajectory` (`evaluate`, `minTime`, `maxTime`; `TrajectoryState`, was `SplineState`); `SplineTrajectory`, `TimeWarpedTrajectory` and `LissajousTrajectory` implement it; `makeScenario` returns a `TrajectoryPtr`.
- **Time warp** (`TimeWarpedTrajectory`): static start T_s, smootherstep ramp T_r, then full speed, as in the user's plan; exact zero rates at rest, chain-rule derivatives.
- **Lissajous** (`LissajousTrajectory`, `LissajousConfig`): 3D Lissajous in F, heading off / planar / tangent, offset waves, constant R_WF and p0; derivatives by second-order forward-mode jets, rotations composed with exact body rates (ω = R_bᵀω_a + ω_b, α = R_bᵀα_a − ω_b × R_bᵀω_a + α_b). Scenario **`figure8`**: Gerono 1:2:3 (3 m × 1.5 m, 0.3 m wobble, 20 s period), planar heading with the camera looking sideways (yaw offset 90°), ±8° roll and pitch sway, 2 s static start and 2 s ramp, in the handheld room. Gate results: dead reckoning 4.4e-9 m over 60 s, derivatives vs central differences 3e-10, C² at the ramp ends; tilting the figure leaves the gyro bit-identical and changes only the accelerometer. Turn-on biases on.
- **Export:** `tools/sim_export` writes `imu.csv`, `groundtruth.csv`, `features.csv`, `landmarks.csv`, `config.yaml` (the plan's files; Hamilton quaternions).
- **Viewer** (user, 2026-10-19: "a 3D plot … Rerun style … what the camera sees … the IMU plots"): `python/play_sim.py` runs `sim_export` and plays it in Rerun (rerun-sdk 0.33.0, the version `projectaria-tools` pins): 3D map, path, body axes, camera frustum, the landmarks seen now with rays; the camera's pixels with trails; gyro, accelerometer and true biases over time. `--save FILE.rrd` instead of the viewer.
- **Benchmark** `~/benchmark/2026-10-19_215144` (unit tests, Stage 1a, Stage 1b, `stage3_sim`, `stage3_observability`) vs the last runs: gate verdicts unchanged (`stage3_sim` FAILs on the same three checks). The new draws move simulated metrics both ways (Stage 1b sim handheld velocity RMSE −31 %, velocity NEES 3.00 → 2.55, inside the band; `stage3_sim` handheld t_d error +16 %, fast rotation extrinsic rotation −20 %; observability no-FEJ control ratios ±60 %, all far above its 1e-6 threshold). The cart (reported, not gated) is heavy-tailed: per-run position NEES medians barely move (no FEJ 3.8 → 4.2, final error median 0.66 m both), but the run-long means jump (no FEJ 7.8 → 84, FEJ 139 → 944) because one no-FEJ run now ends 167 m off and one FEJ run 3.9 km off. Independent review: no correctness bugs; long lines wrapped, a doc comment fixed, a test for the tangent-heading pitch sign added (193 tests pass).

### Evaluation harness

One command runs a config over a dataset list and writes a fixed report:

- **Absolute trajectory error (ATE):** RMSE after 4-DOF alignment (position + yaw), since that's the VIO gauge.
- **Relative error (RE):** translation % and rotation deg/m over segment lengths, rpg_trajectory_evaluation style. Errors are divided by each segment's actual ground-truth path length, not the nominal one, which removes an upward bias of up to one sample spacing.
- **NEES:** pose NEES on simulation over 50 Monte Carlo runs, with the χ² 95% band.
- **Timing:** per-module latency and CPU load on the Jetson Orin, median and 99th percentile.

Implemented as `msckf_eval`: dataset list (`name gt est [tum|euroc]`) in, `report.md` and `metrics.csv` out. ATE alignment can be posyaw, se3 or sim3, optionally fitted on the first N seconds (the Stage 1 scale metric). Until an estimator exists, it evaluates trajectory files already on disk; running the estimator per dataset is added with Stage 1.

## Stage 1: initialization

Stage 1 delivers an initial IMU state (attitude, velocity, biases) with a covariance the filter can trust, from either a static start or a moving one. It runs standalone on recorded data with a simple feature tracker, so it can be built and measured before the real front end exists. Expect about 3 weeks.

Assumptions, as in both source papers: camera-IMU extrinsics and time offset are known from offline calibration, and IMU biases start reasonably close (from a prior calibration or a static window).

### 1a. Static initialization

This is the primary path for the cart, which almost always starts stationary.

1. Detect stationarity over a ~1 s window: accelerometer standard deviation below a threshold and median feature disparity below ~1 px. Both are needed, since a slow constant-velocity cart passes the IMU test alone.
2. Gravity direction from the mean specific force sets roll and pitch; yaw is set to 0 (it's unobservable).
3. v = 0, p = 0, b_g = mean gyro, b_a from prior calibration.
4. Covariance: roll and pitch from accelerometer noise over the window, gyro bias from gyro noise over the window, yaw and position set to a small value since they define the gauge.

Implementation notes (`include/msckf/init/static_init.h`, `tools/static_init_eval`):

- Output is `ImuInitState`: the IMU state and the 15-dim error covariance in the filter's order (δθ, δp, δv, δb_g, δb_a; `imu_err` indices), shared with dynamic init.
- Yaw = 0 means the global x axis is the horizontal projection of the IMU x axis.
- Covariance is the first-order propagation of the window-averaged noise (σ²/T) and the b_a prior: δθ_tilt = ⌊z×⌋(n̄_a + δb_a)/|f|, so tilt and b_a are correlated and that cross term is in P. The biases also get the random walk between the window mean and the window end, σ_w² T / 3: tilt and b_a are otherwise almost perfectly correlated, and leaving it out made the joint NEES overconfident (8-dof NEES 9.3 vs band [7.5, 8.6]).
- Stationarity: accelerometer std (√trace of the sample covariance) ≤ 0.1 m/s², tracker median disparity ≤ 1 px when available, and |f| within 0.3 m/s² of g. Disparity is an optional input until the KLT tracker exists.
- Simulation (200 Monte Carlo runs, random tilt up to 34°, b_a drawn from the prior): mean NEES inside the 95% band for tilt (2 dof), gyro bias (3) and tilt + b_g + b_a (8), checked over four seeds; exact (1e-9) without noise.
- Real data, TUM-VI: no static starts. room1 (and calib-cam1) begin handheld: the lowest 1 s accelerometer std is 0.13 m/s² and all windows are correctly refused, so TUM-VI tests dynamic init only.
- Real data, EuRoC MH_01–05 (gate `stage1a_static_init`): the sequences do not start at rest either. The first ~20 s are a handheld IMU-excitation motion, then the MAV sits on the ground with motors off for a few seconds before take-off, which is where the stationary windows are (2–19 per sequence). Tilt error 0.69–0.89° mean, 0.95° max. Almost all of it is accelerometer bias: with EuRoC's ground-truth b_a as the prior it drops to 0.05–0.13°. Static init cannot separate tilt from b_a, so without a bias calibration ~1° is the floor for an ADIS16448-class IMU.
- Accelerometer bias prior for EuRoC: σ = 0.1 m/s² per axis (uncalibrated MEMS; EuRoC's ground truth has |b_a| ≈ 0.15 m/s²). With the code default 0.05 (which assumes a prior calibration) the tilt NEES on MH_01 was 9.2 (2 dof), overconfident; with 0.1 it is 1.4–2.3.
- Gyro bias on EuRoC (not gated): our estimate is repeatable across stationary windows (0.06–0.31 mrad/s spread) but sits 1.1–1.5 mrad/s from EuRoC's ground-truth b_w in every sequence (NEES 47–80). EuRoC's biases come from its own estimator rather than a measurement, and the mean gyro of a stationary window is the most direct estimate there is, so this is treated as a reference discrepancy to revisit in Stage 3 (the filter will estimate b_g too), not an initializer error.

### 1b. Dynamic initialization

For starts in motion, follow the two-step design in sqrtVINS (Peng, Chen, Huang, TRO 2025):

1. **Feature-less linear solve.** Recover the first-frame velocity and gravity direction without triangulating any feature. Bearings are rotated into the first IMU frame with gyro integration, and the translation direction between keyframes is the eigenvector with the smallest eigenvalue of the summed epipolar-plane normals. IMU preintegration makes the same displacement linear in (v₀, g); projecting it onto the plane orthogonal to that direction removes the unknown scale, leaving a small linear system in v₀ and g. Implement this faithfully from the paper.
2. **Refinement.** Optimize the IMU state, features and covariance jointly. As in sqrtVINS, this is done with iterated filter updates (EKF form here, not square-root), relinearizing until convergence and computing the covariance once at the end. Features stay in the state with their covariance, so the filter has constraints from the first frame after hand-off. This is the primary path. A batch MLE (Ceres), following the OpenVINS initialization report, is kept only as an offline cross-check on accuracy and covariance.
3. **Excitation gate.** Reject the solve if the smallest singular value of the linear system or the accelerometer excitation is below a threshold, and retry with a longer window. Mono scale is only observable through acceleration, so this gate matters most on the cart.

The paper reports a high success rate with windows as short as 100 ms, tested on Jetson Nano as well as workstations. Treat that as the ceiling, not the v1 target.

Implementation, step 1 (`include/msckf/init/featureless_init.h`, 2026-10-11), from the paper's Sec. V-A (Props. 1–2) only:

- Unknowns v and g of the first frame's IMU, in that frame; biases and extrinsics taken as known (as in the paper). For each keyframe pair, the translation direction t is the smallest-eigenvalue eigenvector of Σ nnᵀ over the common features' epipolar normals (bearings rotated into {I0} by the gyro); the preintegrated camera displacement s t = (ΔT_k − ΔT_j) v + ½(ΔT_k² − ΔT_j²) g + (α_k − α_j) + (R_k − R_j) p_IC is projected onto the two other eigenvectors, removing s. (The paper's eq. 60 writes the (v, g) block as −A; reading it as +A flips gravity, which the noise-free test catches.)
- Decisions the paper leaves open: all pairs of the given frames, pairs with < 10 common features skipped, normals not normalized (near-parallel bearings weigh little); the 6-unknown least-squares solution is followed by Gauss-Newton with |g| fixed (g on the sphere, like the paper's (α, β)).
- Excitation gate: smallest singular value of the stacked system with unit-norm columns ≥ 1e-3, and accelerometer excitation ≥ 0.2 m/s², measured as the spread of the specific force rotated into {I0} (gravity is constant there). Thresholds provisional, to be set on the real-data evaluation.
- Tests (`test_featureless_init`): exact without noise (gravity < 1e-3°, velocity < 1e-4 m/s); handheld with noise, 1 s windows, 50 starts over 5 seeds: all accepted, gravity error median 0.24° (p90 0.65°), velocity error median 0.032 m/s (p90 0.10 m/s); a constant-velocity window is refused (excitation 0.07 m/s²).

Evaluation (`tools/dynamic_init_eval`, gate `stage1b_dynamic_init`, 2026-10-11): the paper's protocol (a start every 10 s, windows 0.1–1.0 s, each window starting at a frame), bearings from the adopted front end, left camera only; EuRoC with its ground-truth biases as the paper's "prior calibration", TUM-VI with zero bias (its IMU data is calibrated); velocity truth from differentiated poses for both. A run is *accurate* if accepted and gravity < 1°, velocity < 0.1 m/s or 10 %, scale < 5 % (scale: least-squares ratio of the window's keyframe-pair translations to ground truth, stricter than the paper's Sim(3) fit over 10 s of VIO). First result, **linear solve only (no refinement): FAIL** at the 1 s gate.

| Data, 1 s window | Accepted | Accurate | Gravity / velocity / scale error (median, accepted) |
| --- | --- | --- | --- |
| Sim handheld (10 seeds) | 100 % | 75 % | 0.25° / 0.020 m/s / 1.7 % |
| EuRoC MH_01–05 | 96 % | 40 % | 0.30° / 0.040 m/s / 6.1 % |
| TUM-VI room1 | 100 % | 92 % | 0.34° / 0.033 m/s / 1.5 % |

- At 1 s the medians meet the plan's targets except EuRoC's scale (6.1 % vs 5 %); the shares fail mostly on scale.
- Short windows are far off (0.1–0.3 s: gravity 5–25°, scale errors of hundreds of %), as the paper says the linear solve alone is; its refinement step is what makes short windows work.
- The excitation gate is too weak: the singular-value test accepts most of those bad short-window solutions. To be revisited with the refinement (a relative conditioning measure, or the refined covariance).
- Cart (sim): rejected by the acceleration test in 98–100 % of runs, as intended (it starts on the static path). Fast rotation: gravity 1.25°, scale 48 % at 1 s; little translation for the direction t.
- Runtime: 0.2–3 ms per solve (plan: < 5 ms on Orin; measured on the workstation).

Step 2, refinement (`include/msckf/init/init_refinement.h`, 2026-10-11): one clone (R, p, v) per frame plus shared biases; every iteration relinearizes a prior on the first clone (loose tilt and velocity, tight yaw and position: the gauge) and on the biases, the IMU preintegration between consecutive clones as a residual, and the features (re-triangulated, null-space projected as in the MSCKF update, chi-square gated once with the first iterate's covariance, then fixed), and takes a Gauss-Newton step; covariance = inverse information at convergence. Decisions:

- IMU as a relinearized measurement, not a prior propagated once: the propagated-once version stalled at 0.17° from a 5° start without noise; this one converges to 1e-4°. This is the iterated EKF update in information form; the paper's square-root form is a numerical choice we do not need.
- Features are eliminated, not kept in the state (no SLAM features in v1); the hand-off is the IMU state at the last frame with its 15×15 covariance.
- Gate decision frozen after the first iterate, 20 iterations, convergence 1e-5: the first version oscillated (features swapping in and out) or stopped short.
- Simulation (`test_featureless_init`, biases drawn from the prior for a fair NEES): exact from a perturbed start without noise; 1 s windows gravity error median 0.60° (linear 0.88°, which cannot estimate the bias), NEES 7.82 in [7.24, 8.80]; 0.5 s: 0.67° (linear 2.09°), NEES 7.81, all converge. **0.3 s mono is not reliable**: a quarter of the runs converge to wrong solutions (2–12°) that fit as well as right ones and report ~1° of tilt sigma, so neither the cost nor the covariance can reject them.
- Runtime is **open**: 180–390 ms per 1 s window on the workstation (dense ~200-state solves), against the plan's 50 ms on Orin. To be optimized (block-sparse structure) before Stage 3.

**OKVIS2-X baseline** (read for mechanics, BSD): it has no dynamic initializer: attitude from the mean accelerometer reading (`ImuError::initPose`, i.e. assumes rest), velocity 0 under a speed prior, and its bundle adjustment corrects the start afterwards. ROVIO is similar (attitude from the accelerometer, velocity 0, features at a default inverse depth with large uncertainty, the iterated EKF converges with motion). `dynamic_init_eval` runs this start as method `okvis`: on moving starts its gravity error is 6.4° (sim), 1.9° (EuRoC), 16° (TUM-VI room1) and its velocity error is the full speed, which a filter cannot absorb the way a bundle adjustment can.

**Gate realigned with the plan (2026-10-11).** The first gate combined gravity, velocity and *window* scale into one per-run "accurate" share. The plan defines success as conditions 1–2 (well-posed and through the excitation gate; refinement converges with a valid covariance; condition 3, VIO ATE, in Stage 3) and gravity, velocity and scale as separate metrics, scale being a Sim(3) fit over 10 s of VIO (Stage 3). The gate now checks, for the refined pipeline at 1 s: success rate ≥ 95 %, gravity median < 1°, velocity median < 0.1 m/s; window scale and the all-targets share are reported.

| Refined, 1 s window | Success | Gravity / velocity (median) | Window scale (median) | All targets met |
| --- | --- | --- | --- | --- |
| Sim handheld | 100 % | 0.19° / 0.008 m/s | 0.7 % | 100 % |
| EuRoC MH_01–05 | **89.6 % (FAIL)** | 0.28° / 0.035 m/s | 4.9 % | 46 % |
| TUM-VI room1 | 100 % | 0.27° / 0.014 m/s | 0.3 % | 100 % (also at 0.5 s) |

**Keyframes as in the paper (2026-10-11; goal restated by the user: "sqrtVINS style initialization. It is the most robust algorithm I tested").** The paper selects keyframes "based on the average parallax", 3 for a 0.1 s window and 5 for 0.5 s; we had used every frame. `selectKeyframes` now picks at most 5, first and last always, evenly spaced in cumulative mean rotation-compensated parallax, for both steps. Effect: refinement runtime 180–390 ms → 9–16 ms per window (workstation); simulation 1 s gravity median 0.56° (all frames: 0.60°), NEES 8.24 in band; gate at 1 s: sim 100 % / TUM-VI 100 % / **EuRoC 91.0 %** success (all frames: 89.6 %), gravity 0.19° / 0.28° / 0.23°, velocity 0.015 / 0.015 / 0.030 m/s. EuRoC's 6 failures: excitation gate 3, too few usable features for the refinement 3 (near-hover windows, little parallax). For reference, the paper's own mono success on EuRoC (with the VIO condition, 0.5 m) is 79.6 % at 0.1 s, 92.0 % at 0.5 s, 96.5–100 % at 0.75–1 s; on TUM-VI 93.8–100 %.

**Features in the state, for initialization only (decided by the user, 2026-10-11: "keep features in the state like sqrtVINS - but only for initialization").** The refinement now estimates the landmarks jointly with the keyframe clones (global positions, triangulated once, then Gauss-Newton; eliminated per iteration by the Schur complement on their 3×3 blocks) and hands them to the filter with the IMU state and their joint covariance. The filter uses these landmarks only until they are lost and never adds others (Stage 3); the v1 rule of no SLAM features otherwise stands. Implementation decisions: two-phase chi-square gate (iterate with all landmarks until the step is < 1e-3, gate once there, converge to 1e-5 with the inliers; gating after one step from a 5° start rejected every feature); landmark convergence relative to distance. Results: noise-free from a 5° / 0.37 m/s start, state exact and 131 landmarks within 2e-5 m; Monte Carlo IMU NEES 8.24 and landmark NEES 3.00, both in their bands at 1 s (0.5 s: 7.98 / 2.59, in band); at 0.3 s most of the wrong solutions now fail to converge and are refused. Gate at 1 s: sim 100 %, TUM-VI 100 %, EuRoC 89.6 % (one more non-converging start than without landmarks). Runtime 15–38 ms per window on the workstation after removing two costs (joint-covariance products recomputed per landmark pair; `integrateRange` scanning the whole IMU log, now a binary search); the 50 ms Orin budget still needs measuring, and the dense per-landmark Jacobians are the next saving.

**Retry pipeline, car scenario and the scale gate (2026-10-11).** `initializeDynamic` (`include/msckf/init/dynamic_init.h`): keyframes → linear → refinement, the window growing from 0.5 s by 0.25 s up to 5 s on refusal. Simulated KITTI-like `car` scenario (rolling start, 8–12 m/s, braking to 5 m/s for 90° turns, 10 Hz camera, 100 Hz IMU, street-corridor landmarks: `SimConfig::corridor_*`). The user reports sqrtVINS initializes their real cart well (OKVIS2-X only sometimes), so cart and car starts must initialize dynamically, not only at stops. Findings and decisions:

- Priors on the first clone's tilt and velocity were centred on the linear solution (same data): with 1 m/s the car came out 3–5× overconfident. Now uninformative (0.5 rad, 10 m/s); handheld NEES unchanged.
- The paper has no excitation gate; ours (0.2 m/s² specific-force spread) refused most car and cart windows outright. Removed from the pipeline, replaced by a **scale gate** on the refined hand-off: velocity sigma ≤ 30 % of the estimated speed. Mono scale collapses in weakly accelerated windows (scene and trajectory shrink together and still fit) and the absolute covariance at a collapsed scale looks confident; the relative one does not. Sim: below 30 % consistent (velocity NEES 2.0–2.9), above mostly collapsed (scale off > 20 % in 52 of 73). Real data: solutions above 30 % were still accurate, and 10 % refused good ones (EuRoC 61 %). No absolute floor: it admitted collapsed solutions that look stationary; stationary starts belong to static init.
- Real-data consistency: on EuRoC/TUM-VI the confident solutions (σ_v < 10 % of speed) have velocity NEES 8.7 (3 dof): the noise model (datasheet IMU noise, 1 px bearings) is optimistic for real data, and the differentiated-mocap velocity truth adds noise. **Open**: inflate IMU and pixel noise, tuned on sequences outside the gate's set.

| Retry pipeline (gate run, reported) | Success | Time to init (median) | Gravity / velocity error (median, accepted) | Velocity NEES (3 dof) |
| --- | --- | --- | --- | --- |
| Sim handheld | 100 % | 0.50 s | 0.32° / 0.024 m/s | 3.00 |
| Sim car | 80 % | 2.12 s | 0.47° / 0.54 m/s (7 % of speed) | 3.72 |
| Sim cart | 40 % | 3.00 s | 0.12° / 0.035 m/s | **26.2** |
| Sim fast rotation | 84 % | 0.75 s | 0.32° / 0.038 m/s | 1.96 |
| EuRoC MH_01–05 | 94 % | 0.50 s | 0.27° / 0.033 m/s | 4.95 |
| TUM-VI room1 | 92 % | 0.50 s | 0.30° / 0.033 m/s | 7.44 |

Fixed 1 s windows (gated): sim handheld 98.6 %, EuRoC 89.6 %, TUM-VI 92.3 %: FAIL as before. The simulated cart cruises its 20 m straights at exactly 1 m/s (only vibration), where mono scale is unobservable: refinement fails to converge or keeps too few features, and the few accepted cart solutions are overconfident. Whether a real pushed cart (speed surges from pushing) is closer to this or to the car is open until cart data exists.

**Cart push, real-data noise, KITTI (user, 2026-10-11: yes to noise inflation and KITTI, add push variation to the cart).**

- Simulated cart now pushed: on moving legs the speed surges by ±0.15 m/s at 0.6 Hz (scaled with speed, stops stay exact; peak 0.57 m/s²). Retry pipeline on 10 seeds: **64/70 (91 %) initialize, median 1.25 s**, velocity error 0.11 m/s; velocity NEES 5.5 (6 above chi2_0.99): slightly overconfident, open.
- Real-data noise inflation is tuned by `python/tune_init_noise.py` on sequences no gate uses (EuRoC V1_01–03, TUM-VI room2; `fetch_euroc.sh vicon_room1`, `fetch_tumvi.sh room2`): IMU noise scale × pixel sigma grid, least inflation whose mean velocity NEES is in its 95 % band. `dynamic_init_eval --imu-noise-scale --pixel-sigma`.
- KITTI raw: `scripts/data/fetch_kitti_raw.sh` (unsynced "extract" drives, OXTS IMU at 100 Hz; default 2011_09_26 drives 0005, 0009, 0019, 0035, 0039, ~9.8 GB, CC BY-NC-SA, evaluation only) and `python/kitti_raw_to_euroc.py` (EuRoC layout: image_00, K_00/D_00 with k3, T_BS from calib_imu_to_velo · calib_velo_to_cam, OXTS rates and accelerations, pose ground truth from lat/lon/alt by the devkit's Mercator projection and roll/pitch/yaw). Checked on drive 0035: the world-frame specific force averages (0.28, −0.45, 9.81) m/s² and the gyro yaw rate matches the ground-truth heading to 0.005 rad/s. The Stage 1b gate reports every converted drive (a start every 5 s). First look (drive 0035 only, 14 s): accepted solutions inaccurate (velocity errors 0.4–5.3 m/s at ~6 m/s) and inconsistent; suspects: the front end at 10 Hz without motion prediction, camera–IMU time offset of the unsynced data, unknown OXTS noise.

**Noise tuning and KITTI results (2026-10-11).**

- `tune_init_noise.py` grid (IMU ×1–8, 1–3 px) on EuRoC V1_01–03 + TUM-VI room2: velocity error unchanged by inflation (~0.037 m/s), NEES falls 27.9 → 3.7; at **IMU ×4, 2 px** V1_02 (4.46), V1_03 (3.26) and room2 (3.48) are in or near band; V1_01 (slow, 0.2–0.4 m/s) stays ~3× overconfident at every setting (median NEES 11.8): open. Velocity truth checked: differencing EuRoC's smoothed positions over ±10 ms adds only 0.004 m/s. Adopted in the Stage 1b gate for EuRoC and TUM-VI (`REAL_NOISE`); simulation not inflated. Result: EuRoC retry NEES 1.23, TUM-VI 2.62.
- KITTI data issues found and fixed: OXTS timestamps jump back by up to 40 ms and have gaps up to 0.55 s (converter keeps a strictly increasing stream; the pipeline refuses windows with an IMU gap > 50 ms, `max_imu_gap`); velocity truth from differenced OXTS positions disagrees with the OXTS's fused velocity by 0.2 m/s median (0.5–0.7 m/s p90) at any baseline, so the converter writes the fused velocity into EuRoC's state columns and `dynamic_init_eval` uses state velocity when present. OXTS noise measured against ground truth (`python/kitti_imu_consistency.py`): gyro 1.74e-3 rad/s/√Hz, accelerometer 1.22e-2 m/s²/√Hz (10× / 6× ADIS), used by the converter; no further IMU inflation for KITTI. Camera–IMU time offset checked with `tracker_eval euroc --time-offset`: track residuals are lowest at 0 to −0.02 s (median 1.07 px, p90 4.0 px).
- KITTI retry (5 drives, a start every 5 s): 17/26 (65 %) initialize, median 2.5 s, gravity 0.93°, velocity error 0.89 m/s (speeds 4–14 m/s), velocity NEES 25 (from 971 before the fixes): still ~3× overconfident in sigma. Suspects: the front end at 10 Hz without motion prediction (heavy-tailed residuals, p90 4 px against a 2 px model), remaining OXTS model error.

**Stage 1b re-gated on the retry pipeline (user, 2026-10-11).** The gate now judges `initializeDynamic` as the system runs it, not one fixed window: per gated dataset (sim handheld, EuRoC MH_01–05, TUM-VI room1), success within 5 s ≥ 95 %, time to initialize median ≤ 1 s (plan: ≤ 1 s handheld), gravity median < 1°, velocity median < 0.1 m/s, and on simulation the mean velocity NEES in its 95 % band. Car, cart, fast rotation and KITTI reported; fixed windows reported as diagnostics. Result: **FAIL** on success rate only, everything else passes. (Superseded: **PASS** once the pipeline also takes static and in-place starts, below.)

| Retry pipeline | Success | Time to init (median) | Gravity (= roll/pitch) error median / p90 | Speed error median / p90 (relative median) | Velocity NEES |
| --- | --- | --- | --- | --- | --- |
| Sim handheld | 100 % | 0.50 s | 0.31° / 0.67° | 0.024 / 0.043 m/s (3.7 %) | 3.00 (band 2.45–3.60) |
| EuRoC MH_01–05 | **92.5 %** | 0.50 s | 0.25° / 0.74° | 0.030 / 0.116 m/s (6.2 %) | 1.23 |
| TUM-VI room1 | **91.7 %** (11/12) | 0.50 s | 0.31° / 0.46° | 0.035 / 0.056 m/s (3.7 %) | 2.62 |
| Sim car | 80 % | 2.1 s | 0.46° / 1.86° | 0.54 / 2.15 m/s (6.8 %) | 3.72 |
| Sim cart (pushed) | 91 % | 1.25 s | 0.20° / 0.48° | 0.069 / 0.275 m/s (7.9 %) | 5.50 |
| KITTI raw | 65 % | 2.5 s | 0.93° / 1.92° | 0.89 / 2.41 m/s (11.1 %) | 25.1 |

EuRoC's 5 failures: 4 refinement non-convergence, 1 scale gate; TUM-VI's 1: too few usable features.

**Static and in-place starts (user, 2026-10-11).** The TUM-VI room1 failure (start 0, both cameras) was not a dynamic-init failure.

- **What happens:** the camera is hand-held "still" for the first 6 s.
  - It rotates at 1–6°/s, with 0.1–0.4 m/s² of tremor and 2–8 px of raw disparity per 0.5 s, but translates only 1–3 cm/s.
  - That fails Stage 1a's stillness tests (accelerometer std 0.1 m/s², raw disparity 1 px).
  - The refinement refuses with "features": without translation nothing has the 0.2° parallax.
  - The linear solution was already within 0.5° and 0.15 m/s there.
- **The principle (user):** at rest gravity is the bias-corrected accelerometer reading, no speed needs estimating, and no odometry is needed, since the device is in place.
- **The change:** each attempt of `initializeDynamic` now tries, in order:
  1. **Static** (Stage 1a; disparity from the bearings via `pixels_per_radian`): truly still. b_g is the mean gyro.
  2. **In place** (`inPlaceInitialize`): rotating but not translating.
     - Gravity is the gyro-compensated mean specific force over the window (preintegrated: dRᵀ dv / T), with v = 0.
     - Velocity σ is 0.05 m/s (the residual translation of a hand), and enters the tilt covariance as (v_e − v_s)/T. b_g comes from the prior.
     - Accepted when the rotation-compensated median disparity (first-frame bearings rotated by the gyro into the last frame) is ≤ 1 px over ≥ 10 common features, and the mean specific force is within 0.3 m/s² of g.
  3. **Dynamic** (steps 1–2 and the scale gate).
- **Recording:** runs.csv's `init` column records the path. Unit test `InPlaceInit.RotationWithoutTranslation` checks that pure rotation at up to 0.3 rad/s gives tilt < 1e-3 rad, and that the same rotation at 0.3 m/s is refused (disparity > 5 px).

| Retry pipeline | Before | After |
| --- | --- | --- |
| TUM-VI room1, cam0 | 11/12 | 12/12 (start 0 in place at 2 s, gravity error 0.22°) |
| TUM-VI room1, cam1 | 11/12 | 12/12 (start 0 in place at 0.5 s, 0.42°) |
| EuRoC MH_01–05 | 62/67 | 67/67: the former failures were near-still starts (rotor vibration fails Stage 1a's accelerometer test); 6 starts in place, 1 static, gravity 0.05–0.46° |

Stage 1b gate: **PASS** (room1 success 100 %, median gravity 0.30°, velocity 0.028 m/s, NEES 2.40; EuRoC 100 %, 0.24°, 0.029 m/s, NEES 0.99). Sim, car, cart and KITTI are unchanged (no still starts). In-place NEES is ≈ 0 on EuRoC (v truly ~0), so 0.05 m/s is conservative there.

- **Restart on failure** (`dynamic_init_eval --restart S`, "restart" rows): before this change, restarting every 10 s initialized room1 start 0 at the 10 s restart (10.5 s).
- **Viewer:** `python/play_init.py room1 [--cam cam1] [--t0 0]`. It plays every attempt from a start, drawing the estimated (yellow) and true (green) gravity as plumb lines from the principal point, with the estimated vs true speed, from `trace.csv`.

How the references treat rotation-only starts (from their docs and papers, not verified in code):
- **Basalt:** gravity from the first accelerometer sample, v = 0, then the optimizer. Low-parallax points are simply not triangulated.
- **OKVIS2-X:** mean accelerometer reading plus a zero-speed prior. Its homogeneous landmarks keep points at infinity useful under pure rotation.
- **sqrtVINS (paper):** static or dynamic, with no explicit in-place case.

In-place init is a batch complementary filter, made safe by the vision "not translating" check. A feature-fitted homography is ambiguous with planar scenes, whereas the gyro-predicted one is not. It is still a candidate cross-check of gyro bias and time offset.

**Gate errors as RMSE (user, 2026-10-11: "rmse is better than median").** The Stage 1b gate checks gravity RMSE < 1° and velocity RMSE < 0.1 m/s (time to initialize stays a median, as a latency), and reports scale RMSE over dynamic hand-offs. Still **PASS**:

| Retry pipeline, RMSE | Gravity | Velocity (relative) | Scale |
| --- | --- | --- | --- |
| Sim handheld | 0.45° | 0.041 m/s (7.2 %) | 5.1 % |
| EuRoC MH_01–05 | 0.43° | 0.084 m/s (10.2 %) | 9.1 % |
| TUM-VI room1 | 0.45° | 0.042 m/s (3.9 %) | 2.9 % |
| Sim fast rotation | 0.55° | 0.064 m/s (20.8 %) | 12.4 % |
| Sim cart (pushed) | 0.29° | 0.157 m/s (18.4 %) | 25.0 % |
| Sim car | 1.35° | 1.39 m/s (18.4 %) | 23.7 % |

Scale against the milestone's < 5 %: met only on room1. The tails (worst 28 % EuRoC, 127 % cart, 103 % car) dominate the RMSE; not gated yet.

**The paper's no-refinement variant, and a limit of the feature-less solve (2026-10-11).** The paper (Sec. V-B) says only that "it is possible to skip iterative refinement and use a conservative initial covariance" (0.6 ms on a laptop). It gives no values, and it scores success by the ATE of the following 10 s of VIO, so a rough start that the filter later corrects still counts.

Implemented:
- `FeaturelessInitResult::covariance`: least-squares covariance of (v, gravity tangent). The residual variance comes from the fit, floored by the preintegrated position noise.
- `linearHandoff`: the linear solution propagated to the last keyframe, with that covariance mapped to tilt, position and velocity. Preintegration noise and bias priors are added.
- `InitRefinementPolicy` {kAlways (default), kFallback, kNever}.
- Eval: `dynamic_init_eval --refine`, `--linear-cov-scale`, and an `nr` row per fixed window.

Measured on the tuning sequences and simulation (`nr` rows, scale 1):

| NR, linear only | 0.1 s | 0.3 s | 0.5 s | 1 s |
| --- | --- | --- | --- | --- |
| Sim handheld: gravity RMSE / velocity NEES | 27° / 57 000 | 10.6° / 107 | 1.9° / 7.0 | 0.37° / 9.6 |
| EuRoC V1_01–03 | 4.4° / 11 (1 accepted) | 3.4° / 50 | 3.1° / 27 | 1.1° / 16 |
| TUM-VI room2 | 3.7° / 327 | 1.6° / 18 | 1.1° / 5.9 | 0.79° / 10.5 |
| Sim cart | 8.0° / 8 900 | 5.3° / 2 200 | 2.9° / 18 | 3.5° / 40 |
| Sim car | – | 2.2° / 48 000 | 1.6° / 26 000 | 4.4° / 58 |

The least-squares covariance is overconfident by 3× to 10 000×. Its errors are systematic: a wrong translation direction biases every equation alike, and the residuals stay small. So no fixed factor makes it conservative. kAlways stays the default, and NR remains a diagnostic until Stage 3 can score it by the paper's VIO criterion.

**Straight-path degeneracy of the feature-less solve.**
- **The cause:** each pair's equations are projected onto the plane orthogonal to that pair's translation direction, which removes its scale (Prop. 2). On a straight path every pair's translation is parallel, so the speed along the path vanishes from the system. The least-squares solution returns ≈ 0 for it, which is not an estimate.
- **The evidence:** the linear velocity error is 80–100 % of the speed on the sim cart and car at every window length (0.1–1 s). On handheld motion, whose path curves, it falls to 7 % at 1 s.
- **Who recovers it:** only the refinement does (cart 91 % success, 25 % scale RMSE), through landmark depths shared across frames. The 6 diverged cart refinements start from this ≈ 0 speed.
- **Consistent with the user's experience** (2026-10-11: sqrtVINS "works the best" on a cart driving a boustrophedon): the U-turns change the travel direction, which makes speed observable.
- **Candidate fix (a deviation from the paper, to justify on cart data):** add relative-scale equations from features seen in three or more keyframes. A common feature fixes the ratio of the pair scales s_ij / s_ik, which restores the along-track speed whenever the speed changes. Alternatively, give the refinement an along-track speed start from those triplets.

**Triplet relative-scale equations, tried (2026-10-11).** Implemented in `featurelessInit` (`FeaturelessInitConfig::triplet_scale`). For keyframes i, j, k, a common feature's unit-baseline depths at i give s_ij μ_ij = s_ik μ_ik. With ρ the median ratio, that adds one equation (t_ijᵀ(A_ij x + rb_ij) − ρ t_ikᵀ(A_ik x + rb_ik)) / √(1+ρ²) = 0. Translation signs come from positive depths, and features need ≥ 2° of parallax.

| Sim cart, 1 s, linear solve only | Without | With |
| --- | --- | --- |
| No pixel noise: gravity / speed error | 3.24° / 50 % | 0.19° / 7 % |
| 0.3 px noise | 2.66° / 53 % | 0.36° / 18 % |
| 1 px noise | 2.35° / 85 % | 1.08° / 63 % |

So the equations are right, and the simulator's 1 px noise swamps them: it is drawn independently per frame, where real tracking jitter is ~0.1–0.3 px and correlated.

Through the full retry pipeline they do not pay off. The refinement already recovers the speed from its landmarks, and the extra equations sometimes hand it a worse start that it accepts confidently. Sim cart: scale RMSE 28 → 119 %, NEES 5.2 → 93 (one 0.18 vs 0.90 m/s solution). Car: success 80 → 91 %, but scale 24 → 43 % and NEES 3.7 → 6.7. Handheld and fast rotation are unchanged. **Default off**; re-test on real cart data (`dynamic_init_eval --triplets`). Weighting the triplets by their ratio spread changed nothing and was removed.

**Stillness tests and turns (user, 2026-10-11).**
- **Simulation allowance:** the simulator's independent 1 px per-frame noise kept every still start from passing the 1 px disparity limit. `dynamic_init_eval` sim now adds 3σ (`still_noise_px`; 0 on real data). The sim cart's stops now start static: 11 starts at 0.01–0.16°. Cart success is 100 % and its NEES 3.96.
- **Quantile, not median:** stillness is tested at the 90th percentile of feature disparity (`still_disparity_quantile`). Outdoors most features are distant and barely move while the device translates, and any near feature that moves proves translation.
- **Remaining false in-place starts:** 8 on the sim cart, all at the end of a U-turn arc as the cart decelerates into a stop (0.1–0.6 m/s at window start). Gravity errors are 1–2° (NEES up to 13).
- **Why (user):** a turn is radial, not pure rotation, and the camera looks ahead. Translation along the optical axis barely moves features near the focus of expansion, and the sim's 4 px allowance hides ~4 cm of travel. On real data the limit is 1 px.
- **Why the IMU cannot help:** on an arc the accelerometer sees the centripetal acceleration v·ω (and any braking) as well as gravity. A static or in-place solution, which assumes zero acceleration, therefore tilts its gravity toward the outside of the turn: 0.73° at 0.5 m/s on the 2 m radius, 2.9° at 1 m/s. The gyro-compensated specific force cannot reveal it (constant braking is indistinguishable from tilt), so only vision can.
- **The dynamic path is unaffected:** it models the motion through preintegration (sim cart gravity RMSE 0.32° on dynamic starts).
- **Next step if real cart data shows it:** a coherent-translation test, i.e. fit the expansion pattern (epipole) to all rotation-compensated flow. Its noise falls as 1/√N, rather than thresholding a per-feature quantile.

**Init code review (2026-10-12).** Fixes: the linear solve refuses fewer than six equations (two pairs, no triplets read a nonexistent 6th singular value: on sim fast rotation 5 "conditioning" refusals were that garbage, now "pairs"); the retry refuses a window the IMU does not cover from its start ("imu", was an uncaught throw) and finds a gap straddling the window start; static/in-place successes clear the failed attempts' linear fields; growth must be > 0. The **linear (NR) hand-off covariance** was rederived: the position row had a gravity term that cancels and lacked the tilt coupling; the preintegration dtheta was rotated although already in the last frame; the bias priors were not propagated. They now enter through the window's deltas and through the linear solution (re-solved with the bias perturbed, central differences), with the bias cross-covariance kept. `test_dynamic_init`: tilt + velocity NEES 4.57 (5 dof, 100 windows, biases drawn from the prior), band [4.40, 5.64]. Stage 1b gate (`python -m msckf_gates.stage1b_dynamic_init`): still **PASS**, retry path unchanged (refined hand-off). NR rows (not gated) accept less, since the bias prior now widens the velocity sigma: 1 s windows sim handheld 100 → 80 %, EuRoC 82 → 51 %, TUM-VI 92 → 77 %, fast rotation 40 → 13 %; on sim the biases are given exactly, so there it is conservative.

Remaining gaps to sqrtVINS: (2) the paper's no-refinement variant: implemented, but with no usable conservative covariance yet (above); (3) the window-retry policy of our step 3.

Earlier result, all frames: EuRoC: 7 of 67 starts fail (excitation gate 3, too few usable features 3, no convergence 1). Its window scale misses 5 % in half the runs, tracking excitation: EuRoC's 1 s windows carry 1.1–1.8 m/s² of acceleration against 2.4 (TUM-VI) and 3.5 (sim), and the scale failures drop from 9/15 in the lowest excitation quartile to 3/15 in the highest. Mono scale is observable only through acceleration; the plan's answer is to retry with a longer window (step 3), not yet implemented.

**Cart baseline.** sqrtVINS is the only initializer observed to work on the pushed cart, so it's the reference for cart data. Run it as an unmodified binary on the same segments and windows; it's LGPL-3.0, and its source stays closed under the clean-room rule (user: paper only). On cart data, the Stage 1 gate is matching its success rate.

#### Cold start: the gyro bias (2026-12-26)

**Cause.** EuRoC's gyro bias is 0.08 rad/s. The refinement's prior sigma is 0.005 rad/s (a prior calibration), so zero biases are 16 sigma off. Study `python/msckf_gates/stage1b_bias_study.py`: a start every 2 s on the 11 sequences, 641 starts, before the fix:

| Prior biases | Gravity RMSE | Velocity RMSE | Velocity NEES (3 dof) |
| --- | --- | --- | --- |
| both from ground truth | 0.65 deg | 0.084 m/s | 3.8 |
| gyro known, accelerometer zero | 1.48 deg | 0.098 m/s | 3.5 |
| gyro zero, accelerometer known | 1.94 deg | 0.416 m/s | 14.6 |
| both zero | 2.44 deg | 0.228 m/s | 14.0 |
| both zero, gyro sigma 0.1 rad/s | 3.19 deg | 0.579 m/s | 3.7 |

586 to 605 of the starts succeeded, so the rows cover slightly different sets.

A wider gyro prior makes the start consistent, not accurate.

**Fix: use the rest at the start.** 9 of the 11 sequences start at rest, but only two passed as static: idling motors shake the accelerometer above 0.1 m/s^2, and the in-place test needs the gyro bias. Decisions:
- When the raw disparity is below 1 px, the images decide, up to 2 m/s^2 of accelerometer spread (the zero-velocity update's limits, now shared).
- Gyro bias = mean gyro. Its sigma includes the rotation that 1 px allows over the window. For 0.5 s, the usual window, that is 4.4 mrad/s, divided by the sine of the off-axis angle to cover rotation about the optical axis. It is not fused with the prior: a prior calibration's 5 mrad/s would pull a cold start halfway back to zero.
- Accelerometer bias: at rest only its component along gravity is observable (|f| - g). Static starts estimate it, well when calm. With vibration it is weak (gain 0.11 at the default 0.05 prior sigma and 0.5 s), because the residual velocity change hides it; in-place starts keep the prior. The horizontal components stay correlated with the tilt; the filter separates them once the device rotates.
- This is outside the sqrtVINS paper, which takes the biases as known.

**Result** (`stage3_init_study --bias zero`, ZUPT on, geometric mean ATE over OpenVINS's published): no FEJ 1.62x -> 1.30x, FEJ 2.28x (1 diverged) -> 1.28x (none). The ground-truth start gives 1.29x / 1.29x; our start from ground-truth biases 1.30x / 1.33x. Differences of a few percent are noise. Without ZUPT results stay erratic (V1_02 diverges or not on small changes). Bias sigmas for an uncalibrated IMU (`--bias uncalibrated`) give the same ratios.

**Open.**
- MH_01 and MH_02 start in motion. Dynamic starts from zero biases are unchanged by this fix (NEES 14).
- V1_01 has 0.55 m/s^2 of accelerometer bias, 11 sigma of the default 0.05 prior: 2.6 deg of tilt error against a sigma of 1.2 (1.4 with a 0.1 prior).
- Disparity cannot see slow motion past a distant scene: 1 px in 0.5 s is 0.09 m/s at 20 m and 0.44 m/s at 100 m, against a claimed 0.05 m/s. Watch the outdoor static starts.

#### In-place starts wait for motion (2026-12-27)

**Rule for comparing systems (user):** when to start and how is part of the system. Systems are compared on the whole run from their own first pose, with the start time shown. Shared-time ATE is for diagnosis only.

**Cause.** A handheld device that wobbles without translating started "in place" with v = 0. The hand-off was good. But no feature had parallax, and no zero-velocity update ran in the starts looked at, so the filter drifted on the IMU alone. TUM-VI corridor3 drifted by about 0.7 m, then one feature moved the state by 2.97 m.

**Decision (user: rather start later and be more accurate over the whole trajectory).** `msckf_run` no longer starts in place; it waits until the device stands still or moves. `--in-place` brings the old behaviour back. The initializer's own default (`try_in_place`) is unchanged, so Stage 1b still tests it.

**Result, whole runs** (`stage3_in_place_study`, no FEJ, waiting against in place; the study prints the inverse): TUM-VI 0.84x; EuRoC, UZH-FPV and LaMAria 1.00x. No divergence. room2 0.112 to 0.047 m, room4 0.091 to 0.054, corridor2 0.190 to 0.096, corridor3 0.546 to 0.376. The large errors stay (slides2 5.6 m, corridor1 1.7 m): they are drift, not the start.

**Result, the start alone** (`stage3_start`, a start every 10 s, RMSE ATE over the first 10 s): TUM-VI 0.135 to 0.012 m; EuRoC 0.078 m and UZH-FPV 0.394 m, both unchanged. All 319 starts still succeed; 264 have ground truth to score (EuRoC 120, TUM-VI 96, UZH-FPV 48, none of its starts at rest). The TUM-VI gain comes from the 9 in-place starts, all at the beginning of a recording. The version that starts in place needs `-- --in-place`. The two versions are scored over different seconds when one starts later.

**Same moments for every system** (`stage3_start_compare`, 74 random clips, in-place starts still on; good = started within 10 s and at most 0.1 m ATE over the next 10 s):

| Good starts | msckf_x | OpenVIO | OpenVINS, moving start on | visloc | OpenVINS as shipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| EuRoC, still (20) | 20 | 15 | 16 | 17 | 13 |
| EuRoC, moving (20) | 16 | 13 | 10 | 3 | 0 |
| TUM-VI, still (14) | 13 | 14 | 12 | 14 | 9 |
| TUM-VI, moving (20) | 20 | 20 | 16 | 13 | 0 |

With waiting, msckf_x on the same clips: TUM-VI still 14 of 14, RMSE ATE 0.118 to 0.008 m, median wait 1.4 to 2.1 s; the other three groups keep their counts and errors. On EuRoC msckf_x gets ground-truth bias priors and visloc the calibration's, so TUM-VI is the fairer comparison. msckf_x also uses the whole recording's tracks, cut at the clip, so its first image has mature features; the others detect from scratch.

**Rejected.** Looser bias priors: the starts got worse.

**Open.**
- UZH-FPV starts in mid-flight: 0.39 m, 3.3 deg of tilt, 1.04 m/s.
- The zero-velocity update does not hold a device that turns in place. A rotation-compensated stop test would.

### Stage 1 metrics

The protocol is adopted from sqrtVINS, so results compare directly with its published monocular numbers. Split each sequence into 10 s segments and, at each segment start, run initialization with windows of 0.1, 0.2, 0.3, 0.5, 0.75 and 1.0 s. A run succeeds only if all three hold:

1. The linear system is well-posed and passes the excitation gate.
2. Refinement converges and produces a valid covariance.
3. VIO position ATE over the following 10 s stays below a threshold, reported at 0.1, 0.3 and 0.5 m.

Run on simulation (50 seeds per scenario), EuRoC and TUM-VI (left camera only), and cart data. This judges initialization by whether the VIO that follows actually works, not just by the initial state. Targets below are proposed starting points.

Gate split (decided at the start of Stage 1): condition 3 needs the filter, which is Stage 3. So the Stage 1 gate covers everything measurable against ground truth at hand-off: conditions 1 and 2, gravity, velocity and scale error, initial NEES and runtime. The success rate with condition 3 (VIO ATE over the next 10 s) is re-run, and gated, once Stage 3 exists; the targets below stay as they are.

Build order: 1a static init (needs only the IMU, plus the tracker's median disparity when available), IMU preintegration (cross-checked against GTSAM), a minimal KLT tracker on our camera models that feeds bearings and disparity to the initializer (sqrtVINS style; the Stage 2 front end replaces it), then 1b: linear solve, refinement, excitation gate.

IMU preintegration (`include/msckf/imu/preintegration.h`), decided in implementation:

- Forster et al. (T-RO 2017): ΔR, Δv, Δp in the frame at t_i, bias Jacobians for the first-order bias correction, and the 9×9 covariance in the filter's order (δθ, δp, δv, all in frame i; GTSAM's covariance uses body-frame p, v errors and is rotated for comparison).
- Two step schemes. `kForster` rotates each step's acceleration with ΔR at the step start, as the paper and GTSAM do. That ignores the rotation within the step and is first order: 1.6 mm position error after 1 s of handheld motion at 400 Hz, 14 mm under fast rotation, comparable to the IMU noise over the same window. `kMidpoint` (default) uses ΔR Exp(ω dt / 2), with the half-step rotation carried into the error and bias Jacobians: second order, 10 µm and 78 µm. `kForster` is kept for the GTSAM cross-check.
- `integrateRange` averages the two samples bounding each interval, linearly interpolated at clipped ends.
- Tests: exact simulator states predicted (both schemes, convergence order 2 vs 1 measured), bias Jacobians vs finite differences (3e-7), covariance vs 500 Monte Carlo runs (NEES in band), and `kForster` against GTSAM's ManifoldPreintegration step for step (`test_preintegration_gtsam`, built when GTSAM is found).

Minimal KLT tracker (feeds bearings and disparity to the initializers; the Stage 2 front end replaces it): OpenCV pyramidal LK, forward-backward check, Shi-Tomasi grid detection masked by the camera model's valid region, and RANSAC on unit bearings with angular residuals. Evaluation, decided before implementation:

| Layer | Data | Ground truth | Measures |
| --- | --- | --- | --- |
| Exact multi-frame | TartanAir v2 (CC BY 4.0), left-front pinhole 640×640, 10 Hz: RetroOffice easy/hard, Office hard, OldTownFall easy/hard, OldTownNight hard, AmericanDiner hard | Depth + poses: each feature's true position in every later frame, with occlusion and depth-edge checks (corners often sit on depth edges, where interpolated depth is not trustworthy; such features are excluded and counted) | Pixel error vs track age (drift), accepted-but-wrong rate, RANSAC precision/recall on real failures |
| Real single step | KITTI Flow 2015 (CC BY-NC-SA, evaluation only), 200 training pairs | LiDAR flow, 10 → 11 | End-point error and outlier rate on real driving images |
| Real long tracks | EuRoC MH_01–05 and TUM-VI room1, cam0 and cam1 each as a mono sequence; later KITTI odometry and KITTI-360 fisheye | Ground-truth camera poses (mocap pose + extrinsics) | Triangulation residual of each track (≥ 5 observations), pairwise angular epipolar error, outlier rate, each above a noise floor measured on AprilGrid corners (TUM-VI calib-cam1) |
| Statistics | All of the above | none | Track length (median, survival), features per frame, coverage, runtime |
| Disparity for init | EuRoC still windows (static-init gate) | IMU stationarity + ground-truth motion | Separation of still and moving windows by median disparity |

A rendered ray-caster (exact truth for every camera model) was considered and dropped as overkill: TartanAir gives exact truth on realistic images, its toolkit can re-render Double Sphere and EUCM if needed, and the fisheye models are covered by the real-data layers. Datasets come from `scripts/data/fetch_tartanair.sh` and `fetch_kitti_flow.sh`.

Primary tracker goal (user, 2026-10-11): **track each feature as long as realistically possible, with few drop-and-rediscover events.** Measured on TartanAir, where depth and poses give each feature's true visible span (in the valid region, not occluded), followed past the track's death:

- **Completeness:** tracked length / visible length per track.
- **Premature loss:** ended tracks whose point was still visible, by cause (LK failure, left valid region, forward-backward, RANSAC). The tracker reports every dropped feature with its reason.
- **Re-detection rate:** new detections whose 3D point projects within 2 px of a dropped, still visible track's point (a duplicate landmark for the filter).
- **Overtracked:** tracks followed past their point's visibility (tracking the wrong thing).

First measurement (RetroOffice easy P000, default settings): median tracked length 1 frame against 7 visible, completeness median 0.25, 75 % of ended tracks premature (mostly the 0.5 px forward-backward check), 18 % of new tracks re-detections. Settings are tuned with `python/tracker_sweep.py`, which reports these metrics next to the accuracy guards (gross errors beyond the floor) for a grid of settings.

Findings that shaped the evaluation:

- **TartanAir's truth is not sub-pixel exact.** An oracle (each detection patch aligned straight into the later frame, starting at the true pixel, no tracker involved) disagrees with the depth/pose truth by a median of 0.45 px after one frame and 1.1 px after five, the same as the tracker. Pose timing, depth scale, focal length and principal point were checked and are not the cause; the rendered images and the geometry simply disagree at that level. TartanAir is therefore judged relative to the oracle floor, never in absolute pixels.
- **Real data with pose ground truth only** (EuRoC, TUM-VI): the triangulation residual mixes tracker, ground-truth and calibration error. On TUM-VI the floor is measured with AprilGrid corners (exact static points) on calib-cam1 through the same ground truth: median 0.38 px, p99 1.2 px, against KLT's 0.77 px and 9.4 px on the same sequence. EuRoC has no such board in the Machine Hall; its residuals are reported, not gated. A camera-to-ground-truth time offset was ruled out (0 ms is a sharp minimum).
- **KITTI Flow**: the ground truth is semi-dense, so sampling uses all four neighbours when valid and otherwise inverse-distance weighting within 1.5 px (requiring four valid neighbours left ~5 % of features evaluable).
- **Robust estimation:** LO-MSAC (MSAC scoring, local optimization by iterated reweighted least squares) replaces plain RANSAC: mean F1 0.973 vs 0.937 with 50 % outliers and noise near the threshold. MAGSAC++ is the next step if a gap remains.
- **Track length on real data is observation-weighted.** The baseline per-track median on EuRoC was 2–5 frames although only ~6 of 200 features are replaced per frame (a typical live feature lasts ~35 frames): the per-track median counts every weak detection that dies within a frame or two. The gate uses the median over observations of the length of the track each belongs to (how long the tracks feeding the filter are), and reports the per-track median with the share of tracks dying within 2 frames.
- **Optional drift layer:** MPI Sintel (exact dense flow and occlusion masks for every consecutive pair) would give an exact multi-frame drift measurement by chaining flow, with RANSAC off (non-rigid scenes). Not yet adopted.

Goal refined (user, 2026-10-11): **a high number of stable tracks.** Long tracks alone are not enough; the filter needs many of them, spread over the image, at every frame.

Tuning sweep (`tracker-sweep`, TartanAir P000 of the 7 sets; forward-backward 1 px, LO-MSAC 1 px unless noted):

| Setting | Completeness median / mean | Premature loss | Re-detected | Gross (> floor + 2 px) |
| --- | --- | --- | --- | --- |
| Defaults (3 levels, block 3) | 0.33 / 0.49 | 70 % | 27 % | 4.7 % |
| 4 pyramid levels (5: identical) | 0.43 / 0.51 | 67 % | 23 % | 3.7 % |
| + constant-velocity prediction | 0.42 / 0.51 | 68 % | 24 % | 3.4 % |
| + Shi-Tomasi block 7 | 0.50 / 0.54 | 64 % | 20 % | 3.8 % |
| + block 11 | 0.50 / 0.54 | 64 % | 17 % | 4.0 % |
| + block 11, quality 0.05 | 0.50 / 0.57 | 61 % | 16 % | 4.0 % |

A 31 px LK window was worse. Overtracking rises to ~4 % at quality 0.05. The plateau is the translation-only, raw-intensity, frame-to-frame LK model: ~60 % of ended tracks still die while their point is visible, 74 % of forward-backward drops happen on the first step after detection (median round trip 7.5 px), and gross errors stay ~4 % (gate: 2 %).

**Head-to-head against Basalt (decided 2026-10-11): if Basalt's tracker is better, use it** (BSD-3). Basalt's frame-to-frame flow differs on exactly the weak points above: an SE2 warp on a sparse 52-point patch, mean-normalized intensities (gain invariant), inverse-compositional Gauss-Newton, a 0.3 px forward-backward check, and one FAST corner per empty 50 px cell.

- **Method:** Basalt's own code runs unmodified, not a re-implementation. A hand adaptation was written and discarded in favour of this. The local Basalt checkout's pybind11 module (`src/python/basalt_pybind.cpp`, built with `BASALT_BUILD_PYTHON_BINDINGS=ON`) gains `basalt.OpticalFlow(model, params, width, height, config)`. It wraps `OpticalFlowFactory` (VioConfig defaults, any field overridable) through Basalt's own input and output queues; `process(t_ns, image)` returns the live keypoint ids and pixels. A committed script runs it over a sequence and writes the tracks. A replay mode in `tracker_eval` then scores them with exactly the evaluation used for our tracker. Basalt does not report why a track died, so its drop causes are "unknown". `tracker_eval` and `KltTracker` already share a `FeatureTracker` interface (`include/msckf/vision/feature_tracker.h`), which the replay plugs into.
- **Fairness:** both trackers are run at Basalt's defaults and at a matched feature budget (Basalt's 50 px grid gives ~144 cells on 640×640, against our 200 features; a 40 px grid gives ~256). Our tracker is run at defaults and at the best sweep setting. The same images and the same valid-region mask are used for both.
- **Status (2026-10-11):** the binding is built (`~/work/basalt`, build dir `build/relwithdebinfo` configured with `BASALT_BUILD_SHARED_LIB=OFF`, because the shared libbasalt cannot link vcpkg's non-PIC static ffmpeg) and tested (`test/python/test_basalt_pybind.py`: a known 2.3 / -1.7 px Fourier shift tracked to < 0.05 px RMS). It also exposes Basalt's AprilGrid detector (`detect_aprilgrid`, `aprilgrid_corners_3d`). Instead of a replay mode in `tracker_eval`, both trackers write the same `tracks.csv` (`tracker_eval tracks`, and the Basalt runner in `python/tracker_compare.py`) and one Python scorer computes every metric.
- **How Basalt detects:** only to spawn tracks. After tracking, FAST runs only in grid cells without a live point, one corner per empty cell (threshold 40 halved down to 5); live tracks are never re-detected and a lost track is never recovered. `frame_to_frame` aligns against the previous frame's patch, starting at the previous position (no motion prediction); Basalt's `patch` flow aligns against the patch from the detection frame (no accumulation) and is scored too.

Comparison metrics, chosen for the refined goal. Every one is reported per tracker, per sequence, on TartanAir (with truth) and on EuRoC / TUM-VI cam0 and cam1 (statistics only):

| Question | Metric | How |
| --- | --- | --- |
| How many stable tracks? | Stable tracks per frame | Median over frames of live features with age ≥ 5 and ≥ 10; on TartanAir only those still within floor + 2 px of truth |
| How well spread are the detections? | Cell coverage | Share of the valid region's cells (8×8 grid; a cell counts if ≥ 50 % valid) holding ≥ 1 live feature, median over frames; separately for all features and for stable (age ≥ 5) ones |
|  | Evenness | Normalized entropy of features per cell (1 = perfectly even), median over frames |
|  | Detection placement | Share of new detections landing in empty cells vs next to live features (≤ min. distance), the latter being wasted budget |
| How long do tracks survive? | Survival curve | Kaplan–Meier estimate of P(track age ≥ k), tracks alive at sequence end censored; reported: median survival and survival at 5, 10, 20 frames |
|  | Observation-weighted length | Median length of the track each observation belongs to |
|  | Completeness, premature loss, re-detection, overtracking | As defined above (TartanAir) |
| Are the tracks right? | Accuracy guard | Gross-error share and excess over the oracle floor (TartanAir); triangulation residual against the AprilGrid floor (TUM-VI) |
| Cost | Runtime | ms per frame, same machine, single thread for both |

Decision rule: adopt Basalt's tracker if it gives more stable tracks per frame and longer survival at no worse coverage, and passes the accuracy guards. If it wins on survival but loses on coverage, adopt its tracking and keep our grid detection. Either way the result and the chosen settings are recorded here.

**Drift truth on real images: TUM-VI calib-imu1–4** (static AprilGrid, 20 Hz, fast excitation motion; the calib-cam sequences are only 4 Hz). Basalt's detector gives the corners of every frame; with the published pinhole-equi calibration (Basalt's kb4) their bearings give each frame's board-to-bearing homography (DLT on unit bearings, corners > 1 px refitted out, frames with fit RMS > 0.5 px dropped; median fit 0.09 px). A feature inside the detected board is mapped to board coordinates in its first such frame and predicted in every later one; drift is the pixel distance to that prediction. The floor is the same scoring on the detected corners themselves. Two failure modes are separated:

- **Aliasing:** the grid repeats (pitch ~33 px in the image), and with no motion prediction a tracker whose search starts more than half a pitch from the truth converges on the same pattern on the neighbouring tag. Traced (Basalt track 2270, calib-imu1 frames 228→229): the board moved 19 px up, the track 13.7 px down, landing exactly one tag row off. Counted as a track whose board offset is within 0.2 pitch of a non-zero multiple of the pitch. Natural scenes rarely repeat like this, so aliasing is reported separately from gradual drift.
- **Grid corners:** FAST does not fire on the AprilGrid's X-junctions, Shi-Tomasi does (Basalt's nearest feature to a corner is ≥ 3.2 px away, ours median 0.3 px). Drift at corners is therefore only defined for our tracker; the board-wide homography truth covers both.

Results (`python/tracker_compare.py`, 2026-10-11; medians over sequences, cam0 and cam1 each a sequence; Basalt with its shipped TUM-VI / EuRoC config, also used for TartanAir):

| Data | Tracker | Coverage (stable) | Evenness | Survive ≥ 5 frames | Die within 2 | Drift > 1 px | Aliased | Error at age 5 / 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| calib-imu1–4 | ours | 66 % (59 %) | 0.82 | 39 % | 53 % | 61 % | 7.5 % | 0.26 / 0.58 px |
| | Basalt | 80 % (63 %) | 0.90 | 25 % | 70 % | **2.1 %** | 22 % | **0.07 / 0.15 px** |
| | floor (corners) | | | | | 2.6 % | 0 | 0.08 / 0.10 px |
| room1 | ours | 80 % (50 %) | 0.89 | 35 % | 55 % | | | |
| | Basalt | 86 % (60 %) | 0.93 | 22 % | 71 % | | | |
| EuRoC MH_01–05 | ours | 78 % (70 %) | 0.90 | 42 % | 48 % | | | |
| | Basalt | **98 % (81 %)** | 0.96 | 21 % | 72 % | | | |
| TartanAir (7 × P000) | ours | 83 % (13 %) | 0.94 | 8 % | 81 % | | | |
| | Basalt | 95 % (0 %) | 0.96 | 0.6 % | 96 % | | | |

- **Spread:** Basalt wins everywhere (one FAST corner per empty cell). Our tuned setting (quality 0.05) loses a third of the coverage.
- **Accuracy:** Basalt's tracks barely drift: at the AprilGrid floor through age 20, and 2 % exceed 1 px against 61 % of ours. Its losses are aliasing jumps (22 %, a repeating-pattern effect) rather than drift.
- **Survival:** ours lives longer on every dataset; Basalt's 0.2 px forward-backward limit discards anything uncertain (70 % of its tracks die within 2 frames). On TartanAir (10 Hz; median motion 16–49 px per frame, p90 up to 85 px, against 3 px on EuRoC and 13 px on room1) Basalt keeps almost nothing: without motion prediction the search starts outside its convergence range. Gyro-aided prediction (deferred, user 2026-10-11: "this will come later when we want to squeeze more out of Basalt") targets exactly this and the aliasing.
- Runtime per frame: Basalt 4–9 ms, ours 9–14 ms (same machine, Basalt via its module with TBB).

**Decision (user, 2026-10-11): adopt Basalt's front end, then compare it with sqrtVINS's and try to improve on it.**

- **Adoption by vendoring:** Basalt's flow (frame-to-frame and patch variants, the patch alignment, grid FAST detection, the image pyramid) is copied into `src/vision/` under BSD-3 with attribution, behind `FeatureTracker`, without TBB or vcpkg. Gate: identical ids and pixels to the unmodified Basalt module on the same sequences.
- **sqrtVINS (LGPL-3.0): paper only.** Its code is never opened (user: "don't look at sqrtVINS code. Just the paper"); only the license file was checked. Its front end is re-implemented clean-room from the paper (Peng, Chen, Wu, Huang, T-RO 2025, arXiv 2510.10346) as another `FeatureTracker` and scored with the same metrics.
- **Vendored (2026-10-11):** `include/msckf/vision/basalt_flow.h`, `src/vision/basalt_flow.cpp` (`BasaltFlowTracker`; frame_to_frame and patch, patterns 24/50/51/52, optional valid-region mask). basalt-headers (image, pyramid; byte-identical to Basalt's) moved from test-only to a build dependency. `python/basalt_flow_check.py` gates it against the unmodified module on one sequence per dataset (500 frames): points are matched by position within each frame (not by id, since one point dropped in only one run shifts every later id), and at most 0.1 % of either run's points may lack a partner within 0.01 px. frame_to_frame (adopted) passes everywhere, ≤ 0.02 % unmatched; TartanAir exactly. Not bit-identical: float evaluation order differs (Basalt's -O3 -march=native alone does not reproduce it). Patch mode is reported, not gated: up to 0.6 % unmatched on EuRoC, whole points a median 14 px away, from frame 15 on; its fixed templates make one borderline forward-backward decision persist. Consistent with float sensitivity, unproven; to be resolved if patch mode is ever adopted.
- **Stage 1 tracker gate re-targeted (2026-10-11)** to the adopted front end: `stage1_tracker` runs the vendored flow (`tracker_eval --tracker basalt`, now accepted by every mode) with Basalt's shipped settings pinned in our repo (`msckf_gates.common.FRONT_END_TUMVI` / `FRONT_END_EUROC`: 40 / 50 px grid, 0.2 px forward-backward, pattern 51, 3 levels), plus the valid-region mask so every feature has a bearing. The gate no longer depends on the Basalt checkout. Its synthetic layer is `test_basalt_flow` (known sub-pixel shift: 0.035 px RMSE frame-to-frame, 0.030 px patch; < 2 % of drops away from the image edges; mask keeps features in the model's domain). Thresholds unchanged (the plan's targets). `--tracker klt` re-runs the original KLT gate. First result (`gate_out/stage1_tracker/report.md`): **FAIL**. Passes EuRoC track length (observation-weighted median 50–99 frames; KLT 2–5, failed), room1 median residual 0.10 px above the AprilGrid floor (KLT 0.21), TartanAir median error (at or below the oracle floor), synthetic and disparity. Fails room1 residuals > 2 px (3.4 / 3.3 %, target < 2 %; KLT 8 %) and TartanAir gross errors (2.4–25.9 %, target ≤ 2 %; KLT 1.3–12.9 %). The failures are a minority of grossly wrong tracks: on AmericanDiner the tracks alive at age 10 are a median 90 px off, locked onto repeating texture consistently enough to pass the forward-backward check. Causes: no motion prediction (TartanAir moves 16–49 px per frame; gyro prediction deferred) and no geometric outlier rejection (Basalt's mono front end has none; our pipeline step 5 does, and `FeatureTracker::rejectEpipolarOutliers` already implements it). Seen with `python/play_tracks.py AmericanDiner/Data_hard/P000` (gross errors drawn red, with a line to the true pixel): the gross errors sit on the checkerboard floor, each track jumped one tile to the matching corner and stayed locked (frame 134: 23 of 23 evaluated tracks gross; booths, tables and walls clean). The same repeating-pattern aliasing as on the AprilGrid. Bearing RANSAC in the front end (fits the relative motion to the tracks themselves, no IMU needed) was proposed and declined for now (user, 2026-10-11).

**Deferred front-end improvements** (user, 2026-10-11: note and move on; the stage 1 tracker gate stays at FAIL on TartanAir gross errors and room1 residuals > 2 px until one of these lands):

- **Hybrid Shi-Tomasi / FAST detector.** Checkerboard-like patterns (TartanAir AmericanDiner's floor, the AprilGrid) are where FAST is weak: its corners sit on the X-junctions, which repeat tile to tile, and the tracks jump to the identical neighbour (seen in `play_tracks.py AmericanDiner/Data_hard/P000`). Shi-Tomasi responds to X-junctions properly (on the AprilGrid ours sit 0.3 px from the corners, Basalt's FAST never closer than 3.2 px). Keep Basalt's one-per-empty-cell grid, score candidates with both.
- **Gyro-aided prediction** in the vendored flow: start each alignment at the rotated bearing, so motion beyond half a pattern period (TartanAir: 16–49 px per frame) no longer converges on the neighbour.
- **Bearing RANSAC** (declined for now): reject tracks inconsistent with the relative motion fitted to all tracks.
- `tracker_compare` variant `vendored` runs it, so the adopted tracker is in every benchmark run; `python/play_tracks.py` plays a TUM-VI recording with its tracks (imshow).
- **Improvements** are measured on top of the vendored Basalt flow. Gyro-aided prediction is deferred until we want to squeeze more out of Basalt (user, 2026-10-11).

| Metric | How | v1 target |
| --- | --- | --- |
| Success rate | Share of segment starts meeting all three conditions, per window length and ATE threshold (condition 3 from Stage 3 on) | ≥ 95% at 0.5 m with a 1 s window on EuRoC and TUM-VI |
| Cart success rate | Same protocol on cart sessions, static and rolling starts | ≥ the sqrtVINS binary on the same segments |
| Time to initialize | Shortest window meeting the success target | ≤ 1 s handheld; static path on cart |
| Gravity direction error | Angle between estimated and ground-truth gravity in the first IMU frame | < 1° |
| Velocity error | Norm vs ground truth | < 0.1 m/s or < 10% |
| Scale error | Sim(3) fit of the first 10 s to ground truth, 100 × (max(s, 1/s) − 1) | < 5% |
| Initial NEES | Roll, pitch, velocity, gyro bias on simulation | Inside the χ² 95% band |
| Runtime | Linear solve and refinement on Orin | Linear < 5 ms, refinement < 50 ms |

Sources: [sqrtVINS, arXiv 2510.10346](https://arxiv.org/abs/2510.10346v1).

## Stage 2: front end

Stage 2 produces long, clean feature tracks on raw distorted images for every camera model, and hands the back end a list of observations per feature. Images are never undistorted: undistortion is impossible beyond 180° and wastes resolution on wide lenses. Expect about 3 weeks.

### Pipeline per frame

1. **Pyramid:** 3–4 levels, optional CLAHE for lighting changes outdoors.
2. **Gyro-aided prediction:** rotate each feature's bearing by the gyro-integrated rotation since the last frame (through the extrinsic), project with the camera model, and use that as the KLT starting point. This is what keeps tracks alive under fast rotation and strong distortion.
3. **KLT tracking:** inverse-compositional Lucas-Kanade on the distorted image, coarse to fine. Basalt's patch optical flow is the reference for mechanics. OpenCV's pyramidal LK is the baseline to beat.
4. **Forward-backward check:** track back to the previous frame and drop tracks that return more than ~0.5 px from where they started.
5. **Geometric outlier rejection:** RANSAC on unit bearings, never on pixels, with angular residuals. With rotation known from the gyro, a 2-point model for translation direction is enough and cheap; 5-point is the fallback. Bearings make this valid past 180°.
6. **Detection:** refill empty cells of a grid (FAST or Shi-Tomasi), masked by the camera model's validity region and a minimum spacing, to a target of 150–250 tracked features.
7. **Track management:** each track keeps its id, timestamps, pixels and bearings. A track is sent to the back end when it ends or reaches the clone-window length. In Stage 2 this lives in a simple container; Stage 2b replaces it with the real map.

The front end also outputs median disparity per frame, which Stage 1 and the zero-velocity update in Stage 3 both use.

### Stage 2 metrics

Measured on simulation (exact ground-truth projections, with injected outliers), EuRoC, TUM-VI and UZH-FPV. Real-data accuracy uses ground-truth poses: the angular epipolar error of each track pair. Targets are proposed starting points.

| Metric | How | v1 target |
| --- | --- | --- |
| Tracking accuracy | Pixel error vs ground-truth projection on simulation | RMSE < 0.3 px |
| Track length | Observation-weighted median frames per track (see Stage 1 notes), and share reaching window length | Median ≥ 8 at 20 Hz on EuRoC |
| Coverage | Share of grid cells with a live track; share of tracks with ray angle > 60° on fisheye | > 70% of cells; periphery not empty |
| Outlier rate after RANSAC | Tracks above a ground-truth angular-error threshold | < 2% |
| RANSAC precision and recall | Against injected outlier labels on simulation | Both > 95% |
| Gyro-prediction gain | Track survival on UZH-FPV with vs without prediction | Clear improvement, reported per sequence |
| Runtime | Per frame on Orin at 640×480 | < 8 ms |

## Stage 2b: feature and frame map

Stage 2b builds the bookkeeping layer that owns every frame, feature and observation: the "map". The front end writes into it, and triangulation, the MSCKF update, marginalization, the zero-velocity update and the Stage 4 keyframes all read from it. It comes right after the front end, because its access patterns are only clear once real tracks exist. Expect about 2 weeks.

### Study first: three reference designs

All three are BSD-licensed, so reading them for mechanics is within the clean-room rule. Spend the first few days on a one-page comparison of how each one stores, queries and deletes, then design your own.

- **COLMAP:** an offline SfM scene graph. Each image holds its 2D points with links to 3D points, each 3D point holds a track of (image, point index) pairs, and a separate correspondence graph holds the raw matches. The reference for clean bidirectional links and track merging and splitting.
- **OKVIS2-X:** a keyframe-based factor-graph VIO/SLAM. Observations are keyed by an identifier of (frame, camera, keypoint), and landmarks keep their observation sets. Closest to a live sliding window with keyframes and loop closure, and the newest of the three.
- **Basalt:** a landmark database for a sliding window. Each landmark is hosted in a keyframe as bearing plus inverse distance, observations are grouped by target frame, and there are explicit routines to drop frames and landmarks on marginalization. The reference for fast window-shaped deletions.

### Entities

- **Frame:** id, timestamp, camera id, keyframe flag, link to its clone index in the filter state, and the ids of features observed in it.
- **Feature:** id, status (tracking, lost, used in update, rejected), ordered observations, and an optional anchor frame plus inverse-depth estimate with a quality flag once triangulated.
- **Observation:** frame id, feature id, pixel, unit bearing, and noise.

Ids are monotonic 64-bit integers that are never reused. Structures reference each other by id, never by pointer, so deletion can't leave dangling references.

### Operations

| Operation | Used by | Target cost |
| --- | --- | --- |
| Insert observation | Front end, every frame | O(1) |
| Features seen in a frame | Detection masking, marginalization | O(features in frame) |
| Observations of a feature | Triangulation, MSCKF update | O(track length) |
| Finished or max-length tracks | MSCKF update | O(finished tracks) |
| Tracks touching the oldest clone | Marginalization, before removal | O(features in that frame) |
| Delete feature | After update or rejection | O(track length) |
| Delete frame | Marginalization; also removes its observations | O(features in frame) |
| Remap clone indices | After marginalization shifts the state | O(window) |

### Concurrency

One writer at a time. The front end inserts during a frame; at the frame boundary the back end takes a batch (the tracks to process and the frame to marginalize) as a copy, so the filter never reads while the front end writes. The batch hand-off is also the natural place for logging and replay.

### Stage 2b metrics

| Metric | How | v1 target |
| --- | --- | --- |
| Correctness | Randomized insert, query and delete sequences checked against a naive reference model | 0 mismatches over 10⁶ operations |
| Invariants | Every link valid in both directions; no dangling ids after any deletion | Checked after every operation in tests |
| Agreement with front end | Track lengths and counts in the map equal the front end's own | Exact |
| Latency | All operations for one frame on Orin, 250 features × 11 frames | < 0.5 ms per frame |
| Stress | 2,000 features × 50 frames | < 5 ms per frame |
| Memory | Resident size over a 1 h run | Flat after warm-up |
| Replay | Serialize, reload and re-run the back end from saved batches | Bit-identical estimates |

## Stage 3: back end (MSCKF)

Stage 3 is a standard error-state MSCKF with IMU-pose clones, FEJ, online extrinsic and time-offset calibration, and a zero-velocity update for the cart. Expect about 5 weeks, plus 2 weeks of tuning on real data.

### State

- **IMU:** R_GI, p, v, b_g, b_a, with a 15-dim error state.
- **Calibration:** extrinsic R_IC, p_IC (6), time offset t_d (1), image center offset (2, `image_center_sigma`, off by default: helps where the published center is off, UZH-FPV indoor 45, but makes EuRoC worse and claims too small a sigma; see `progress.md`). Other intrinsics are not estimated.
- **Clones:** IMU poses at image times, window N ≈ 11, configurable.

### Propagation

Nominal state is integrated with RK4 over IMU samples. Covariance uses the closed-form transition matrix from MSCKF 2.0, rewritten in this doc's Hamilton convention:

$$
\dot{\delta\theta} = -\lfloor\hat\omega\times\rfloor\delta\theta - \delta b_g - n_g, \qquad \dot{\delta v} = -\hat R_{GI}\lfloor\hat a\times\rfloor\delta\theta - \hat R_{GI}\,\delta b_a - \hat R_{GI}\,n_a, \qquad \dot{\delta p} = \delta v
$$

FEJ: each state keeps its first estimate, and every Φ and H is evaluated there. The FEJ switch is a config flag so its effect can be measured.

### Cloning

Propagate to the image time t_cam + t_d, clone the IMU pose, and augment P with the clone Jacobian. The time-offset column of that Jacobian comes from the current v and ω.

### Feature update

1. **Triangulate** each finished track: anchored inverse depth in the first observing clone, Gauss-Newton on bearings. Reject on low parallax, poor conditioning, or rays pointing away from the point. (Implemented: ρ < 0 rejected, points at infinity (ρ = 0) kept; the filter linearizes in the same parameters: see "Progress".)
2. **Linearize** the pixel residual through the camera model's Jacobian. With ⁱp_f = R_GIᵀ(p_f − p_GI) and ᶜp_f = R_ICᵀ(ⁱp_f − p_IC), the clone blocks are ⌊ⁱp̂_f×⌋ for δθ, −R̂_GIᵀ for position, and R̂_GIᵀ for the feature, each multiplied by R_ICᵀ and the camera Jacobian.
3. **Nullspace projection** with Givens rotations, then a χ² gate at 95% with 2M − 3 degrees of freedom.
4. **Stack and compress** all accepted features with QR, then a Joseph-form update and injection R ← R̂ Exp(δθ).
5. **Marginalize** the oldest clone when the window is full, after using every track that touches it.

### Zero-velocity update

When the IMU and the front-end disparity both say stationary, apply v = 0 as a measurement and stop adding clones. Without it, a stopped cart lets velocity and bias errors grow, since the visual update has no parallax.

The same holds "in place" (user, 2026-10-11: no odometry while in place). A hand-held device rotating without translating should also hold position with v = 0. Use the test from Stage 1b's in-place start: rotation-compensated disparity ≤ 1 px, rather than the raw-disparity and accelerometer-spread tests, which tremor and rotation fail. Rotation keeps being integrated from the gyro.

#### Zero-velocity update: results (2026-12-26)

**Cause.** EuRoC's drone stands still early in most sequences (MH_01: 20 to 44 s). Without parallax no update ran, the IMU drifted by metres, and FEJ kept linearizing at the drifted clones. `python/drift_timeline.py` shows it per 5 s window.

**Design.**
- *Stop test (replaced on 2026-12-27, see "Shake against creep"):* every image of the last 1 s, and the first image of the stop, within 1 px of the newest (90th percentile), with at least half of its features in common. The accelerometer test is loose (2 m/s²): idling motors reach 1.4 m/s² on EuRoC. A jump in the newest IMU readings ends the stop.
- *Update:* the pose is held, not integrated. R_GIᵀ v = 0, mean gyro = b_g and mean acc = −R_GIᵀ g + b_a are measurements. Body-frame velocity keeps yaw unobservable under FEJ; v = 0 in G does not.
- *Window:* no clone is added and tracks wait, so the baseline from before the stop survives.
- *No χ² gate on v:* an overconfident filter refused every update of the MH_02 stop. A fixed 0.5 m/s bound replaces it. Known limit: a faster estimate, or a badly wrong b_a, can still refuse a real stop.

**Study** (`stage3_init_study`, 11 EuRoC sequences, geometric mean of ATE over OpenVINS's published ATE, inflated noise; diverged runs are capped, so those ratios are lower bounds):

| Start | FEJ | No ZUPT | ZUPT |
| --- | --- | --- | --- |
| ours, ground-truth prior biases | off | 3.49x, 1 div | 1.35x |
| ours, ground-truth prior biases | on | 18.76x, 4 div | 1.34x |
| ours, zero prior biases | off | 2.95x | 1.62x |
| ours, zero prior biases | on | 6.02x, 2 div | 2.28x, 1 div |
| ground-truth state (first study) | off | 3.05x | 1.29x |
| ground-truth state (first study) | on | 12.17x, 3 div | 1.29x |

With the calibrated filter noise and zero prior biases, ZUPT on: ours 2.34x, 1 div (no FEJ) and 3.23x, 2 div (FEJ); from the ground-truth state 1.45x for both. The loss is almost all on MH_04, V1_02 and V1_01; the other eight sequences score within about 7 % of the ground-truth start. The inflated noise hides part of it (V1_02 finishes only there without FEJ), so it stays.

**Initialization.** Every EuRoC gate starts from ground-truth biases, which hid its errors. From zero biases it is off by 3.1° and 0.52 m/s (sigma 0.11) on MH_04, where FEJ diverges, and by 3.6° and 0.38 m/s (sigma 0.07) on V1_02.

**Other datasets** (`~/benchmark/2026-12-26_201227`):
- UZH-FPV: 9 of 16 diverge without FEJ (13 before), 6 with FEJ. Small filter changes move single sequences between about 1 m and 1000 m, so single results there mean little until the tracks last longer.
- LaMAria and TUM-VI room1-2: unchanged, no stops.
- TUM-VI corridors and slides (new): 0.1 to 5.6 m without FEJ; corridor3 diverges with FEJ.
- Simulation: unchanged. The update never fires there, because 1 px of white noise alone gives 3 px of disparity. With the threshold at 4 px (`msckf_sim_eval --zupt-disparity 4`, an option since replaced by `--zupt-shake`, 10 runs) the cart still diverges, so its cause is another one.

#### Shake against creep: the averaged stop test (2026-12-27)

**Cause of the MH_03 jump.** The drone idles on wooden planks about 0.4 m from the camera. Images shake by about 0.5 px (RMS), close features more than far ones, for less than 1 mm of motion. Some pair of images within 1 s then exceeded 1 px, the stop was refused, and the state drifted on the IMU alone for 1.75 s. At takeoff, 8 mm of motion gave 1.2 deg of true parallax. The 56 features used were good (1 outlier among the window's 148 tracks, `python/first_update_check.py`), but corrected a wrong state in one step: 0.4 m of position, 1 deg of tilt.

**Design.** A shake averages out, a creep does not.
- *Shake:* every image of the last 1 s within 3 px of the newest (90th percentile), and the newest within 1.5 px of the stop's mean, which catches a departure.
- *Drift:* each feature's mean bearing over the newest 0.5 s against its mean over the first 0.5 s of the stop, extended to the whole time since the stop began. When the first features are lost, the drift so far is kept.
- *Hysteresis (user):* a drift of 0.7 px at most enters a stop, 1 px at most stays in it. The old test used 1 px for both.

**Result** (47 sequences, no FEJ, against the old test, `python/compare_studies.py`): ATE 1.00x on EuRoC, 0.99x on UZH-FPV. TUM-VI and LaMAria hold no image with either test, so they say nothing about it. No divergence. Largest tilt error in the 5 s after the first update: MH_03 3.93 to 0.55 deg, V2_02 2.20 to 0.82 deg. MH_03's position NEES per dof: 30.8 to 1.9.

**Rejected.**
- A plain 3 px limit: a cart at 0.05 m/s, 20 m from the scene, would count as still most of the time.
- A first version of this test, 1 px to enter and 1.5 px to stay (review): it forgot the drift whenever half the features were lost, so a creep of 0.7 px/s was held almost without a break, and it released departures up to 0.35 s later than the old test.
- A least baseline of 5 cm per feature, as visloc uses: 0.96x on TUM-VI but 1.04x on UZH-FPV (indoor_45_4: 0.36 to 0.54 m). Kept as an option (`--min-baseline`), off. Study: `python -m msckf_gates.stage3_start_study`.

**Limits.**
- The held images with ground truth (1230 on EuRoC, 27 on UZH-FPV) are true stops. Slow motion past a distant scene is covered by unit tests only.
- A creep below 0.7 px/s (0.03 m/s at 20 m) is still held part of the time, as before.
- The cold start still uses its own 1 px test on image pairs.

### Window size (2026-12-27)

`stage3_window_study`, no FEJ, ATE against 11 clones (in-place starts still on):

| Clones | EuRoC | UZH-FPV | TUM-VI | LaMAria | ms per image, EuRoC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 1.00 | 1.00 | 1.00 | 1.00 | 2.5 |
| 15 | 0.98 | 0.95 | 0.86 | 1.06 | 4.2 |
| 20 | 0.92 | 0.91 | 1.02 | 1.07 | 7.1 |
| 30 | 0.88 | 0.89 | 0.93 | 1.05 | 15.7 |

- No run of 176 diverged. With FEJ 5 did; without counting those, UZH-FPV was 1.14 to 1.26x worse.
- TUM-VI is erratic: room4 and slides1 jump at 20 clones. Part of its spread was the in-place start.
- The yaw sigma shrinks with the window while the yaw error stays (EuRoC: 0.83 to 0.42 deg against about 0.7). Correlated track errors are suspected, not tested.

**Decision.** 11 clones for now; 20 is the candidate. Long-lived landmarks look like the larger gain: without its landmarks OpenVIO's whole-run ATE is 3.3x on EuRoC, 2.1x on TUM-VI and 2.0x on UZH-FPV (geometric means).

### Tracker or filter: OpenVIO's tracks in our filter (2026-12-29)

With 50 landmarks, V1_03, V2_02 and V2_03 stayed at about 2x OpenVINS. `msckf_gates.openvio_tracks` exports OpenVIO's
tracks and `stage3_repeat_study --sequences` runs our filter on them. Median ATE in m of 3 varied runs, same settings:

| Sequence | OpenVINS | Our tracks | OpenVIO KLT | KLT + re-found | Our tracks, no landmarks | KLT, no landmarks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V1_01 (control) | 0.059 | 0.063 | 0.068 | 0.072 | 0.080 | 0.087 |
| V1_03 | 0.066 | 0.150 | 0.080 | 0.077 | 0.099 | 0.104 |
| V2_02 | 0.066 | 0.124 | 0.089 | 0.079 | 0.113 | 0.100 |
| V2_03 | 0.147 | 0.362 | 0.154 | 0.155 | 0.341 | 0.111 |

"No landmarks" is today's filter, which also has no FEJ. The others: `--landmarks 50 --settled-velocity-sigma 0.2`.
No run was lost. Ours and KLT start at the same time and are scored over the same span.

- **The front end causes most of the gap.** On the three hard sequences OpenVIO's tracks cut the error to 0.54x
  (geometric mean): from 2.19x to 1.19x OpenVINS. "Front end" includes its detector and its feature count.
- **Two things change at once:** track length and feature count. Which one matters is not tested.

| Sequence | Features per image, ours / KLT | Observations in tracks of 12 images or more, ours / KLT |
| --- | ---: | ---: |
| V1_01 | 230 / 182 | 83 / 83 % |
| V1_03 | 135 / 201 | 37 / 53 % |
| V2_02 | 160 / 171 | 56 / 65 % |
| V2_03 | 135 / 185 | 24 / 39 % |

- **FEJ with landmarks loses to today's filter on our tracks,** on all three. On KLT tracks it wins on V1_03 and V2_02.
  V2_03 gains from the KLT without landmarks too (0.341 to 0.111). FEJ and landmarks are not separated here.
- **"Re-found" does not measure re-finding.** Our filter drops a landmark at the first image without it, so a re-found
  one starts anew. Only V2_02 gains more than the spread of its runs.
- **The KLT is worse in places.** The gate rejects 4 to 11 % of its tracks on the hard sequences, ours about 1 %. At one
  image of V2_03 it keeps 2 features, ours 111. On the control its error is 9 % larger.
- **No gyro prediction is needed for this gain.** OpenVIO uses OpenCV's optical flow: 21 px window, 3 levels above the
  image, forward-backward check at 0.5 px (ours: 0.2 px), brightness gain compensation. It adds a 10 deg rotation check,
  a cap per grid cell that keeps the longest tracks, and corners 20 px apart.
- **Against OpenVINS the numbers are not like for like.** Ours start from ground-truth biases as prior. OpenVINS starts
  3 to 5 s later, so it is scored over less.

**Next.** Find which part gives the gain, feature count included, then change our front end and check all datasets.

### Tracker study: the current tracker stays (2026-12-29)

`msckf_gates.stage3_tracker_study`, 41 sequences, 50 landmarks. Median ATE over that of the current tracker (geometric
mean):

| Tracker | EuRoC | TUM-VI | UZH-FPV | V1_03, V2_02, V2_03 |
| --- | ---: | ---: | ---: | ---: |
| 1.0 px forward-backward check (now 0.2 px) | 1.09x | 0.96x | 0.96x | 0.61x |
| 1.0 px check, denser grid | 1.19x | same | 1.20x | 0.63x |
| OpenCV KLT | 1.34x | 2.17x (3 runs lost) | 1.40x | 0.51x |

On TUM-VI the denser grid is the one already in use, so both 1.0 px rows are the same run there.

- **Decision: keep the current tracker.** The best alternative is level over all 41 (0.99x). It loses 2 TUM-VI runs
  without FEJ and 3 with FEJ only.
- Longer tracks help the hard Vicon rooms and hurt the Machine Hall (1.65x to 2.01x). The cause is open.

### Lost and drifting features (2026-12-29)

`msckf_gates.stage3_track_quality` scores tracks on EuRoC with ground-truth poses. Loss: a feature that the true rotation
puts inside the next image is missing there. Drift: distance from the epipolar line of the first sighting.

| Tracker | Lost in view per image, hard Vicon / Machine Hall | Over 3 px off after 10 images, hard Vicon / Machine Hall |
|---|---:|---:|
| Ours (Basalt's; visloc the same) | 37 % / 8.6 % | **11 % / 7 %** |
| Ours with a 1.0 px check | 24 % / 4.5 % | 15 % / 10 % |
| Our OpenCV KLT | **19 % / 2.8 %** | 18 % / 12 % |
| OpenVIO, tracker only | 22 % / 6.3 % | 30 % / 16 % |
| OpenVIO with re-finding | 22 % / 5.6 % | 30 % / 17 % |
| OKVIS2 | 23 % / 14 %, of it 12 / 9 found again | 19 % / 9 % |

- **Our copy of Basalt's flow is right:** Basalt's own module and visloc give the same numbers.
- **Ours loses features early.** The 0.2 px forward-backward check drops 34 % per image on V1_03 and 47 % on V2_03. Above
  30 px per image ours loses 93 %, OpenVIO 48 %, OKVIS2 38 % (hard Vicon rooms).
- **Ours drifts least, partly by selection:** it drops the hard features, so its survivors come from easier moments. In
  the Machine Hall it keeps more accurate old features than OpenVIO: 24493 against 19783 at 20 images. In the hard Vicon
  rooms it is 4611 against 5503.
- **OKVIS2 finds more than half of its lost features again** by matching descriptors to its map (one camera, no loop
  closures here). It can match two keypoints to one landmark: the first counts.
- **OpenVIO's re-finding changes little here:** 21.7 instead of 21.8 % lost.
- **Limits:** drift includes the error of the ground truth and sees one direction. Occlusions count as losses. The easy
  Vicon rooms do not tell trackers apart: V1_01 has 42 to 50 % over 3 px for all of them, so its ground truth is off.
- **OpenVIO has no gyro prediction.** Its check is 0.5 px, with up to 30 iterations, and it corrects brightness.

### Longer window and more landmarks: no change (2026-12-29)

`stage3_repeat_study`, `gate_out/stage3_window_landmarks_euroc`. Median ATE over that of 11 images and 50 landmarks:

| Tracks | 20 images, 50 landmarks | 11 images, 150 landmarks | 20 images, 150 landmarks |
| --- | ---: | ---: | ---: |
| Ours | 0.98x | 0.97x | **0.92x** |

- With both, ours is at 0.88x OpenVINS, 0.89x sqrtVINS, 1.02x OpenVIO and 0.96x visloc. It is better than with 11 images and
  50 landmarks on 6 of 11 sequences.
- V1_03 gains (0.150 to 0.105 m) but its runs spread from 0.100 to 0.197 m. V2_02 and V2_03 do not gain.
- A landmark needs a track over the whole window. On V2_03 20 images leave 7 landmarks on average, 11 images leave 12.
- On OpenVIO's tracks both changes give no gain (1.177x against 1.154x).
- **Cost, idle machine:** V1_02 6.8 to 12.7 ms per image. MH_05 10.6 to 43 ms, 36 % of its images over the 50 ms budget.

The same on the other datasets, over 11 images and 50 landmarks:

| Dataset | 20 images, 50 landmarks | 20 images, 150 landmarks |
| --- | ---: | ---: |
| TUM-VI (14) | 1.08x | 1.00x |
| UZH-FPV (16) | 0.99x | 0.99x |

- TUM-VI is mixed: corridor2 0.427 to 0.145 m, slides1 0.334 to 0.758 m, corridor3 0.068 to 0.131 m.
- No run was lost. Over all 41 sequences both changes together give 0.97x.
- **Decision: keep 11 images and 50 landmarks.** 3 % does not pay for up to 4x the time per image.

### Comparison with the four other systems (2026-12-29)

`msckf_gates.stage3_full_comparison`. Our filter with 50 landmarks (median of 3 varied runs) over the others (one run).
Whole-run ATE, geometric mean over the sequences both finished, count in brackets:

| Dataset | OpenVINS | sqrtVINS | OpenVIO | visloc |
| --- | ---: | ---: | ---: | ---: |
| EuRoC | 0.95x (11) | 0.98x (10) | 1.11x (11) | 1.04x (11) |
| TUM-VI | 0.71x (10) | 0.51x (14) | 1.11x (14) | 0.62x (14) |
| UZH-FPV | 0.85x (16) | 0.70x (6) | 0.68x (16) | 0.85x (16) |
| LaMAria, raw IMU, R_01 to R_03 | 0.60x (3) | 0.67x (2) | 0.70x (3) | 0.57x (3) |
| LaMAria, corrected IMU, R_01 to R_13 | 0.52x (13) | 0.53x (11) | 0.92x (13) | 0.42x (12) |

- **Better than OpenVINS on TUM-VI and UZH-FPV, level on EuRoC.** On EuRoC ours is better on 5 of 11. How much
  OpenVINS varies is unknown: three of the four stored MH_04 results are identical. Corrected: the 1.07x given here
  before used the MH_04 run of 2026-10-20 (0.043 m), which stopped after 113 of 1615 poses. Next: repeated OpenVINS runs.
- **OpenVIO is the one to beat:** ahead on EuRoC and TUM-VI.
- **Ours lost no run.** OpenVINS lost 2 and gave no result on 2 (TUM-VI).
- **The ground-truth bias prior does not matter on EuRoC:** from zero biases 0.96x, 0.98x, 1.11x and 1.04x.
- **Not like for like:** the others start later and are scored over less, except visloc, which starts earlier. On
  LaMAria our noise was chosen on the same recordings. OpenVINS and sqrtVINS ran their EuRoC settings with the datasheet noise there.
- **Landmarks are not a clear gain on corrected LaMAria:** 0.97x of ours without them, better on 7 of 13.

### Fewer lost features, and overconfident landmarks (2026-12-29)

Options of the vendored flow, all off by default (then its output is byte-identical to before): `--skip-failed-levels`,
`--backward-from-start`, `--epipolar-px` (the KLT's RANSAC check). "New options" below: the first two and 4 levels.
ATE over that of the current tracker, 50 landmarks, median of 3 runs, EuRoC (`stage3_tracker_study`):

| Matching | Hard Vicon | Easy Vicon | Machine Hall | All 11 |
|---|---:|---:|---:|---:|
| Previous image, new options | 0.66x | 0.95x | 1.15x | 0.94x |
| Previous image, new options, 1 px epipolar check | 0.65x | 0.91x | 1.03x | 0.88x |
| Detection image (`--basalt-type patch`) | 0.50x | 1.09x | 1.35x | 0.97x |
| Detection image, 1 px epipolar check | 0.71x | 1.16x | 1.13x | 1.00x |
| Detection image, skipping levels, 4 levels | 0.39x | 1.16x | 1.24x | 0.89x |
| Detection image, skipping levels, 4 levels, check | 0.55x | 1.12x | 1.28x | 0.98x |

- **Candidate: previous image, new options, 1 px check.** 0.88x on EuRoC, 0.87x on TUM-VI, 1.05x on UZH-FPV, 0.94x over
  all 41, better on 23, no run lost. Without the check 0.95x on TUM-VI and 1.05x on UZH-FPV.
- **Not conclusive.** It was picked from many variants on EuRoC, where the detection image with 4 levels is as good. The
  3 runs vary the filter's noise on the same tracks. TUM-VI is 0.94x without slides3 (0.33x).
- Against OpenVIO (one run): 0.97x on EuRoC, 0.98x on TUM-VI (was 1.11x and 1.12x), 0.71x on UZH-FPV (was 0.68x).
- **Worse on:** MH_01 (2.08x), UZH-FPV indoor_forward_5 (2.20x) and the indoor 45 degree flights (1.17x), TUM-VI
  corridor3 (1.47x) and corridor4 (1.38x).
- More iterations or levels alone: only the tracks were scored, on 5 EuRoC sequences. Iterations barely change the loss.
  More levels lose features whose coarse patch leaves the image.
- `--backward-from-start` tests nothing with the detection image: its patch always finds itself.

Current tracker to candidate, one run per sequence (`stage3_consistency`; NEES per degree of freedom, median):

| Dataset | ARE, deg | NEES yaw | NEES position |
|---|---:|---:|---:|
| EuRoC | 1.30 to 1.32 | 4.6 to 4.3 | 4.6 to 5.1 |
| TUM-VI | 1.49 to 1.60 | 2.0 to 3.1 | 1.8 to 1.7 |
| UZH-FPV | 1.31 to 1.46 | 7.7 to 10.1 | 2.8 to 4.2 |

**Landmarks make the filter overconfident.** The yaw NEES on EuRoC goes from 0.8 to 4.6 (median), in the Machine Hall
from 1.0 to 9.8. A lower pixel noise makes it worse.

**One possible cause: tracking drift.** Simulated handheld motion, 6 runs of 60 s, 0.3 px noise, the filter expecting
2 px. With a random walk of 0.25 px per image on the tracks (`msckf_sim_eval --pixel-walk`) the rotation NEES goes from
0.57 to 2.96; without landmarks it stays at 0.59. `--landmark-drift PX` adds that walk to the direction of each
landmark: NEES 0.65, and the position error falls from 0.068 to 0.031 m. On EuRoC, current tracks:

| Expected drift, px per image | ATE | ARE, deg | NEES yaw, median / worst | NEES position |
|---|---:|---:|---:|---:|
| none | 1.00x | 1.30 | 4.6 / 33 | 4.6 / 28 |
| 0.25 | 1.10x | 1.31 | 0.9 / 13 | 3.0 / 19 |
| 0.5 | 1.10x | 1.31 | 0.7 / 9 | 2.4 / 16 |
| 1 | 1.10x | 1.31 | 0.8 / 8 | 2.0 / 13 |

- **On real data it only widens the claimed uncertainty.** The errors do not fall as in simulation, so drift
  is not shown to be the cause. Ground truth, calibration and IMU errors are not ruled out.
- ATE 1.22x to 1.29x in the Machine Hall, 0.89x to 0.92x in the hard Vicon rooms.
- With the candidate's tracks and 1 px of noise the Machine Hall's yaw NEES stays at 11.3 (ATE 0.99x, 0.88x without).
- UZH-FPV's indoor 45 degree flights: 1.02x to 1.07x, with the candidate's tracks 1.22x to 1.30x. The yaw NEES
  there is 7.6 without landmarks already.
- Not run on TUM-VI, LaMAria and the other flights. All of this stays off by default.

### FEJ and landmarks wait for motion (2026-12-29)

**Defect.** "Settled" (FEJ and landmarks on) asked only for a velocity sigma of at most 0.2 m/s over a window of images.
A device at rest passes: V1_03 settled after 0.6 s, before takeoff, and took 50 landmarks within 0.3 s at 6.2 s, with
almost no baseline.

**Change.** `--settled-travel M`: the positions since the start or the last stop must also have spanned M once (diagonal
of their bounding box), or 10 s must have passed without the zero-velocity update. That limit also counts slow creep and
rest which the update misses. Turning in place is no travel. Later stops do not unsettle the filter. Default 0: output identical to before.

50 landmarks, current tracks, median of 3 runs (`stage3_tracker_study`, `stage3_stored_runs`). NEES per degree of
freedom, median over the sequences, one run (`stage3_consistency`):

| Dataset, 0.5 m | ATE over no wait | ARE, deg | NEES yaw | NEES position |
|---|---:|---:|---:|---:|
| EuRoC (11) | 0.965x | 1.30 to 1.28 | 4.6 to 3.1 | 4.6 to 3.7 |
| UZH-FPV (16) | 1.009x | 1.31 to 1.32 | 7.7 to 6.8 | 2.8 to 2.8 |
| TUM-VI (14) | 0.996x | 1.49 to 1.45 | 2.0 to 1.4 | 1.8 to 1.7 |

- **The ATE gain is V1_03:** 0.150 to 0.105 m, position NEES 11.2 to 2.8. V2_02 and V2_03 do not change: their tracks
  break in fast turns. Worst: UZH-FPV outdoor_forward_3, 0.468 to 0.524 m. V1_03's rotation error
  rises from 1.96 to 2.14 deg. MH_02 is 8 % worse, V1_02 10 % better.
- **Six runs settle by the 10 s limit, not by the span:** MH_02 and UZH-FPV outdoor_forward_3 and _5, indoor_forward_5,
  _7 and _10. The UZH-FPV ones are nearly still (below 0.1 m/s) for most of it. Not tested if the limit costs accuracy.
- 1 m instead of 0.5 m: 0.974x on EuRoC. The threshold is not critical.
- **Tried and dropped:** the distance from the resting place instead of the span, 1.010x. MH_01 is shaken to and fro by
  hand for 20 s, stays within 0.5 m and settled only after 47 s (0.054 to 0.101 m).
- **With the candidate tracker** the wait adds little: 0.877x to 0.865x on EuRoC (V1_03 0.100 to 0.080 m), 0.873x to
  0.883x on TUM-VI, 1.048x to 1.072x on UZH-FPV, all over the current tracker without the wait.
- LaMAria (walking, 13 recordings with corrected IMU, 3 raw): the wait changes the ATE by less than 1 %.
- **Recommended with landmarks.**

**Evaluation from the repository only (2026-12-30).** `scripts/run_systems_tables.sh` scores ours, OpenVINS, sqrtVINS,
visloc and OpenVIO the same way and writes the tables of README.md and docs/results.md. Decisions:

- **Drift, not heading:** the starting heading is a free choice. Yaw drift, scale error and scale drift are measured over
  path segments (`drift.py`).
- LaMAria R_11 to R_13 are left out: sparse ground truth, 13 to 18 poses. Yaw drift and scale leave out ground truth with
  holes over 5 s and correct its clock (UZH-FPV indoors: 8 to 17 ms late).
- **No ranking by yaw NEES:** it holds each system's starting uncertainty. Ours starts nearly certain, so most of
  what it claims is drift: 0.33 deg on EuRoC against a real 0.91 deg. To be solved before stage 4.

**How landmarks are chosen today.** Tracks that span the window, at least 1 degree of parallax, the oldest first while
there is room. No ranking by depth, distance or place in the image. A landmark leaves when its track is lost, after two
gate rejections in a row, or when its depth moves 30 % from the first estimate. Its rows leave the covariance, which is
exact marginalization: what a bad landmark already did to the pose stays. So the choice matters more than the ejection.

**The epipolar check** (KLT and the candidate tracker) uses the linear 8-point fit, which a plane or a pure rotation
makes degenerate, and nothing detects that. Planned: the gyro's rotation and 2 points, which a plane does not fool.

The order of the next steps is in [`progress.md`](progress.md).

### UZH-FPV: the IMU noise (2026-12-26)

**Cause of the divergences.** The dataset's published densities are 0.05 rad/s/sqrt(Hz) and 0.1 m/s^2/sqrt(Hz), and we inflated them x4. At rest the 16 flights show 0.00007-0.00012 and 0.0009-0.0014 (`python/imu_rest_noise.py`, the quietest 2 s; it gives about EuRoC's published values on MH_05 and V1_03). With noise that large the filter hardly trusts the gyro, and its chi-square gate rejects almost nothing.

**Others.** visloc-rs (MIT / Apache-2.0) uses 0.0025 / 0.025. OpenVINS's UZH configs use EuRoC's densities. visloc tracks with the same Basalt flow settings as ours, except 4 pyramid levels, and its recipe there does not turn on its gyro prediction: tracking was not the difference. Lower noise alone did not save visloc's mono runs (2 still diverged): it also holds still from the first frame until the IMU moves. We have the start from rest and the zero-velocity update for that.

**Study** `python/msckf_gates/stage3_uzh_study.py [--fej]`, 16 flights, same tracks and filter. Diverged, then mean and worst ATE RMSE of the others (over different flights when some diverge):

| IMU noise, bearing noise | no FEJ | FEJ |
| --- | --- | --- |
| published x4, 2 px (before) | 8, 4.96 / 15.80 m | 7, 3.25 / 9.62 m |
| published, 2 px | 4, 0.55 / 0.98 m | 5, 0.79 / 1.87 m |
| visloc's, 2 px (adopted) | 0, 0.35 / 0.71 m | 1, 0.46 / 1.46 m |
| visloc's, 1 px | 1, 0.33 / 0.69 m | 0, 0.88 / 8.23 m |
| OpenVINS's, 2 px | 0, 0.42 / 0.98 m | 0, 0.46 / 1.36 m |
| OpenVINS's, 1.5 px | 0, 0.40 / 0.91 m | 1, 0.47 / 1.68 m |
| visloc's, 2 px, 4 pyramid levels | 0, 0.35 / 0.73 m | 0, 0.44 / 0.81 m |

**Decisions.**
- Noise is set per dataset (`Sequence.noise`). UZH-FPV uses `config/uzh_fpv_imu.yaml`, not inflated.
- Three pyramid levels stay: a fourth shortens the tracks (3.1 images against 3.8) and does not change the error.
- FEJ stays off. With the adopted noise it loses indoor_45_4 and is clearly worse on indoor_45_12 and indoor_45_13.

**Caveat.** visloc chose its values on these same flights, and so did we among the candidates: this is not an independent test.

### The x4 noise recheck: ATE, NIS, NEES (2026-12-26)

**Study** `python/msckf_gates/stage3_noise_study.py` sweeps the filter's noise, initialization unchanged, no FEJ. ATE is the geometric mean over the present setting's. NEES is per degree of freedom, median over the sequences that did not diverge, yaw and position aligned at the first image (`eval::TrajectoryNees`, written by `msckf_run --gt`).

| IMU, bearing noise | EuRoC ATE, diverged | EuRoC NEES yaw / position | TUM-VI rooms ATE | rooms NEES yaw / position |
| --- | --- | --- | --- | --- |
| x4, 2 px (present) | 1.00, 0 | 0.6 / 2.1 | 1.00 | 0.3 / 0.6 |
| x4, 1 px | 0.92, 0 | 1.8 / 4.0 | 1.02 | 0.6 / 0.6 |
| x2, 1 px | 0.96, 0 | 2.6 / 7.8 | 1.03 | 0.9 / 1.2 |
| x1, 1 px | 1.55, 1 | 10.1 / 16.4 | 1.07 | 1.7 / 2.8 |

- x4, 1 px on the other held-out sets: TUM-VI corridors and slides 0.72 (corridor2 and 3 get worse), LaMAria 0.87, fisheye 0.78. x6 and x8 are no better on EuRoC; 0.5 px diverges on two sequences.
- The median NIS per row stays below 0.2 in every setting, so typical features fit far better than the noise claims. At x4, 0.5 px the gate still rejects 4 % of the features (median, 8 % at worst): a few are far worse than the rest.
- The medians hide bad runs at x4, 2 px: MH_01 yaw 8.4; MH_03 position 31, V1_01 position 8.5.
- FEJ does not reduce the attitude NEES on EuRoC, and raises the rooms' position NEES from 0.6 to 4.5 (x4, 2 px) and 14.7 (x4, 1 px).

**Do not read the tilt NEES as filter consistency** (3 to 117 per degree of freedom): the ground truth's attitude is not accurate enough (`python/attitude_offset.py`).
- TUM-VI rooms: the ground truth jitters 0.17-0.31 deg from image to image against the estimate. Runs at x1 and x4 differ by 0.03-0.21 deg from each other in five of six rooms, and both by 0.28-0.47 deg from it.
- V1_01: a constant body rotation explains most of 2.5 deg, the same at x1 and x4.
- V2_01-03: a ground-truth vertical off by about 0.5-0.7 deg, similar in all three and at both noises.
- Machine Hall (0.26-0.64 deg): not explained by constant offsets; the ground truth's own accuracy is unknown. In MH_03 the filter was at fault, fixed on 2026-12-27 ("Shake against creep").

**Decision.** x4, 2 px stays. Of the settings tested it is the least inconsistent in yaw and position on EuRoC, not a consistent one; 1 px is more accurate on average but less consistent there.

### Error parameterization: FEJ vs right-invariant

The target is GNSS-denied or partially denied operation, so yaw and position stay unobservable for long stretches and consistency matters. Both error parameterizations are implemented behind the same interface: standard multiplicative error with FEJ, and right-invariant SE₂(3) error. Only Φ, the clone Jacobian, H and the reset differ; clones, nullspace projection and QR are shared. Keep whichever has the better NEES over long simulated runs; ATE decides only if both are consistent.

### Progress (2026-10-11)

Code: `include/msckf/filter/`, `src/filter/` (`filter_state`, `propagator`, `feature_update`, `msckf`, `sim_run`), `tools/msckf_sim_eval.cpp`, gate `python/msckf_gates/stage3_sim.py`, tests `test_filter_propagation`, `test_filter_update`.

- **Propagation:** RK4 nominal; Φ in closed form from the preintegrated deltas and their bias Jacobians, with R_k Δv and R_k Δp written as state differences so FEJ evaluates Φ at first estimates only. Q is the preintegration covariance mapped to the global frame plus the bias walk. Φ matches central differences of the RK4 propagation to < 1e-6 over 50 ms. Over 0.5 s the mismatch is 4e-7 to 1.6e-6, falling 4× when the IMU rate doubles (midpoint bias Jacobians vs RK4, second order). Propagation-only NEES (200 runs, 1 s, 15 dof): 14.93 handheld, 14.96 cart, 15.28 fast rotation, band [14.25, 15.77].
- **Cloning:** the time-offset column [ω; v] matches finite differences.
- **Update:** pixel residual through the camera Jacobian, extrinsic blocks; FEJ for clones (rotation and position at cloning). The feature is one triangulated estimate from the current clones, as in MSCKF 2.0 (the yaw and translation nullspace holds for any feature point; an extra FEJ triangulation was tried and made no difference).
- **FEJ vs MSCKF 2.0 (Li & Mourikis, IJRR 2013, `~/work/docs/`):** the paper's attitude error is global (ᴵ_G R ≈ ᴵ_G R̂ (I − ⌊ᴳθ̃×⌋)), so its Φ_θθ = I and it freezes only position and velocity (eqs. 54–56). Ours is body-frame (plan conventions), where the yaw direction R̂ᵀg depends on the rotation estimate, so clone rotations need first estimates too; checked by hand for Φ and H. Using the paper's partial FEJ with our error was tested and is not equivalent (fast-rotation position NEES 10.8). The paper's simulations are a fast car (240 features per image, tracks 4–4.5 frames, 1 px; MSCKF 2.0 NEES 5.89); our slow cart is outside that regime. Its "ideal MSCKF" (Jacobians at the truth) corresponds to `--oracle-jacobians`, which does not fix our cart. The plan's Givens nullspace projection is a Householder QR here (same subspace). Triangulation (`geometry/triangulation`, shared with the init) first used Gauss-Newton on a global xyz point; replaced by anchored inverse depth (decision below). H matches central differences (< 1e-6 relative).
- **Decision: anchored inverse depth for triangulation (user, 2026-10-17).** As in Mourikis & Roumeliotis (ICRA 2007) and the plan. The point is (α, β, ρ) in the first observing camera, p_A = [α, β, 1] / ρ, with the anchor frame turned so its z axis is the anchor's measured bearing: rays past 90° off the optical axis (fisheye) start at α = β = 0, which Mourikis's z = 1 plane cannot represent. Gauss-Newton on the tangent-plane bearing residuals (plan: "on bearings", not normalized-plane pixels as in Mourikis), from the midpoint solution; ρ p_C = R_CA [α, β, 1] + ρ t_CA stays finite as ρ → 0, so far, low-parallax points stay well conditioned. Rejects: rays near parallel (midpoint), point behind the anchor or any camera, ρ ≤ 0. The filter's H_f stays in xyz: H_f^(αβρ) = H_f^(xyz) ∂p/∂(α, β, ρ) with an invertible 3×3 factor, so the left nullspace and the projected update are unchanged. Tests: `test_triangulation` (exact recovery, 120° off axis, 500 m at 0.01° parallax, parallel rays, behind the cameras); a NaN inverse depth is rejected. Benchmark `~/benchmark/2026-10-17_124932` vs `2026-10-12_004139`: handheld bit-identical (same cost, same minimizer); triangulation rejects within 0.01 % (fast rotation +97 of 706k); position NEES shifts within noise (paired per-run differences: fast rotation +0.26 ± 0.16, cart no-FEJ +0.90 ± 0.72, about half the runs worse); Stage 1b still PASS (sim velocity NEES 3.00 → 3.11). Inverse depth does not by itself fix fast rotation or the cart: the 1° parallax gate still drops the far points it handles well. Starting at ρ ≈ 0 when the midpoint lands behind the anchor was considered and skipped: it affects ~100 of 700k features; revisit if the parallax gate is relaxed. Independent review of f94d01c (2026-10-17): no correctness bugs; Jacobian vs central differences 7.8e-10 relative. Open: at low parallax under noise the solver now reaches the true least-squares point, which can be far beyond the true depth (up to 224× in the reviewer's 200 m trials, where the old 5-iteration xyz solve stalled short); the parallax gate looks at bearings, not the estimate, so these points reach the update and the init seeds (`init_refinement` gates at 0.2°). A maximum-depth gate was considered and dropped (user, 2026-10-17): a point at infinity has no depth but still constrains rotation.
- **Decision: features linearized in anchored inverse depth, points at infinity representable (user, 2026-10-17).** `triangulate` returns an `AnchoredPoint` (fixed anchor frame, x = (α, β, ρ)); rays without a midpoint start at infinity instead of being rejected (no baseline leaves ρ at 0); a solution with ρ < 0 (rays meeting behind the cameras) is rejected. A first version clamped ρ to 0 and left such tracks to the χ² gate; the independent review showed the gate cannot see them (the nullspace projection removes exactly the ρ direction: 5.7° of parallax, 23 px raw residual, 0 px projected), so they are rejected in triangulation. `linearizeFeature` works on h = ρ p_C (every camera model is invariant to a positive scale), so at ρ = 0 the clone-position and extrinsic-translation blocks vanish and only rotations are constrained; checked against central differences at finite ρ and at ρ = 0. The xyz Jacobian could not do this: ∂p/∂ρ = −p/ρ diverges at infinity, so the earlier "same nullspace" argument holds for finite points only. The init still needs finite points (ρ > 0).
- **Window policy (2026-10-17): compared with MSCKF 2007, MSCKF 2.0 and OpenVINS; FIFO kept.** Mourikis & Roumeliotis (2007, §III-E) remove N_max/3 evenly spaced poses from the second-oldest and keep the oldest, for baseline; MSCKF 2.0 (Li & Mourikis 2012/13) adds a hybrid: tracks longer than the window become EKF-SLAM features in the state; OpenVINS (paper and docs only, clean room) removes the oldest clone every image (`max_clones`) and also keeps SLAM features (`max_slam`, anchored inverse depth, anchor moved when its clone goes). Ours is OpenVINS's window without SLAM features. The 2007 scheme was not adopted: it buys baseline more weakly than SLAM features and holds the oldest pose's (FEJ) linearization point for a long time, which works against the open FEJ problem. Measured instead: a longer FIFO window (`--clones`), to see whether baseline is the bottleneck.
- **Window sweep, simulation** (`stage3_sim.py --clones`, 50 runs × 60 s, `gate_out/stage3_sim_clones_20`, `_30`; 11 = benchmark `2026-10-17_204231`; times inflated by 12 parallel runs at 20 and 30):

  | max_clones | handheld final pos. RMSE (FEJ) | handheld ext. translation | fast rot. final pos. RMSE (FEJ / no FEJ) | fast rot. position NEES (FEJ) | cart final pos. RMSE (FEJ / no FEJ) | cart position NEES (FEJ) |
  | --- | --- | --- | --- | --- | --- | --- |
  | 11 | 4.9 cm | 3.1 mm | 7.4 / 6.3 cm | 6.4 | 17.9 / 0.97 m | 141 |
  | 20 | 4.1 cm | 2.3 mm | 6.7 / 5.6 cm | 7.2 | 1.6 / 0.29 m | 96 |
  | 30 | 3.9 cm | 2.3 mm | 6.9 / 5.5 cm | 7.7 | 17.9 / 0.59 m | 230 |

  A longer window helps accuracy everywhere, the cart most (no FEJ 0.97 → 0.29 m at 20), so baseline limits the cart. It does not fix fast-rotation consistency (NEES rises with the window). With FEJ the cart improves at 20 and collapses again at 30, while no FEJ stays good: longer-held first estimates hurt, which supports FEJ's linearization error as the cause of the FEJ NEES problem (Handover item 1).
- **Real data (2026-10-17): `tools/msckf_run`, gate `stage3_real`.** Sequences in EuRoC layout with the Stage 1b front-end tracks (`msckf_gates/sequences.py`, shared with the Stage 1b gate and cached in its output), initialization by `initializeDynamic` (retried every 0.5 s), the Stage 1b noise inflation (IMU ×4, 2 px; EuRoC with ground-truth biases as the init's prior calibration, as in Stage 1b), extrinsic and t_d estimated from the calibration (0.5°, 1 cm, 5 ms). Gate: no divergence, where a run whose ATE RMSE exceeds 10 % of its distance counts as diverged (a lost filter can stay finite); ATE, rotation ATE, RE and time per image recorded. ATE RMSE (position + yaw alignment) for the window sweep (`gate_out/stage3_real_clones_*`):

  | max_clones | MH_01 | MH_02 | MH_03 | MH_04 | MH_05 | TUM-VI room1 | LaMAria R_01 | R_02 | R_03 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | 11 | 15.4 m | 5.81 m | 0.96 m | 1.17 m | 1.46 m | 0.089 m | 0.23 m | 0.74 m | 0.34 m |
  | 20 | 14.7 m | 17.4 m | 1.42 m | 3.29 m | 1.22 m | 0.062 m | 0.28 m | 0.83 m | 0.37 m |
  | 30 | 7.3 m | 16.0 m | 586 m | 4.93 m | 1.87 m | 0.065 m | 0.28 m | 0.84 m | 0.25 m |

  Back-end time per image (11 / 20 / 30 clones, two gates in parallel at 20 and 30): about 3 / 10 / 20 ms. **Decision: keep max_clones = 11.** On real data a longer window helps only TUM-VI (−30 %), is mixed on LaMAria and makes EuRoC worse (MH_03 is lost at 30); its cost grows about quadratically. SLAM features are not justified by these numbers until EuRoC works; the cart result keeps them on the list. EuRoC diagnosis (MH_01, 11 clones): the drone stands still from about 20 s to 44 s; with no parallax every track fails the 1° gate, no update runs, and the IMU drifts about 40 m (zero-velocity update needed). MH_03–05 at 1–1.5 m are not explained yet. NIS per row ≈ 0.03 at 2 px: the init's inflated pixel noise is too pessimistic for the filter.
- **FEJ on real data (review of c9d4771, 2026-10-17).** ATE RMSE, same tracks and noise, `gate_out/stage3_real` (both variants now run by the gate):

  | | MH_01 | MH_02 | MH_03 | MH_04 | MH_05 | TUM-VI room1 | LaMAria R_01 | R_02 | R_03 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | FEJ | 15.4 m | 5.81 m | 0.96 m | 1.17 m | 1.46 m | 0.089 m | 0.23 m | 0.74 m | 0.34 m |
  | no FEJ | 2.60 m | 0.84 m | 0.29 m | 0.36 m | 0.31 m | 0.058 m | 0.19 m | 0.91 m | 0.30 m |

  The reviewer ruled out the extrinsic and t_d (fixing them changes ATE < 10 %), the biases (`--bias zero` worse) and the window (20 clones worse); with FEJ, noise ×1 / 1 px gives MH_03 0.42 m, so inflated noise and FEJ compound. The FEJ error is rotation drift (MH_03 rotation ATE 5.9° vs 1.3°). This revises the MH_01/02 diagnosis: the stand-still drift is real, but without FEJ MH_01 is 2.6 m, not 15 m.
- **Comparison with the OpenVINS docs (2026-10-17; docs.openvins.com propagation, update, FEJ pages and sub-pages; maths only, no source).**
  - *Propagation, equivalent:* OpenVINS's left JPL error on the global-to-IMU rotation, I_G R = Exp(−δθ) I_G R̂, is our right error on R_GI (same body-frame δθ); additive p, v, biases; g = [0, 0, 9.81] with a_m = a + R g, ours g = [0, 0, −9.81] with a_m = Rᵀ(a − g), the same model. Their Φ (per IMU sample, constant or analytically integrated readings, Φ_θθ = ΔR, Φ_θbg = −ΔR J_r Δt, Φ_vθ = −Rᵀ⌊Δv⌋, Φ_pθ = −Rᵀ⌊Δp⌋, bias blocks identity) is ours per image interval from the preintegration; their Q is σ²/Δt per sample through G plus σ_w² Δt bias walk, ours the preintegration covariance plus σ_w² T. Our mean is RK4 on interpolated readings, theirs zeroth order or closed form for constant readings: ours is at least as accurate. With FEJ both evaluate Φ(x_{k+1|k}, x_{k|k−1}), the propagated estimate (ours `nav_fej`), "to ensure the semi-group property".
  - *FEJ, one difference:* the docs' derivation evaluates H at first estimates of every state it involves, the feature included ("the initial triangulated value"). Our MSCKF features are re-triangulated from the clones' current estimates at each use, while H takes the clones' first estimates (`feature_update.cpp:44-55`): the point and its anchor do not belong to the poses H is evaluated at, and the gap grows with the corrections since cloning (degrees of rotation on EuRoC). The docs do not say how OpenVINS handles MSCKF (out-of-state) features here. Also not FEJ in ours: the extrinsic and bias Jacobians (audit #4). Resolved 2026-10-19: the mixed point is not the cause (Stage 3 "FEJ audit"); the OpenVINS docs and ICRA 2020 paper accept FEJ's linearization error outright ("the inconsistencies far outweigh this") and keep the transient small by starting from a converged state and by delayed landmark initialization. Their documented Φ_θθ is the gyro's relative rotation, not the endpoint attitudes; the experiment shows the Φ choice does not matter for the penalty.
  - *Update, equivalent or stricter:* QR nullspace projection (ColPivHouseholderQR) and thin-QR compression as ours; they keep 2n − 3 rows assuming rank(H_f) = 3, ours 2n − rank (review fix); their covariance update is the standard form, ours Joseph. χ² gating is not on these pages. Their camera model chain is distortion ∘ normalized projection ∘ transform; ours projects h = ρ p_C through the generic model (needed at ρ = 0). Their "anchored inverse depth (MSCKF version)" is our (α, β, ρ) with the anchor frame on the optical axis (ours turned to the anchor's bearing); they also offer Civera's (θ, φ, ρ), see "Planned" below, and note the global MSCKF inverse depth is singular as z → 0. Their anchor pose is a state with its own Jacobians; ours is held fixed, which spans the same columns after projection (independent review, c40cf69).
  - *Zero-velocity update (missing here, Handover item 3):* residual "true acceleration and angular rate are zero", z = −(a_m − b_a − I_G R g) and −(ω_m − b_g), Jacobians −⌊R g×⌋ for rotation and −I for the biases, noise the IMU noise inflated by α ∈ [50, 100] for detection; detection by a χ² test on that residual plus a velocity-magnitude check (it enforces constant, not zero, velocity), or the mean feature disparity between images. This is the design to follow for EuRoC MH_01/02 and the cart's stops.
- **Planned: Civera-style anchored inverse depth (user, 2026-10-17).** [x/z, y/z, 1/z] is a pinhole parameterization: it needs z > 0 in the anchor frame and measures depth along one axis. Civera, Davison & Montiel (T-RO 2008) use the anchor's camera position, a unit bearing m(θ, φ) from azimuth and elevation, and inverse distance ρ: p = p_A + m(θ, φ) / ρ. That is defined in every direction (singular only at the poles of the angle chart, which can be placed away from the bearing) and matches the spherical camera models (TUM-VI fisheye, Aria). In the MSCKF the anchor is the anchor clone's camera pose (the "anchored pose"), so the anchor stays in the state's clones and the feature has 3 parameters. Today's partial mitigation: the anchor frame is turned so its z axis is the anchor's measured bearing (α = β = 0 there), which handles rays past 90° off the optical axis at triangulation. What it does not cover: a different anchor (SLAM features, where the anchor moves when its clone is marginalized), where the point can sit at z ≤ 0 of the new anchor frame; and depth along an axis rather than distance along the ray. Scope: `AnchoredPoint`, `triangulate`, `linearizeFeature` (H_f in (θ, φ, ρ); keep h = ρ p_C so ρ = 0 stays representable), `init_refinement`, `unobservableDirections` (landmark rows), the tests; worth doing together with SLAM features. Gate: Jacobians vs central differences; results on the pinhole simulation equal within noise (same minimizer, different chart); no worse on TUM-VI room1.
- **Parallax gate sweep with inverse-depth Jacobians** (`stage3_sim.py --min-parallax`, 50 runs × 60 s, `gate_out/stage3_sim_par1`, `_par05_fix`, `_par0_fix`; ρ < 0 rejected):

  | Gate | fast_rotation final error (FEJ) | fast_rotation position epochs in band, FEJ / no FEJ | cart final error, FEJ / no FEJ | cart orientation epochs in band, no FEJ |
  | --- | --- | --- | --- | --- |
  | 1° (default) | 7.7 cm, 0.57° | 0.6 / 47 % | 17.9 / 0.97 m | 90 % |
  | 0.5° | 6.2 cm, 0.54° | 0.4 / 34 % | 8.0 / 1.8 m | 1 % |
  | 0° | 6.3 cm, 0.53° | 0.4 / 0 % | 22.5 / 2.0 m | 1 % |

  At 1° every number matches the xyz version (finite points: equivalent Jacobians; benchmark `~/benchmark/2026-10-17_163522` identical to `2026-10-17_145125` apart from timing). Below 1°, fast rotation gains accuracy (−19 % position, −7 % rotation error, extrinsics 0.005° / 0.39 mm vs 0.007° / 0.51 mm) but turns overconfident, and the cart's orientation turns inconsistent. The first sweep, with ρ clamped to 0, was worse on the cart with FEJ (170–204 m below 0.5°): the clamped features were the hidden-inconsistency tracks the review found. The simulated scenes have no true points at infinity: low-parallax features are near wall points seen along the motion, and evaluating −ρ J R at a ρ near 0 makes the position update overconfident (the cart failure mode above). **The 1° default stays.** Candidates to use far points safely, untested: a rotation-only update for features whose ρ is consistent with 0; a gate on the triangulated depth uncertainty instead of parallax. Real far points (LaMAria outdoor, KITTI) are where the benefit should show.
- **Observability check (2026-10-17), gate `stage3_observability`: PASS.** `tools/msckf_observability` runs one noisy MSCKF simulation with FEJ and one without, and for windows of 20 images (one every 5 s) stacks O = [H_1; H_2 Φ(2,1); …] for the IMU state and 20 landmarks (seen in ≥ 3 images, anchored in their first), with each Φ the transition the filter applied to P (`FilterState::Phi_last`, recorded per image) and H from `linearizeFeature` at the clone's first estimate (FEJ) or at its image's updated estimate (no FEJ; approximate, since the filter uses the clone's estimate at the time of the update, after more corrections); N is `unobservableDirections` (global translation; yaw: δθ = R̂ᵀz, δp = z × p, δv = z × v, landmarks moved by z × p_f). Results (30 s per scenario):

  | Scenario | FEJ: unobservable directions | FEJ: max ‖O n‖ / (‖O‖_F ‖n‖) | No FEJ: unobservable | No FEJ: yaw ‖O n‖ / (‖O‖_F ‖n‖), median / max |
  | --- | --- | --- | --- | --- |
  | handheld | 4 in every window (5) | 6.2e-17 | 3 | 1.5e-4 / 2.9e-4 |
  | fast_rotation | 4 in every window (5) | 7.6e-17 | 3 | 2.1e-4 / 6.9e-4 |
  | cart | 4 in every window (6) | 3.2e-17 | 3 | 7.1e-5 / 1.3e-4 |

  (After the review fixes, benchmark `2026-10-17_204231`; the norm is now Frobenius and the no-FEJ Φ the filter's own. Margin of the 1e-8 rank threshold: the 5th smallest scaled singular value has median 5e-4 on handheld, 1.5e-3 on fast rotation, 3.2e-6 with FEJ on the cart, the thinnest.)

  The plan's target ("4 unobservable directions with FEJ") is met; without FEJ, yaw gains spurious information, as theory predicts. Unit tests pin the two properties behind it: Φ(x_0, x_1) N(x_0) = N(x_1) for any two linearization points, and each observation's H annihilates N at its clone. **So the higher position NEES with FEJ (fast rotation 0.6 % of epochs in band vs 47 % without; cart 139 vs 7.8) does not come from the propagation or measurement Jacobians losing the nullspace.** The FEJ half is close to an algebraic identity once Φ and H are consistent (the unit test shows Φ(x_a, x_b) N(x_a) = N(x_b) for any x_a, x_b), so it mainly guards the wiring; review of c40cf69 made it use the filter's recorded Φ, and breaking the propagator's FEJ selection now fails it (3 directions, yaw 1e-4). A unit test pins that selection (`FejLinearizesAtPropagatedEstimate`); `FejFreezesCloneJacobians` pins the clones' side. The no-FEJ half is a gated control (median yaw ratio ≥ 1e-6), so a comparison that stops distinguishing the two fails too. Confirmed 2026-10-19 (Stage 3 "FEJ audit"): the penalty is FEJ's own cost, concentrated in the initialization transient. Not covered by this check: the clones' augmentation and marginalization, the extrinsic and t_d columns (the extrinsic and t_d are observable and outside N; the clone Jacobian maps N onto the clones by construction).
- **Independent review of 0ad58af (2026-10-17):** the ρ < 0 rejection is complete. Found: a track with no baseline and inconsistent bearings gets ρ = 0, so H_f's ρ column is zero and the unpivoted Householder QR discarded a left-nullspace row that held the inconsistency (40 px became 0.05 px). Fixed: `projectOutFeature` uses column-pivoted QR and keeps 2M − rank(H_f) rows, with one χ² degree of freedom each. Open (also in the xyz version): Gauss-Newton's 5 iterations have no convergence check, so an unconverged solve can be accepted; seen only at outlier-level noise (0.02 rad), where the χ² gate should catch it.
- **Window:** a track is used when it ends or when the oldest of `max_clones` (11) clones goes; a landmark seen after its track was used starts a new track (marginalized independently, no double counting).
- **Gate `stage3_sim` (50 runs × 60 s, 1 px; gated: handheld, fast_rotation; cart reported): FAIL.** Handheld consistent with and without FEJ (orientation / position NEES 3.11 / 3.12, band [2.36, 3.72]), 4.9 cm final error RMSE, 3.3 ms per image; extrinsic rotation 0.025°, t_d 0.03 ms pass; extrinsic translation 3.1 mm fails (target 1 mm). Fast rotation: all calibration passes (0.5 mm, 0.007°, 0.014 ms) but position NEES 6.14 with FEJ (3.71 without); cart position NEES 139 with FEJ, 7.8 without (final run on the staged code, `gate_out/stage3_sim/report.md`). Under the gate's per-epoch criterion (average NEES inside the band in ≥ 90 % of epochs, adopted in review): handheld orientation / position 97 / 100 % with FEJ (99 / 100 % without) pass; fast rotation 85 / 1 % with FEJ and 84 / 53 % without, so fast rotation is inconsistent in position with or without FEJ, worse with it. The FEJ excess is explained in "FEJ audit" (2026-10-19).
- **Consistency criterion changed (code review, 2026-10-12):** the run-long mean NEES was checked against the band for one epoch's 50-run average, far too wide for a mean over ~1200 epochs. The gate now requires the per-epoch average inside that band in ≥ 90 % of epochs (95 % expected for independent epochs; slack for correlation); the run-long mean is reported. Re-scored on the run above: handheld 97 / 100 % (orientation / position) with FEJ, 99 / 100 % without, pass; fast rotation 85 / 0.6 % with FEJ (53 % position without), fail; cart 34 / 0.9 %. The gate also refuses missing runs or a run > 1 % shorter than the others instead of truncating all runs to it.
- **Simulation, 20 runs × 30 s, 1 px (first look):** handheld consistent with and without FEJ (orientation / position NEES 2.94 / 3.39, band [2.02, 4.17]); 3.6 cm final error; 2.9 ms per image median. Extrinsic rotation and t_d converge (0.04°, 0.04 ms); extrinsic translation 3.7 mm after 30 s (target 1 mm).
- **Cart (simulation) is overconfident:** position NEES 20.5 with FEJ, 6.7 without, ~1 m drift in 30 s, along the horizontal velocity (scale); biases and orientation stay consistent; the propagation alone is consistent. Ruled out with `msckf_sim_eval` diagnostics: calibration (same with extrinsic and t_d fixed), triangulation convergence (30 iterations: identical), FEJ point mismatch, bookkeeping (30 clones fine on handheld), per-feature NIS (0.97 per row). Found: features accepted by the 1° parallax gate have a depth bias (log ratio −0.06 at the start, before drift; handheld 0.000), from selecting on noisy parallax; selecting on the true parallax removes the bias but not the overconfidence. The cart's features are low-parallax (depth error std 20 % vs 6 % handheld); without the gate it diverges, with a stricter one too few survive. Inflating the filter's pixel noise 3× makes it nearly consistent (pose NEES 3.6–8.5). Working explanation: second-order error of poorly triangulated points, coherent across a batch under forward motion. Candidate fixes: clones at keyframes (parallax-spaced) instead of every image, an unbiased feature-quality test, a ZUPT for the stops. Deprioritized (user, 2026-10-11).

### FEJ audit (2026-10-19)

Read-only audit of the equations document (`docs/monoMSCKF_equations-Hamilton_body-frame_FEJ.md`) against MSCKF 2.0 and of the filter code against it. Equations: all correct under our conventions; the document was corrected in three places (the δρ column of H_f is the anchor-to-camera baseline and vanishes only under zero baseline, not as ρ → 0; the fixed-anchor-frame variant the code uses is documented as an equivalent reparameterization; a new Section 7.9 on the cost of body-frame FEJ). Code: `propagator`, `feature_update`, `filter_state`, `msckf`, `preintegration`, `triangulation` match the document block for block; no correctness bug. The FEJ switch and the observability gate are right, so the FEJ penalty had to be FEJ's own linearization error. Measured with patched copies of `propagator.cpp` and `feature_update.cpp` (environment switches, outside the repo) on fast rotation, 50 runs × 60 s, the gate's seeds:

| Variant | position NEES | epochs in band | final position RMSE |
| --- | --- | --- | --- |
| FEJ (repo) | 6.52 | 1 % | 0.080 m |
| no FEJ | 4.01 | 21 % | 0.071 m |
| FEJ in Φ only | 4.02 | 22 % | 0.071 m |
| FEJ in H only | 6.74 | 1 % | 0.081 m |
| FEJ, clones of the first 5 s at current estimates | 4.03 | 23 % | 0.070 m |
| FEJ, initial errors × 0.2 | 3.37 | 89 % | 0.061 m |
| no FEJ, initial errors × 0.2 | 3.20 | 98 % | 0.060 m |

Findings: (1) Φ's FEJ costs nothing; H's frozen clone poses carry the whole excess. (2) The excess is created between 1 and 5 s after the start (position RMSE 0.060 vs 0.041 m at 2–5 s), while the perturbed attitude, velocity, biases and calibration are being pulled in and clone corrections reach 2.7° and centimetres; afterwards the first-estimate gaps are 0.013° and 3 mm (median) and cost nothing. The early error is kept for the whole run because global position is unobservable, which is why position NEES stays out of band while orientation and velocity NEES recover. (3) Attitude is unaffected by full FEJ (rotation RMSE 0.507° vs 0.510°); with H frozen but Φ current the attitude NEES stays at 3.9 and rotation error is 20 % worse, so the endpoint Φ_θθ must stay. (4) Low-translation motion amplifies it: the fast-rotation window spans ~12 cm, so millimetre gaps are a few percent of the baseline the parallax rests on; the cart starts stopped and diverges inside 3 s with FEJ (velocity NEES 323 at 2–3 s). (5) Nullspace leak through R̂_i\* inside H_f (equations document, 7.9) is real but small here; building H_f at the current pose while H_x stays frozen breaks the nullspace and is worse (7.53). OpenVINS (docs and ICRA 2020 paper, read-only): FEJ everywhere, linearization error accepted, consistent in their simulation (position NEES 2.0) because only the calibration is perturbed and SLAM landmarks use delayed initialization; no warm-up gate documented.

Decision (user, 2026-10-19): FEJ is correct and stays; the first test sweep runs without it. Options recorded for later: per-clone warm-up gate (a `frozen` flag set at cloning once the bias, extrinsic and t_d standard deviations drop below thresholds; first-estimate gap statistics in `UpdateStats` to choose them), tighter initial covariance from the initializer, or the right-invariant error. Cleanups noted, none measurable: Φ's bias columns and Q at the current R̂_k; `addClone` should copy `nav_fej` when no propagation happened; short tracks dropping their oldest observation at marginalization (audit #7).

### Equation audit vs the plan (2026-10-17)

Every equation in the plan artifact (Conventions, Double Sphere, Stage 1a, Stage 3) was checked against the code at 8debcea. Audit only; no code changed.

**Matches:** Hamilton R_GI with right perturbation for the IMU, the extrinsic and the clones; additive v, p errors in G; g = [0, 0, −9.81]; aₘ = R_GIᵀ(a − g) + b_a in the simulator and RK4; t_imu = t_cam + t_d. The closed-form Φ agrees with the continuous error dynamics above (Φ_θθ = R_{k+1}ᵀR_k, Φ_θ,bg = ∂ΔR/∂b_g, Φ_vθ = −⌊R_kΔv×⌋R_k, Φ_v,ba = R_k ∂Δv/∂b_a, Φ_pv = T·I). Clone Jacobian: identity on δθ, δp and the [ω; v] time-offset column at t_cam + t_d. H clone and feature blocks as in step 2 above; extrinsic blocks ⌊ᶜp×⌋ and −R_ICᵀ. χ² gate at 95 % with 2M − 3 dof, QR compression, Joseph form, injection R ← R̂ Exp(δθ). Double Sphere projection. Stage 1a gravity, biases and yaw gauge.

**Deviations:**

| # | Plan | Code | Where | Status |
| --- | --- | --- | --- | --- |
| 1 | Error-state order [δθ, δb_g, δv, δb_a, δp] | [δθ, δp, δv, δb_g, δb_a] | `include/msckf/init/imu_init_state.h` (`imu_err`) | Open |
| 2 | Solà's reset Jacobian G = I − ½⌊δθ×⌋ applied to P after injection | No reset | `FilterState::inject`, `featureUpdate` | Open (second order; untested) |
| 3 | MSCKF 2.0 closed-form Φ and continuous-time Q | Φ from the preintegrated deltas and bias Jacobians; Q = preintegration covariance mapped to G plus bias walk, without bias cross-coupling | `src/filter/propagator.cpp` | Equivalent to first order; Φ matches finite differences (see Progress) |
| 4 | Every Φ and H at first estimates | Clone poses and IMU p, v, R frozen. Not frozen: H's extrinsic blocks (current R_IC, p_IC), Φ's bias Jacobians (current biases). The IMU linearization point is the last propagated estimate (standard FEJ) | `linearizeFeature`, `imuTransition` | Closed 2026-10-19: not the cause of the FEJ penalty ("FEJ audit"); using the frozen R̂_k in Φ's bias columns and Q is harmless (zero rows of N) but deviates from the equations document's rule, a cleanup |
| 5 | Anchored inverse depth triangulation | Was Gauss-Newton on a global xyz point. Cost is bearing residuals (plan), not Mourikis's normalized-plane pixels | `src/geometry/triangulation.cpp` | Fixed 2026-10-17: anchored inverse depth (Progress, decision) |
| 6 | Givens nullspace projection | Householder QR | `featureUpdate` | Justified: same subspace |
| 7 | Use every track touching the oldest clone before marginalizing | Tracks with < 3 observations (`min_observations`) drop their observation in that clone unused | `Msckf::addImage` | Open (minor) |
| 8 | Zero-velocity update | `zeroVelocityUpdate`, `StationarityDetector` | `src/filter/zero_velocity.cpp` | Closed 2026-12-26 |
| 9 | FEJ and right-invariant SE₂(3) behind one interface | FEJ multiplicative error only | — | Open (Handover, item 3) |
| 10 | Window policy (Mourikis & Roumeliotis 2007, §III-E): when N_max is reached, remove N_max/3 evenly spaced poses starting from the second-oldest, always keep the oldest | FIFO: the oldest clone goes every image once the window is full (as OpenVINS); tracks touching it are used | `Msckf::addImage` | Kept (decision 2026-10-17, Progress "Window policy") |

The Hamilton-reference and error-state-order paragraphs under Conventions were added to the artifact after this file was last synced, so items 1 and 2 were not visible here when the filter was written.

### Fast-rotation checklist (user, 2026-10-20)

Likelier causes of poor fast-rotation results (UZH-FPV, EuRoC V1_02, the fast-rotation simulation), roughly in order; each item names what we know so far:

1. **Time offset t_d.** Pixel error ≈ angular rate × focal length × timing error: at 5 rad/s with f ≈ 450 px, 1 ms gives about 2 px (UZH-FPV's Snapdragon has f ≈ 275 px, so ~1.4 px per ms). t_d is estimated online from the calibrated value (Kalibr's `timeshift_cam_imu`, ≈ −15 ms on UZH-FPV, applied before initialization; 5 ms prior sigma); whether it converges on the fast sequences is not checked yet. To do: record t_d and its sigma per frame in `msckf_run` and plot them for UZH-FPV and V1_02.
2. **Rolling shutter**, if the camera has one: the error grows with rotation rate the same way. EuRoC and UZH-FPV's Snapdragon cameras are global shutter; LaMAria's Aria SLAM cameras are global shutter too; the cart's Insta360 lens is not (Stage 2b).
3. **Tracking.** Motion blur, short tracks and KLT failures leave fewer and worse features, which makes triangulation weak. Measured 2026-10-19: tracks last 2.8 frames on UZH-FPV and 3.7 on V1_02 (10.5 on V1_01) with the frame-to-frame flow, and the filter runs on 0–16 features. This is the first thing to fix (Stage 2, gyro-aided prediction).
4. **Extrinsic rotation error.** A small error in R_IC turns into a sizeable pixel error under fast rotation. R_IC is estimated online from the published calibration (0.5° prior sigma); same check as t_d.
5. **IMU saturation or rate**, on the drone / FPV data in particular. UZH-FPV's Snapdragon IMU runs at 500 Hz; saturation not checked. To do: count samples at the range limit per sequence in the converter's gravity check.

### Baselines, run as binaries (2026-10-19)

The plan's accuracy target is "ATE within 20 % of OpenVINS mono, run as a binary", and the user asked to start comparing against OpenVINS and sqrtVINS "without looking at their code". Two layers:

- **Published numbers** (`python/msckf_gates/baselines.py`): the sqrtVINS paper's Table VI (T-RO 2025, arXiv 2510.10346), average ATE in degrees / meters on all 11 EuRoC sequences, monocular with online calibration, for OpenVINS (default configuration, double precision) and sqrtVINS (same configuration). The paper reports no TUM-VI or UZH-FPV numbers; OpenVINS's documentation reports none either. `stage3_real` records our ATE over each published ATE per EuRoC sequence and the geometric mean over EuRoC, per FEJ setting. The paper's averaging and alignment are ov_eval's; ours is RMSE after a position + yaw alignment, so the ratios are indicative.
- **Measured** (`stage3_baselines`, `python/msckf_gates/stage3_baselines.py`, `scripts/baselines/run_baseline.sh`): both systems cloned unmodified into `~/work/non_commercial/` (the clean-room fence is the directory: OpenVINS is GPL, sqrtVINS LGPL; only READMEs, `docs/*.dox`, config YAMLs and launch files were read, never a source file) and built in a user-space ROS1 noetic from RoboStack (`~/micromamba`, no sudo; build flags only: `-DCMAKE_POLICY_VERSION_MINIMUM=3.5`, the conda Eigen include path, `-include cassert -include fstream` for GCC 15). Each sequence is written once as a ROS1 bag by `python/euroc_to_rosbag.py` (pure Python `rosbags`, mono cam0 + IMU, the systems' topic names) into `/mnt/c/Users/user/data/rosbags/`; `run_baseline.sh` runs `roslaunch <pkg> serial.launch` monocular (`max_cameras:=1 use_stereo:=false`) with the system's own config for EuRoC, TUM-VI and UZH-FPV and a generated one for LaMAria's pinhole export (the EuRoC estimator settings with LaMAria's calibration, IMU noise and gravity), records `/…/poseimu` with ov_eval's `pose_to_file`, and `msckf_eval` scores the result exactly as ours. The raw LaMAria fisheye is skipped (neither system has Fisheye624). `stage3_real` then also records our ATE over each measured ATE, per sequence and as a geometric mean over the sequences both ran. Runs take about real time per sequence (the default `--workers 3` run separate ROS masters), so `stage3_baselines` is the last benchmark in `run_benchmarks.sh`.
- **Comparison (2026-10-20): us against OpenVINS and sqrtVINS, all monocular, all scored by `msckf_eval` (ATE RMSE in m, position + yaw alignment).** Baselines from `~/benchmark/2026-10-20_011648` with the systems' default configs (EuRoC Machine Hall started at the launch files' recommended offsets 40 / 35 / 17.5 / 15 / 15 s, everything else at 0 s), LaMAria from `gate_out/stage3_baselines` (generated config, dynamic initializer); ours from the same benchmark run. "div": ATE over 10 % of the distance travelled; "fail": no trajectory; bold: best of the three.

| Sequence | OpenVINS | sqrtVINS | Ours, no FEJ | Ours, FEJ |
| --- | --- | --- | --- | --- |
| EuRoC MH_01 | **0.117** | 0.119 | 2.598 | div |
| EuRoC MH_02 | 0.213 | **0.109** | 0.837 | 5.808 |
| EuRoC MH_03 | **0.126** | fail | 0.293 | 0.959 |
| EuRoC MH_04 | 0.043 (invalid: 113 of 1615 poses) | **0.196** | 0.356 | 1.171 |
| EuRoC MH_05 | 0.469 | 0.421 | **0.306** | 1.459 |
| EuRoC V1_01 | **0.059** | 0.070 | 0.126 | 3.679 |
| EuRoC V1_02 | 0.067 | **0.054** | div | div |
| EuRoC V1_03 | **0.066** | 0.077 | 0.125 | 0.477 |
| EuRoC V2_01 | 0.115 | 0.114 | **0.098** | div |
| EuRoC V2_02 | 0.066 | **0.065** | 0.186 | 0.236 |
| EuRoC V2_03 | **0.147** | 0.153 | 0.434 | div |
| TUM-VI room1 | 0.070 | 1.670 | **0.058** | 0.089 |
| TUM-VI room2 | 0.077 | **0.050** | 0.112 | 0.169 |
| LaMAria R_01 | 0.423 | div | **0.186** | 0.233 |
| LaMAria R_02 | 4.478 | 2.750 | **0.908** | 0.740 |
| LaMAria R_03 | **0.158** | 0.174 | 0.298 | 0.343 |
| LaMAria fisheye R_01 / R_02 / R_03 | no Fisheye624 | no Fisheye624 | 0.128 / 0.725 / 0.341 | 0.123 / 0.568 / 0.331 |
| UZH-FPV indoor_forward 3 | **0.321** | 0.394 | 9.275 | div |
| UZH-FPV indoor_forward 5 / 6 / 7 / 9 / 10 | 0.19 / 0.23 / 0.38 / 0.33 / 0.20 | 0.19 / 0.27 / 0.49 / 0.25 / 0.21 | div ×5 | div, div, 10.6, div, div |
| UZH-FPV indoor_45 2 / 4 / 9 / 12 / 13 / 14 | 0.27 / 0.30 / 0.36 / 0.29 / 0.28 / 0.25 | fail ×6 | div ×6 | 8.8, div ×5 |
| UZH-FPV outdoor_forward 1 / 3 / 5 | 0.46 / 1.08 / 0.24 | fail ×3 | div / 26.8 / div | div ×3 |
| UZH-FPV outdoor_45_1 | 0.433 | fail | div | div |

  Summary over the 32 sequences all three ran on (the fisheye export excluded): runs that finished without diverging, OpenVINS 32, sqrtVINS 20, ours 17. Where both finished, we are better than OpenVINS on 5 of 17 (geometric mean of our ATE / theirs 2.5×) and better than sqrtVINS on 4 of 14 (1.8×). We win on MH_05, V2_01, TUM-VI room1 and LaMAria R_01 / R_02 and are typically 2–3× worse on the rest of EuRoC and TUM-VI; the gap is the 15 divergences (UZH-FPV and V1_02: tracks last ~3 frames, Stage 2 gyro-aided prediction) and MH_01 / MH_02 (still periods, zero-velocity update). FEJ is worse everywhere except LaMAria. TUM-VI rooms 3–6, corridors and slides are not in this table yet (downloading 2026-10-20).
  The published OpenVINS EuRoC numbers (0.06–0.41 m) and the measured ones agree to within the alignment and averaging differences, except MH_02 (0.21 vs 0.17) and MH_04 (0.16 vs 0.25). sqrtVINS, with its own configs: MH_03 never initializes from the 17.5 s start (its static initializer waits for a jerk after a rest; its dynamic initializer is off in its EuRoC config, and we do not tune their configs), TUM-VI room1 drifts to 1.67 m, and its `uzhfpv_indoor_45` and `uzhfpv_outdoor` configs make the node exit at start (`class_loader::LibraryUnloadException`, no estimator output), while its `uzhfpv_indoor` config runs; it also segfaults at the end of every bag after the trajectory is written (harmless). OpenVINS is the plan's reference and runs everywhere. **Where our front end holds (TUM-VI, EuRoC V2_01, LaMAria) we are at or near OpenVINS, and on LaMAria R_01 and R_02 ahead of both baselines with their default EuRoC settings; where it loses tracks (UZH-FPV, V1_02) we diverge and OpenVINS does not.** The first LaMAria attempt of this run failed in our generated config (unindented YAML sequences, which OpenCV's FileStorage rejects; fixed and verified with `cv2.FileStorage`), so LaMAria and the re-extracted UZH-FPV outdoor_45_1 are in the follow-up run (`stage3_baselines` + `stage3_real` together).

### Stage 3 metrics

| Metric | How | v1 target |
| --- | --- | --- |
| Jacobian correctness | Every Φ and H block vs finite differences | Relative error < 1e-6 |
| Observability | Numerical rank and ‖O·N‖ on simulation, FEJ on vs off | 4 unobservable directions with FEJ |
| Consistency | Average NEES of orientation and position over 50 Monte Carlo runs | Inside the χ² 95% band with FEJ |
| Accuracy | ATE (4-DOF aligned) and RE on EuRoC, TUM-VI, UZH-FPV | Within 20% of OpenVINS mono, run as a binary |
| Drift on cart data | Final position error as % of distance, RTK as ground truth | Reported per run; baseline for later work |
| Calibration convergence | Extrinsic and t_d from a perturbed start on simulation | < 0.1°, < 0.5 ms; camera position: NEES in the band, error at most half of the start's (until 2026-12-30: < 1 mm) |
| Robustness | Divergences per hour of data | 0 on all test sequences |
| Runtime | Full pipeline on Orin | Real time at 20 Hz camera, < 30% of one core for the back end |

Running OpenVINS as an unmodified binary for comparison is compatible with the clean-room rule; reading its source is not.

## Stage 4: pose-graph back end and loop closure

Stage 4 adds a GTSAM factor graph on keyframes that removes drift through loop closures, while the MSCKF keeps running unchanged as the odometry source. Expect about 5 weeks.

### Architecture

- **Decoupled:** the filter never receives loop information in v1. The back end publishes a correction T_map_odom, and the corrected pose is that correction composed with the filter's pose. This avoids feeding the same information back twice.
- **Keyframes:** selected from filter clones by parallax, distance and time. Each stores its bearings, triangulated points, loop descriptors, and the filter's covariance at selection.
- **Odometry factors:** 6-DOF between-factors from consecutive keyframes, with covariance from the filter's joint marginal of the two poses. Roll and pitch get prior factors from gravity, which stays observable without GNSS. Overlapping filter windows make consecutive factors slightly correlated; keyframe spacing keeps this small, and it's checked on simulation.
- **Solver:** iSAM2 for incremental updates, with a full batch re-solve after each accepted loop.

### Loop closure

1. **Detection:** global descriptors from the existing VPR stack, or a bag of words as a baseline, against keyframes outside a recent-time window.
2. **Verification:** match local features, then P3P RANSAC on bearings against the old keyframe's triangulated points, so it works on fisheye and >180° lenses. Refine the relative pose and accept on inlier count and reprojection error.
3. **Robustness:** loop factors use a robust kernel or graduated non-convexity, so one false loop can't bend the map.
4. **Scale check:** mono-inertial scale is observable but drifts under weak excitation. Log the scale disagreement at each loop; switch loop factors to Sim(3) only if it proves significant on cart data.

### Stage 4 metrics

| Metric | How | v1 target |
| --- | --- | --- |
| Loop precision and recall | Against ground-truth revisits within a radius | Precision > 99%, recall reported |
| False-loop robustness | Inject 10% false loops on simulation | ATE changes < 5% |
| Drift removal | ATE before vs after on sequences with revisits | Reported per sequence; no sequence worse |
| Latency | iSAM2 update per keyframe on Orin | < 50 ms |
| Memory | Graph and keyframe storage per km | Reported; baseline for long scans |

Test data with revisits: EuRoC Machine Hall, TUM-VI room and corridor sequences, and cart scans with deliberately repeated lines.

## Stage 5: GNSS, whenever it exists

Stage 5 adds GNSS as optional factors in the Stage 4 graph, so the same system handles a scan with full, partial, or no GNSS without a mode switch. Expect about 4 weeks.

### Design

- **GNSS position factors** on keyframes, interpolated to the fix time with VIO odometry, including the antenna lever arm and a GNSS-IMU time offset.
- **Noise from fix quality:** RTK fixed, float and single each get their own covariance, with a robust kernel against multipath near buildings and trees.
- **Frame alignment:** a T_ENU_map variable (yaw and translation, since gravity already fixes roll and pitch). It's added once the GNSS track has enough spatial spread to make yaw observable, then kept across outages.
- **No GNSS at all:** the variable is never created, and the graph is just VIO plus loops.
- **Optional later:** a GNSS update inside the filter for real-time georeferenced output. The intermittent-GPS VIO work from the OpenVINS group (Lee et al., ICRA 2020) is the reference for online alignment there.

The Stage 3 consistency work pays off here: after an outage, an overconfident filter makes the first fixes look like outliers. That's why NIS at re-acquisition is a gate.

### Stage 5 metrics

Cut artificial outages of 30 s, 2 min and 5 min from cart runs with continuous RTK, so ground truth exists through each gap. Then add real denied runs (urban canyon, tree cover).

| Metric | How | v1 target |
| --- | --- | --- |
| Outage drift | Position error at the end of each outage, % of distance traveled | Reported per outage length; baseline for later work |
| Re-acquisition consistency | NIS of the first GNSS factors after each outage | Inside the χ² 95% band |
| Correction jump | Pose change at re-acquisition | Matches the drift, no overshoot |
| Alignment accuracy | Yaw and translation of T_ENU_map vs ground truth | < 0.5° yaw after alignment |
| Multipath rejection | Injected GNSS outliers on simulation | Rejected without moving the map |

## Datasets

Use the left camera only from stereo datasets. Together these cover every camera model, from rich handheld excitation to slow, planar, cart-like motion. Specs below are from memory and approximate; check each dataset's page before relying on a number.

| Dataset | Camera model exercised | Motion | Ground truth | Why it's here |
| --- | --- | --- | --- | --- |
| Own simulator | All four models | Handheld, cart, fast rotation | Exact | NEES, observability, calibration convergence |
| EuRoC MAV | Pinhole + radtan | Drone, indoor | Vicon / laser tracker, full trajectory | Standard accuracy benchmark, easy comparison |
| TUM-VI | KB4 and unified + radtan (~195° lens) | Handheld, indoor and outdoor | Mocap in the room, start/end only elsewhere | The >180° test; published `pinhole-equi` and `omni-radtan` calibrations |
| TUM-VIE | Wide-angle frame cameras; check the calibration model before use | Handheld and head-mounted, sports, HDR, indoor and outdoor | Mocap at start and end only | Stage 2–3 robustness: fast motion, HDR, drift at sequence end. Not for Stage 1 metrics |
| UZH-FPV | Equidistant fisheye | Aggressive drone flight | Laser tracker | Fast rotation, motion blur, gyro-aided tracking |
| Rosario | Pinhole | Slow agricultural robot, planar | RTK GPS | Closest public match to the cart's motion |
| KITTI raw (unsynced extract) | Pinhole + radtan (k3) | Car, 10 Hz camera, 100 Hz OXTS | OXTS GPS/INS (fused velocity) | Car-like init, **diagnosis only**: no camera–IMU sync, filtered OXTS "IMU", timestamp jumps and gaps; the init's sim car is consistent where KITTI is not |
| Zurich Urban MAV (AGZ) | Pinhole + radtan (k1 k2 p1 p2 k3, `calibration_data.npz`) | Tethered MAV flying 5–15 m over Zurich streets, ~2 km, ~45 min | Photogrammetric camera poses (Street View aligned, UTM 32N) for every 30th image only | Aerial urban front-end data; weak for VIO (below) |
| Exodigo cart (own) | ZED-X left (pinhole), one Insta360 lens (DS) | Slow, planar, frequent stops | RTK GPS | The target system |

**Zurich Urban MAV (AGZ), as found on disk (2026-10-11; not integrated, user paused it for the handover):**
- **Layout:** `/mnt/c/Users/user/data/zurich_mav/AGZ/` holds 81 169 JPEGs (`MAV Images/00001.jpg`…, 1920×1080 colour GoPro, ~30 Hz).
- **Calibration:** `calibration_data.npz`: fx 893.4, fy 898.3, cx 951.1, cy 555.1; distortion (−0.2805, 0.1158, −0.00098, 0.00016, −0.0270); from 30 images in `MAV Images Calib/`.
- **Logs (`Log Files/*.csv`, timestamps in µs):**
  - `RawGyro.csv` and `RawAccel.csv` run at only **10 Hz**.
  - `OnboardPose.csv` (Pixhawk) runs at 50 Hz: rates, accelerations, its velocity, accelerometer bias and attitude, plus tether data.
  - `OnboardGPS.csv` has one row per image (imgid and timestamp: the image clock).
  - `GroundTruthAGL.csv` has 2 708 poses, every 30th image (~1 Hz): UTM position and photogrammetric angles omega/phi/kappa in degrees, plus the raw GPS.
- **Also present:** `AGZ.bag` (212 MB) and `air-ground-data/` (the IROS13 air-ground matching subset), plus the papers under `zurich_mav/papers/`.
- **Assessment:**
  - Good for the front end: urban aerial imagery at 30 Hz.
  - Poor for VIO and init: the IMU is 10 Hz raw or 50 Hz filtered, there is **no camera–IMU extrinsic or time-offset calibration**, the GoPro is rolling-shutter, and ground truth is 1 Hz.
  - Before use: a converter to the EuRoC layout (like `kitti_raw_to_euroc.py`), probably downscaled to 960×540, and an extrinsic estimated or taken from the IJRR17 paper. Then front-end metrics (track length, spread) against TartanAir and EuRoC. The repo needs a committed fetch script (`scripts/data/`), per the no-throwaway-scripts rule.

Record the cart sessions with a calibration sequence (Kalibr, Basalt calibration) at the start of each campaign, and include stops and turns on purpose so initialization and the zero-velocity update are exercised.

## Packages

Everything linked into the filter is permissively licensed, so the result stays commercially usable. Licenses are from memory; confirm each before shipping. The core library is ROS-free, with an optional ROS 2 wrapper.

**Linked into the filter:**

| Package | Role | License |
| --- | --- | --- |
| Eigen | Linear algebra, QR, Givens | MPL-2.0 |
| Sophus | SO(3)/SE(3), Exp/Log, Hamilton | MIT |
| Ceres Solver | Batch MLE refinement in initialization | BSD-3 |
| OpenCV | Image I/O, pyramids, FAST; LK only as a baseline | Apache-2.0 (4.5+) |
| yaml-cpp, spdlog | Config, logging | MIT |
| GoogleTest | Unit tests, Jacobian checks | BSD-3 |
| Rerun or Pangolin | Live visualization of tracks, clones, covariance | MIT / Apache-2.0 |

From Stage 4, GTSAM (BSD-3) is also linked, for the iSAM2 pose graph and the GNSS factors.

**Tools, used outside the filter:**

- **Kalibr** and **Basalt calibration:** camera-IMU calibration for our own rigs (cart), all models including DS and EUCM. Kalibr would run in Docker (ROS 1 Noetic image from its own Dockerfile), since Ubuntu 24.04 has no ROS 1; not needed for public datasets, which ship calibrations.
- **basalt-headers** (BSD-3): test-only dependency for the Stage 0 camera cross-check, pinned by hash; never linked into the filter.
- **evo:** ATE and RE plots. It's GPL, which is fine for a standalone evaluation tool that isn't linked.
- **COLMAP:** offline SfM poses as orientation ground truth on cart data, where RTK only gives position.

**Reference implementations for mechanics (read, don't copy):**

- **Basalt:** camera model formulas and validity checks, patch optical flow, IMU preintegration.
- **GTSAM:** preintegration math and Lie-group utilities, as a cross-check for the initialization factors. Built once from the local checkout by `scripts/deps/build_gtsam.sh` (system Eigen, no -march=native, no Boost/TBB) and found with `-DGTSAM_DIR`; only `test_preintegration_gtsam` links it until Stage 4.
- **COLMAP:** robust triangulation checks and RANSAC infrastructure.
- **OpenSfM:** fisheye camera handling and bearing-based geometry.

Never opened during implementation: OpenVINS, VINS-Mono, ORB-SLAM3 source (all GPL).

## Milestones and gates

The plan runs about 29 weeks for one engineer: about 20 to working VIO, then loop closure and GNSS, with each stage gated on its own metrics before the next begins.

| Stage | Duration | Scope | Gate to pass before the next stage |
| --- | --- | --- | --- |
| 0 · Camera models, simulator, evaluation harness | ~2 weeks | Pinhole, KB4, Double Sphere, EUCM, unified + radtan behind one interface | Round trip < 1e-6 px, Jacobians < 1e-6, simulated IMU integration exact |
| 1 · Initialization | ~3 weeks | Static path for the cart, sqrtVINS-style dynamic path | ≥ 95% success at 0.5 m ATE, gravity < 1°, scale < 5%, initial NEES in band |
| 2 · Front end | ~3 weeks | Gyro-aided KLT on raw images, RANSAC on bearings | Tracking < 0.3 px, outliers < 2%, < 8 ms per frame on Orin |
| 2b · Feature and frame map | ~2 weeks | Study COLMAP, OKVIS2-X, Basalt, then build an id-based store | 0 mismatches vs reference model, < 0.5 ms per frame, flat memory |
| 3 · MSCKF back end and tuning | ~5 weeks + 2 tuning | FEJ vs invariant error, online calibration, zero-velocity update | VIO done: NEES in band, ATE within 20% of OpenVINS mono, real time on Orin |
| 4 · Pose graph and loop closure (GTSAM) | ~5 weeks | Decoupled iSAM2 graph, VPR loops verified by P3P on bearings | Loop precision > 99%, robust to 10% false loops, < 50 ms per keyframe |
| 5 · GNSS: full, partial or none | ~4 weeks | Optional position factors, ENU alignment, fix-quality noise | Done: NIS in band at re-acquisition, yaw alignment < 0.5° |

Gate thresholds are the proposed v1 targets from each stage's metrics table. Re-baseline them after the first full run on cart data.

## Appendix: papers

Grouped by where each is used. Venues and years are from memory; verify before citing formally.

**Core (requested)**

1. Mourikis & Roumeliotis, "A Multi-State Constraint Kalman Filter for Vision-aided Inertial Navigation," ICRA 2007. The original MSCKF.
2. Li & Mourikis, "High-precision, consistent EKF-based visual-inertial odometry," IJRR 2013. MSCKF 2.0: closed-form Φ, observability, FEJ, online extrinsics.
3. Geneva, Eckenhoff, Lee, Yang & Huang, "OpenVINS: A Research Platform for Visual-Inertial Estimation," ICRA 2020, plus the OpenVINS documentation derivations.
4. Peng, Chen, Wu & Huang, "sqrtVINS: Robust and Ultrafast Square-Root Filter-based 3D Motion Tracking," T-RO 2025 (arXiv 2510.10346). Feature-less dynamic initialization and iterated refinement.
5. Usenko, Demmel, Schubert, Stückler & Cremers, "Visual-Inertial Mapping with Non-Linear Factor Recovery," RA-L 2020. Basalt: patch optical flow, marginalization, factor recovery for Stage 4.

**Conventions and error state (Stage 3)**

6. Trawny & Roumeliotis, "Indirect Kalman Filter for 3D Attitude Estimation," tech report, Univ. of Minnesota, 2005. JPL quaternion and error-state reference.
7. Sommer et al., "Why and How to Avoid the Flipped Quaternion Multiplication," Aerospace 2018. JPL vs Hamilton translation.
8. Barrau & Bonnabel, "The Invariant Extended Kalman Filter as a Stable Observer," IEEE TAC 2017. Right-invariant SE₂(3) error.
9. Wu, Zhang, Su, Huang & Dissanayake, "An Invariant-EKF VINS Algorithm for Improving Consistency," IROS 2017. Invariant MSCKF.
10. Li & Mourikis, "Online temporal calibration for camera-IMU systems," IJRR 2014. Time-offset state.

**Initialization and degenerate motion (Stage 1)**

11. Geneva & Huang, OpenVINS state initialization technical report. Static and Dong-Si dynamic initialization, MLE cross-check.
12. Dong-Si & Mourikis, "Estimator initialization in vision-aided inertial navigation with unknown camera-IMU calibration," IROS 2012. The baseline sqrtVINS compares against.
13. Wu, Guo, Georgiou & Roumeliotis, "VINS on Wheels," ICRA 2017. Unobservable scale under ground-vehicle motion; the cart's core problem.
14. Yang, Geneva, Eckenhoff & Huang, "Degenerate Motion Analysis for Aided INS with Online Spatial and Temporal Sensor Calibration," RA-L 2019. Which motions starve calibration states.
15. Forster, Carlone, Dellaert & Scaramuzza, "On-Manifold Preintegration for Real-Time Visual-Inertial Odometry," T-RO 2017. Preintegration for initialization and the Stage 4 graph.

**Camera models and front end (Stages 0 and 2)**

16. Usenko, Demmel & Cremers, "The Double Sphere Camera Model," 3DV 2018.
17. Kannala & Brandt, "A Generic Camera Model and Calibration Method for Conventional, Wide-Angle, and Fish-Eye Lenses," PAMI 2006.
18. Baker & Matthews, "Lucas-Kanade 20 Years On: A Unifying Framework," IJCV 2004. Inverse-compositional KLT.
19. Troiani, Martinelli, Laugier & Scaramuzza, "2-Point-based Outlier Rejection for Camera-IMU Systems with Applications to Micro Aerial Vehicles," ICRA 2014. Gyro-aided 2-point RANSAC.
20. Kneip, Scaramuzza & Siegwart, "A Novel Parametrization of the Perspective-Three-Point Problem," CVPR 2011. P3P on bearings for loop verification.

**Back end, loops and GNSS (Stages 4 and 5)**

21. Kaess, Johannsson, Roberts, Ila, Leonard & Dellaert, "iSAM2: Incremental Smoothing and Mapping Using the Bayes Tree," IJRR 2012.
22. Yang, Antonante, Tzoumas & Carlone, "Graduated Non-Convexity for Robust Spatial Perception," RA-L 2020. Robust loop factors.
23. Lee, Eckenhoff, Geneva & Huang, "Intermittent GPS-aided VIO: Online Initialization and Calibration," ICRA 2020. ENU alignment and partial GNSS.
