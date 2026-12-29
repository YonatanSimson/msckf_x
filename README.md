# msckf_x

A monocular camera + IMU **Multi-State Constraint Kalman Filter** in C++17, written from the papers in gated stages. The target is slow, planar, often-stopping ground vehicles (a survey cart) as well as handheld and drone motion, with fisheye and >180° lenses supported from the start.

**License:** GPL-3.0 (`LICENSE`); third-party components and their licenses are listed in `THIRD_PARTY.md`.

**Clean-room:** the math comes from the papers (MSCKF, MSCKF 2.0, the OpenVINS docs, sqrtVINS, Solà). GPL implementations (OpenVINS, VINS-Mono, ORB-SLAM3) are never opened. Everything linked into the filter is permissively licensed (Eigen, Sophus, OpenCV, basalt-headers, yaml-cpp, apriltag). The full design, decisions and running log are in [`mono-msckf-plan.md`](docs/mono-msckf-plan.md).

## Status

Each stage must pass a metric gate, on simulation and on real data, before the next stage starts.

| Stage | Scope | State |
|---|---|---|
| 0 | Camera models, simulator, evaluation harness | **Done**: reprojection gate passes |
| 1a | Static initialization | **Done** |
| 1 | Feature tracking (vendored Basalt patch flow, KLT baseline) | Tracker gate **fails** on TartanAir checkerboard aliasing; deferred |
| 1b | Dynamic initialization (sqrtVINS feature-less linear solve + refinement) | **Done**: gate passes |
| 2 | Front end: gyro-aided tracking, RANSAC on bearings | In progress |
| 3 | MSCKF back end: FEJ, online extrinsic and time offset, nullspace update | Core and long-lived landmarks implemented; simulation gate **fails** (see below) |
| 4 | Pose graph and loop closure (GTSAM iSAM2) | Not started |
| 5 | Optional GNSS factors | Not started |

**Stage 3, current results (simulation, 50 runs × 60 s, 1 px noise):**
- **Handheld motion:** consistent, with orientation / position NEES inside the χ² band in 97 / 100 % of epochs. Final error is 4.9 cm, at 3.3 ms per image.
- **Fast rotation:** calibration converges (0.5 mm, 0.007°, 0.014 ms), but position is inconsistent.
- **FEJ:** the observability check passes (4 unobservable directions). FEJ still raises position NEES on fast rotation: it freezes the errors of the first seconds into the clones.

**Real data (EuRoC, 11 sequences, mono):** no divergence, ATE 1.30x OpenVINS's published numbers (geometric mean) with the zero-velocity update, from zero biases or ground-truth ones (FEJ: 1.28x / 1.33x). UZH-FPV, 16 flights: no divergence, ATE 0.35 m on average and 0.71 m at worst, with its own IMU noise (`config/uzh_fpv_imu.yaml`) instead of the published one. FEJ is off in these gated runs: with it `indoor_45_4` and TUM-VI `corridor3` diverge.

## Progress

Updated 2026-12-29. Details and reasons: [`mono-msckf-plan.md`](docs/mono-msckf-plan.md).

**Goal:** equal or better than OpenVINS on EuRoC, TUM-VI and UZH-FPV.

### Results

ATE of msckf_x with 50 landmarks over that of each other system (below 1.0 ours is better). Geometric mean over the
sequences both finished, count in brackets. Ours is the median of 3 varied runs, the others one run. Ours lost none.

| Dataset | OpenVINS | sqrtVINS | OpenVIO | visloc | Ours, default |
|---|---:|---:|---:|---:|---:|
| EuRoC | 0.95x (11) | 0.98x (10) | **1.11x** (11) | **1.04x** (11) | 0.77x (11) |
| TUM-VI | 0.71x (10) | 0.51x (14) | **1.11x** (14) | 0.62x (14) | 0.70x (14) |
| UZH-FPV | 0.85x (16) | 0.70x (6) | 0.68x (16) | 0.85x (16) | 0.83x (16) |
| LaMAria, raw IMU, R_01 to R_03 | 0.60x (3) | 0.67x (2) | 0.70x (3) | 0.57x (3) | 0.94x (3) |
| LaMAria, corrected IMU, R_01 to R_13 | 0.52x (13) | 0.53x (11) | 0.92x (13) | 0.42x (12) | 0.97x (13) |

- Every sequence: `python -m msckf_gates.stage3_full_comparison` (report in `gate_out/stage3_full_comparison/`).
- OpenVINS lost 2 and did not start on 2 TUM-VI sequences. sqrtVINS has no result on 1 EuRoC and 10 UZH-FPV ones.
- Whole-run errors, so a later start is scored over less. OpenVINS starts 6 s after ours on EuRoC and UZH-FPV (median),
  18 to 44 s in the Machine Hall. visloc starts 0.5 to 3 s before ours.
- **On EuRoC ours is level with OpenVINS, not ahead.** Ours is better on 5 of 11, and OpenVINS changes from run to run:
  three benchmark runs give 0.95x, one gives 1.07x (MH_04 0.043 instead of 0.156 m).
- Landmarks are off by default: `msckf_run --landmarks 50 --settled-velocity-sigma 0.2`. An image takes
  7 ms (V1_02) to 11 ms (MH_05) on an idle machine.
- On EuRoC ours starts from ground-truth biases as prior and visloc from calibration biases. The others have none. It
  does not matter for ours: from zero biases it is at 0.96x OpenVINS, 0.98x sqrtVINS, 1.11x OpenVIO and 1.04x visloc.
- sqrtVINS lost LaMAria R_01, and R_06 with the corrected IMU. On LaMAria landmarks help some recordings
  and hurt others: R_08 2.03 to 0.85 m, R_12 8.1 to 12.3 m.
- Corrected LaMAria against OpenVIO is close: ours is better on 7 of 13. visloc lost R_10, but beats ours on the two
  longest, R_12 and R_13. Our noise setting there (x2, 1 px) was chosen on the same 13 recordings.
  OpenVINS and sqrtVINS ship no LaMAria config: they ran their EuRoC settings with the datasheet IMU noise.
- "Ours, default" has no landmarks, no settled-velocity option and, except on LaMAria, no FEJ.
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

### To do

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
- [ ] Lose fewer features in fast motion: more iterations and levels, brightness correction, gyro prediction
- [x] Tracker options that lose fewer features (with landmarks), ATE over that of the current tracker: 0.88x on EuRoC,
  0.87x on TUM-VI, 1.05x on UZH-FPV. Level with OpenVIO on the first two. Off by default
- [ ] Decide on them as default: rotation and UZH-FPV's 45 degree flights (1.17x) get worse. LaMAria is not run
- [ ] Find why landmarks make the filter overconfident (yaw NEES 0.8 to 4.6 on EuRoC). `--landmark-drift` widens the
  uncertainty but costs accuracy (1.10x)
- [x] Review the tracker study, track quality and comparison code
- [ ] A median of repeated OpenVINS runs on EuRoC
- [ ] Decide if landmarks become the default
- [ ] Re-find lost landmarks (needs the filter's prediction in the tracker)
- [ ] Simulation gate: still fails

## What's in it

| Module | Contents |
|---|---|
| `camera/` | Pinhole + radtan, Kannala-Brandt, Double Sphere, EUCM, unified (omni) + radtan behind one interface, cross-checked against Basalt |
| `imu/` | RK4 propagation, on-manifold preintegration (cross-checked against GTSAM) |
| `init/` | Static init; feature-less dynamic init with landmark refinement, keyframes, scale gate and retry |
| `vision/` | Vendored Basalt patch optical flow, minimal KLT tracker, bearing RANSAC |
| `geometry/` | Anchored inverse-depth triangulation on bearings (works past 90° off-axis) |
| `filter/` | MSCKF state, closed-form Φ from preintegration with FEJ, cloning with time offset, nullspace-projected update with χ² gating, QR compression, Joseph form |
| `sim/` | Spline trajectories (handheld, fast rotation, car, pushed cart) and synthetic IMU + features |
| `eval/` | ATE / RE with alignment, NEES, timing, reports |
| `calib/` | AprilGrid detection, Kalibr calibration I/O, per-image board pose |

**Conventions:** Hamilton quaternions, body-to-global rotation R_GI, right (body-frame) perturbation, z-up gravity, t_imu = t_cam + t_d, SI units. A unit test pins each of these down.

## Build

You need CMake ≥ 3.24, Ninja, Eigen ≥ 3.4 and OpenCV 4. Sophus, basalt-headers, GoogleTest, apriltag and yaml-cpp are fetched by CMake.

```bash
cmake -S . -B build -G Ninja
cmake --build build
(cd build && ctest --output-on-failure)
```

The GTSAM preintegration cross-check test is optional. Run `scripts/deps/build_gtsam.sh` once and the test is built automatically from then on.

## Data, gates and benchmarks

```bash
scripts/data/fetch_euroc.sh        # also: fetch_tumvi.sh, fetch_tartanair.sh, fetch_kitti_raw.sh, fetch_kitti_flow.sh
pip install -e python/             # gate checkers and viewers (see python/README.md)
scripts/run_gates.sh               # build, unit tests, then every stage gate → gate_out/<gate>/report.md
scripts/run_benchmarks.sh          # dated run with manifest, compared against the previous run for regressions
```

Datasets used: EuRoC (all 11 sequences), TUM-VI (fisheye at about 195°), UZH-FPV (Snapdragon, `python/uzh_fpv_to_euroc.py`), LaMAria (Project Aria: the undistorted pinhole export, `python/lamaria_to_euroc.py`, and the raw Fisheye624 SLAM cameras, `python/lamaria_fisheye_to_euroc.py`), TartanAir, KITTI raw (diagnosis only), plus the built-in simulator for NEES, observability and calibration convergence.

Baselines: OpenVINS and sqrtVINS run as unmodified binaries (`scripts/baselines/run_baseline.sh`, bags from `python/euroc_to_rosbag.py`, benchmark `stage3_baselines`) from clones under `~/work/non_commercial/`, a directory nothing in this repository reads code from; the published EuRoC numbers are in `python/msckf_gates/baselines.py`.

visloc-rs (MIT / Apache-2.0, a Basalt port) runs from a clone in `~/work/visloc-rs` (`$MSCKF_VISLOC`), benchmark `stage3_visloc`: its documented mono recipes on EuRoC, TUM-VI and UZH-FPV, scored against its published ATEs and against ours. Build it with Rust: `cargo build --locked --profile release-rt --example basalt_euroc_vio_demo`.

OpenVIO (MIT, a mono MSCKF with SLAM landmarks) runs from a clone in `~/work/openvio` (`$MSCKF_OPENVIO`), benchmark `stage3_openvio`: EuRoC and TUM-VI with its own configs against the ATEs of its paper, UZH-FPV with a derived config, next to the other systems. Build it with `cmake -S . -B build -DTBB_FOUND=FALSE -DSUITESPARSE=OFF && cmake --build build -j8`.

## References

- Mourikis & Roumeliotis, ICRA 2007 (MSCKF)
- Li & Mourikis, IJRR 2013 (MSCKF 2.0)
- Geneva et al., ICRA 2020 (OpenVINS)
- Peng et al., T-RO 2025 (sqrtVINS)
- Usenko et al., 3DV 2018 (Double Sphere)
- Solà, *Quaternion kinematics for the error-state Kalman filter*, 2017

The full list is in the appendix of [`mono-msckf-plan.md`](docs/mono-msckf-plan.md).
