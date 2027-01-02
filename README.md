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
| After 4 | Multiple maps in one common frame (true position and heading) | Not planned in detail yet |

**Stage 3, current results (simulation, 50 runs × 60 s, 1 px noise, default setting):**
- **Handheld motion:** passes. Orientation / position NEES are inside the χ² band in 98 / 99 % of epochs. Final error 2.8 cm.
- **Fast rotation:** 6.5 cm, but too sure of its position (mean NEES 4.2 instead of 3) and of the camera's position in the
  IMU frame (3.7). This fails the gate.
- **Survey cart (simulation, reported only):** 0.24 m off (RMSE, 20 runs on 20 paths, worst 0.61 m) after a survey of
  20 m x 20 m in 11 minutes, 150 degree fisheye at 1080p, started at rest. From about 22 s on the filter is too sure of its
  position.

**Real data (54 recordings of EuRoC, TUM-VI, UZH-FPV and LaMAria):** none lost, with the default setting or without FEJ.

## Progress

**Goal:** equal or better than OpenVINS. Then stage 4, pose graph and loop closure. Beating OpenVIO is a bonus.

Mono, over the sequences every listed system finished (count in brackets). ATE is position error, ARE rotation error.
NEES is 1 when a filter's claimed uncertainty is right, above 1 when it is too sure.

<!-- systems tables: begin, written by stage3_systems_docs -->

| Dataset | System | ATE, m | ARE, deg | Yaw drift | Scale error | Scale drift | NEES yaw* | NEES tilt | NEES position |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **EuRoC** (10 of 11) | msckf_x | 0.099 | 1.35 | 2.49 | 1.06 | 1.08 | 3.6 | 6.5 | 3.0 |
|  | OpenVINS | 0.118 | 1.51 | 3.68 | 1.56 | 1.18 | 1.0 | 91.0 | 3.0 |
|  | sqrtVINS | 0.114 | 1.70 | 4.22 | 1.73 | 1.34 | 1.5 | 48.7 | 3.2 |
|  | visloc | 0.112 | 1.38 | 1.90 | 1.46 | 0.78 | - | - | - |
|  | OpenVIO | 0.100 | 1.49 | 2.45 | 1.37 | 0.76 | 2.6 | 98.7 | 14.9 |
| **TUM-VI** (10 of 14) | msckf_x | 0.104 | 1.31 | 1.85 | 0.44 | 0.36 | 2.9 | 10.0 | 1.5 |
|  | OpenVINS | 0.165 | 2.26 | 4.08 | 0.43 | 0.32 | 4.4 | 114.2 | 5.4 |
|  | sqrtVINS | 0.272 | 1.96 | 3.30 | 0.55 | 0.35 | 13.1 | 100.4 | 17.9 |
|  | visloc | 0.237 | 2.55 | 4.31 | 1.30 | 1.02 | - | - | - |
|  | OpenVIO | 0.102 | 1.16 | 1.34 | 0.74 | 0.43 | 3.4 | 142.5 | 16.9 |
| **UZH-FPV** (16 of 16) | msckf_x | 0.288 | 1.49 | 1.54 | 0.76 | 0.95 | 8.3 | 4.9 | 4.2 |
|  | OpenVINS | 0.317 | 1.27 | 1.48 | 1.04 | 0.88 | 0.4 | 213.0 | 18.0 |
|  | visloc | 0.317 | 1.67 | 2.20 | 0.83 | 0.74 | - | - | - |
|  | OpenVIO | 0.395 | 1.92 | 2.58 | 0.82 | 1.00 | 11.6 | 12.4 | 19.3 |
| **LaMAria** (7 of 10) | msckf_x | 0.979 | 1.45 | 1.23 | 0.76 | 1.15 | 10.2 | 7.8 | 7.0 |
|  | OpenVINS | 2.357 | 2.43 | 2.37 | 1.36 | 1.60 | 29.9 | 13.6 | 88.9 |
|  | sqrtVINS | 2.243 | 2.37 | 1.59 | 1.69 | 1.80 | 54.1 | 13.9 | 117.4 |
|  | visloc | 2.633 | 1.84 | 1.40 | 3.24 | 3.05 | - | - | - |
|  | OpenVIO | 1.076 | 1.34 | 0.95 | 0.68 | 0.79 | 11.4 | 31.3 | 79.5 |

<!-- systems tables: end -->

Yaw drift (deg per 100 m) is over path segments: the starting heading cancels. Scale error (%) is also over segments,
scale drift (%) from the first to the second half of the path.

\* Do not rank systems by yaw NEES: one that starts with a large yaw uncertainty scores low.
Position NEES has the same bias, but weaker.

LaMAria with corrected IMU data. visloc (Basalt in Rust) gives no uncertainty. sqrtVINS finished only 6 of 16 UZH-FPV
flights.

- **One setting of ours for all:** 50 landmarks, the candidate tracker, FEJ after 0.5 m of motion. It was chosen partly on
  EuRoC. It is the default of `msckf_run` and of the gates' front end, which since
  2027-01-02 also uses a larger patch in noisy dark images.
- **Weakest:** the fast turns of EuRoC V2_02 and V2_03, where feature tracks break.
- **Too sure of its heading**, on all four datasets.
- **Yaw drift grows with lost features:** in 20 s, 0.3 deg when 90 to 95 % survive an image, 0.8 deg at 60 to 80 %.

**Next:**

- [x] Goal check against OpenVINS passed: ATE 0.81x on EuRoC, 0.58x on TUM-VI, 0.92x on UZH-FPV, 0.47x on LaMAria
  ([`progress.md`](docs/progress.md))
- [x] Make the checked setting the default
- [ ] Why the filter gets too sure on the simulated survey, from the first turn on (does not hold up stage 4)
- [ ] Stage 4

Every sequence: [`results.md`](docs/results.md). Caveats and the full to-do list: [`progress.md`](docs/progress.md).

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
