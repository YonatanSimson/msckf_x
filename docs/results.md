# Results, every sequence

2026-12-30. Each cell: ATE (m) / ARE (deg) / NEES yaw / NEES tilt / NEES position.
NEES is per degree of freedom, averaged over the run. Made by
`scripts/run_systems_tables.sh`.

- **msckf_x:** `--landmarks 50 --settled-velocity-sigma 0.2 --settled-travel 0.5` on the candidate tracker's tracks
  (`--skip-failed-levels --levels 4 --backward-from-start --epipolar-px 1`). ATE and ARE are medians of 3 varied runs.
- The other systems are single runs. Their results change from run to run.
- Whole-run errors after aligning yaw and position. The systems start at different times: OpenVINS 18 to 44 s after ours
  in the Machine Hall.
- OpenVIO ships no UZH-FPV config: it ran its TUM-VI one with our IMU noise for these flights, not tuned.
- On EuRoC ours starts from ground-truth biases as a prior. With the current tracker that made no difference.
- **Yaw drift:** change of the yaw error between the ends of path segments (10 to 50 % of the path), deg per 100 m. The
  starting heading cancels, so it is the fair heading comparison.
- **Scale error:** how far the size of a segment is from the truth, %, mean over the same segments. **Scale drift:** the
  change of scale from the first to the second half of the path, %. Both: median over the sequences (`drift.py`).
- Yaw drift also holds the attitude's jitter. Compare systems with it, not datasets.
- TUM-VI's corridors and slides have ground truth only at the start and the end. Yaw drift and scale are left out there:
  their TUM-VI values are of the rooms.
- **Do not rank by yaw NEES.** Yaw and position are aligned at each system's first pose. That takes away the starting
  error but not the starting uncertainty, so a system that starts unsure scores low. Position NEES: same bias, weaker.
  The yaw table shows the error and the claimed uncertainty instead (RMS over a run, median over the sequences).
- Tilt needs no alignment. Errors in the ground truth's attitude raise its NEES, most for systems that claim little.
- LaMAria R_11 to R_13 are left out: their ground truth is sparse and covers only 13 to 18 poses.
- LaMAria: IMU data corrected with the published calibration, 13 recordings. Our runs need that dataset's support, which
  is not in this commit yet.
- UZH-FPV's ground truth is 8 to 17 ms off in time on the indoor flights, -4 to 7 ms outdoors: ours, OpenVINS and
  OpenVIO agree within 2 ms on each (`scripts/run_time_offsets.sh`). Yaw drift and
  scale are corrected for it, on every dataset. ATE, ARE and NEES are not: ARE and yaw NEES read too high there.
- Small ATE differences are noise. On EuRoC ours, OpenVINS and OpenVIO are not clearly apart.
- EuRoC V1_01's ground-truth attitude is off by several degrees, so its ARE of 5 to 6 deg says little.
- Summary rows: geometric means of ATE and ARE, medians of NEES, over the sequences all systems finished. A system that
  finished fewer than half is left out of that.

<!-- systems tables: begin, written by stage3_systems_docs -->

## EuRoC

Over 10 of 11 sequences. Yaw drift (deg per 100 m) and scale (%) over 10 of them.

| System | Finished | ATE, m | ARE, deg | Yaw drift | Scale error | Scale drift | NEES yaw | NEES tilt | NEES position |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| msckf_x | 11 of 11 | 0.099 | 1.35 | 2.49 | 1.06 | 1.08 | 3.6 | 6.5 | 3.0 |
| OpenVINS | 11 of 11 | 0.118 | 1.51 | 3.68 | 1.56 | 1.18 | 1.0 | 91.0 | 3.0 |
| sqrtVINS | 10 of 11 | 0.114 | 1.70 | 4.22 | 1.73 | 1.34 | 1.5 | 48.7 | 3.2 |
| visloc | 11 of 11 | 0.112 | 1.38 | 1.90 | 1.46 | 0.78 | - | - | - |
| OpenVIO | 11 of 11 | 0.100 | 1.49 | 2.45 | 1.37 | 0.76 | 2.6 | 98.7 | 14.9 |

| System | Yaw error, deg | Claimed sigma, deg | Sigma at the first scored image, deg |
| --- | ---: | ---: | ---: |
| msckf_x | 0.91 | 0.33 | 0.12 |
| OpenVINS | 1.15 | 1.16 | 1.28 |
| sqrtVINS | 1.23 | 1.00 | 0.99 |
| OpenVIO | 0.93 | 0.37 | 0.32 |

| Sequence | msckf_x | OpenVINS | sqrtVINS | visloc | OpenVIO |
| --- | ---: | ---: | ---: | ---: | ---: |
| euroc_MH_01_easy | 0.111 / 1.18 / 16.9 / 6.4 / 4.7 | 0.117 / 1.48 / 2.7 / 43.0 / 12.1 | 0.119 / 1.87 / 5.9 / 10.6 / 2.1 | 0.073 / 1.53 | 0.187 / 1.16 / 47.1 / 27.9 / 167.6 |
| euroc_MH_02_easy | 0.135 / 0.60 / 1.0 / 2.9 / 5.9 | 0.213 / 1.18 / 1.2 / 51.0 / 35.4 | 0.109 / 0.92 / 0.7 / 14.8 / 4.3 | 0.093 / 0.63 | 0.088 / 0.65 / 10.1 / 35.9 / 43.2 |
| euroc_MH_03_medium | 0.093 / 1.11 / 16.4 / 3.8 / 6.4 | 0.126 / 1.26 / 1.9 / 12.7 / 3.4 | - | 0.087 / 1.36 | 0.128 / 1.41 / 4.6 / 39.0 / 4.1 |
| euroc_MH_04_difficult | 0.175 / 1.15 / 5.4 / 3.7 / 2.4 | 0.156 / 0.87 / 0.2 / 19.2 / 3.1 | 0.196 / 1.04 / 1.0 / 12.8 / 4.5 | 0.170 / 1.32 | 0.112 / 1.05 / 2.2 / 16.7 / 14.9 |
| euroc_MH_05_difficult | 0.161 / 1.09 / 17.1 / 2.1 / 3.4 | 0.469 / 0.86 / 0.8 / 16.9 / 21.6 | 0.421 / 1.17 / 5.3 / 25.2 / 31.9 | 0.193 / 0.61 | 0.339 / 0.79 / 28.2 / 20.4 / 76.1 |
| euroc_V1_01_easy | 0.056 / 5.38 / 0.5 / 282.3 / 23.1 | 0.059 / 5.80 / 0.7 / 3040.5 / 2.8 | 0.070 / 5.90 / 0.2 / 1833.2 / 2.9 | 0.047 / 5.39 | 0.064 / 5.60 / 0.2 / 4279.8 / 3.4 |
| euroc_V1_02_medium | 0.050 / 2.01 / 3.0 / 4.7 / 2.6 | 0.067 / 1.70 / 1.3 / 58.4 / 2.0 | 0.054 / 1.64 / 0.4 / 30.9 / 0.8 | 0.057 / 2.01 | 0.065 / 1.96 / 0.5 / 79.5 / 2.6 |
| euroc_V1_03_difficult | 0.080 / 1.77 / 2.4 / 6.7 / 2.1 | 0.066 / 2.87 / 1.4 / 123.6 / 2.8 | 0.077 / 2.80 / 2.0 / 66.5 / 1.7 | 0.090 / 1.84 | 0.060 / 2.63 / 1.3 / 117.9 / 0.7 |
| euroc_V2_01_easy | 0.051 / 0.83 / 1.4 / 16.7 / 4.3 | 0.115 / 0.92 / 0.1 / 155.3 / 3.1 | 0.114 / 1.19 / 1.0 / 94.9 / 3.5 | 0.057 / 0.95 | 0.087 / 1.32 / 0.5 / 195.9 / 48.3 |
| euroc_V2_02_medium | 0.074 / 1.03 / 5.0 / 37.1 / 1.5 | 0.066 / 1.54 / 4.0 / 450.1 / 2.2 | 0.065 / 1.61 / 7.3 / 257.8 / 1.1 | 0.123 / 0.92 | 0.071 / 1.35 / 2.9 / 507.0 / 1.3 |
| euroc_V2_03_difficult | 0.248 / 1.41 / 4.2 / 20.4 / 2.0 | 0.147 / 1.20 / 0.3 / 338.3 / 2.4 | 0.153 / 1.88 / 6.3 / 169.3 / 3.6 | 0.830 / 1.87 | 0.108 / 1.67 / 12.4 / 349.5 / 14.9 |

## TUM-VI

Over 10 of 14 sequences. Yaw drift (deg per 100 m) and scale (%) over 5 of them.

| System | Finished | ATE, m | ARE, deg | Yaw drift | Scale error | Scale drift | NEES yaw | NEES tilt | NEES position |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| msckf_x | 14 of 14 | 0.104 | 1.31 | 1.85 | 0.44 | 0.36 | 2.9 | 10.0 | 1.5 |
| OpenVINS | 10 of 14 | 0.165 | 2.26 | 4.08 | 0.43 | 0.32 | 4.4 | 114.2 | 5.4 |
| sqrtVINS | 14 of 14 | 0.272 | 1.96 | 3.30 | 0.55 | 0.35 | 13.1 | 100.4 | 17.9 |
| visloc | 14 of 14 | 0.237 | 2.55 | 4.31 | 1.30 | 1.02 | - | - | - |
| OpenVIO | 14 of 14 | 0.102 | 1.16 | 1.34 | 0.74 | 0.43 | 3.4 | 142.5 | 16.9 |

| System | Yaw error, deg | Claimed sigma, deg | Sigma at the first scored image, deg |
| --- | ---: | ---: | ---: |
| msckf_x | 1.16 | 0.60 | 0.20 |
| OpenVINS | 2.47 | 1.23 | 1.43 |
| sqrtVINS | 1.68 | 0.49 | 0.46 |
| OpenVIO | 0.63 | 0.37 | 0.35 |

| Sequence | msckf_x | OpenVINS | sqrtVINS | visloc | OpenVIO |
| --- | ---: | ---: | ---: | ---: | ---: |
| tumvi_corridor1 | 0.604 / 11.24 / 2.8 / 6.6 / 7.0 | 1.050 / 29.87 / 25.0 / 61.9 / 27.1 | 0.260 / 6.61 / 3.2 / 60.7 / 22.7 | 0.583 / 16.85 | 0.166 / 5.01 / 16.6 / 109.7 / 10.9 |
| tumvi_corridor2 | 0.369 / 2.22 / 4.5 / 5.7 / 1.2 | 0.102 / 1.21 / 2.6 / 75.6 / 7.7 | 0.644 / 2.28 / 22.8 / 64.6 / 184.8 | 0.653 / 11.31 | 0.223 / 5.13 / 1.2 / 96.8 / 42.7 |
| tumvi_corridor3 | 0.104 / 0.65 / 1.2 / 5.3 / 1.3 | 0.480 / 2.32 / 6.5 / 59.6 / 5.8 | 1.330 / 4.17 / 100.0 / 58.6 / 33.7 | 0.716 / 1.09 | 0.362 / 1.16 / 7.1 / 68.7 / 129.9 |
| tumvi_corridor4 | 0.102 / 2.06 / 1.1 / 3.5 / 1.5 | 0.317 / 3.65 / 1.5 / 30.7 / 45.4 | 0.288 / 1.90 / 33.0 / 23.1 / 10.5 | 0.245 / 0.76 | 0.062 / 0.49 / 0.5 / 36.3 / 1.5 |
| tumvi_corridor5 | 0.393 / 5.21 / 3.2 / 2.3 / 0.4 | - | 0.185 / 1.90 / 2.6 / 25.9 / 82.3 | 0.375 / 2.33 | 0.275 / 0.74 / 1.0 / 29.7 / 24.2 |
| tumvi_room1 | 0.052 / 0.83 / 3.1 / 10.0 / 3.4 | 0.070 / 1.13 / 5.6 / 110.1 / 1.9 | 1.670 / 5.41 / 16.9 / 102.1 / 144.2 | 0.095 / 1.12 | 0.031 / 0.62 / 4.0 / 138.9 / 18.6 |
| tumvi_room2 | 0.046 / 0.63 / 0.7 / 21.7 / 1.1 | 0.077 / 2.47 / 12.3 / 241.5 / 5.0 | 0.050 / 0.59 / 0.7 / 219.2 / 3.9 | 0.082 / 3.12 | 0.044 / 0.55 / 2.4 / 265.8 / 15.5 |
| tumvi_room3 | 0.044 / 0.80 / 2.0 / 24.6 / 1.0 | 0.083 / 1.62 / 1.4 / 291.1 / 2.2 | 0.080 / 1.23 / 6.9 / 266.2 / 13.2 | 0.129 / 5.50 | 0.080 / 1.83 / 20.7 / 325.7 / 18.4 |
| tumvi_room4 | 0.025 / 0.58 / 4.1 / 14.9 / 1.6 | 0.028 / 0.73 / 3.2 / 168.5 / 3.0 | 0.043 / 0.97 / 5.5 / 154.7 / 7.6 | 0.047 / 0.94 | 0.035 / 0.70 / 2.7 / 197.5 / 15.4 |
| tumvi_room5 | 0.047 / 1.11 / 7.8 / 10.0 / 2.5 | 0.095 / 1.32 / 2.5 / 118.4 / 1.9 | 0.083 / 1.68 / 19.9 / 104.4 / 11.4 | 0.198 / 2.32 | 0.068 / 0.74 / 1.5 / 146.1 / 65.9 |
| tumvi_room6 | 0.017 / 0.45 / 1.4 / 13.4 / 0.7 | - | 0.045 / 1.33 / 14.8 / 125.6 / 18.6 | 0.020 / 0.87 | 0.049 / 1.15 / 22.1 / 165.1 / 57.7 |
| tumvi_slides1 | 0.409 / 4.07 / 25.5 / 9.0 / 2.2 | lost | 1.981 / 11.54 / 37.8 / 75.4 / 35.5 | 0.441 / 2.96 | 0.262 / 1.81 / 1.3 / 118.4 / 6.6 |
| tumvi_slides2 | 1.025 / 5.55 / 0.6 / 11.7 / 3.1 | lost | 0.728 / 5.82 / 29.4 / 111.4 / 54.0 | 1.036 / 10.13 | 1.214 / 17.82 / 3.7 / 155.2 / 42.8 |
| tumvi_slides3 | 0.512 / 1.69 / 6.4 / 12.3 / 2.9 | 0.769 / 2.59 / 12.4 / 238.7 / 33.7 | 1.464 / 1.09 / 9.3 / 98.7 / 305.5 | 0.878 / 1.74 | 0.524 / 0.90 / 7.7 / 165.1 / 8.4 |

## UZH-FPV

Over 16 of 16 sequences. Yaw drift (deg per 100 m) and scale (%) over 16 of them.

| System | Finished | ATE, m | ARE, deg | Yaw drift | Scale error | Scale drift | NEES yaw | NEES tilt | NEES position |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| msckf_x | 16 of 16 | 0.288 | 1.49 | 1.54 | 0.76 | 0.95 | 8.3 | 4.9 | 4.2 |
| OpenVINS | 16 of 16 | 0.317 | 1.27 | 1.48 | 1.04 | 0.88 | 0.4 | 213.0 | 18.0 |
| sqrtVINS | 6 of 16 | - | - | - | - | - | - | - | - |
| visloc | 16 of 16 | 0.317 | 1.67 | 2.20 | 0.83 | 0.74 | - | - | - |
| OpenVIO | 16 of 16 | 0.395 | 1.92 | 2.58 | 0.82 | 1.00 | 11.6 | 12.4 | 19.3 |

| System | Yaw error, deg | Claimed sigma, deg | Sigma at the first scored image, deg |
| --- | ---: | ---: | ---: |
| msckf_x | 1.92 | 0.69 | 0.47 |
| OpenVINS | 0.77 | 1.15 | 1.15 |
| OpenVIO | 2.32 | 1.17 | 1.16 |

| Sequence | msckf_x | OpenVINS | sqrtVINS | visloc | OpenVIO |
| --- | ---: | ---: | ---: | ---: | ---: |
| uzh_indoor_45_12 | 0.361 / 2.25 / 20.3 / 8.6 / 4.7 | 0.288 / 0.77 / 0.4 / 110.6 / 18.2 | - | 0.400 / 2.43 | 0.499 / 2.53 / 12.1 / 9.1 / 22.2 |
| uzh_indoor_45_13 | 0.369 / 2.71 / 25.3 / 3.7 / 2.7 | 0.282 / 1.01 / 1.3 / 224.8 / 24.4 | - | 0.371 / 2.75 | 0.612 / 4.43 / 30.2 / 10.8 / 22.8 |
| uzh_indoor_45_14 | 0.383 / 2.88 / 23.1 / 6.1 / 3.8 | 0.253 / 1.53 / 4.0 / 514.5 / 13.6 | - | 0.426 / 3.02 | 0.600 / 4.59 / 40.6 / 13.1 / 19.2 |
| uzh_indoor_45_2 | 0.451 / 2.65 / 21.6 / 5.1 / 6.8 | 0.266 / 0.94 / 0.4 / 264.6 / 16.4 | - | 0.646 / 3.44 | 0.600 / 2.73 / 16.2 / 11.1 / 36.9 |
| uzh_indoor_45_4 | 0.384 / 2.45 / 21.5 / 3.8 / 4.8 | 0.299 / 0.60 / 0.3 / 153.3 / 27.7 | - | 0.375 / 2.12 | 0.519 / 2.89 / 17.7 / 5.7 / 28.2 |
| uzh_indoor_45_9 | 0.344 / 1.70 / 5.4 / 16.9 / 1.4 | 0.356 / 1.72 / 0.5 / 1330.2 / 38.1 | - | 0.365 / 1.84 | 0.407 / 2.45 / 6.1 / 32.8 / 14.2 |
| uzh_indoor_forward_10 | 0.260 / 0.87 / 2.1 / 4.8 / 7.4 | 0.204 / 0.88 / 0.4 / 137.6 / 10.3 | 0.210 / 0.90 / 92.6 / 149.0 / 51.1 | 0.269 / 1.58 | 1.229 / 3.24 / 2.1 / 54.5 / 24.2 |
| uzh_indoor_forward_3 | 0.156 / 1.23 / 2.7 / 14.0 / 1.6 | 0.321 / 2.31 / 15.3 / 611.3 / 17.4 | 0.394 / 2.70 / 1345.3 / 626.5 / 112.7 | 0.174 / 1.36 | 0.306 / 1.68 / 69.9 / 34.9 / 28.6 |
| uzh_indoor_forward_5 | 0.299 / 0.94 / 0.6 / 7.1 / 4.6 | 0.188 / 0.56 / 0.4 / 95.3 / 5.0 | 0.193 / 0.65 / 138.0 / 47.6 / 67.9 | 0.083 / 0.57 | 0.129 / 0.65 / 2.5 / 11.8 / 16.1 |
| uzh_indoor_forward_6 | 0.182 / 1.68 / 11.0 / 16.5 / 2.4 | 0.226 / 1.73 / 5.0 / 941.1 / 7.4 | 0.266 / 1.76 / 582.7 / 966.8 / 83.7 | 0.176 / 1.71 | 0.201 / 1.74 / 25.4 / 42.2 / 7.7 |
| uzh_indoor_forward_7 | 0.208 / 1.89 / 5.6 / 12.7 / 6.7 | 0.382 / 5.44 / 13.4 / 808.0 / 21.2 | 0.486 / 5.92 / 672.5 / 896.1 / 167.1 | 0.211 / 2.24 | 0.145 / 1.75 / 1.5 / 31.5 / 2.0 |
| uzh_indoor_forward_9 | 0.130 / 0.84 / 4.0 / 4.5 / 2.6 | 0.326 / 1.02 / 0.3 / 201.2 / 18.0 | 0.250 / 1.32 / 84.7 / 279.8 / 28.7 | 0.216 / 1.38 | 0.175 / 1.00 / 22.1 / 14.1 / 19.3 |
| uzh_outdoor_45_1 | 0.307 / 0.92 / 2.5 / 3.9 / 5.4 | 0.433 / 1.17 / 0.3 / 630.4 / 27.7 | - | 0.433 / 1.02 | 0.377 / 1.55 / 4.2 / 7.1 / 9.8 |
| uzh_outdoor_forward_1 | 0.461 / 1.19 / 13.9 / 3.6 / 9.5 | 0.462 / 1.20 / 1.2 / 104.2 / 18.0 | - | 0.414 / 1.37 | 0.714 / 1.19 / 0.5 / 22.8 / 15.4 |
| uzh_outdoor_forward_3 | 0.560 / 1.85 / 16.1 / 2.2 / 3.8 | 1.082 / 3.58 / 18.1 / 118.6 / 47.8 | - | 0.653 / 2.33 | 0.654 / 1.56 / 3.3 / 10.4 / 44.8 |
| uzh_outdoor_forward_5 | 0.155 / 0.56 / 0.6 / 2.1 / 0.7 | 0.238 / 0.77 / 0.3 / 98.3 / 3.7 | - | 0.512 / 0.66 | 0.345 / 1.06 / 11.1 / 5.9 / 4.2 |

## LaMAria

Over 7 of 10 sequences. Yaw drift (deg per 100 m) and scale (%) over 7 of them.

| System | Finished | ATE, m | ARE, deg | Yaw drift | Scale error | Scale drift | NEES yaw | NEES tilt | NEES position |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| msckf_x | 10 of 10 | 0.979 | 1.45 | 1.23 | 0.76 | 1.15 | 10.2 | 7.8 | 7.0 |
| OpenVINS | 10 of 10 | 2.357 | 2.43 | 2.37 | 1.36 | 1.60 | 29.9 | 13.6 | 88.9 |
| sqrtVINS | 8 of 10 | 2.243 | 2.37 | 1.59 | 1.69 | 1.80 | 54.1 | 13.9 | 117.4 |
| visloc | 9 of 10 | 2.633 | 1.84 | 1.40 | 3.24 | 3.05 | - | - | - |
| OpenVIO | 10 of 10 | 1.076 | 1.34 | 0.95 | 0.68 | 0.79 | 11.4 | 31.3 | 79.5 |

| System | Yaw error, deg | Claimed sigma, deg | Sigma at the first scored image, deg |
| --- | ---: | ---: | ---: |
| msckf_x | 2.18 | 0.55 | 0.15 |
| OpenVINS | 4.58 | 0.74 | 0.37 |
| sqrtVINS | 3.69 | 0.53 | 0.50 |
| OpenVIO | 1.48 | 0.38 | 0.34 |

| Sequence | msckf_x | OpenVINS | sqrtVINS | visloc | OpenVIO |
| --- | ---: | ---: | ---: | ---: | ---: |
| lamaria_rectified_R_01_easy | 0.270 / 1.19 / 17.4 / 7.3 / 4.9 | 0.459 / 1.04 / 10.0 / 14.0 / 20.2 | lost | 0.359 / 1.42 | 0.443 / 1.50 / 16.5 / 27.7 / 43.3 |
| lamaria_rectified_R_02_easy | 0.401 / 1.13 / 7.5 / 23.6 / 2.8 | 3.368 / 1.34 / 11.2 / 11.5 / 135.3 | 2.348 / 2.20 / 54.1 / 10.7 / 81.3 | 1.733 / 0.89 | 1.357 / 1.36 / 9.7 / 41.6 / 79.5 |
| lamaria_rectified_R_03_easy | 0.259 / 1.00 / 9.1 / 5.0 / 4.2 | 0.147 / 0.63 / 1.4 / 10.9 / 3.0 | 0.168 / 0.68 / 3.9 / 9.6 / 8.8 | 0.356 / 1.41 | 0.127 / 0.57 / 1.5 / 12.8 / 13.4 |
| lamaria_rectified_R_04_medium | 0.455 / 0.88 / 11.4 / 8.4 / 3.9 | 2.356 / 2.33 / 72.5 / 13.3 / 90.1 | 9.268 / 9.49 / 1752.1 / 46.0 / 2884.1 | 2.047 / 2.17 | 0.469 / 0.76 / 25.8 / 32.2 / 22.7 |
| lamaria_rectified_R_05_medium | 2.190 / 3.64 / 203.7 / 7.8 / 44.0 | 3.896 / 6.79 / 300.5 / 16.6 / 119.4 | 2.280 / 4.32 / 452.1 / 13.6 / 132.7 | 3.318 / 2.59 | 1.713 / 3.10 / 275.4 / 28.6 / 98.0 |
| lamaria_rectified_R_06_medium | 1.413 / 1.51 / 66.2 / 7.8 / 41.3 | 1.459 / 1.67 / 13.3 / 15.7 / 16.2 | lost | 4.638 / 1.64 | 1.134 / 0.78 / 14.2 / 35.5 / 67.2 |
| lamaria_rectified_R_07_medium | 1.775 / 1.93 / 47.4 / 7.4 / 14.7 | 3.585 / 2.90 / 57.8 / 13.6 / 54.1 | 3.175 / 1.84 / 52.3 / 13.9 / 58.7 | 6.372 / 1.02 | 2.357 / 1.66 / 57.1 / 31.3 / 81.5 |
| lamaria_rectified_R_08_hard | 1.204 / 0.96 / 10.2 / 8.9 / 7.0 | 7.959 / 5.09 / 29.9 / 17.4 / 88.9 | 2.824 / 1.76 / 9.2 / 17.7 / 117.4 | 3.964 / 1.63 | 1.850 / 1.46 / 11.4 / 31.1 / 12.7 |
| lamaria_rectified_R_09_hard | 3.896 / 2.02 / 5.2 / 7.7 / 25.2 | 3.115 / 2.55 / 3.0 / 16.2 / 5.8 | 3.809 / 2.13 / 210.1 / 23.3 / 358.4 | 8.304 / 6.09 | 2.755 / 1.72 / 7.4 / 36.5 / 605.0 |
| lamaria_rectified_R_10_hard | 2.348 / 1.32 / 3.7 / 15.8 / 19.1 | 5.050 / 3.75 / 17.8 / 13.8 / 23.1 | 3.998 / 3.46 / 47.2 / 16.3 / 59.6 | lost | 1.987 / 1.13 / 3.7 / 53.5 / 20.1 |

Left out, under 100 poses with ground truth: lamaria_rectified_R_11_5cp, lamaria_rectified_R_12_10cp, lamaria_rectified_R_13_15cp.

<!-- systems tables: end -->

## Goal check

ATE of msckf_x against OpenVINS, 2026-12-30, `scripts/run_goal_check.sh`. Median and, in brackets, the three varied runs,
sorted. Rule: `python/msckf_gates/goal_rule.py`.

### Goal check, euroc

| Recording | msckf_x, m | OpenVINS, m | Ratio |
| --- | ---: | ---: | ---: |
| euroc_MH_01_easy | 0.112 (0.086, 0.112, 0.119) | 0.199 (0.117, 0.199, lost) | 0.56x |
| euroc_MH_02_easy | 0.147 (0.137, 0.147, 0.156) | 0.194 (0.181, 0.194, 0.213) | 0.75x |
| euroc_MH_03_medium | 0.130 (0.091, 0.130, 0.150) | 0.152 (0.126, 0.152, 0.174) | 0.86x |
| euroc_MH_04_difficult | 0.194 (0.177, 0.194, 0.248) | 0.184 (0.156, 0.184, 0.203) | 1.05x |
| euroc_MH_05_difficult | 0.163 (0.155, 0.163, 0.189) | 0.464 (0.403, 0.464, 0.469) | 0.35x |
| euroc_V1_01_easy | 0.057 (0.055, 0.057, 0.061) | 0.058 (0.057, 0.058, 0.059) | 0.98x |
| euroc_V1_02_medium | 0.056 (0.051, 0.056, 0.064) | 0.067 (0.062, 0.067, 0.067) | 0.85x |
| euroc_V1_03_difficult | 0.082 (0.081, 0.082, 0.090) | 0.073 (0.066, 0.073, 0.073) | 1.13x |
| euroc_V2_01_easy | 0.053 (0.047, 0.053, 0.060) | 0.135 (0.115, 0.135, 0.147) | 0.39x |
| euroc_V2_02_medium | 0.074 (0.067, 0.074, 0.079) | 0.066 (0.066, 0.066, 0.071) | 1.11x |
| euroc_V2_03_difficult | 0.269 (0.248, 0.269, 0.311) | 0.153 (0.147, 0.153, 0.175) | 1.75x |

### Goal check, tumvi

| Recording | msckf_x, m | OpenVINS, m | Ratio |
| --- | ---: | ---: | ---: |
| tumvi_room1 | 0.052 (0.051, 0.052, 0.052) | 0.061 (0.059, 0.061, 0.070) | 0.85x |
| tumvi_room2 | 0.044 (0.043, 0.044, 0.046) | 0.077 (0.073, 0.077, 0.080) | 0.57x |
| tumvi_room3 | 0.057 (0.044, 0.057, 0.069) | 0.083 (0.073, 0.083, 0.091) | 0.69x |
| tumvi_room4 | 0.023 (0.021, 0.023, 0.025) | 0.025 (0.023, 0.025, 0.028) | 0.92x |
| tumvi_room5 | 0.047 (0.045, 0.047, 0.052) | 0.087 (0.071, 0.087, 0.095) | 0.53x |
| tumvi_room6 | 0.021 (0.017, 0.021, 0.024) | 0.064 (0.063, 0.064, 0.097) | 0.32x |
| tumvi_corridor1 | 0.604 (0.433, 0.604, 0.970) | 1.099 (1.050, 1.099, 1.191) | 0.55x |
| tumvi_corridor2 | 0.177 (0.134, 0.177, 0.369) | 0.174 (0.102, 0.174, 0.315) | 1.02x |
| tumvi_corridor3 | 0.223 (0.104, 0.223, 0.301) | 0.926 (0.480, 0.926, 1.299) | 0.24x |
| tumvi_corridor4 | 0.102 (0.102, 0.102, 0.132) | 0.280 (0.254, 0.280, 0.317) | 0.37x |
| tumvi_corridor5 | 0.068 (0.041, 0.068, 0.407) | lost (lost, lost, lost) | - |
| tumvi_slides1 | 0.584 (0.434, 0.584, 0.879) | lost (lost, lost, lost) | - |
| tumvi_slides2 | 1.369 (1.025, 1.369, 1.406) | lost (1.899, lost, lost) | - |
| tumvi_slides3 | 0.910 (0.438, 0.910, 1.121) | 0.922 (0.769, 0.922, 1.527) | 0.99x |

### Goal check, uzh

| Recording | msckf_x, m | OpenVINS, m | Ratio |
| --- | ---: | ---: | ---: |
| uzh_indoor_forward_3 | 0.157 (0.118, 0.157, 0.178) | 0.350 (0.321, 0.350, 0.361) | 0.45x |
| uzh_indoor_forward_5 | 0.279 (0.211, 0.279, 0.381) | 0.183 (0.147, 0.183, 0.188) | 1.52x |
| uzh_indoor_forward_6 | 0.183 (0.164, 0.183, 0.183) | 0.220 (0.214, 0.220, 0.226) | 0.83x |
| uzh_indoor_forward_7 | 0.198 (0.197, 0.198, 0.208) | 0.382 (0.368, 0.382, 0.392) | 0.52x |
| uzh_indoor_forward_9 | 0.131 (0.119, 0.131, 0.197) | 0.364 (0.326, 0.364, 0.368) | 0.36x |
| uzh_indoor_forward_10 | 0.263 (0.248, 0.263, 0.284) | 0.198 (0.171, 0.198, 0.204) | 1.33x |
| uzh_indoor_45_2 | 0.453 (0.419, 0.453, 0.457) | 0.279 (0.266, 0.279, 0.284) | 1.63x |
| uzh_indoor_45_4 | 0.351 (0.345, 0.351, 0.381) | 0.265 (0.250, 0.265, 0.299) | 1.32x |
| uzh_indoor_45_9 | 0.425 (0.288, 0.425, 0.888) | 0.341 (0.324, 0.341, 0.356) | 1.25x |
| uzh_indoor_45_12 | 0.479 (0.331, 0.479, 0.499) | 0.268 (0.234, 0.268, 0.288) | 1.79x |
| uzh_indoor_45_13 | 0.365 (0.346, 0.365, 0.399) | 0.283 (0.282, 0.283, 0.324) | 1.29x |
| uzh_indoor_45_14 | 0.410 (0.386, 0.410, 0.429) | 0.275 (0.253, 0.275, 0.275) | 1.49x |
| uzh_outdoor_forward_1 | 0.400 (0.361, 0.400, 0.461) | 0.533 (0.462, 0.533, 0.564) | 0.75x |
| uzh_outdoor_forward_3 | 0.561 (0.560, 0.561, 0.574) | 1.082 (1.061, 1.082, 1.082) | 0.52x |
| uzh_outdoor_forward_5 | 0.163 (0.141, 0.163, 0.165) | 0.238 (0.228, 0.238, 0.255) | 0.69x |
| uzh_outdoor_45_1 | 0.315 (0.308, 0.315, 0.333) | 0.433 (0.424, 0.433, 0.440) | 0.73x |

### Goal check, lamaria_rectified

| Recording | msckf_x, m | OpenVINS, m | Ratio |
| --- | ---: | ---: | ---: |
| lamaria_rectified_R_01_easy | 0.251 (0.170, 0.251, 0.257) | 0.459 (0.295, 0.459, 0.509) | 0.55x |
| lamaria_rectified_R_02_easy | 0.401 (0.310, 0.401, 0.457) | 2.957 (1.773, 2.957, 3.218) | 0.14x |
| lamaria_rectified_R_03_easy | 0.130 (0.102, 0.130, 0.259) | 0.182 (0.150, 0.182, 0.209) | 0.71x |
| lamaria_rectified_R_04_medium | 0.400 (0.319, 0.400, 0.458) | 2.029 (2.019, 2.029, 2.317) | 0.20x |
| lamaria_rectified_R_05_medium | 2.078 (2.021, 2.078, 2.188) | 3.780 (3.081, 3.780, 4.236) | 0.55x |
| lamaria_rectified_R_06_medium | 2.713 (1.384, 2.713, 3.036) | 2.011 (0.781, 2.011, 2.824) | 1.35x |
| lamaria_rectified_R_07_medium | 2.414 (1.779, 2.414, 2.459) | 4.709 (4.156, 4.709, 4.994) | 0.51x |
| lamaria_rectified_R_08_hard | 1.214 (1.213, 1.214, 1.279) | 5.928 (5.049, 5.928, 6.897) | 0.20x |
| lamaria_rectified_R_09_hard | 3.927 (3.885, 3.927, 8.620) | 3.353 (2.855, 3.353, 3.459) | 1.17x |
| lamaria_rectified_R_10_hard | 3.069 (2.348, 3.069, 3.312) | 5.108 (4.508, 5.108, 6.180) | 0.60x |
