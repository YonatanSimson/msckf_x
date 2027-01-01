#pragma once

#include "msckf/filter/landmark_error.h"
#include "msckf/filter/msckf.h"
#include "msckf/sim/simulator.h"

#include <sophus/se3.hpp>

#include <cstdint>
#include <vector>

namespace msckf::filter {

/// Where the initial state of a simulated run comes from.
enum class SimStart {
  kDrawn,      ///< the truth, minus errors drawn from the claimed covariance
  kStatic,     ///< static initialization on the second before t_start; throws when the device moves there
  kEstimated,  ///< msckf_run's initialization from t_start on, at rest or in motion
};

// How a simulated filter run starts: at the true state at the first frame at
// or after t_start, minus an error drawn from the initial covariance (so the
// NEES of a Monte Carlo set is meaningful). The same for the calibration, and
// for the image center when options.state estimates it, with its sigma there.
// The other starts estimate it from the data, as a real device does.
struct SimRunConfig {
  double t_start = 1.0;
  double sigma_theta = 0.5 * M_PI / 180.0;  // rad, each axis
  double sigma_p = 0.01;                    // m
  double sigma_v = 0.05;                    // m/s
  double sigma_bg = 2e-3;                   // rad/s
  double sigma_ba = 2e-2;                   // m/s^2
  double sigma_ext_theta = 0.5 * M_PI / 180.0;  // rad
  double sigma_ext_p = 0.01;                    // m
  double sigma_td = 0.005;                      // s
  bool perturb = true;  // draw the initial errors; false starts at the truth
  /// The estimated starts get the true position and yaw, and bias priors that are off by a draw with the sigmas below.
  SimStart start = SimStart::kDrawn;
  double static_acc_bias_sigma = 0.1;  // m/s^2, msckf_run's for an unknown bias
  double gyro_bias_sigma = 0.01;       // rad/s, kEstimated only; the start is told 0.1, as in msckf_run
  uint64_t seed = 1;
};

// Filter state against the truth after each image.
struct SimEpoch {
  double t = 0.0;  // camera time
  Sophus::SE3d T_est, T_true;     // IMU pose at the image time
  Eigen::Matrix<double, 6, 6> cov_pose = Eigen::Matrix<double, 6, 6>::Zero();  // [dtheta, dp]
  Eigen::Vector3d v_est = Eigen::Vector3d::Zero(), v_true = Eigen::Vector3d::Zero();
  Eigen::Matrix3d cov_v = Eigen::Matrix3d::Zero();
  double nees_bg = 0.0, nees_ba = 0.0;  // gyro / accelerometer bias, 3 dof each
  Eigen::Vector3d ext_theta_err = Eigen::Vector3d::Zero();  // Log(R_IC_est^T R_IC_true)
  Eigen::Vector3d ext_p_err = Eigen::Vector3d::Zero();
  double nees_ext_p = 0.0;  // of ext_p_err, 3 dof; 0 when the extrinsic is not estimated
  double td_err = 0.0;
  Eigen::Vector2d center_err = Eigen::Vector2d::Zero();  // image center, px
  double center_nees = 0.0;                              // 2 dof; 0 when it is not estimated
  // IMU state at the image time: the propagated estimate (where FEJ
  // linearizes, and the image's clone's first estimate) and the updated one;
  // Phi is the filter's IMU transition from the previous image to this one.
  NavState nav_prior, nav_post;
  Matrix15d Phi = Matrix15d::Identity();
  int observations = 0;  // in the image
  UpdateStats update;
  std::vector<LandmarkError> landmarks;
  bool straight_travel = false;  // FrameResult::straight_travel
  bool zero_velocity = false;    ///< handled by the zero-velocity update
  double time_ms = 0.0;
};

// camera: the simulator's camera model.
std::vector<SimEpoch> runFilterOnSimulation(const Simulator& sim, const CameraModelPtr& camera, const SimData& data,
                                            const MsckfOptions& options, const SimRunConfig& config);

}  // namespace msckf::filter
