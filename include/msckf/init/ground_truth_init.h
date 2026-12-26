#pragma once

#include "msckf/init/imu_init_state.h"
#include "msckf/io/euroc.h"

#include <string>
#include <vector>

namespace msckf {

/// First ground-truth state at or after time t.
/// @throws std::runtime_error if the ground truth ends before t (or is empty).
const io::EurocState& groundTruthAtOrAfter(const std::vector<io::EurocState>& states, double t);

/// Diagnosis only: starts the filter at a ground-truth state, with a covariance
/// at the ground truth's own accuracy. Separates initialization errors from
/// filter errors.
ImuInitState groundTruthInit(const io::EurocState& truth);

/// Prior biases for an initializer: "gt" both from the truth, "gyro-gt" / "acc-gt" only that one (the other
/// zero, to see each one's effect), "zero" neither.
struct BiasPrior {
  Eigen::Vector3d gyro = Eigen::Vector3d::Zero();
  Eigen::Vector3d acc = Eigen::Vector3d::Zero();
};

/// The prior biases of the given kind at time t; `states` may be empty for "zero".
/// @throws std::invalid_argument for another kind, std::runtime_error without ground truth at or after t.
BiasPrior biasPrior(const std::string& kind, const std::vector<io::EurocState>& states, double t);

/// Errors of an initial state that do not depend on its free yaw and position.
struct InitStateError {
  double tilt_deg = 0.0;       ///< between the estimated and true gravity directions
  double velocity_mps = 0.0;   ///< IMU-frame velocity
  double gyro_bias_rps = 0.0;  ///< rad/s
  double acc_bias_mps2 = 0.0;  ///< m/s^2
};

/// Error of an initial state against the ground truth at the same time.
InitStateError initStateError(const ImuInitState& estimate, const io::EurocState& truth);

}  // namespace msckf
