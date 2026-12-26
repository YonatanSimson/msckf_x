#include "msckf/init/ground_truth_init.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace msckf {

namespace {

// Accuracy of EuRoC's batch ground truth, one sigma. Position is the gauge.
constexpr double kAttitudeSigma = 0.2 * M_PI / 180.0;  // rad
constexpr double kPositionSigma = 1e-3;                // m
constexpr double kVelocitySigma = 0.02;                // m/s
constexpr double kGyroBiasSigma = 1e-3;                // rad/s
constexpr double kAccBiasSigma = 0.02;                 // m/s^2

}  // namespace

const io::EurocState& groundTruthAtOrAfter(const std::vector<io::EurocState>& states, double t) {
  const auto it = std::lower_bound(states.begin(), states.end(), t,
                                   [](const io::EurocState& s, double v) { return s.t < v; });
  if (it == states.end()) throw std::runtime_error("no ground-truth state at or after t = " + std::to_string(t));
  return *it;
}

ImuInitState groundTruthInit(const io::EurocState& truth) {
  ImuInitState init;
  init.t = truth.t;
  init.nav = {truth.R_GI, truth.p, truth.v};
  init.gyro_bias = truth.bg;
  init.acc_bias = truth.ba;
  Eigen::Matrix<double, imu_err::kDim, 1> sigma;
  sigma.segment<3>(imu_err::kTheta).setConstant(kAttitudeSigma);
  sigma.segment<3>(imu_err::kP).setConstant(kPositionSigma);
  sigma.segment<3>(imu_err::kV).setConstant(kVelocitySigma);
  sigma.segment<3>(imu_err::kBg).setConstant(kGyroBiasSigma);
  sigma.segment<3>(imu_err::kBa).setConstant(kAccBiasSigma);
  init.P = sigma.cwiseAbs2().asDiagonal();
  return init;
}

BiasPrior biasPrior(const std::string& kind, const std::vector<io::EurocState>& states, double t) {
  if (kind == "zero") return {};
  const bool gyro = kind == "gt" || kind == "gyro-gt", acc = kind == "gt" || kind == "acc-gt";
  if (!gyro && !acc) throw std::invalid_argument("unknown bias prior: " + kind);
  const io::EurocState& truth = groundTruthAtOrAfter(states, t);
  BiasPrior prior;
  if (gyro) prior.gyro = truth.bg;
  if (acc) prior.acc = truth.ba;
  return prior;
}

InitStateError initStateError(const ImuInitState& estimate, const io::EurocState& truth) {
  const Eigen::Vector3d up_estimate = estimate.nav.R_GI.inverse() * Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d up_truth = truth.R_GI.inverse() * Eigen::Vector3d::UnitZ();
  InitStateError error;
  error.tilt_deg = std::atan2(up_estimate.cross(up_truth).norm(), up_estimate.dot(up_truth)) * 180.0 / M_PI;
  error.velocity_mps = (estimate.nav.R_GI.inverse() * estimate.nav.v_GI - truth.R_GI.inverse() * truth.v).norm();
  error.gyro_bias_rps = (estimate.gyro_bias - truth.bg).norm();
  error.acc_bias_mps2 = (estimate.acc_bias - truth.ba).norm();
  return error;
}

}  // namespace msckf
