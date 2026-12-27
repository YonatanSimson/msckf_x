#include "msckf/eval/trajectory_nees.h"

#include <cmath>

namespace msckf::eval {

namespace {
constexpr double kMaxGroundTruthGap = 0.05;  // s, as associate()
}  // namespace

Sophus::SE3d yawPositionAlignment(const Sophus::SE3d& T_est, const Sophus::SE3d& T_true) {
  const Eigen::Matrix3d R = (T_est.so3() * T_true.so3().inverse()).matrix();
  const Sophus::SO3d R_yaw = Sophus::SO3d::rotZ(std::atan2(R(1, 0) - R(0, 1), R(0, 0) + R(1, 1)));
  return {R_yaw, T_est.translation() - R_yaw * T_true.translation()};
}

std::optional<TrajectoryNeesSample> TrajectoryNees::evaluate(double t, const Sophus::SE3d& T_est, const Matrix6d& cov) {
  Sophus::SE3d T_true;
  if (!interpolatePose(ground_truth_, t, kMaxGroundTruthGap, T_true)) return std::nullopt;
  if (!T_est_true_) {
    T_est_true_ = yawPositionAlignment(T_est, T_true);
    return std::nullopt;
  }
  const Sophus::SE3d T_true_aligned = *T_est_true_ * T_true;
  return TrajectoryNeesSample{poseNees(T_est, cov, T_true_aligned), attitudeNees(T_est, cov, T_true_aligned)};
}

}  // namespace msckf::eval
