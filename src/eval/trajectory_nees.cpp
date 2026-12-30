#include "msckf/eval/trajectory_nees.h"

#include <array>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace msckf::eval {

namespace {
constexpr double kMaxGroundTruthGap = 0.05;  // s, as associate()

Eigen::Matrix3d symmetric(const double* upper) {
  Eigen::Matrix3d m;
  m << upper[0], upper[1], upper[2], upper[1], upper[3], upper[4], upper[2], upper[4], upper[5];
  return m;
}
}  // namespace

std::vector<UncertainPose> readUncertainPoses(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::vector<UncertainPose> out;
  for (std::string line; std::getline(in, line);) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream row(line);
    std::array<double, 20> v;
    for (double& x : v) row >> x;
    if (!row || !(row >> std::ws).eof()) throw std::runtime_error("no pose with covariance in " + path + ": " + line);
    UncertainPose p{v[0], {Eigen::Quaterniond(v[7], v[4], v[5], v[6]).normalized(), {v[1], v[2], v[3]}}};
    p.cov.topLeftCorner<3, 3>() = symmetric(&v[8]);
    p.cov.bottomRightCorner<3, 3>() = symmetric(&v[14]);
    out.push_back(p);
  }
  return out;
}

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
