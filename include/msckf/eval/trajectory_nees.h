#pragma once

#include "msckf/eval/nees.h"
#include "msckf/eval/trajectory.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace msckf::eval {

/// A pose with the covariance of its [dtheta, dp] error, as for poseNees.
struct UncertainPose {
  double t = 0.0;
  Sophus::SE3d T_GI;
  Matrix6d cov = Matrix6d::Zero();
};

/// Reads the recording format of OpenVINS's evaluation tools: "t tx ty tz qx qy qz qw" and the upper triangles of the
/// orientation's (body frame) and the position's 3x3 covariance, row by row. Their cross covariance is not in it.
/// @throws std::runtime_error if the file cannot be read or a line has not 20 numbers.
std::vector<UncertainPose> readUncertainPoses(const std::string& path);

/// NEES of one pose, whole and split about gravity.
struct TrajectoryNeesSample {
  PoseNees pose;
  AttitudeNees attitude;
};

/// Pose NEES of a running estimate against a recorded ground truth, whose global frame differs by the free yaw
/// and position. These are fixed once, at the first pose the ground truth covers: later yaw and position errors
/// are drift, which the filter's covariance has to explain.
class TrajectoryNees {
 public:
  explicit TrajectoryNees(Trajectory ground_truth) : ground_truth_(std::move(ground_truth)) {}

  /// NEES of the estimate at time t.
  /// @param cov covariance of [dtheta, dp], as for poseNees.
  /// @return nullopt where the ground truth does not cover t, and at the pose that fixes the frame.
  std::optional<TrajectoryNeesSample> evaluate(double t, const Sophus::SE3d& T_est, const Matrix6d& cov);

 private:
  Trajectory ground_truth_;
  std::optional<Sophus::SE3d> T_est_true_;  // from the ground truth's global frame to the estimate's
};

/// The rotation about global z and the translation that move T_true onto T_est (its position exactly, its
/// attitude up to the tilt error).
Sophus::SE3d yawPositionAlignment(const Sophus::SE3d& T_est, const Sophus::SE3d& T_true);

}  // namespace msckf::eval
