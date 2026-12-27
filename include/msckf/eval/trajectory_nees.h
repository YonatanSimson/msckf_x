#pragma once

#include "msckf/eval/nees.h"
#include "msckf/eval/trajectory.h"

#include <optional>
#include <utility>

namespace msckf::eval {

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
