#pragma once

#include "msckf/imu/imu_types.h"

#include <Eigen/Core>

#include <deque>
#include <optional>

namespace msckf::filter {

/// Limits on the motion, averaged over StraightTravelOptions::window.
struct StraightTravelLimits {
  double max_rotation_rate;  ///< rad/s, of the net rotation: a shake averages out
  double max_acceleration;   ///< m/s^2, of the net change in velocity
  double min_speed;          ///< m/s, at the newest image
};

/// Which features to ignore while the device travels straight.
enum class ConeScope {
  kAllFeatures,   ///< the filter does not use them at all
  kNewLandmarks,  ///< they do not join the state, but still update it once
};

/// Straight travel at a constant speed, and the cone around its direction in which features show little parallax.
struct StraightTravelOptions {
  double cone_deg = 0.0;  ///< half angle of the cone, ahead and behind; 0 ignores no feature
  ConeScope scope = ConeScope::kAllFeatures;
  double window = 1.0;  ///< s
  /// Hysteresis: strict limits, held for enter_hold, to enter; loose ones, broken for leave_hold, to leave.
  StraightTravelLimits enter{0.05, 0.35, 0.4};
  StraightTravelLimits leave{0.10, 0.70, 0.2};
  double enter_hold = 0.5;  ///< s
  double leave_hold = 0.3;  ///< s
};

/// Decides from the IMU whether the device travels straight at a constant speed.
class StraightTravelDetector {
 public:
  explicit StraightTravelDetector(const StraightTravelOptions& options);

  /// Adds one propagation from image to image: the state before and after it. The change between them comes from the
  /// IMU alone, without the jumps of the updates.
  void addPropagation(double dt, const NavState& before, const NavState& after);
  /// The device stands still: straight travel ends at once.
  void stop();
  bool isStraight() const { return straight_; }

 private:
  struct Step {
    double dt;
    Eigen::Vector3d rotation, velocity_change;  // global frame
  };

  bool covered() const { return covered_time_ >= options_.window - 1e-6; }
  bool within(const StraightTravelLimits& limits, double speed) const;

  StraightTravelOptions options_;
  std::deque<Step> steps_;
  double covered_time_ = 0.0;   // s, of steps_
  double contrary_time_ = 0.0;  // s, for which the motion has asked for the other answer
  bool straight_ = false;
};

/// Whether a bearing (unit, camera frame) lies in the cone of half angle cone_rad around the direction of travel
/// (unit, camera frame), ahead or behind. With bearings from the camera model this is the cone's exact outline in the
/// image, distortion included.
bool inTravelCone(const Eigen::Vector3d& bearing, const Eigen::Vector3d& travel, double cone_rad);

}  // namespace msckf::filter
