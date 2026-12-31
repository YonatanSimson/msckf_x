#pragma once

#include "msckf/sim/spline.h"

#include <Eigen/Core>

#include <cstdint>
#include <vector>

namespace msckf {

/// A boustrophedon survey of a square: parallel passes, back and forth, with a turn to the next one after each. The
/// cart steers like a bicycle: its rear axle moves where the cart points, and the steering angle, limited in size and
/// rate, sets the curvature. The passes are closer than a U-turn is wide, so each turn swings away from the next pass
/// first, then loops back. Only the start is at rest; speed, steering and heading change smoothly.
struct SurveyPlan {
  double area = 20.0;           ///< m, side of the square
  double overhang = 1.0;        ///< m: how far the IMU may leave it in a turn, which begins inside if it must
  double pass_spacing = 1.0;    ///< m, between neighboring passes, on average
  double spacing_spread = 0.1;  ///< m: each spacing is drawn within this of the average
  double wheelbase = 1.0;       ///< m
  double imu_ahead = 0.5;       ///< m, of the IMU before the rear axle
  double max_steering_deg = 45.0;
  double max_steering_rate_deg = 40.0;      ///< deg/s, at turn_speed
  double pass_speed = 1.0;                  ///< m/s, of the rear axle
  double turn_speed = 0.5;                  ///< m/s
  double braking_length = 2.0;              ///< m of the pass before and after a turn, over which the speed changes
  double start_time = 3.0;                  ///< s, from rest to full speed
  double min_rest = 1.5, max_rest = 4.0;    ///< s at rest before the start, drawn per run
  double push_speed = 0.15, push_hz = 0.6;  ///< a person pushes: speed varies by this much (m/s at pass_speed)
};

/// Where the drive is on its path.
struct SurveyPose {
  Eigen::Vector2d p = Eigen::Vector2d::Zero();  ///< m, of the IMU; the drive starts at 0
  double yaw = 0.0;                             ///< rad
  double speed = 0.0;                           ///< m/s, of the rear axle
  int pass = 0;                                 ///< passes completed, the turn after each included
};

/// The drive at a fixed step, from rest: as many passes as fit in the duration.
std::vector<SurveyPose> driveSurvey(const SurveyPlan& plan, double duration, double step, uint64_t seed);

/// The same drive as a trajectory, with the cart's ground vibration (0.5 degrees at full speed).
SplineTrajectory makeSurvey(double duration, uint64_t seed);

}  // namespace msckf
