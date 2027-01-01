#pragma once

#include "msckf/sim/spline.h"

#include <Eigen/Core>

#include <cstdint>

namespace msckf {

/// An FPV drone's flight: at rest on the ground, a level take-off, laps of a figure-8 whose size and height vary a
/// little as a pilot flies them, then a stop over the start, a controlled landing close to it, and rest.
struct DroneFlight {
  int laps = 20;
  double lap_time = 10.0;                       ///< s, at full speed
  double half_length = 8.0, half_width = 4.0;   ///< m, of the figure-8: 7 m/s in the middle
  double size_spread = 0.06;                    ///< share by which a pilot's laps differ in size
  double height = 2.0, height_spread = 0.4;     ///< m above the ground; the height varies by this much at most
  double ground_height = 0.15;                  ///< m, of the IMU while the drone stands
  double landing_spread = 0.15;                 ///< m per axis (sigma) between the landing and the take-off
  double rest = 5.0;                            ///< s before the take-off
  double climb = 4.0, descent = 5.0;            ///< s
  double run_up = 4.0;                          ///< s, from hovering to full speed, and back
  double drag = 0.35;                           ///< m/s^2 per m/s: how far it leans forward to keep its speed
};

/// Position and heading of the flight at any time; at rest after the landing.
class DronePath {
 public:
  /// The seed draws the pilot's variations and where the drone lands.
  DronePath(const DroneFlight& flight, uint64_t seed);

  /// Position of the IMU in the global frame at time t, s.
  Eigen::Vector3d position(double t) const;
  /// Yaw along the path, also while the drone hovers over its start (rad).
  double heading(double t) const;
  /// When the drone touches the ground again (s).
  double landingTime() const;

 private:
  double lapPhase(double t) const;
  Eigen::Vector2d onFigure(double phase) const;

  DroneFlight flight_;
  double wave_phase_[4];
  Eigen::Vector2d landing_;
};

/// The IMU's motion: the drone leans so that its thrust gives the acceleration and overcomes gravity and drag, and
/// points along its path. It shakes a little in flight and stands exactly still on the ground. Covers [0, duration].
SplineTrajectory makeDroneFlight(double duration, uint64_t seed);

}  // namespace msckf
