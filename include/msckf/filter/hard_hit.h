#pragma once

#include "msckf/imu/imu_types.h"

#include <Eigen/Core>

#include <limits>

namespace msckf::filter {

/// When a hard hit makes the estimated speed doubtful.
struct HardHitOptions {
  double acc = 60.0;         ///< m/s^2: a reading this strong is a hit. Landings reach 80 to 157 per axis on UZH-FPV
  /// m/s: change of the estimated velocity across the hits that makes it doubtful. 0.5 at least in UZH-FPV's hard
  /// landings, and next to nothing when a vehicle drives on over a bump.
  double speed_jump = 0.3;
  /// s after the last hit that the speed stays doubtful. A drone that bounces may leave its first stop again.
  double memory = 10.0;
};

/// Watches for hits that leave the estimated velocity wrong: a hard landing clips the accelerometer, so the filter
/// misses a part of the braking and believes that the device still moves.
class HardHitDetector {
 public:
  explicit HardHitDetector(const HardHitOptions& options) : options_(options) {}

  /// Takes in the next IMU sample and the velocity estimated before it, m/s.
  void addImu(const ImuSample& sample, const Eigen::Vector3d& velocity);
  /// Takes in the velocity estimated for the image at time t (IMU clock).
  void addImage(double t, const Eigen::Vector3d& velocity);
  /// Whether the speed is doubtful at time t.
  bool speedIsDoubtful(double t) const;

 private:
  HardHitOptions options_;
  double last_hit_ = -std::numeric_limits<double>::infinity();
  Eigen::Vector3d velocity_before_ = Eigen::Vector3d::Zero();  // the first of the hits that belong together
  bool after_hit_ = false;  // the velocity after the hits is not known yet
  double doubtful_until_ = -std::numeric_limits<double>::infinity();
};

}  // namespace msckf::filter
