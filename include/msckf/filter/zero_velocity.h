#pragma once

#include "msckf/filter/filter_state.h"
#include "msckf/init/dynamic_init.h"
#include "msckf/init/static_init.h"

#include <deque>
#include <optional>
#include <vector>

namespace msckf::filter {

/// Zero-velocity update (plan, Stage 3 "Zero-velocity update").
struct ZeroVelocityOptions {
  bool enabled = true;
  double window = 1.0;            ///< s, over which nothing may move
  /// Between the newest image and every one of the window. Loose: a drone idling on a table sees the wood 0.4 m
  /// away move by up to 3 px for less than 1 mm.
  /// The newest image may be half of it away from the stop's mean.
  double max_shake_px = 3.0;
  /// Motion that does not average out, over the time since the stop began: at most this to enter a stop, and
  /// release_drift_px to stay in it (hysteresis). A shake averages out, a creep does not.
  double max_drift_px = 0.7;
  double release_drift_px = 2.0;
  double disparity_quantile = DynamicInitConfig{}.still_disparity_quantile;
  /// Share of the newest image's features that every image of the window must have: a few tracks stuck on the
  /// lens or on a repeating pattern are no evidence of a stop.
  double min_common_fraction = DynamicInitConfig{}.still_min_common_fraction;
  /// m/s^2. Loose, unlike the static initialization's 0.1: a drone's idling motors reach 1.4 on EuRoC while
  /// the images stand still.
  double max_acc_std = DynamicInitConfig{}.still_max_acc_std;
  double velocity_sigma = 0.01;     ///< m/s, per axis: residual motion while the test calls it still
  /// m/s: a faster state refuses a stop, unless a hit came shortly before. In steady travel past a far scene the IMU
  /// and the images look the same as at rest. A hard hit clips the accelerometer, and then the speed is what is wrong.
  double max_speed = 0.5;
  double hit_acc = 60.0;     ///< m/s^2: a reading this strong is a hit. Landings reach 80 to 157 per axis on UZH-FPV
  double hit_memory = 10.0;  ///< s that a hit excuses a fast state
};

/// Decides whether the device stands still, from the images and IMU samples of the last window.
class StationarityDetector {
 public:
  /// @param pixels_per_radian the camera's focal length, to express bearing angles as disparity.
  StationarityDetector(const ZeroVelocityOptions& options, double pixels_per_radian);

  /// Adds the newest image (IMU clock) and forgets those older than the window needs.
  void addFrame(InitFrame frame);
  /// Whether the device stood still over the window that ends at the newest image.
  /// False while the images do not cover the window, and as soon as the newest
  /// readings depart from the window's.
  bool isStationary(const std::vector<ImuSample>& imu, const Eigen::Vector3d& acc_bias) const;
  /// Whether the features stayed within max_shake_px from the oldest image kept to the newest, at least half a window
  /// later, and enough of them are in both. Weaker than isStationary: it rules out travel, but for a far scene.
  bool imagesRest() const;
  /// Window length, s: how far back isStationary needs IMU samples.
  double window() const { return options_.window; }

 private:
  bool imagesStill() const;
  bool enoughInCommon(const BearingPairs& common) const;
  bool within(const InitFrame& frame, double limit_px) const;
  void anchorStop();
  void endStop();
  double driftPx() const;

  ZeroVelocityOptions options_;
  double pixels_per_radian_;
  std::deque<InitFrame> frames_;
  std::optional<InitFrame> stop_start_;  // mean bearings over the stop's first half window, at its first image's time
  double carried_drift_px_ = 0.0;  // of the current stop, before stop_start_ was last replaced
  double drift_px_ = 0.0;          // of the current stop, in all
  bool images_still_ = false;
};

/// Moves the state to time t as standing still: the pose is held, the biases
/// walk, and R_GI^T v = 0, the mean gyro reading (= b_g) and the mean specific force
/// (= -R_GI^T g + b_a) are measurements. The IMU is not also integrated, so it
/// is not counted twice; their noise is the spread measured in the interval when
/// vibration makes it larger than the sensor's. No clone is added, which keeps the window's baseline
/// from before the stop. With FEJ the linearization point (nav_fej) stays the
/// one from before the stop, so the transition is the identity.
/// The state's speed is not checked here: after a hard landing it can be off by more than 1 m/s, and only this update
/// corrects it.
/// @return false, with the state unchanged, if there is no IMU sample in (s.t, t].
bool zeroVelocityUpdate(FilterState& s, const std::vector<ImuSample>& imu, double t, const ImuNoise& noise,
                        const ZeroVelocityOptions& options);

}  // namespace msckf::filter
