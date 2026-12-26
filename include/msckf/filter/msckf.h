#pragma once

#include "msckf/camera/camera_model.h"
#include "msckf/filter/feature_update.h"
#include "msckf/filter/filter_state.h"
#include "msckf/filter/zero_velocity.h"

#include <map>
#include <optional>
#include <vector>

namespace msckf::filter {

struct MsckfOptions {
  StateOptions state;
  ImuNoise noise;
  UpdateOptions update;
  ZeroVelocityOptions zero_velocity;
  int max_clones = 11;  // sliding window
};

// One feature observation in an image: track id and raw pixel.
struct FeatureObservation {
  int64_t id = 0;
  Eigen::Vector2d uv = Eigen::Vector2d::Zero();
};

struct FrameResult {
  UpdateStats update;
  bool zero_velocity = false;  ///< the image was handled by the zero-velocity update
  Sophus::SE3d T_GI;           ///< IMU pose at the image time, after the update
  Eigen::Matrix<double, 6, 6> cov_pose = Eigen::Matrix<double, 6, 6>::Zero();  ///< its [dtheta, dp] covariance
  double time_ms = 0.0;
};

// Monocular MSCKF (plan, Stage 3). An image taken standing still only gets the
// zero-velocity update: no clone, and the tracks wait. Any other image:
//  1. propagate to the image time t_cam + t_d and clone the IMU pose;
//  2. append the observations to their tracks;
//  3. update with every track that ended (not seen in this image) and, when
//     the window is over max_clones, with every track seen in the oldest
//     clone; tracks used are discarded;
//  4. marginalize the oldest clone when the window is over max_clones.
class Msckf {
 public:
  // calib_cov: covariance of [dtheta_IC, dp_IC, dt_d] (rows of what is not
  // estimated are ignored).
  Msckf(CameraModelPtr camera, const ImuInitState& init, const Sophus::SO3d& R_IC, const Eigen::Vector3d& p_IC,
        double t_d, const Eigen::Matrix<double, 7, 7>& calib_cov, const MsckfOptions& options);

  // IMU samples in time order; they must cover each image time before the
  // image is added.
  void addImu(const ImuSample& sample);
  FrameResult addImage(double t_cam, const std::vector<FeatureObservation>& observations);

  const FilterState& state() const { return state_; }
  const MsckfOptions& options() const { return options_; }

 private:
  bool holdStill(double t);
  void trimImu();

  CameraModelPtr camera_;
  MsckfOptions options_;
  FilterState state_;
  std::vector<ImuSample> imu_;
  std::map<int64_t, FeatureTrack> tracks_;
  StationarityDetector stationarity_;
};

}  // namespace msckf::filter
