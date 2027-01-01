#pragma once

#include "msckf/camera/camera_model.h"
#include "msckf/filter/feature_update.h"
#include "msckf/filter/filter_state.h"
#include "msckf/filter/landmark_update.h"
#include "msckf/filter/straight_travel.h"
#include "msckf/filter/zero_velocity.h"

#include <Eigen/Geometry>

#include <limits>
#include <map>
#include <optional>
#include <set>
#include <vector>

namespace msckf::filter {

struct MsckfOptions {
  StateOptions state;
  ImuNoise noise;
  UpdateOptions update;
  LandmarkOptions landmarks;
  ZeroVelocityOptions zero_velocity;
  StraightTravelOptions straight_travel;
  int max_clones = 11;  // sliding window
  /// FEJ and new landmarks wait until the velocity was known this well (m/s, IMU frame) for a whole window. A filter
  /// that ran on the IMU alone corrects a large error at once; first estimates from before that would stay wrong.
  double settled_velocity_sigma = std::numeric_limits<double>::infinity();
  /// They also wait until the positions since the start or the last stop once spanned this much (m, the diagonal of
  /// their bounding box). At rest the velocity is known well, but the depths, the scale and the accelerometer bias are
  /// not. Moving to and fro counts, turning in place does not.
  double settled_travel_m = 0.0;
  /// Longest wait for that motion, s, over the images without the zero-velocity update. Rest that it handles does not
  /// count: it teaches the filter nothing about depth. Slow creep and rest it misses do count.
  double settled_max_wait = 10.0;
};

// One feature observation in an image: track id and raw pixel.
struct FeatureObservation {
  int64_t id = 0;
  Eigen::Vector2d uv = Eigen::Vector2d::Zero();
};

struct FrameResult {
  UpdateStats update;
  LandmarkStats landmarks;
  bool zero_velocity = false;  ///< the image was handled by the zero-velocity update
  Sophus::SE3d T_GI;           ///< IMU pose at the image time, after the update
  Eigen::Matrix<double, 6, 6> cov_pose = Eigen::Matrix<double, 6, 6>::Zero();  ///< its [dtheta, dp] covariance
  double velocity_sigma = 0.0;  ///< before the update (FilterState::bodyVelocitySigma)
  bool straight_travel = false;  ///< travels straight at a constant speed (StraightTravelDetector)
  bool settled = true;          ///< velocity known and moved enough for FEJ and new landmarks
  double time_ms = 0.0;
};

// Monocular MSCKF (plan, Stage 3). An image taken standing still only gets the
// zero-velocity update: no clone, and the tracks wait. Any other image:
//  1. propagate to the image time t_cam + t_d and clone the IMU pose;
//  2. drop the landmarks not seen, and append the observations of every other
//     feature to its track;
//  3. update with every track that ended (not seen in this image) and, when
//     the window is over max_clones, with every track seen in the oldest
//     clone; tracks used are discarded;
//  4. update with the landmarks seen, and make landmarks of the tracks of 3
//     that span the whole window, as far as there is room;
//  5. marginalize the oldest clone when the window is over max_clones.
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
  // The tracks an image uses up.
  struct SpentTracks {
    std::vector<FeatureTrack> ended;    // for the feature update
    std::vector<FeatureTrack> spanning;  // seen in every clone of the full window: landmark candidates
  };

  bool windowIsFull() const;
  void updateSettled(double t_cam, double velocity_sigma);
  void updateTravel(double t_cam);
  void addMovingImage(double t_cam, const std::vector<FeatureTrack>& seen, FrameResult* result);
  bool holdStill(double t);
  Eigen::Vector3d propagateTo(double t);
  bool inIgnoredCone(const FeatureTrack& track) const;
  std::vector<FeatureTrack> usableObservations(const std::vector<FeatureTrack>& seen) const;
  std::vector<FeatureTrack> takeLandmarkObservations(const std::vector<FeatureTrack>& seen, LandmarkStats* stats);
  void extendTracks(const std::vector<FeatureTrack>& seen);
  std::set<int64_t> joiningTracks(double t_cam, int room) const;
  SpentTracks takeSpentTracks();
  void updateLandmarks(const std::vector<FeatureTrack>& observations, const std::vector<FeatureTrack>& candidates,
                       FrameResult* result);
  void trimImu();

  CameraModelPtr camera_;
  MsckfOptions options_;
  FilterState state_;
  std::vector<ImuSample> imu_;
  std::map<int64_t, FeatureTrack> tracks_;
  StationarityDetector stationarity_;
  StraightTravelDetector straight_travel_;
  int settled_images_ = 0;  // in a row, up to now
  bool settled_;
  Eigen::AlignedBox3d travelled_;  // IMU positions since the start or the last stop
  bool has_travelled_;             // they spanned settled_travel_m once, or the wait was over
  double moving_time_ = 0.0;       // s, from image to image without the zero-velocity update
  double last_image_time_;         // camera clock
  double last_hit_time_ = -std::numeric_limits<double>::infinity();  // IMU clock; ZeroVelocityOptions::hit_acc
};

}  // namespace msckf::filter
