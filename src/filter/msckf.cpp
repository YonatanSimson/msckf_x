#include "msckf/filter/msckf.h"

#include "msckf/filter/propagator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <set>
#include <utility>

namespace msckf::filter {

namespace {

// The image's features with a bearing, as tracks of one observation.
std::vector<FeatureTrack> unprojected(const CameraModel& camera, const Eigen::Vector2d& center_offset, double t_cam,
                                      const std::vector<FeatureObservation>& observations) {
  std::vector<FeatureTrack> out;
  for (const FeatureObservation& o : observations) {
    Eigen::Vector3d bearing;
    if (camera.unproject(o.uv - center_offset, bearing)) out.push_back({o.id, {t_cam}, {o.uv}, {bearing}});
  }
  return out;
}

InitFrame bearings(const std::vector<FeatureTrack>& seen, double t_imu) {
  InitFrame frame;
  frame.t = t_imu;
  for (const FeatureTrack& o : seen) frame.bearings.emplace_back(o.id, o.bearing.front());
  return frame;
}

}  // namespace

Msckf::Msckf(CameraModelPtr camera, const ImuInitState& init, const Sophus::SO3d& R_IC, const Eigen::Vector3d& p_IC,
             double t_d, const Eigen::Matrix<double, 7, 7>& calib_cov, const MsckfOptions& options)
    : camera_(std::move(camera)), options_(options), state_(init, R_IC, p_IC, t_d, options.state, calib_cov),
      stationarity_(options.zero_velocity, pixelsPerRadian(*camera_)),
      settled_(std::isinf(options.settled_velocity_sigma) && options.settled_travel_m <= 0.0),
      travelled_(init.nav.p_GI), has_travelled_(options.settled_travel_m <= 0.0), last_image_time_(init.t - t_d) {}

void Msckf::addImu(const ImuSample& sample) { imu_.push_back(sample); }

FrameResult Msckf::addImage(double t_cam, const std::vector<FeatureObservation>& observations) {
  const auto t0 = std::chrono::steady_clock::now();
  FrameResult result;
  const std::vector<FeatureTrack> seen = unprojected(*camera_, state_.image_center_offset, t_cam, observations);
  if (options_.zero_velocity.enabled) stationarity_.addFrame(bearings(seen, t_cam + state_.t_d));
  if (options_.zero_velocity.enabled && holdStill(t_cam + state_.t_d)) {
    result.zero_velocity = true;
    travelled_ = Eigen::AlignedBox3d(state_.nav.p_GI);
    result.velocity_sigma = state_.bodyVelocitySigma();
    result.T_GI = Sophus::SE3d(state_.nav.R_GI, state_.nav.p_GI);
    result.cov_pose = state_.P.topLeftCorner<6, 6>();
  } else {
    addMovingImage(t_cam, seen, &result);
  }
  last_image_time_ = t_cam;
  if (!settled_) state_.resetFirstEstimates();
  result.settled = settled_;
  result.landmarks.in_state = static_cast<int>(state_.landmarks().size());
  trimImu();
  result.time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return result;
}

void Msckf::addMovingImage(double t_cam, const std::vector<FeatureTrack>& seen, FrameResult* result) {
  // 1. Propagate and clone.
  const Eigen::Vector3d omega = propagate(state_, imu_, t_cam + state_.t_d, options_.noise);
  state_.addClone(t_cam, omega);
  result->velocity_sigma = state_.bodyVelocitySigma();
  updateSettled(t_cam, result->velocity_sigma);

  // 2. Landmarks and tracks.
  const std::vector<FeatureTrack> of_landmarks = takeLandmarkObservations(seen, &result->landmarks);

  // 3, 4. Updates.
  const SpentTracks spent = takeSpentTracks();
  result->update = featureUpdate(state_, *camera_, spent.ended, options_.update);
  updateLandmarks(of_landmarks, spent.spanning, result);

  const size_t newest = state_.clones().size() - 1;
  result->T_GI = Sophus::SE3d(state_.clones()[newest].R_GI, state_.clones()[newest].p_GI);
  result->cov_pose = state_.P.block<6, 6>(state_.cloneIndex(newest), state_.cloneIndex(newest));

  // 5. Marginalize the oldest clone.
  if (windowIsFull()) state_.marginalizeClone(0);
}

// Settled when this image and a window of images before it had a velocity uncertainty below the limit, and the device
// has moved.
void Msckf::updateSettled(double t_cam, double velocity_sigma) {
  settled_images_ = velocity_sigma <= options_.settled_velocity_sigma ? settled_images_ + 1 : 0;
  updateTravel(t_cam);
  const bool velocity_known = std::isinf(options_.settled_velocity_sigma) || settled_images_ > options_.max_clones;
  settled_ = velocity_known && has_travelled_;
}

// Later stops do not count: the scale and the biases stay known.
void Msckf::updateTravel(double t_cam) {
  moving_time_ += t_cam - last_image_time_;
  travelled_.extend(state_.nav.p_GI);
  const bool far_enough = travelled_.diagonal().norm() >= options_.settled_travel_m;
  has_travelled_ = has_travelled_ || far_enough || moving_time_ >= options_.settled_max_wait;
}

bool Msckf::windowIsFull() const { return static_cast<int>(state_.clones().size()) > options_.max_clones; }

// Extends the tracks with the features that are no landmarks and returns the landmarks' observations.
std::vector<FeatureTrack> Msckf::takeLandmarkObservations(const std::vector<FeatureTrack>& seen,
                                                          LandmarkStats* stats) {
  std::vector<int64_t> seen_ids;
  for (const FeatureTrack& o : seen) seen_ids.push_back(o.id);
  std::sort(seen_ids.begin(), seen_ids.end());
  removeLostLandmarks(state_, seen_ids, stats);
  std::set<int64_t> landmark_ids;
  for (const Landmark& l : state_.landmarks()) landmark_ids.insert(l.id);
  std::vector<FeatureTrack> of_landmarks, others;
  for (const FeatureTrack& o : seen) (landmark_ids.count(o.id) > 0 ? of_landmarks : others).push_back(o);
  extendTracks(others);
  return of_landmarks;
}

void Msckf::extendTracks(const std::vector<FeatureTrack>& seen) {
  for (const FeatureTrack& o : seen) {
    FeatureTrack& tr = tracks_[o.id];
    tr.id = o.id;
    tr.t_cam.push_back(o.t_cam.front());
    tr.uv.push_back(o.uv.front());
    tr.bearing.push_back(o.bearing.front());
  }
}

// Removes the tracks that ended, and those in the oldest clone if it is about to go.
Msckf::SpentTracks Msckf::takeSpentTracks() {
  const bool full = windowIsFull();
  const double t_cam = state_.clones().back().t_cam;
  const double oldest = state_.clones().front().t_cam;
  const int room_in_state = options_.landmarks.max_landmarks - static_cast<int>(state_.landmarks().size());
  int room = settled_ ? room_in_state : 0;
  SpentTracks spent;
  std::vector<int64_t> done;
  for (auto& [id, tr] : tracks_) {
    const bool ended = tr.t_cam.back() != t_cam;
    const bool in_oldest = full && tr.t_cam.front() == oldest;
    if (ended || (in_oldest && static_cast<int>(tr.t_cam.size()) >= options_.update.min_observations)) {
      const bool spans = !ended && tr.t_cam.size() == state_.clones().size();
      (spans && room-- > 0 ? spent.spanning : spent.ended).push_back(std::move(tr));
      done.push_back(id);
    } else if (in_oldest) {
      // Too short to use: forget its observation in the clone that goes.
      tr.t_cam.erase(tr.t_cam.begin());
      tr.uv.erase(tr.uv.begin());
      tr.bearing.erase(tr.bearing.begin());
      if (tr.t_cam.empty()) done.push_back(id);
    }
  }
  for (int64_t id : done) tracks_.erase(id);
  return spent;
}

void Msckf::updateLandmarks(const std::vector<FeatureTrack>& observations, const std::vector<FeatureTrack>& candidates,
                            FrameResult* result) {
  addTrackingDrift(state_, options_.landmarks.drift_px / pixelsPerRadian(*camera_));
  landmarkUpdate(state_, *camera_, observations, options_.update, &result->landmarks);
  removeBadLandmarks(state_, options_.landmarks, &result->landmarks);
  for (const FeatureTrack& track : candidates) {
    result->update += addLandmarkFromTrack(state_, *camera_, track, options_.update, &result->landmarks);
  }
  removeBadLandmarks(state_, options_.landmarks, &result->landmarks);
}

// The zero-velocity update to time t, if the device stands still; false when it does not.
bool Msckf::holdStill(double t) {
  return t > state_.t && stationarity_.isStationary(imu_, state_.acc_bias) &&
         zeroVelocityUpdate(state_, imu_, t, options_.noise, options_.zero_velocity);
}

// Keeps the IMU samples still needed: from the one before the state time, or before the stillness window.
void Msckf::trimImu() {
  const double needed = state_.t - (options_.zero_velocity.enabled ? stationarity_.window() : 0.0);
  const auto later = [](double v, const ImuSample& x) { return v < x.t; };
  const auto keep = std::upper_bound(imu_.begin(), imu_.end(), needed, later);
  if (keep - imu_.begin() > 1) imu_.erase(imu_.begin(), keep - 1);
}

}  // namespace msckf::filter
