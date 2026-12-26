#include "msckf/filter/msckf.h"

#include "msckf/filter/propagator.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace msckf::filter {

namespace {

// The image's features with a bearing, as tracks of one observation.
std::vector<FeatureTrack> unprojected(const CameraModel& camera, double t_cam,
                                      const std::vector<FeatureObservation>& observations) {
  std::vector<FeatureTrack> out;
  for (const FeatureObservation& o : observations) {
    Eigen::Vector3d bearing;
    if (camera.unproject(o.uv, bearing)) out.push_back({o.id, {t_cam}, {o.uv}, {bearing}});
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
      stationarity_(options.zero_velocity, pixelsPerRadian(*camera_)) {}

void Msckf::addImu(const ImuSample& sample) { imu_.push_back(sample); }

FrameResult Msckf::addImage(double t_cam, const std::vector<FeatureObservation>& observations) {
  const auto t0 = std::chrono::steady_clock::now();
  const auto elapsedMs = [&] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  FrameResult result;
  const std::vector<FeatureTrack> seen = unprojected(*camera_, t_cam, observations);

  if (options_.zero_velocity.enabled) {
    stationarity_.addFrame(bearings(seen, t_cam + state_.t_d));
    if (holdStill(t_cam + state_.t_d)) {
      result.zero_velocity = true;
      result.T_GI = Sophus::SE3d(state_.nav.R_GI, state_.nav.p_GI);
      result.cov_pose = state_.P.topLeftCorner<6, 6>();
      trimImu();
      result.time_ms = elapsedMs();
      return result;
    }
  }

  // 1. Propagate and clone.
  const Eigen::Vector3d omega = propagate(state_, imu_, t_cam + state_.t_d, options_.noise);
  state_.addClone(t_cam, omega);

  // 2. Extend the tracks.
  for (const FeatureTrack& o : seen) {
    FeatureTrack& tr = tracks_[o.id];
    tr.id = o.id;
    tr.t_cam.push_back(t_cam);
    tr.uv.push_back(o.uv.front());
    tr.bearing.push_back(o.bearing.front());
  }

  // 3. Tracks that ended, and those in the oldest clone if it is about to go.
  const bool full = static_cast<int>(state_.clones().size()) > options_.max_clones;
  const double oldest = state_.clones().front().t_cam;
  std::vector<FeatureTrack> use;
  std::vector<int64_t> done;
  for (auto& [id, tr] : tracks_) {
    const bool ended = tr.t_cam.back() != t_cam;
    const bool in_oldest = full && tr.t_cam.front() == oldest;
    if (ended || (in_oldest && static_cast<int>(tr.t_cam.size()) >= options_.update.min_observations)) {
      use.push_back(std::move(tr));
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
  result.update = featureUpdate(state_, *camera_, use, options_.update);

  const size_t newest = state_.clones().size() - 1;
  result.T_GI = Sophus::SE3d(state_.clones()[newest].R_GI, state_.clones()[newest].p_GI);
  result.cov_pose = state_.P.block<6, 6>(state_.cloneIndex(newest), state_.cloneIndex(newest));

  // 4. Marginalize the oldest clone.
  if (full) state_.marginalizeClone(0);

  trimImu();
  result.time_ms = elapsedMs();
  return result;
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
