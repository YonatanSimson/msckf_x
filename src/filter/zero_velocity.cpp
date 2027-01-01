#include "msckf/filter/zero_velocity.h"

#include "msckf/core/constants.h"
#include "msckf/filter/feature_update.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <optional>
#include <utility>

namespace msckf::filter {

namespace {

using Vector9d = Eigen::Matrix<double, 9, 1>;

constexpr double kMinRestingShare = 0.25;  // of the newest image: in fast travel only a few far points last
constexpr double kDepartureSigmas = 5.0;
constexpr double kMinAccSigma = 2e-3;   // m/s^2, of a window's mean reading
constexpr double kMinGyroSigma = 2e-4;  // rad/s

// IMU readings averaged over an interval, with the sigma of each mean (per axis).
struct MeanReading {
  Eigen::Vector3d gyro, acc;
  double gyro_sigma = 0.0, acc_sigma = 0.0;
};

// Per-axis sigma of the mean of the columns, from their spread around it.
double sigmaOfMean(const Eigen::Matrix3Xd& x) {
  const double n = static_cast<double>(x.cols());
  if (n < 2) return 0.0;
  return std::sqrt((x.colwise() - x.rowwise().mean()).squaredNorm() / (3.0 * (n - 1.0) * n));
}

// The samples in (t0, t1]; nothing when there is none.
std::optional<MeanReading> meanReading(const std::vector<ImuSample>& imu, double t0, double t1, const ImuNoise& noise) {
  const auto later = [](double v, const ImuSample& x) { return v < x.t; };
  const auto first = std::upper_bound(imu.begin(), imu.end(), t0, later);
  const auto last = std::upper_bound(first, imu.end(), t1, later);
  if (first == last) return std::nullopt;
  Eigen::Matrix3Xd gyro(3, last - first), acc(3, last - first);
  for (auto it = first; it != last; ++it) {
    gyro.col(it - first) = it->gyro;
    acc.col(it - first) = it->acc;
  }
  const double root_dt = std::sqrt(t1 - t0);
  return MeanReading{gyro.rowwise().mean(), acc.rowwise().mean(),
                     std::max(noise.gyro_noise / root_dt, sigmaOfMean(gyro)),
                     std::max(noise.acc_noise / root_dt, sigmaOfMean(acc))};
}

struct StillMeasurement {
  Eigen::MatrixXd H;  // rows divided by their sigma: unit measurement noise
  Vector9d r;
};

// Residuals of [R_GI^T v = 0; gyro = b_g; acc = -R_GI^T g + b_a], whitened by their sigmas.
// The velocity is measured in the IMU frame: v = 0 in the global frame would observe yaw whenever the
// linearization point moves (H N = z x v there, 0 here).
StillMeasurement linearizeStill(const FilterState& s, const MeanReading& mean, double velocity_sigma) {
  using namespace imu_err;
  const NavState& lin = s.options().fej ? s.nav_fej : s.nav;
  const Sophus::SO3d R_IG = lin.R_GI.inverse();
  StillMeasurement m{Eigen::MatrixXd::Zero(9, s.dim()), Vector9d::Zero()};
  m.H.block<3, 3>(0, kTheta) = Sophus::SO3d::hat(R_IG * lin.v_GI);
  m.H.block<3, 3>(0, kV) = R_IG.matrix();
  m.H.block<3, 3>(3, kBg).setIdentity();
  m.H.block<3, 3>(6, kTheta) = Sophus::SO3d::hat(R_IG * -kGravity);
  m.H.block<3, 3>(6, kBa).setIdentity();
  m.r << -(s.nav.R_GI.inverse() * s.nav.v_GI), mean.gyro - s.gyro_bias, mean.acc - s.acc_bias + s.nav.R_GI.inverse() * kGravity;
  Vector9d weight;
  weight << Eigen::Vector3d::Constant(1.0 / velocity_sigma), Eigen::Vector3d::Constant(1.0 / mean.gyro_sigma),
      Eigen::Vector3d::Constant(1.0 / mean.acc_sigma);
  m.H = (weight.asDiagonal() * m.H).eval();
  m.r = weight.cwiseProduct(m.r);
  return m;
}

// Per-axis spread of the mean readings over the intervals of length dt before t0, back to t_start. Vibration swells and
// fades over many samples, so these means vary by more than independent samples would let them.
struct MeanSpread {
  double gyro = 0.0, acc = 0.0;
};

MeanSpread spreadOfMeans(const std::vector<ImuSample>& imu, double t_start, double t0, double dt) {
  std::vector<MeanReading> means;
  for (double t = t0; t - dt >= t_start - 1e-6; t -= dt) {
    if (const auto mean = meanReading(imu, t - dt, t, ImuNoise{})) means.push_back(*mean);
  }
  if (means.size() < 2) return {};
  const double n = static_cast<double>(means.size());
  Eigen::Vector3d gyro = Eigen::Vector3d::Zero(), acc = Eigen::Vector3d::Zero();
  for (const MeanReading& m : means) {
    gyro += m.gyro / n;
    acc += m.acc / n;
  }
  MeanSpread squares;
  for (const MeanReading& m : means) {
    squares.gyro += (m.gyro - gyro).squaredNorm();
    squares.acc += (m.acc - acc).squaredNorm();
  }
  return {std::sqrt(squares.gyro / (3.0 * (n - 1.0))), std::sqrt(squares.acc / (3.0 * (n - 1.0)))};
}

// Whether the readings since t0 continue those of the window [t_end - window, t_end]: a departure shows here
// before the images have moved far enough. Judged by the window's own spread, not by the state.
bool readingsContinue(const std::vector<ImuSample>& imu, double t_start, double t0, double t_end) {
  const std::optional<MeanReading> all = meanReading(imu, t_start, t_end, ImuNoise{});
  const std::optional<MeanReading> newest = meanReading(imu, t0, t_end, ImuNoise{});
  if (!all || !newest) return false;
  const double root_ratio = std::sqrt((t_end - t_start) / (t_end - t0));  // sigma of the shorter mean
  // Of the window's first half only: a gentle departure would otherwise widen the limit that should catch it.
  const MeanSpread earlier = spreadOfMeans(imu, t_start, 0.5 * (t_start + t_end), t_end - t0);
  const double acc_sigma = std::max(root_ratio * std::max(all->acc_sigma, kMinAccSigma), earlier.acc);
  const double gyro_sigma = std::max(root_ratio * std::max(all->gyro_sigma, kMinGyroSigma), earlier.gyro);
  return (newest->acc - all->acc).norm() <= kDepartureSigmas * acc_sigma &&
         (newest->gyro - all->gyro).norm() <= kDepartureSigmas * gyro_sigma;
}

// Mean bearing of every feature seen in all the images of [t0, t1], at time t0.
InitFrame meanFrame(const std::deque<InitFrame>& frames, double t0, double t1) {
  std::map<int64_t, std::pair<Eigen::Vector3d, int>> sums;
  int images = 0;
  for (const InitFrame& f : frames) {
    if (f.t < t0 || f.t > t1) continue;
    ++images;
    for (const auto& [id, bearing] : f.bearings) {
      auto& [sum, count] = sums.try_emplace(id, Eigen::Vector3d::Zero(), 0).first->second;
      sum += bearing;
      ++count;
    }
  }
  InitFrame mean;
  mean.t = t0;
  for (const auto& [id, s] : sums) {
    if (s.second == images) mean.bearings.emplace_back(id, s.first.normalized());
  }
  return mean;
}

}  // namespace

StationarityDetector::StationarityDetector(const ZeroVelocityOptions& options, double pixels_per_radian)
    : options_(options), pixels_per_radian_(pixels_per_radian) {}

void StationarityDetector::addFrame(InitFrame frame) {
  frames_.push_back(std::move(frame));
  // The oldest image kept is the last one at or before the window's start.
  while (frames_.size() > 1 && frames_[1].t <= frames_.back().t - window()) frames_.pop_front();
  if (!imagesStill()) return endStop();
  if (!stop_start_ || !enoughInCommon(commonBearings(*stop_start_, frames_.back()))) anchorStop();
  if (!within(*stop_start_, options_.max_shake_px / 2.0)) return endStop();

  const double drift = driftPx();
  drift_px_ = carried_drift_px_ + drift;
  const bool was_still = images_still_;
  images_still_ = drift >= 0.0 && drift_px_ <= (was_still ? options_.release_drift_px : options_.max_drift_px);
  if (images_still_) return;
  // A creep. After a stop, ask for a whole new window before the next one.
  if (was_still) frames_.erase(frames_.begin(), frames_.end() - 1);
  endStop();
}

// Measures the drift from the window's first half on. A stop that goes on, its first features lost, keeps the
// drift it had: otherwise a creep that keeps losing features would never add up.
void StationarityDetector::anchorStop() {
  carried_drift_px_ = drift_px_;
  stop_start_ = meanFrame(frames_, frames_.front().t, frames_.front().t + window() / 2.0);
}

void StationarityDetector::endStop() {
  images_still_ = false;
  stop_start_.reset();
  carried_drift_px_ = drift_px_ = 0.0;
}

bool StationarityDetector::imagesStill() const {
  if (frames_.front().t > frames_.back().t - window()) return false;
  return std::all_of(frames_.begin(), frames_.end() - 1,
                     [&](const InitFrame& f) { return within(f, options_.max_shake_px); });
}

// Displacement between the mean bearings of the stop's first half window and of the newest one, extended to the
// whole time since the stop began: what a steady creep has moved by. Negative without common features.
double StationarityDetector::driftPx() const {
  const double half = window() / 2.0, elapsed = frames_.back().t - stop_start_->t;
  const InitFrame newest = meanFrame(frames_, frames_.back().t - half, frames_.back().t);
  const BearingPairs common = commonBearings(*stop_start_, newest);
  return disparityQuantile(common, options_.disparity_quantile) * pixels_per_radian_ * elapsed / (elapsed - half);
}

bool StationarityDetector::isStationary(const std::vector<ImuSample>& imu, const Eigen::Vector3d& acc_bias) const {
  if (!images_still_) return false;
  StaticInitConfig config;
  config.window = options_.window;
  config.max_acc_std = options_.max_acc_std;
  config.acc_bias_prior = acc_bias;
  const double t_end = frames_.back().t;
  return checkStationary(imu, t_end, config).stationary &&
         readingsContinue(imu, t_end - window(), frames_[frames_.size() - 2].t, t_end);
}

bool StationarityDetector::imagesRest() const {
  if (frames_.empty() || frames_.back().t - frames_.front().t < window() / 2.0) return false;
  const BearingPairs common = commonBearings(frames_.front(), frames_.back());
  const double share = static_cast<double>(common.size()) / static_cast<double>(frames_.back().bearings.size());
  return !common.empty() && share >= kMinRestingShare &&
         disparityQuantile(common, options_.disparity_quantile) * pixels_per_radian_ <= options_.max_shake_px;
}

bool StationarityDetector::enoughInCommon(const BearingPairs& common) const {
  const double needed = options_.min_common_fraction * static_cast<double>(frames_.back().bearings.size());
  return !common.empty() && static_cast<double>(common.size()) >= needed;
}

bool StationarityDetector::within(const InitFrame& frame, double limit_px) const {
  const BearingPairs common = commonBearings(frame, frames_.back());
  return enoughInCommon(common) &&
         disparityQuantile(common, options_.disparity_quantile) * pixels_per_radian_ <= limit_px;
}

bool zeroVelocityUpdate(FilterState& s, const std::vector<ImuSample>& imu, double t, const ImuNoise& noise,
                        const ZeroVelocityOptions& options) {
  using namespace imu_err;
  const std::optional<MeanReading> mean = meanReading(imu, s.t, t, noise);
  if (!mean) return false;
  const double dt = t - s.t;
  const StillMeasurement m = linearizeStill(s, *mean, options.velocity_sigma);

  // The residual motion of each interval is new: sigma_v stays near velocity_sigma instead of averaging down.
  s.P.diagonal().segment<3>(kV).array() += options.velocity_sigma * options.velocity_sigma;
  s.P.diagonal().segment<3>(kP).array() += std::pow(options.velocity_sigma * dt, 2);
  s.P.diagonal().segment<3>(kBg).array() += noise.gyro_bias_walk * noise.gyro_bias_walk * dt;
  s.P.diagonal().segment<3>(kBa).array() += noise.acc_bias_walk * noise.acc_bias_walk * dt;
  s.t = t;
  s.Phi_last.setIdentity();
  kalmanUpdate(s, m.H, m.r, 1.0);
  return true;
}

}  // namespace msckf::filter
