#include "msckf/filter/zero_velocity.h"

#include "msckf/core/constants.h"
#include "msckf/filter/feature_update.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

namespace msckf::filter {

namespace {

using Vector9d = Eigen::Matrix<double, 9, 1>;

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

// Whether the readings since t0 continue those of the window [t_end - window, t_end]: a departure shows here
// before the images have moved by max_disparity_px. Judged by the window's own spread, not by the state.
bool readingsContinue(const std::vector<ImuSample>& imu, double t_start, double t0, double t_end) {
  const std::optional<MeanReading> all = meanReading(imu, t_start, t_end, ImuNoise{});
  const std::optional<MeanReading> newest = meanReading(imu, t0, t_end, ImuNoise{});
  if (!all || !newest) return false;
  const double root_ratio = std::sqrt((t_end - t_start) / (t_end - t0));  // sigma of the shorter mean
  return (newest->acc - all->acc).norm() <= kDepartureSigmas * root_ratio * std::max(all->acc_sigma, kMinAccSigma) &&
         (newest->gyro - all->gyro).norm() <= kDepartureSigmas * root_ratio * std::max(all->gyro_sigma, kMinGyroSigma);
}

}  // namespace

StationarityDetector::StationarityDetector(const ZeroVelocityOptions& options, double pixels_per_radian)
    : options_(options), pixels_per_radian_(pixels_per_radian) {}

void StationarityDetector::addFrame(InitFrame frame) {
  frames_.push_back(std::move(frame));
  // The oldest image kept is the last one at or before the window's start.
  while (frames_.size() > 1 && frames_[1].t <= frames_.back().t - window()) frames_.pop_front();
  images_still_ = imagesStill();
  if (!images_still_) {
    stop_start_.reset();
  } else if (!stop_start_ || !enoughInCommon(commonBearings(*stop_start_, frames_.back()))) {
    stop_start_ = frames_.front();  // a new stop, or its first image has lost its tracks
  } else if (!nothingMovedSince(*stop_start_)) {
    // Slow creep: too little to see within a window. Ask for a whole new window before the next stop.
    images_still_ = false;
    stop_start_.reset();
    frames_.erase(frames_.begin(), frames_.end() - 1);
  }
}

bool StationarityDetector::imagesStill() const {
  if (frames_.front().t > frames_.back().t - window()) return false;
  return std::all_of(frames_.begin(), frames_.end() - 1, [&](const InitFrame& f) { return nothingMovedSince(f); });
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

bool StationarityDetector::enoughInCommon(const BearingPairs& common) const {
  const double needed = options_.min_common_fraction * static_cast<double>(frames_.back().bearings.size());
  return !common.empty() && static_cast<double>(common.size()) >= needed;
}

bool StationarityDetector::nothingMovedSince(const InitFrame& frame) const {
  const BearingPairs common = commonBearings(frame, frames_.back());
  return enoughInCommon(common) && disparityQuantile(common, options_.disparity_quantile) * pixels_per_radian_ <=
                                       options_.max_disparity_px;
}

bool zeroVelocityUpdate(FilterState& s, const std::vector<ImuSample>& imu, double t, const ImuNoise& noise,
                        const ZeroVelocityOptions& options) {
  using namespace imu_err;
  const std::optional<MeanReading> mean = meanReading(imu, s.t, t, noise);
  if (!mean) return false;
  if (s.nav.v_GI.norm() > options.max_speed) return false;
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
