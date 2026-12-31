#include "msckf/filter/sim_start.h"

#include "msckf/init/dynamic_init.h"
#include "msckf/init/static_init.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

namespace msckf::filter {

namespace {

constexpr double kRetryStep = 0.5;       // s between attempts, as msckf_run
constexpr double kLongestSearch = 60.0;  // s
// Of the pixel noise: two still images differ by this, the noise being new in each.
constexpr double kStillNoise = 3.0;
constexpr double kGyroBiasClaim = 0.1;   // rad/s, msckf_run's for an unknown bias

constexpr double kGaugeSigma = 1e-3;     // rad and m, as StaticInitConfig

double yawOf(const Sophus::SO3d& R) { return std::atan2(R.matrix()(1, 0), R.matrix()(0, 0)); }

// The change of yawOf by a small rotation in the global frame, per radian about each axis.
Eigen::RowVector3d yawJacobian(const Sophus::SO3d& R) {
  const Eigen::Vector3d x = R.matrix().col(0);
  const double h2 = x.head<2>().squaredNorm();
  return {-x.z() * x.x() / h2, -x.z() * x.y() / h2, 1.0};
}

// The frames of the search, as bearings, at the IMU times the filter believes in.
std::vector<InitFrame> bearingFrames(const SimData& data, const SimCameraClaim& claim, double t_start) {
  std::vector<InitFrame> out;
  for (const CameraFrame& frame : data.frames) {
    if (frame.t_cam < t_start || frame.t_cam > t_start + kLongestSearch) continue;
    InitFrame& seen = out.emplace_back();
    seen.t = frame.t_cam + claim.time_offset;
    for (const Observation& o : frame.observations) {
      Eigen::Vector3d bearing;
      if (claim.camera->unproject(o.uv + claim.center_shift, bearing))
        seen.bearings.emplace_back(o.landmark_id, bearing);
    }
  }
  return out;
}

}  // namespace

const GroundTruth& truthAt(const SimData& d, double t) {
  const auto it = std::lower_bound(d.imu_truth.begin(), d.imu_truth.end(), t - 1e-9,
                                   [](const GroundTruth& g, double v) { return g.t < v; });
  return it == d.imu_truth.end() ? d.imu_truth.back() : *it;
}

ImuInitState perturbedStart(const GroundTruth& g0, const SimRunConfig& config, const Draw& draw) {
  using namespace imu_err;
  ImuInitState init;
  init.t = g0.t;
  init.nav = g0.state;
  init.nav.R_GI = init.nav.R_GI * Sophus::SO3d::exp(-draw(config.sigma_theta));
  init.nav.p_GI -= draw(config.sigma_p);
  init.nav.v_GI -= draw(config.sigma_v);
  init.gyro_bias = g0.gyro_bias - draw(config.sigma_bg);
  init.acc_bias = g0.acc_bias - draw(config.sigma_ba);
  Eigen::Matrix<double, kDim, 1> sd;
  sd << Eigen::Vector3d::Constant(config.sigma_theta), Eigen::Vector3d::Constant(config.sigma_p),
      Eigen::Vector3d::Constant(config.sigma_v), Eigen::Vector3d::Constant(config.sigma_bg),
      Eigen::Vector3d::Constant(config.sigma_ba);
  init.P = sd.cwiseAbs2().asDiagonal();
  return init;
}

ImuInitState staticStart(const std::vector<ImuSample>& imu, const GroundTruth& g0, const StartNoise& noise) {
  StaticInitConfig static_config;
  static_config.noise = noise.imu;
  static_config.acc_bias_sigma = noise.config.static_acc_bias_sigma;
  // The drawn prior error must not look like motion.
  static_config.max_gravity_error = std::max(static_config.max_gravity_error, 5.0 * noise.config.static_acc_bias_sigma);
  static_config.acc_bias_prior = g0.acc_bias - noise.draw(noise.config.static_acc_bias_sigma);
  StationarityCheck check;
  std::optional<ImuInitState> init = staticInitialize(imu, g0.t, static_config, std::nullopt, &check);
  if (!init) throw std::runtime_error("no static start: " + check.reason);
  init->nav.R_GI = Sophus::SO3d::rotZ(yawOf(g0.state.R_GI) - yawOf(init->nav.R_GI)) * init->nav.R_GI;
  init->nav.p_GI = g0.state.p_GI;
  return *init;
}

ImuInitState estimatedStart(const SimData& data, const SimCameraClaim& claim, const StartNoise& noise) {
  const SimRunConfig& config = noise.config;
  const GroundTruth& truth = truthAt(data, config.t_start);
  const Eigen::Vector3d gyro_prior = truth.gyro_bias - noise.draw(config.gyro_bias_sigma);
  const Eigen::Vector3d acc_prior = truth.acc_bias - noise.draw(config.static_acc_bias_sigma);
  DynamicInitConfig init;
  init.pixels_per_radian = pixelsPerRadian(*claim.camera);
  init.refinement.bearing_sigma = claim.pixel_sigma / init.pixels_per_radian;
  init.refinement.gyro_bias_sigma = kGyroBiasClaim;
  init.refinement.acc_bias_sigma = init.static_init.acc_bias_sigma = config.static_acc_bias_sigma;
  init.static_init.max_disparity_px += kStillNoise * claim.pixel_sigma;
  init.in_place_max_disparity_px += kStillNoise * claim.pixel_sigma;
  const std::vector<InitFrame> frames = bearingFrames(data, claim, config.t_start);
  const double t_last = frames.empty() ? 0.0 : frames.back().t - init.max_window;
  for (double t = config.t_start; t < t_last; t += kRetryStep) {
    const DynamicInitResult r =
        initializeDynamic(data.imu, frames, t, claim.T_IC, gyro_prior, acc_prior, noise.imu, init);
    if (r.ok) return r.refinement.state;
  }
  throw std::runtime_error("no start within " + std::to_string(kLongestSearch) + " s");
}

void alignToTruth(const NavState& truth, ImuInitState* init) {
  using namespace imu_err;
  const Sophus::SO3d turn = Sophus::SO3d::rotZ(yawOf(truth.R_GI) - yawOf(init->nav.R_GI));
  init->nav.R_GI = turn * init->nav.R_GI;
  init->nav.v_GI = turn * init->nav.v_GI;
  init->nav.p_GI = truth.p_GI;

  // Attitude errors are in the body frame, position and velocity errors in the global one.
  const Eigen::Matrix3d R = init->nav.R_GI.matrix();
  const Eigen::RowVector3d yaw = yawJacobian(init->nav.R_GI) * R;
  const Eigen::Vector3d z = Eigen::Vector3d::UnitZ();
  Matrix15d J = Matrix15d::Identity();
  J.block<3, 3>(kTheta, kTheta) -= R.transpose() * z * yaw;
  J.block<3, 3>(kV, kV) = turn.matrix();
  J.block<3, 3>(kV, kTheta) = -z.cross(init->nav.v_GI) * yaw;
  J.block<3, 3>(kP, kP).setZero();
  init->P = (J * init->P * J.transpose()).eval();
  const Eigen::Vector3d z_body = R.transpose() * z;
  init->P.block<3, 3>(kTheta, kTheta) += kGaugeSigma * kGaugeSigma * z_body * z_body.transpose();
  init->P.block<3, 3>(kP, kP) += kGaugeSigma * kGaugeSigma * Eigen::Matrix3d::Identity();
}

}  // namespace msckf::filter
