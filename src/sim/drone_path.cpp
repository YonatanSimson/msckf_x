#include "msckf/sim/drone_path.h"

#include "msckf/core/constants.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace msckf {

namespace {

// From 0 to 1 over u in [0, 1], with zero slope and curvature at both ends.
double smoothStep(double u) {
  u = std::clamp(u, 0.0, 1.0);
  return u * u * u * (10.0 + u * (6.0 * u - 15.0));
}

// Its integral from 0 to u, for u in [0, 1].
double smoothStepIntegral(double u) { return u * u * u * u * (2.5 + u * (u - 3.0)); }

// Body axes for a thrust along `lift` and a nose that points as far along `yaw` as the lean allows.
Sophus::SO3d leaning(const Eigen::Vector3d& lift, double yaw) {
  Eigen::Matrix3d R;
  R.col(2) = lift.normalized();
  R.col(1) = R.col(2).cross(Eigen::Vector3d(std::cos(yaw), std::sin(yaw), 0.0)).normalized();
  R.col(0) = R.col(1).cross(R.col(2));
  return Sophus::SO3d::fitToSO3(R);
}

}  // namespace

DronePath::DronePath(const DroneFlight& flight, uint64_t seed) : flight_(flight) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> phase(0.0, 2.0 * M_PI);
  std::normal_distribution<double> miss(0.0, flight.landing_spread);
  for (double& p : wave_phase_) p = phase(rng);
  landing_ = {miss(rng), miss(rng)};
}

double DronePath::landingTime() const {
  return flight_.rest + flight_.climb + flight_.laps * flight_.lap_time + flight_.run_up + flight_.descent;
}

// The angle flown along the figure-8, 2 pi per lap: it starts and ends smoothly, on whole laps.
double DronePath::lapPhase(double t) const {
  const double rate = 2.0 * M_PI / flight_.lap_time, ramp = flight_.run_up;
  const double steady = flight_.laps * flight_.lap_time - ramp;
  const double flown = t - flight_.rest - flight_.climb;
  const double in = std::clamp(flown / ramp, 0.0, 1.0);
  const double out = std::clamp((flown - ramp - steady) / ramp, 0.0, 1.0);
  const double during = std::clamp(flown - ramp, 0.0, steady);
  return rate * (ramp * smoothStepIntegral(in) + during + ramp * (out - smoothStepIntegral(out)));
}

Eigen::Vector2d DronePath::onFigure(double phase) const {
  const double size = 1.0 + flight_.size_spread * std::sin(0.37 * phase + wave_phase_[0]);
  const double width = 1.0 + flight_.size_spread * std::sin(0.23 * phase + wave_phase_[1]);
  return {size * flight_.half_length * std::sin(phase), width * flight_.half_width * std::sin(2.0 * phase)};
}

Eigen::Vector3d DronePath::position(double t) const {
  const double t_down = landingTime() - flight_.descent;
  const double up = smoothStep((t - flight_.rest) / flight_.climb) - smoothStep((t - t_down) / flight_.descent);
  const double wave = 0.6 * std::sin(0.61 * t + wave_phase_[2]) + 0.4 * std::sin(1.13 * t + wave_phase_[3]);
  const Eigen::Vector2d drift = landing_ * smoothStep((t - t_down) / flight_.descent);
  const Eigen::Vector2d p = onFigure(lapPhase(t)) + drift;
  return {p.x(), p.y(), flight_.ground_height + up * (flight_.height + flight_.height_spread * wave)};
}

double DronePath::heading(double t) const {
  constexpr double kStep = 1e-4;
  const double phase = lapPhase(t);
  const Eigen::Vector2d along = onFigure(phase + kStep) - onFigure(phase - kStep);
  return std::atan2(along.y(), along.x());
}

SplineTrajectory makeDroneFlight(double duration, uint64_t seed) {
  constexpr double kKnotDt = 0.1, kStep = 0.02;
  constexpr double kShakeRad = 0.6 * M_PI / 180.0, kFullShakeSpeed = 1.0;
  const DroneFlight flight;
  const DronePath path(flight, seed);
  SplineTrajectory spline(0.0, kKnotDt);
  const int knots = static_cast<int>(std::ceil(duration / kKnotDt)) + 4;
  for (int k = 0; k < knots; ++k) {
    const double t = k * kKnotDt;
    const Eigen::Vector3d before = path.position(t - kStep), p = path.position(t), after = path.position(t + kStep);
    const Eigen::Vector3d v = (after - before) / (2.0 * kStep), a = (after - 2.0 * p + before) / (kStep * kStep);
    const double shake = kShakeRad * std::min(1.0, v.norm() / kFullShakeSpeed);
    const Sophus::SO3d wobble = Sophus::SO3d::rotX(shake * std::sin(2.0 * M_PI * 2.9 * t)) *
                                Sophus::SO3d::rotY(shake * std::sin(2.0 * M_PI * 2.1 * t + 1.0));
    spline.addControlPose(leaning(a - kGravity + flight.drag * v, path.heading(t)) * wobble, p);
  }
  return spline;
}

}  // namespace msckf
