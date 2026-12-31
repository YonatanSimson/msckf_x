#include "msckf/sim/survey_path.h"

#include "msckf/sim/attitude.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace msckf {

namespace {

constexpr double kPathStep = 0.005;  // m
constexpr double kEasePeak = 1.875;  // largest slope of ease

// 0 to 1 over u in [0, 1], with the first two derivatives 0 at both ends.
double ease(double u) {
  u = std::clamp(u, 0.0, 1.0);
  return u * u * u * (u * (6.0 * u - 15.0) + 10.0);
}

// One loop turn to the left, as headings (rad, 0 to pi) of the rear axle every kPathStep.
struct Turn {
  std::vector<double> heading;
  double sideways = 0.0;  // m, from its start to its end
  double reach = 0.0;     // m ahead of the rear axle's start that the IMU gets to

  double length() const { return kPathStep * static_cast<double>(heading.size() - 1); }

  double at(double s) const {
    const double u = std::clamp(s / kPathStep, 0.0, static_cast<double>(heading.size() - 1));
    const size_t i = std::min(static_cast<size_t>(u), heading.size() - 2);
    return heading[i] + (u - static_cast<double>(i)) * (heading[i + 1] - heading[i]);
  }
};

class TurnPlanner {
 public:
  explicit TurnPlanner(const SurveyPlan& plan)
      : plan_(plan),
        steering_(plan.max_steering_deg * M_PI / 180.0),
        ease_length_(kEasePeak * plan.max_steering_deg * plan.turn_speed / plan.max_steering_rate_deg) {}

  // The turn that ends `spacing` to the left. The more it first swings to the right, the less far it ends.
  Turn plan(double spacing) const {
    double low = 0.0, high = 2.0;
    if (drive(low).sideways < spacing) throw std::invalid_argument("passes too far apart for a loop turn");
    for (int i = 0; i < 40; ++i) {
      const double swing = 0.5 * (low + high);
      (drive(swing).sideways > spacing ? low : high) = swing;
    }
    return drive(high);
  }

 private:
  // Steers right, left until the way back mirrors the way there, and right again. swing up to 1: the share of the full
  // steering to the right; above: full, held for swing - 1 quarter circles.
  Turn drive(double swing) const {
    std::vector<double> half{0.0};  // up to the middle, where the heading is pi / 2
    while (half.back() < 0.5 * M_PI) {
      const double s = (static_cast<double>(half.size()) - 0.5) * kPathStep;
      half.push_back(half.back() + kPathStep * std::tan(steeringAt(s, swing)) / plan_.wheelbase);
    }
    Turn turn;
    turn.heading = half;
    const double excess = half.back() - 0.5 * M_PI;  // under a step's worth
    for (size_t i = half.size() - 1; i-- > 0;) turn.heading.push_back(M_PI + 2.0 * excess - half[i]);
    for (double& heading : turn.heading) heading *= M_PI / turn.heading.back();
    measure(&turn);
    return turn;
  }

  // In the first half, where the last ease is to the left.
  double steeringAt(double s, double swing) const {
    const double share = std::clamp(swing, 1e-3, 1.0);
    const double held = std::max(0.0, swing - 1.0) * 0.5 * M_PI * plan_.wheelbase / std::tan(steering_);
    const double right_length = share * ease_length_, left_length = (1.0 + share) * ease_length_;
    const double to_right = ease(s / right_length), to_left = ease((s - right_length - held) / left_length);
    return steering_ * ((1.0 + share) * to_left - share * to_right);
  }

  void measure(Turn* turn) const {
    double ahead = 0.0;
    for (size_t i = 0; i + 1 < turn->heading.size(); ++i) {
      const double yaw = 0.5 * (turn->heading[i] + turn->heading[i + 1]);
      ahead += kPathStep * std::cos(yaw);
      turn->sideways += kPathStep * std::sin(yaw);
      turn->reach = std::max(turn->reach, ahead + plan_.imu_ahead * std::cos(yaw));
    }
  }

  SurveyPlan plan_;
  double steering_, ease_length_;  // rad, m
};

// The rear axle's path as functions of the distance driven.
class SurveyPath {
 public:
  // Long enough for the distance; every turn's spacing is drawn from rng.
  SurveyPath(const SurveyPlan& plan, double distance, std::mt19937_64& rng) : plan_(plan) {
    std::uniform_real_distribution<double> spacing(plan.pass_spacing - plan.spacing_spread,
                                                   plan.pass_spacing + plan.spacing_spread);
    const TurnPlanner planner(plan);
    double from_edge = -plan.imu_ahead;  // where the pass starts, from the edge of the area behind it
    for (double start = 0.0; start <= distance; start += legs_.back().straight + legs_.back().turn.length()) {
      Turn turn = planner.plan(spacing(rng));
      const double turn_at = plan.area + plan.overhang - turn.reach;
      legs_.push_back({start, turn_at - from_edge, std::move(turn)});
      from_edge = plan.area - turn_at;
    }
  }

  int pass(double s) const {
    const auto later = [](double v, const Leg& leg) { return v < leg.start; };
    return static_cast<int>(std::upper_bound(legs_.begin(), legs_.end(), s, later) - legs_.begin()) - 1;
  }

  double yaw(double s) const {
    const Leg& leg = legs_[static_cast<size_t>(pass(s))];
    const double turned = leg.turn.at(s - leg.start - leg.straight);
    return pass(s) % 2 == 0 ? turned : M_PI - turned;
  }

  double speed(double s) const {
    const Leg& leg = legs_[static_cast<size_t>(pass(s))];
    const double along = s - leg.start, to_turn = leg.straight - along;
    const double near_next = to_turn > 0.0 ? 1.0 - to_turn / plan_.braking_length : 1.0;
    const double near_last = pass(s) > 0 ? 1.0 - along / plan_.braking_length : 0.0;
    const double slowed = ease(std::max(near_next, near_last));
    return plan_.pass_speed + slowed * (plan_.turn_speed - plan_.pass_speed);
  }

 private:
  struct Leg {
    double start, straight;  // m
    Turn turn;
  };

  SurveyPlan plan_;
  std::vector<Leg> legs_;
};

}  // namespace

std::vector<SurveyPose> driveSurvey(const SurveyPlan& plan, double duration, double step, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> rest(plan.min_rest, plan.max_rest), phase(0.0, 2.0 * M_PI);
  const double t_start = rest(rng), push_phase = phase(rng);
  const SurveyPath path(plan, duration * (plan.pass_speed + plan.push_speed), rng);
  const auto speedAt = [&](double t, double s) {
    const double push = plan.push_speed / plan.pass_speed * std::cos(2.0 * M_PI * plan.push_hz * t + push_phase);
    return ease((t - t_start) / plan.start_time) * path.speed(s) * (1.0 + push);
  };
  std::vector<SurveyPose> out;
  const auto heading = [](double yaw) { return Eigen::Vector2d(std::cos(yaw), std::sin(yaw)); };
  Eigen::Vector2d rear(-plan.imu_ahead, 0.0);
  double s = 0.0;
  for (double t = 0.0; t <= duration; t = static_cast<double>(out.size()) * step) {
    out.push_back({rear + plan.imu_ahead * heading(path.yaw(s)), path.yaw(s), speedAt(t, s), path.pass(s)});
    const double ds = step * speedAt(t + 0.5 * step, s + 0.5 * step * speedAt(t, s));
    rear += ds * heading(path.yaw(s + 0.5 * ds));
    s += ds;
  }
  return out;
}

SplineTrajectory makeSurvey(double duration, uint64_t seed) {
  constexpr double kStep = 0.01, kKnotDt = 0.2, kHeight = 0.8;
  constexpr double kVibrationRad = 0.5 * M_PI / 180.0, kBounce = 0.002;
  const SurveyPlan plan;
  const std::vector<SurveyPose> drive = driveSurvey(plan, duration + 6.0 * kKnotDt, kStep, seed);
  const size_t steps_per_knot = static_cast<size_t>(std::lround(kKnotDt / kStep));
  SplineTrajectory spline(0.0, kKnotDt);
  for (size_t i = 0; i < drive.size(); i += steps_per_knot) {
    const double t = static_cast<double>(i) * kStep, share = drive[i].speed / plan.pass_speed;
    const Sophus::SO3d R = fromRollPitchYaw(kVibrationRad * share * std::sin(2.0 * M_PI * 1.3 * t),
                                            kVibrationRad * share * std::sin(2.0 * M_PI * 0.9 * t + 1.0), drive[i].yaw);
    const double bounce = kBounce * share * std::sin(2.0 * M_PI * 1.7 * t);
    spline.addControlPose(R, Eigen::Vector3d(drive[i].p.x(), drive[i].p.y(), kHeight + bounce));
  }
  return spline;
}

}  // namespace msckf
