#include "msckf/filter/straight_travel.h"

#include <cmath>

namespace msckf::filter {

StraightTravelDetector::StraightTravelDetector(const StraightTravelOptions& options) : options_(options) {}

void StraightTravelDetector::addPropagation(double dt, const NavState& before, const NavState& after) {
  steps_.push_back({dt, (after.R_GI * before.R_GI.inverse()).log(), after.v_GI - before.v_GI});
  covered_time_ += dt;
  while (covered_time_ - steps_.front().dt >= options_.window - 1e-6) {
    covered_time_ -= steps_.front().dt;
    steps_.pop_front();
  }
  const double speed = after.v_GI.norm();
  const bool wants_straight = covered() && within(straight_ ? options_.leave : options_.enter, speed);
  contrary_time_ = wants_straight == straight_ ? 0.0 : contrary_time_ + dt;
  if (contrary_time_ < (straight_ ? options_.leave_hold : options_.enter_hold)) return;
  straight_ = wants_straight;
  contrary_time_ = 0.0;
}

void StraightTravelDetector::stop() {
  steps_.clear();
  covered_time_ = contrary_time_ = 0.0;
  straight_ = false;
}

bool StraightTravelDetector::within(const StraightTravelLimits& limits, double speed) const {
  Eigen::Vector3d rotation = Eigen::Vector3d::Zero(), velocity_change = Eigen::Vector3d::Zero();
  for (const Step& step : steps_) {
    rotation += step.rotation;
    velocity_change += step.velocity_change;
  }
  return rotation.norm() <= limits.max_rotation_rate * covered_time_ &&
         velocity_change.norm() <= limits.max_acceleration * covered_time_ && speed >= limits.min_speed;
}

bool inTravelCone(const Eigen::Vector3d& bearing, const Eigen::Vector3d& travel, double cone_rad) {
  return std::abs(bearing.dot(travel)) > std::cos(cone_rad);
}

}  // namespace msckf::filter
