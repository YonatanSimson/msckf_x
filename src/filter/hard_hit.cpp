#include "msckf/filter/hard_hit.h"

namespace msckf::filter {

namespace {

constexpr double kBurst = 1.0;    // s: hits closer than this belong together, as of a bouncing landing
constexpr double kSettled = 0.05;  // s after the last hit from which the velocity counts as that after it

}  // namespace

void HardHitDetector::addImu(const ImuSample& sample, const Eigen::Vector3d& velocity) {
  if (sample.acc.norm() <= options_.acc) return;
  if (sample.t - last_hit_ > kBurst) velocity_before_ = velocity;
  last_hit_ = sample.t;
  after_hit_ = true;
}

void HardHitDetector::addImage(double t, const Eigen::Vector3d& velocity) {
  if (!after_hit_ || t < last_hit_ + kSettled) return;
  after_hit_ = false;
  if ((velocity - velocity_before_).norm() > options_.speed_jump) doubtful_until_ = last_hit_ + options_.memory;
}

bool HardHitDetector::speedIsDoubtful(double t) const { return t <= doubtful_until_; }

}  // namespace msckf::filter
