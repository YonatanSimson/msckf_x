// A device that has landed while the filter believes it still moves: the filter must notice that it rests.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "filter_fixture.h"
#include "msckf/core/constants.h"
#include "msckf/filter/msckf.h"

namespace msckf::filter {
namespace {

constexpr double kSampleTime = 1.0 / 200.0;  // s
constexpr int kSamplesPerImage = 10, kSamplesAhead = 4;  // the IMU is read a little past each image

// What the sensors of a device show over time, and what the filter believes at the start.
struct Course {
  double speed = 0.0;     // m/s along x, believed at the start
  double shake = 0.0;     // m/s^2, back and forth all the time
  double hit = 0.0;       // m/s^2 along y, for 20 ms from 0.5 s on
  double rebound = 0.0;   // m/s^2, for the next 20 ms; a clipped one is weaker than the hit
  double moving_until = 0.0;  // s: the image shifts until then
  double duration = 3.0;  // s
};

// A landing at the sensor's limit: the estimate gains 2 m/s that the device does not have.
Course clippedLanding() {
  Course course;
  course.hit = 100.0;
  return course;
}

// 60 points, spread over the image, moved to the right.
std::vector<FeatureObservation> imageShiftedBy(double px) {
  std::vector<FeatureObservation> seen;
  for (int i = 0; i < 60; ++i) {
    seen.push_back({i, Eigen::Vector2d(50.0 + px + 55.0 * (i % 10), 80.0 + 55.0 * (i / 10))});
  }
  return seen;
}

struct Outcome {
  FrameResult last;
  int still_images = 0, straight_images = 0;
  Eigen::Vector3d velocity;
};

Outcome follow(const Course& course) {
  ImuInitState init;
  init.nav.v_GI = {course.speed, 0.0, 0.0};
  init.P = Matrix15d::Identity() * 1e-3;
  Msckf filter(camera(), init, Sophus::SO3d(), Eigen::Vector3d::Zero(), 0.0,
               Eigen::Matrix<double, 7, 7>::Identity() * 1e-6, MsckfOptions{});
  Outcome outcome;
  for (int i = 0; i * kSampleTime <= course.duration; ++i) {
    const double t = i * kSampleTime;
    Eigen::Vector3d acc = -kGravity + Eigen::Vector3d(i % 2 == 0 ? course.shake : -course.shake, 0.0, 0.0);
    if (i >= 101 && i < 105) acc.y() += course.hit;
    if (i >= 105 && i < 109) acc.y() -= course.rebound;
    filter.addImu({t, Eigen::Vector3d::Zero(), acc});
    if (i < kSamplesPerImage || i % kSamplesPerImage != kSamplesAhead) continue;
    const double t_image = t - kSamplesAhead * kSampleTime;
    outcome.last = filter.addImage(t_image, imageShiftedBy(10.0 * std::min(t_image, course.moving_until)));
    outcome.still_images += outcome.last.zero_velocity ? 1 : 0;
    outcome.straight_images += outcome.last.straight_travel ? 1 : 0;
  }
  outcome.velocity = filter.state().nav.v_GI;
  return outcome;
}

TEST(Landing, StopsAFilterThatBelievesItMovesFast) {
  const Outcome outcome = follow(clippedLanding());

  EXPECT_TRUE(outcome.last.zero_velocity);
  EXPECT_LT(outcome.velocity.norm(), 0.02);
}

TEST(Landing, StopsWhileTheMotorsStillRun) {
  Course course = clippedLanding();
  course.shake = 0.5;

  EXPECT_TRUE(follow(course).last.zero_velocity);
}

// It may as well travel past a scene too far to show it.
TEST(Landing, KeepsAFastEstimateWithoutAHit) {
  Course course;
  course.speed = 1.6;

  const Outcome outcome = follow(course);

  EXPECT_EQ(outcome.still_images, 0);
  EXPECT_GT(outcome.velocity.norm(), 1.0);
}

// A car at night: only far lights in view, and a pothole that leaves its speed as it was.
TEST(Landing, KeepsTheSpeedOfAVehicleThatDrivesOnOverABump) {
  Course course;
  course.speed = 5.0;
  course.hit = course.rebound = 100.0;
  course.duration = 15.0;

  const Outcome outcome = follow(course);

  EXPECT_EQ(outcome.still_images, 0);
  EXPECT_NEAR(outcome.velocity.x(), 5.0, 0.1);
}

TEST(Landing, TrustsTheSpeedAgainSomeTimeAfterTheHit) {
  Course course = clippedLanding();
  course.moving_until = 11.0;
  course.duration = 15.0;

  EXPECT_EQ(follow(course).still_images, 0);
}

// So strong a shake is refused as a stop.
TEST(Landing, IsNeverStraightTravelWhileTheImagesRest) {
  Course course = clippedLanding();
  course.shake = 3.0;

  const Outcome outcome = follow(course);

  EXPECT_FALSE(outcome.last.zero_velocity);
  EXPECT_EQ(outcome.straight_images, 0);
}

}  // namespace
}  // namespace msckf::filter
