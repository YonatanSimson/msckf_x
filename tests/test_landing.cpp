// A device that has landed while the filter believes it still moves: the filter must notice that it rests.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "filter_fixture.h"
#include "msckf/core/constants.h"
#include "msckf/filter/msckf.h"

namespace msckf::filter {
namespace {

// The same 60 points in every image, spread over it.
std::vector<FeatureObservation> stillImage() {
  std::vector<FeatureObservation> seen;
  for (int i = 0; i < 60; ++i) seen.push_back({i, Eigen::Vector2d(100.0 + 55.0 * (i % 10), 80.0 + 55.0 * (i / 10))});
  return seen;
}

struct Rest {
  FrameResult last;
  int straight_images = 0;
  Eigen::Vector3d velocity;
};

// 3 s at rest from an estimate that moves at 1.6 m/s: a hit there and back after 0.5 s, and all along a +-shake.
Rest restWithWrongVelocity(double shake, double hit = 100.0) {
  ImuInitState init;
  init.nav.v_GI = {1.6, 0.0, 0.0};
  init.P = Matrix15d::Identity() * 1e-3;
  Msckf filter(camera(), init, Sophus::SO3d(), Eigen::Vector3d::Zero(), 0.0,
               Eigen::Matrix<double, 7, 7>::Identity() * 1e-6, MsckfOptions{});
  Rest rest;
  for (int i = 0; i <= 600; ++i) {
    Eigen::Vector3d shaken = -kGravity + Eigen::Vector3d(i % 2 == 0 ? shake : -shake, 0.0, 0.0);
    if (i == 100 || i == 101) shaken.y() += i == 100 ? hit : -hit;
    filter.addImu({i / 200.0, Eigen::Vector3d::Zero(), shaken});
    if (i == 0 || i % 10 != 0) continue;
    rest.last = filter.addImage(i / 200.0, stillImage());
    rest.straight_images += rest.last.straight_travel ? 1 : 0;
  }
  rest.velocity = filter.state().nav.v_GI;
  return rest;
}

TEST(Landing, StopsAFilterThatBelievesItMovesFast) {
  const Rest rest = restWithWrongVelocity(0.0);

  EXPECT_TRUE(rest.last.zero_velocity);
  EXPECT_LT(rest.velocity.norm(), 0.02);
}

TEST(Landing, StopsWhileTheMotorsStillRun) { EXPECT_TRUE(restWithWrongVelocity(0.5).last.zero_velocity); }

// It may as well travel past a scene too far to show it.
TEST(Landing, KeepsAFastEstimateWithoutAHit) {
  const Rest rest = restWithWrongVelocity(0.0, 0.0);

  EXPECT_FALSE(rest.last.zero_velocity);
  EXPECT_GT(rest.velocity.norm(), 1.0);
}

// So strong a shake is refused as a stop.
TEST(Landing, IsNeverStraightTravelWhileTheImagesRest) {
  const Rest rest = restWithWrongVelocity(3.0);

  EXPECT_FALSE(rest.last.zero_velocity);
  EXPECT_EQ(rest.straight_images, 0);
}

}  // namespace
}  // namespace msckf::filter
