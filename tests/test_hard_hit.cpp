// When a hard hit makes the estimated speed doubtful.

#include <gtest/gtest.h>

#include "msckf/filter/hard_hit.h"

namespace msckf::filter {
namespace {

ImuSample reading(double t, double acc) { return {t, Eigen::Vector3d::Zero(), Eigen::Vector3d(0.0, 0.0, acc)}; }

Eigen::Vector3d forwards(double speed) { return {speed, 0.0, 0.0}; }

TEST(HardHit, LeavesTheSpeedDoubtfulForAWhileWhenItJumped) {
  HardHitDetector detector{HardHitOptions{}};

  detector.addImu(reading(1.0, 100.0), forwards(2.0));
  detector.addImage(1.1, forwards(1.5));

  EXPECT_TRUE(detector.speedIsDoubtful(1.2));
  EXPECT_TRUE(detector.speedIsDoubtful(10.9));
  EXPECT_FALSE(detector.speedIsDoubtful(11.1));
}

TEST(HardHit, ABumpThatLeavesTheSpeedAsItWasDoesNotCount) {
  HardHitDetector detector{HardHitOptions{}};

  detector.addImu(reading(1.0, 100.0), forwards(5.0));
  detector.addImage(1.02, forwards(6.0));  // in the middle of it
  detector.addImage(1.1, forwards(5.1));

  EXPECT_FALSE(detector.speedIsDoubtful(1.2));
}

TEST(HardHit, AJumpWithoutAHitDoesNotCount) {
  HardHitDetector detector{HardHitOptions{}};

  detector.addImu(reading(1.0, 50.0), forwards(2.0));
  detector.addImage(1.1, forwards(1.0));

  EXPECT_FALSE(detector.speedIsDoubtful(1.2));
}

TEST(HardHit, ComparesWithTheSpeedBeforeTheFirstHitOfABounce) {
  HardHitDetector detector{HardHitOptions{}};

  for (const double t : {1.0, 1.4, 1.8}) {  // each hit takes only 0.2 m/s
    detector.addImu(reading(t, 100.0), forwards(2.0 - 0.5 * (t - 1.0)));
    detector.addImage(t + 0.1, forwards(1.8 - 0.5 * (t - 1.0)));
  }

  EXPECT_TRUE(detector.speedIsDoubtful(2.0));
}

}  // namespace
}  // namespace msckf::filter
