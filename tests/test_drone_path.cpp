// The FPV drone's figure-8: rest, level take-off, laps, a landing close to the start, rest.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

#include "msckf/sim/drone_path.h"
#include "msckf/sim/scenarios.h"
#include "msckf/sim/simulator.h"

namespace msckf {
namespace {

constexpr double kDuration = 224.0;

double leanDeg(const Sophus::SO3d& R) { return std::acos(std::min(1.0, R.matrix()(2, 2))) * 180.0 / M_PI; }

TEST(DronePath, StandsLevelAndStillBeforeTheTakeOffAndAfterTheLanding) {
  const DroneFlight flight;
  const DronePath path(flight, 1);
  const SplineTrajectory motion = makeDroneFlight(kDuration, 1);

  for (const double t : {1.0, 2.5, path.landingTime() + 0.5, kDuration - 0.5}) {
    const TrajectoryState s = motion.evaluate(t);
    EXPECT_LT(s.v_GI.norm(), 1e-6) << t;
    EXPECT_LT(s.omega_I.norm(), 1e-6) << t;
    EXPECT_LT(leanDeg(s.R_GI), 0.01) << t;
    EXPECT_NEAR(s.p_GI.z(), flight.ground_height, 1e-6) << t;
  }
}

TEST(DronePath, LandsCloseToTheTakeOff) {
  const SplineTrajectory motion = makeDroneFlight(kDuration, 1);

  const double miss = (motion.evaluate(kDuration).p_GI - motion.evaluate(0.0).p_GI).norm();

  EXPECT_GT(miss, 0.01);
  EXPECT_LT(miss, 0.6);
}

TEST(DronePath, TouchesDownGently) {
  const DronePath path(DroneFlight{}, 1);
  const SplineTrajectory motion = makeDroneFlight(kDuration, 1);

  EXPECT_LT(motion.evaluate(path.landingTime() - 0.5).v_GI.norm(), 0.2);
}

TEST(DronePath, FliesTwentyLapsThroughTheMiddle) {
  const DronePath path(DroneFlight{}, 1);

  int crossings = 0;  // of the short axis, twice a lap
  for (double t = 8.0; t < path.landingTime() - 6.0; t += 0.01) {
    crossings += path.position(t).x() * path.position(t + 0.01).x() < 0.0;
  }

  EXPECT_NEAR(crossings, 39, 1);  // the first and the last are the start and the end
}

TEST(DronePath, FliesFastAndLeansLikeADrone) {
  const SplineTrajectory motion = makeDroneFlight(kDuration, 1);

  double top_speed = 0.0, top_lean = 0.0, low = 10.0, high = 0.0;
  for (double t = 15.0; t < 200.0; t += 0.05) {
    const TrajectoryState s = motion.evaluate(t);
    top_speed = std::max(top_speed, s.v_GI.norm());
    top_lean = std::max(top_lean, leanDeg(s.R_GI));
    low = std::min(low, s.p_GI.z());
    high = std::max(high, s.p_GI.z());
  }

  EXPECT_NEAR(top_speed, 7.3, 0.8);
  EXPECT_GT(top_lean, 25.0);
  EXPECT_LT(top_lean, 50.0);
  EXPECT_GT(low, 1.5);
  EXPECT_GT(high - low, 0.4);
}

TEST(DronePath, CameraLooksFortyFiveDegreesUpFromTheFrame) {
  const Eigen::Vector3d axis = defaultSimConfig(Scenario::kDrone).R_IC * Eigen::Vector3d::UnitZ();

  EXPECT_NEAR(axis.x(), std::sqrt(0.5), 1e-9);
  EXPECT_NEAR(axis.z(), std::sqrt(0.5), 1e-9);
}

}  // namespace
}  // namespace msckf
