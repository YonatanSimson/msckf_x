// Where a simulated run starts from: static initialization at rest, refused in motion.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "filter_fixture.h"
#include "msckf/filter/sim_run.h"
#include "msckf/sim/scenarios.h"

namespace msckf::filter {
namespace {

std::vector<SimEpoch> simulateStaticStart(Scenario scenario, uint64_t seed) {
  SimConfig c = defaultSimConfig(scenario);
  c.duration = 1.5;
  c.seed = seed;
  const auto cam = camera();
  const Simulator sim(c, makeScenario(scenario, 2.5, 1), cam);
  MsckfOptions options;
  options.noise = c.imu_noise;
  options.update.pixel_noise = c.pixel_noise;
  SimRunConfig config;
  config.static_start = true;
  config.seed = 1000 + seed;
  return runFilterOnSimulation(sim, cam, sim.run(), options, config);
}

double orientationNees(const SimEpoch& e) {
  const Eigen::Vector3d error = (e.T_est.so3().inverse() * e.T_true.so3()).log();
  const Eigen::Matrix3d cov = e.cov_pose.topLeftCorner<3, 3>();
  return error.dot(cov.ldlt().solve(error));
}

TEST(SimRun, StaticStartKnowsThatACartAtRestDoesNotMove) {
  const std::vector<SimEpoch> epochs = simulateStaticStart(Scenario::kCart, 1);

  ASSERT_FALSE(epochs.empty());
  const SimEpoch& first = epochs.front();
  EXPECT_LT((first.v_est - first.v_true).norm(), 0.01);
  EXPECT_LT((first.T_est.translation() - first.T_true.translation()).norm(), 0.01);
}

// The bias prior is drawn with the sigma the filter is told, so the tilt it causes must fit the claim.
TEST(SimRun, StaticStartClaimsItsTiltHonestly) {
  constexpr int kRuns = 20;
  double nees = 0.0;
  for (uint64_t seed = 1; seed <= kRuns; ++seed) {
    const std::vector<SimEpoch> epochs = simulateStaticStart(Scenario::kCart, seed);
    ASSERT_FALSE(epochs.empty());
    nees += orientationNees(epochs.front()) / kRuns;
  }

  EXPECT_GT(nees, 1.0);
  EXPECT_LT(nees, 5.0);
}

// The figure-8 rests at a yaw of 135 deg; static initialization alone would say 0.
TEST(SimRun, StaticStartTakesTheTrueYaw) {
  const std::vector<SimEpoch> epochs = simulateStaticStart(Scenario::kFigure8, 1);

  ASSERT_FALSE(epochs.empty());
  const Sophus::SO3d& R_true = epochs.front().T_true.so3();
  ASSERT_GT(std::abs(std::atan2(R_true.matrix()(1, 0), R_true.matrix()(0, 0))), 1.0);
  EXPECT_LT((epochs.front().T_est.so3().inverse() * R_true).log().norm(), 0.05);
}

TEST(SimRun, StaticStartIsRefusedInMotion) {
  EXPECT_THROW(simulateStaticStart(Scenario::kHandheld, 1), std::runtime_error);
}

}  // namespace
}  // namespace msckf::filter
