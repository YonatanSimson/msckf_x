// Where a simulated run starts from: static initialization at rest, refused in motion.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "filter_fixture.h"
#include "msckf/filter/sim_run.h"
#include "msckf/filter/sim_start.h"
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
  config.start = SimStart::kStatic;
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

// The survey cart from rest (t = 1) and at full speed (t = 8).
std::vector<SimEpoch> simulateEstimatedStart(double t_start) {
  SimConfig c = defaultSimConfig(Scenario::kSurvey);
  c.duration = 16.0;
  const CameraModelPtr cam = scenarioCamera(Scenario::kSurvey);
  const Simulator sim(c, makeScenario(Scenario::kSurvey, 17.0, 1), cam);
  SimRunConfig config;
  config.start = SimStart::kEstimated;
  config.t_start = t_start;
  return runFilterOnSimulation(sim, cam, sim.run(), MsckfOptions{}, config);
}

// A start in its own frame with errors drawn from its covariance, a yaw error linked to all others among them.
struct DrawnStart {
  NavState truth;  // in the true frame, which differs by a yaw and a shift
  ImuInitState init;
};

DrawnStart drawStart(std::mt19937_64& rng) {
  using namespace imu_err;
  std::normal_distribution<double> n01;
  ImuInitState init;
  init.nav.R_GI = Sophus::SO3d::rotZ(0.4) * Sophus::SO3d::rotY(0.5) * Sophus::SO3d::rotX(0.3);
  init.nav.v_GI = {1.0, 0.5, 0.1};
  init.nav.p_GI = {0.5, 0.2, 0.0};
  Matrix15d L = 1e-3 * Matrix15d::Identity();
  for (int r = 0; r < kDim; ++r)
    for (int c = 0; c < r; ++c) L(r, c) = 2e-3 * std::sin(1.0 + r * 3 + c * 5);
  init.P = L * L.transpose();
  Eigen::Matrix<double, kDim, 1> e;
  for (double& value : e) value = n01(rng);
  e = (L * e).eval();
  const Sophus::SO3d frame = Sophus::SO3d::rotZ(1.2);
  NavState truth;
  truth.R_GI = frame * init.nav.R_GI * Sophus::SO3d::exp(e.segment<3>(kTheta));
  truth.v_GI = frame * (init.nav.v_GI + e.segment<3>(kV));
  truth.p_GI = frame * (init.nav.p_GI + e.segment<3>(kP)) + Eigen::Vector3d(3.0, 4.0, 5.0);
  return {truth, init};
}

TEST(SimRun, AlignedStartClaimsTheErrorsItHas) {
  constexpr int kDraws = 2000;
  std::mt19937_64 rng(1);
  double nees = 0.0;
  for (int i = 0; i < kDraws; ++i) {
    DrawnStart start = drawStart(rng);
    alignToTruth(start.truth, &start.init);
    Eigen::Matrix<double, 6, 1> error;
    error << (start.init.nav.R_GI.inverse() * start.truth.R_GI).log(), start.truth.v_GI - start.init.nav.v_GI;
    Eigen::Matrix<double, 6, 6> cov;
    using imu_err::kTheta, imu_err::kV;
    cov << start.init.P.block<3, 3>(kTheta, kTheta), start.init.P.block<3, 3>(kTheta, kV),
        start.init.P.block<3, 3>(kV, kTheta), start.init.P.block<3, 3>(kV, kV);
    nees += error.dot(cov.ldlt().solve(error)) / kDraws;
  }

  EXPECT_NEAR(nees, 5.0, 0.4);  // attitude and velocity less the yaw, which is known
}

TEST(SimRun, AlignedStartKnowsItsPosition) {
  std::mt19937_64 rng(1);
  DrawnStart start = drawStart(rng);
  alignToTruth(start.truth, &start.init);

  using imu_err::kDim, imu_err::kP, imu_err::kV;
  EXPECT_LT((start.init.nav.p_GI - start.truth.p_GI).norm(), 1e-12);
  EXPECT_LT((start.init.P.block<3, 3>(kP, kV)).norm(), 1e-12);
  EXPECT_LT((start.init.P.block<3, 3>(kP, kP)).trace(), 1e-5);
}

TEST(SimRun, EstimatedStartWorksAtRest) {
  const std::vector<SimEpoch> epochs = simulateEstimatedStart(1.0);

  ASSERT_FALSE(epochs.empty());
  EXPECT_LT(epochs.front().v_true.norm(), 1e-3);
  EXPECT_LT((epochs.front().v_est - epochs.front().v_true).norm(), 0.05);
}

TEST(SimRun, EstimatedStartWorksInMotion) {
  const std::vector<SimEpoch> epochs = simulateEstimatedStart(8.0);

  ASSERT_FALSE(epochs.empty());
  const SimEpoch& first = epochs.front();
  EXPECT_GT(first.v_true.norm(), 0.5);
  const Eigen::Vector3d error = first.v_est - first.v_true;
  EXPECT_LT(error.norm(), 0.5 * first.v_true.norm());
  EXPECT_LT(error.dot(first.cov_v.ldlt().solve(error)), 25.0);
  EXPECT_LT((first.T_est.translation() - first.T_true.translation()).norm(), 0.1);
}

}  // namespace
}  // namespace msckf::filter
