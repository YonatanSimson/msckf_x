// Ground-truth start of the filter and the error of an initial state against it.

#include <gtest/gtest.h>

#include "msckf/init/ground_truth_init.h"

#include <cmath>
#include <stdexcept>

namespace msckf {
namespace {

io::EurocState truthState(double t) {
  io::EurocState s;
  s.t = t;
  s.R_GI = Sophus::SO3d::exp(Eigen::Vector3d(0.3, -0.2, 1.1));
  s.p = Eigen::Vector3d(1, 2, 3);
  s.v = Eigen::Vector3d(0.4, -0.5, 0.6);
  s.bg = Eigen::Vector3d(0.01, 0.02, 0.03);
  s.ba = Eigen::Vector3d(0.1, 0.2, 0.3);
  return s;
}

TEST(GroundTruthInit, PicksTheFirstStateAtOrAfterTheTime) {
  const std::vector<io::EurocState> states = {truthState(1.0), truthState(2.0), truthState(3.0)};

  EXPECT_DOUBLE_EQ(groundTruthAtOrAfter(states, 1.5).t, 2.0);
}

TEST(GroundTruthInit, ThrowsWhenTheTruthEndsBeforeTheTime) {
  const std::vector<io::EurocState> states = {truthState(1.0)};

  EXPECT_THROW(groundTruthAtOrAfter(states, 1.5), std::runtime_error);
}

TEST(GroundTruthInit, HasNoErrorAgainstItsOwnTruth) {
  const InitStateError error = initStateError(groundTruthInit(truthState(1.0)), truthState(1.0));

  EXPECT_NEAR(error.tilt_deg, 0.0, 1e-9);
  EXPECT_NEAR(error.velocity_mps, 0.0, 1e-12);
  EXPECT_DOUBLE_EQ(error.gyro_bias_rps, 0.0);
  EXPECT_DOUBLE_EQ(error.acc_bias_mps2, 0.0);
}

TEST(BiasPrior, TakesOnlyTheRequestedBiasFromTheTruth) {
  const BiasPrior prior = biasPrior("gyro-gt", {truthState(1.0)}, 0.5);

  EXPECT_EQ(prior.gyro, truthState(1.0).bg);
  EXPECT_EQ(prior.acc, Eigen::Vector3d::Zero());
}

TEST(BiasPrior, ZeroNeedsNoTruth) { EXPECT_EQ(biasPrior("zero", {}, 0.5).gyro, Eigen::Vector3d::Zero()); }

TEST(BiasPrior, ThrowsOnAnUnknownKind) {
  EXPECT_THROW(biasPrior("half", {truthState(1.0)}, 0.5), std::invalid_argument);
}

TEST(InitStateError, IgnoresTheYawGauge) {
  ImuInitState estimate = groundTruthInit(truthState(1.0));
  const Sophus::SO3d yaw = Sophus::SO3d::rotZ(0.7);
  estimate.nav.R_GI = yaw * estimate.nav.R_GI;
  estimate.nav.v_GI = yaw * estimate.nav.v_GI;

  const InitStateError error = initStateError(estimate, truthState(1.0));

  EXPECT_NEAR(error.tilt_deg, 0.0, 1e-9);
  EXPECT_NEAR(error.velocity_mps, 0.0, 1e-12);
}

TEST(InitStateError, MeasuresTheTilt) {
  ImuInitState estimate = groundTruthInit(truthState(1.0));
  estimate.nav.R_GI = Sophus::SO3d::rotX(2.0 * M_PI / 180.0) * estimate.nav.R_GI;

  EXPECT_NEAR(initStateError(estimate, truthState(1.0)).tilt_deg, 2.0, 1e-9);
}

}  // namespace
}  // namespace msckf
