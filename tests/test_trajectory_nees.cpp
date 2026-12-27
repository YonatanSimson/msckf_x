// NEES of an estimate against a ground truth in another yaw and position frame.

#include <gtest/gtest.h>

#include "msckf/eval/trajectory_nees.h"

#include <cmath>

namespace msckf::eval {
namespace {

const Sophus::SE3d kFrame(Sophus::SO3d::rotZ(1.2), Eigen::Vector3d(3.0, -2.0, 0.5));  // estimate's from the truth's

Trajectory tiltedTruth() {
  Trajectory truth;
  for (int k = 0; k <= 100; ++k) {
    const double t = 0.01 * k;
    truth.push_back({t, Sophus::SE3d(Sophus::SO3d::rotX(0.3) * Sophus::SO3d::rotZ(t), Eigen::Vector3d(t, 2 * t, 0.0))});
  }
  return truth;
}

TEST(TrajectoryNees, IgnoresTheFreeYawAndPosition) {
  const Trajectory truth = tiltedTruth();
  TrajectoryNees nees(truth);
  nees.evaluate(truth[0].t, kFrame * truth[0].T_GI, Matrix6d::Identity());

  const auto n = nees.evaluate(truth[80].t, kFrame * truth[80].T_GI, Matrix6d::Identity());

  ASSERT_TRUE(n);
  EXPECT_NEAR(n->pose.pose, 0.0, 1e-18);
}

TEST(TrajectoryNees, ScalesALaterPositionErrorByItsSigma) {
  const Trajectory truth = tiltedTruth();
  TrajectoryNees nees(truth);
  nees.evaluate(truth[0].t, kFrame * truth[0].T_GI, Matrix6d::Identity());
  const Sophus::SE3d drift(Sophus::SO3d(), Eigen::Vector3d(0.2, 0.0, 0.0));

  const auto n = nees.evaluate(truth[80].t, drift * kFrame * truth[80].T_GI, 0.01 * Matrix6d::Identity());

  ASSERT_TRUE(n);
  EXPECT_NEAR(n->pose.position, 4.0, 1e-9);
}

// Tilted estimate, sigma 0.01 rad about the body x and y axes and 0.02 rad about z.
Matrix6d anisotropicCovariance() {
  Eigen::Matrix<double, 6, 1> sigma;
  sigma << 0.01, 0.01, 0.02, 1.0, 1.0, 1.0;
  return sigma.cwiseAbs2().asDiagonal();
}

TEST(AttitudeNees, PutsARotationAboutGravityIntoTheYaw) {
  const Sophus::SE3d T_est(Sophus::SO3d::rotX(M_PI / 2.0), Eigen::Vector3d::Zero());  // body y is up

  const Sophus::SE3d yaw(Sophus::SO3d::rotZ(0.03), Eigen::Vector3d::Zero());

  const AttitudeNees n = attitudeNees(T_est, anisotropicCovariance(), yaw * T_est);

  EXPECT_NEAR(n.yaw, 9.0, 1e-9);
  EXPECT_NEAR(n.yaw_error, 0.03, 1e-12);
  EXPECT_NEAR(n.tilt, 0.0, 1e-18);
}

TEST(AttitudeNees, PutsARotationAboutAHorizontalAxisIntoTheTilt) {
  const Sophus::SE3d T_est(Sophus::SO3d::rotX(M_PI / 2.0), Eigen::Vector3d::Zero());  // body z is horizontal
  const Sophus::SE3d tilt(Sophus::SO3d::rotY(0.04), Eigen::Vector3d::Zero());

  const AttitudeNees n = attitudeNees(T_est, anisotropicCovariance(), tilt * T_est);

  EXPECT_NEAR(n.tilt, 4.0, 1e-9);
  EXPECT_NEAR(n.tilt_error, 0.04, 1e-12);
  EXPECT_NEAR(n.yaw, 0.0, 1e-18);
}

TEST(AttitudeNees, IsInfiniteForANegativeVariance) {
  Matrix6d cov = Matrix6d::Identity();
  cov(2, 2) = -1.0;
  const Sophus::SE3d T_true(Sophus::SO3d::rotZ(0.1), Eigen::Vector3d::Zero());

  const AttitudeNees n = attitudeNees(Sophus::SE3d(), cov, T_true);

  EXPECT_TRUE(std::isinf(n.yaw));
}

TEST(TrajectoryNees, HasNoValueOutsideTheGroundTruth) {
  TrajectoryNees nees(tiltedTruth());

  EXPECT_FALSE(nees.evaluate(5.0, Sophus::SE3d(), Matrix6d::Identity()));
}

}  // namespace
}  // namespace msckf::eval
