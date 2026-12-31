// The landmark diagnosis: errors as seen from the device.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "filter_fixture.h"
#include "msckf/filter/landmark_error.h"
#include "msckf/filter/landmark_update.h"

namespace msckf::filter {
namespace {

// A state moved and turned as a whole, landmark included, knows the scene around it as well as before.
TEST(LandmarkErrors, IgnoreADriftOfTheWholeState) {
  Fixture fx = makeFixture(true);
  fx.state.P *= 1e-4;
  LandmarkStats stats;
  addLandmarkFromTrack(fx.state, *camera(), fx.track, UpdateOptions{}, &stats);
  ASSERT_EQ(stats.added, 1);
  const Sophus::SE3d drift(Sophus::SO3d::rotZ(0.3), Eigen::Vector3d(2.0, -1.0, 0.0));
  const NavState nav = fx.state.nav;
  NavState drifted_truth = nav;
  drifted_truth.R_GI = drift.so3() * nav.R_GI;
  drifted_truth.p_GI = drift * nav.p_GI;
  drifted_truth.v_GI = drift.so3() * nav.v_GI;
  std::vector<msckf::Landmark> points = fx.data.landmarks;
  std::vector<msckf::Landmark> drifted = points;
  for (msckf::Landmark& l : drifted) l.p_G = drift * l.p_G;

  const LandmarkError before = landmarkErrors(fx.state, nav, points).front();
  const LandmarkError after = landmarkErrors(fx.state, drifted_truth, drifted).front();

  EXPECT_NEAR(before.nees, after.nees, 1e-6);
  EXPECT_NEAR(before.range_error, after.range_error, 1e-9);
  EXPECT_NEAR(before.angle_deg, after.angle_deg, 1e-6);
}

// Changing the state by a small error must change the relative position as the claim's Jacobian says: with a
// covariance of that one error, its NEES is 1.
TEST(LandmarkErrors, NeesIsOneForAnErrorOfOneSigma) {
  Fixture fx = makeFixture(true);
  fx.state.P *= 1e-4;
  LandmarkStats stats;
  addLandmarkFromTrack(fx.state, *camera(), fx.track, UpdateOptions{}, &stats);
  ASSERT_EQ(stats.added, 1);
  Eigen::VectorXd dx = Eigen::VectorXd::Zero(fx.state.dim());
  for (int k = 0; k < fx.state.dim(); ++k) dx(k) = 1e-5 * std::sin(1.0 + k);
  FilterState truth = fx.state;
  truth.inject(dx);
  std::vector<msckf::Landmark> points = fx.data.landmarks;
  points.at(static_cast<size_t>(fx.track.id)).p_G = truth.landmarks().front().f.point();
  fx.state.P = dx * dx.transpose() + 1e-16 * Eigen::MatrixXd::Identity(dx.size(), dx.size());

  const LandmarkError error = landmarkErrors(fx.state, truth.nav, points).front();

  EXPECT_NEAR(error.nees, 1.0, 0.02);
  EXPECT_NEAR(std::abs(error.range_error), error.range_sigma, 0.02 * error.range_sigma);
}

}  // namespace
}  // namespace msckf::filter
