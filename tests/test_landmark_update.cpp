// Landmarks in the filter state: adding one uses its track exactly like the plain feature update, their
// measurement Jacobians are right and keep the unobservable directions, and removing one leaves the rest alone.

#include "filter_fixture.h"
#include "msckf/filter/landmark_update.h"
#include "msckf/filter/msckf.h"
#include "msckf/filter/observability.h"

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <vector>

namespace msckf::filter {
namespace {

// The initial covariance of the fixture is 1 m, 1 rad: scaled to a filter's usual one.
void tightenCovariance(FilterState& s) { s.P *= 1e-4; }

// The track with noise, so that the residual is not zero.
FeatureTrack noisy(FeatureTrack track) {
  for (size_t k = 0; k < track.uv.size(); ++k) {
    const double phase = static_cast<double>(k);
    track.uv[k] += Eigen::Vector2d(0.4 * std::sin(3.0 * phase), 0.4 * std::cos(5.0 * phase));
    camera()->unproject(track.uv[k], track.bearing[k]);
  }
  return track;
}

FeatureTrack lastObservation(const FeatureTrack& track) {
  return {track.id, {track.t_cam.back()}, {track.uv.back()}, {track.bearing.back()}};
}

// The fixture with its landmark added from the track.
Fixture withLandmark(bool fej) {
  Fixture fx = makeFixture(fej);
  tightenCovariance(fx.state);
  LandmarkStats stats;
  addLandmarkFromTrack(fx.state, *camera(), noisy(fx.track), UpdateOptions{}, &stats);
  EXPECT_EQ(stats.added, 1);
  return fx;
}

TEST(LandmarkUpdate, AddedAndRemovedEqualsPlainFeatureUpdate) {
  Fixture fx = makeFixture(true);
  tightenCovariance(fx.state);
  FilterState plain = fx.state;
  const FeatureTrack track = noisy(fx.track);
  LandmarkStats stats;

  const UpdateStats a = featureUpdate(plain, *camera(), {track}, UpdateOptions{});
  const UpdateStats b = addLandmarkFromTrack(fx.state, *camera(), track, UpdateOptions{}, &stats);
  ASSERT_EQ(fx.state.landmarks().size(), 1u);
  fx.state.removeLandmark(0);

  EXPECT_EQ(a.used, 1);
  EXPECT_NEAR(a.nis, b.nis, 1e-9);
  EXPECT_LT((plain.P - fx.state.P).norm(), 1e-10 * plain.P.norm());
  EXPECT_LT((plain.nav.p_GI - fx.state.nav.p_GI).norm(), 1e-10);
  EXPECT_LT((plain.nav.R_GI.inverse() * fx.state.nav.R_GI).log().norm(), 1e-10);
  EXPECT_LT((plain.clones()[2].p_GI - fx.state.clones()[2].p_GI).norm(), 1e-10);
}

// The state with the landmark equals the batch solution: a very uncertain landmark put into the state first, then
// every row of the track at once.
TEST(LandmarkUpdate, AddedCovarianceEqualsAnUninformedLandmarkUpdatedWithTheWholeTrack) {
  Fixture fx = makeFixture(true);
  tightenCovariance(fx.state);
  FilterState batch = fx.state;
  const FeatureTrack track = noisy(fx.track);
  UpdateStats update;
  const auto linearized = linearizeTrack(batch, *camera(), track, UpdateOptions{}, &update);
  ASSERT_TRUE(linearized);
  constexpr double kUninformed = 1e6;
  batch.addLandmark({track.id, linearized->f, linearized->f, 0},
                    {kUninformed * Eigen::Matrix3d::Identity(), Eigen::MatrixXd::Zero(3, batch.dim())});
  const int at = batch.landmarkIndex(0);
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(linearized->fj.r.size(), batch.dim());
  H.leftCols(at) = linearized->fj.H_x.leftCols(at);
  H.middleCols<3>(at) = linearized->fj.H_f;
  H.rightCols(batch.dim() - at - 3) = linearized->fj.H_x.rightCols(batch.dim() - at - 3);
  LandmarkStats stats;

  kalmanUpdate(batch, H, linearized->fj.r, 1.0);
  addLandmarkFromTrack(fx.state, *camera(), track, UpdateOptions{}, &stats);

  EXPECT_LT((batch.P - fx.state.P).norm(), 1e-5 * batch.P.norm());
  EXPECT_LT((batch.landmarks()[0].f.x - fx.state.landmarks()[0].f.x).norm(), 1e-6);
  EXPECT_LT((batch.nav.p_GI - fx.state.nav.p_GI).norm(), 1e-6);
}

// A step of the landmark along its own correction: the residual of the next observation moves by H dx.
TEST(LandmarkUpdate, InjectMovesTheLandmarkAlongItsJacobian) {
  Fixture fx = withLandmark(false);
  const FeatureTrack seen = lastObservation(fx.track);
  const size_t newest = fx.state.clones().size() - 1;
  FeatureJacobian before, after;
  ASSERT_TRUE(linearizeFeature(fx.state, *camera(), seen, {newest}, fx.state.landmarks()[0].f, &before));
  Eigen::VectorXd dx = Eigen::VectorXd::Zero(fx.state.dim());
  dx.segment<3>(fx.state.landmarkIndex(0)) << 1e-6, -2e-6, 1e-6;

  fx.state.inject(dx);

  ASSERT_TRUE(linearizeFeature(fx.state, *camera(), seen, {newest}, fx.state.landmarks()[0].f, &after));
  const Eigen::Vector2d predicted = before.H_f * dx.segment<3>(fx.state.landmarkIndex(0));
  EXPECT_LT((before.r - after.r - predicted).norm(), 1e-4 * predicted.norm());
}

TEST(LandmarkUpdate, ObservationReducesUncertaintyOfLandmarkAndPose) {
  Fixture fx = withLandmark(true);
  const Eigen::MatrixXd P = fx.state.P;
  const int l = fx.state.landmarkIndex(0), c = fx.state.cloneIndex(fx.state.clones().size() - 1);
  LandmarkStats stats;

  landmarkUpdate(fx.state, *camera(), {lastObservation(fx.track)}, UpdateOptions{}, &stats);

  EXPECT_EQ(stats.used, 1);
  EXPECT_LT((fx.state.P.block<3, 3>(l, l).trace()), (P.block<3, 3>(l, l).trace()));
  EXPECT_LT((fx.state.P.block<6, 6>(c, c).trace()), (P.block<6, 6>(c, c).trace()));
}

TEST(LandmarkUpdate, TrackingDriftLoosensOnlyTheDirectionOfTheLandmark) {
  Fixture fx = withLandmark(true);
  const Eigen::MatrixXd P = fx.state.P;
  const int l = fx.state.landmarkIndex(0);

  addTrackingDrift(fx.state, 1e-3);

  Eigen::MatrixXd expected = P;
  expected(l, l) += 1e-6;
  expected(l + 1, l + 1) += 1e-6;
  EXPECT_LT((fx.state.P - expected).norm(), 1e-15);
}

// With FEJ the whole life of a landmark keeps global position and yaw unobservable: a state whose covariance grows
// without bound along N keeps that growth through adding the landmark and through its updates.
TEST(LandmarkUpdate, FejKeepsUnobservableDirectionsUncertain) {
  Fixture fx = makeFixture(true);
  tightenCovariance(fx.state);
  // Move every estimate off its first estimate, as earlier updates would.
  fx.state.inject(1e-3 * Eigen::VectorXd::LinSpaced(fx.state.dim(), -1.0, 1.0));
  const Eigen::Vector3d z = Eigen::Vector3d::UnitZ();
  Eigen::MatrixXd N = Eigen::MatrixXd::Zero(fx.state.dim(), 4);
  for (size_t i = 0; i < fx.state.clones().size(); ++i) {
    const Clone& c = fx.state.clones()[i];
    const int at = fx.state.cloneIndex(i);
    N.block<3, 3>(at + 3, 0).setIdentity();
    N.block<3, 1>(at, 3) = c.R_GI_fej.inverse() * z;
    N.block<3, 1>(at + 3, 3) = z.cross(c.p_GI_fej);
  }
  constexpr double kUnknown = 100.0;
  fx.state.P += kUnknown * N * N.transpose();
  LandmarkStats stats;

  addLandmarkFromTrack(fx.state, *camera(), fx.track, UpdateOptions{}, &stats);
  ASSERT_EQ(stats.added, 1);
  fx.state.inject(1e-3 * Eigen::VectorXd::LinSpaced(fx.state.dim(), 1.0, -1.0));
  landmarkUpdate(fx.state, *camera(), {lastObservation(fx.track)}, UpdateOptions{}, &stats);

  ASSERT_EQ(stats.used, 1);
  const size_t newest = fx.state.clones().size() - 1;
  NavState x;
  x.R_GI = fx.state.clones()[newest].R_GI_fej;
  x.p_GI = fx.state.clones()[newest].p_GI_fej;
  const Eigen::MatrixXd N_pose = unobservableDirections(x, {fx.state.landmarks()[0].f_fej});
  // P must still contain kUnknown N N^T: P - kUnknown N N^T stays positive semidefinite (up to rounding).
  const int c = fx.state.cloneIndex(newest), l = fx.state.landmarkIndex(0);
  std::vector<int> columns;
  for (int k = 0; k < 6; ++k) columns.push_back(c + k);
  for (int k = 0; k < 3; ++k) columns.push_back(l + k);
  Eigen::MatrixXd N_kept(9, 4);
  N_kept << N_pose.topRows<6>(), N_pose.bottomRows<3>();
  const Eigen::MatrixXd rest = fx.state.P(columns, columns) - kUnknown * N_kept * N_kept.transpose();
  EXPECT_GT(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(rest).eigenvalues().minCoeff(), -1e-6);
}

TEST(LandmarkUpdate, RemovingALandmarkKeepsEveryOtherEntry) {
  Fixture fx = withLandmark(true);
  Landmark second = fx.state.landmarks()[0];
  second.id += 1;
  fx.state.addLandmark(second, {Eigen::Matrix3d::Identity(), Eigen::MatrixXd::Constant(3, fx.state.dim(), 0.5)});
  const Eigen::MatrixXd P = fx.state.P;
  const int l = fx.state.landmarkIndex(0), n = fx.state.dim();
  std::vector<int> kept;
  for (int k = 0; k < n; ++k) {
    if (k < l || k >= l + 3) kept.push_back(k);
  }

  fx.state.removeLandmark(0);

  EXPECT_EQ(fx.state.P, Eigen::MatrixXd(P(kept, kept)));
  ASSERT_EQ(fx.state.landmarks().size(), 1u);
  EXPECT_EQ(fx.state.landmarks()[0].id, second.id);
  EXPECT_EQ(fx.state.cloneIndex(0), l + 3);
}

TEST(LandmarkUpdate, UnseenLandmarkIsRemoved) {
  Fixture fx = withLandmark(true);
  LandmarkStats stats;

  removeLostLandmarks(fx.state, {fx.track.id}, &stats);
  EXPECT_EQ(stats.removed, 0);
  removeLostLandmarks(fx.state, {fx.track.id + 1}, &stats);

  EXPECT_EQ(stats.removed, 1);
  EXPECT_TRUE(fx.state.landmarks().empty());
}

TEST(LandmarkUpdate, OutlierIsRejectedAndRemovedAfterTwoInARow) {
  Fixture fx = withLandmark(true);
  const Eigen::MatrixXd P = fx.state.P;
  FeatureTrack outlier = lastObservation(fx.track);
  outlier.uv.front().x() += 50.0;
  LandmarkStats stats;

  landmarkUpdate(fx.state, *camera(), {outlier}, UpdateOptions{}, &stats);
  removeBadLandmarks(fx.state, LandmarkOptions{}, &stats);
  EXPECT_EQ(fx.state.P, P);
  EXPECT_EQ(fx.state.landmarks().size(), 1u);
  landmarkUpdate(fx.state, *camera(), {outlier}, UpdateOptions{}, &stats);
  removeBadLandmarks(fx.state, LandmarkOptions{}, &stats);

  EXPECT_EQ(stats.rejected_chi2, 2);
  EXPECT_TRUE(fx.state.landmarks().empty());
}

TEST(LandmarkUpdate, AcceptedObservationResetsTheRejections) {
  Fixture fx = withLandmark(true);
  const FeatureTrack good = lastObservation(fx.track);
  FeatureTrack outlier = good;
  outlier.uv.front().x() += 50.0;
  LandmarkStats stats;

  for (const FeatureTrack& seen : {outlier, good, outlier}) {
    landmarkUpdate(fx.state, *camera(), {seen}, UpdateOptions{}, &stats);
  }
  removeBadLandmarks(fx.state, LandmarkOptions{}, &stats);

  EXPECT_EQ(stats.rejected_chi2, 2);
  EXPECT_EQ(fx.state.landmarks().size(), 1u);
}

// The depth moved by half: with FEJ the Jacobians still use the first one, so the landmark goes.
TEST(LandmarkUpdate, LandmarkFarFromItsFirstEstimateIsRemovedWithFejOnly) {
  for (const bool fej : {true, false}) {
    Fixture fx = withLandmark(fej);
    Eigen::VectorXd dx = Eigen::VectorXd::Zero(fx.state.dim());
    dx(fx.state.landmarkIndex(0) + 2) = 0.5 * fx.state.landmarks()[0].f.x.z();
    fx.state.inject(dx);
    LandmarkStats stats;

    removeBadLandmarks(fx.state, LandmarkOptions{}, &stats);

    EXPECT_EQ(fx.state.landmarks().size(), fej ? 0u : 1u);
  }
}

// The velocity in the IMU frame does not depend on the yaw, so an unknown yaw does not count against it.
TEST(Settling, BodyVelocitySigmaIgnoresYawUncertainty) {
  using namespace imu_err;
  Fixture fx = makeFixture(true);
  FilterState& s = fx.state;
  s.P.setZero();
  s.P.block<3, 3>(kV, kV) = 0.04 * Eigen::Matrix3d::Identity();
  EXPECT_NEAR(s.bodyVelocitySigma(), 0.2, 1e-12);
  Eigen::VectorXd yaw = Eigen::VectorXd::Zero(s.dim());
  yaw.segment<3>(kTheta) = s.nav.R_GI.inverse() * Eigen::Vector3d::UnitZ();
  yaw.segment<3>(kV) = Eigen::Vector3d::UnitZ().cross(s.nav.v_GI);

  s.P += yaw * yaw.transpose();

  EXPECT_NEAR(s.bodyVelocitySigma(), 0.2, 1e-9);
}

TEST(Settling, ResetFirstEstimatesGivesTheJacobiansWithoutFej) {
  Fixture fx = withLandmark(true);
  fx.state.inject(1e-2 * Eigen::VectorXd::LinSpaced(fx.state.dim(), -1.0, 1.0));

  fx.state.resetFirstEstimates();

  EXPECT_EQ(fx.state.nav_fej.v_GI, fx.state.nav.v_GI);
  EXPECT_EQ(fx.state.landmarks()[0].f_fej.x, fx.state.landmarks()[0].f.x);
  for (const Clone& c : fx.state.clones()) {
    EXPECT_EQ(c.p_GI_fej, c.p_GI);
    EXPECT_EQ(c.R_GI_fej.matrix(), c.R_GI.matrix());
  }
}

// 3 s at rest with a wrong initial velocity: the zero-velocity update corrects it.
std::vector<FrameResult> runAtRest(const MsckfOptions& options) {
  ImuInitState init;
  init.nav.v_GI = Eigen::Vector3d(0.2, -0.1, 0.2);
  init.P = 1e-2 * Matrix15d::Identity();
  Msckf filter(camera(), init, Sophus::SO3d(), Eigen::Vector3d::Zero(), 0.0,
               1e-6 * Eigen::Matrix<double, 7, 7>::Identity(), options);
  for (int k = 0; k <= 640; ++k) filter.addImu({k / 200.0, Eigen::Vector3d::Zero(), Eigen::Vector3d(0.0, 0.0, 9.81)});
  std::vector<FeatureObservation> obs;
  for (int k = 0; k < 40; ++k) obs.push_back({k, Eigen::Vector2d(100.0 + 70.0 * (k % 8), 80.0 + 70.0 * (k / 8))});
  std::vector<FrameResult> out;
  for (int f = 1; f <= 60; ++f) out.push_back(filter.addImage(f / 20.0, obs));
  return out;
}

// Runs the whole filter on a simulated walk and returns the images' results.
std::vector<FrameResult> runMsckf(const MsckfOptions& options) {
  SimConfig c = defaultSimConfig(Scenario::kHandheld);
  c.duration = 5.0;
  const auto cam = camera();
  const Simulator sim(c, makeScenario(Scenario::kHandheld, 6.0, 7), cam);
  const SimData d = sim.run();
  ImuInitState init;
  init.t = d.frames[20].t_cam + c.time_offset;
  init.nav = sim.trueState(init.t);
  init.P = 1e-4 * Matrix15d::Identity();
  Msckf filter(cam, init, c.R_IC, c.p_IC, c.time_offset, 1e-8 * Eigen::Matrix<double, 7, 7>::Identity(), options);
  for (const ImuSample& s : d.imu) filter.addImu(s);
  std::vector<FrameResult> out;
  for (size_t f = 21; f + 2 < d.frames.size(); ++f) {
    std::vector<FeatureObservation> obs;
    for (const Observation& o : d.frames[f].observations) obs.push_back({o.landmark_id, o.uv});
    out.push_back(filter.addImage(d.frames[f].t_cam, obs));
  }
  return out;
}

TEST(Landmarks, FilterFillsTheStateUpToTheLimitAndUsesThem) {
  MsckfOptions options;
  options.landmarks.max_landmarks = 5;

  const std::vector<FrameResult> results = runMsckf(options);

  int most = 0, used = 0;
  for (const FrameResult& r : results) {
    most = std::max(most, r.landmarks.in_state);
    used += r.landmarks.used;
  }
  EXPECT_EQ(most, 5);
  EXPECT_GT(used, 50);
}

TEST(Landmarks, FilterWithTrackingDriftIsLessSureOfThePose) {
  MsckfOptions options;
  options.landmarks.max_landmarks = 30;
  const double without = runMsckf(options).back().cov_pose.trace();

  options.landmarks.drift_px = 1.0;
  const double with = runMsckf(options).back().cov_pose.trace();

  EXPECT_GT(with, 1.05 * without);
}

TEST(Settling, NoLandmarkBeforeAWholeWindowOfSettledImages) {
  MsckfOptions options;
  options.landmarks.max_landmarks = 5;
  options.settled_velocity_sigma = 10.0;  // always below: only the count of images matters

  const std::vector<FrameResult> results = runMsckf(options);

  for (int k = 0; k < options.max_clones; ++k) {
    EXPECT_FALSE(results[static_cast<size_t>(k)].settled);
    EXPECT_EQ(results[static_cast<size_t>(k)].landmarks.added, 0);
  }
  EXPECT_TRUE(results[static_cast<size_t>(options.max_clones)].settled);
}

TEST(Settling, NeverSettledIsTheFilterWithoutFej) {
  MsckfOptions unsettled, no_fej;
  unsettled.settled_velocity_sigma = 0.0;
  no_fej.state.fej = false;

  const Sophus::SE3d a = runMsckf(unsettled).back().T_GI, b = runMsckf(no_fej).back().T_GI;

  EXPECT_LT((a.translation() - b.translation()).norm(), 1e-12);
}

TEST(Settling, NeverSettledIsTheFilterWithoutFejDuringAStop) {
  MsckfOptions unsettled, no_fej;
  unsettled.settled_velocity_sigma = 0.0;
  no_fej.state.fej = false;

  const std::vector<FrameResult> a = runAtRest(unsettled), b = runAtRest(no_fej);

  ASSERT_TRUE(a.back().zero_velocity);
  for (size_t k = 0; k < a.size(); ++k) {
    EXPECT_LT((a[k].cov_pose - b[k].cov_pose).norm(), 1e-9 * b[k].cov_pose.norm()) << "image " << k;
  }
}

TEST(Settling, HeldImageReportsTheFiltersOwnState) {
  MsckfOptions options;
  options.settled_velocity_sigma = 0.0;

  const FrameResult held = runAtRest(options).back();

  ASSERT_TRUE(held.zero_velocity);
  EXPECT_FALSE(held.settled);
  EXPECT_GT(held.velocity_sigma, 0.0);
}

TEST(Settling, UnsettledFilterAddsNoLandmark) {
  MsckfOptions options;
  options.landmarks.max_landmarks = 5;
  options.settled_velocity_sigma = 0.0;

  for (const FrameResult& r : runMsckf(options)) EXPECT_EQ(r.landmarks.added, 0);
}

}  // namespace
}  // namespace msckf::filter
