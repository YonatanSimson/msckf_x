// Zero-velocity update: when the device counts as standing still, and what the update does to the state.

#include <gtest/gtest.h>

#include "msckf/core/constants.h"
#include "msckf/filter/zero_velocity.h"

#include <Eigen/Cholesky>

#include <cmath>
#include <vector>

namespace msckf::filter {
namespace {

constexpr double kPixelsPerRadian = 450.0;
const Eigen::Vector3d kGyroBias(0.01, -0.02, 0.03);
const Eigen::Vector3d kAccBias(0.05, 0.02, -0.03);

NavState tiltedNav() {
  NavState nav;
  nav.R_GI = Sophus::SO3d::exp(Eigen::Vector3d(0.2, -0.1, 0.7));
  nav.p_GI = Eigen::Vector3d(1, 2, 3);
  return nav;
}

// Noise-free readings of a device standing still at tiltedNav(), 200 Hz over [0, duration].
std::vector<ImuSample> stillImu(double duration) {
  std::vector<ImuSample> imu;
  const Eigen::Vector3d acc = tiltedNav().R_GI.inverse() * -kGravity + kAccBias;
  for (int i = 0; i <= std::lround(duration * 200.0); ++i) imu.push_back({i / 200.0, kGyroBias, acc});
  return imu;
}

// 20 features turned by a number of pixels, their ids from first_id on.
InitFrame shiftedFrame(double t, double pixels, int64_t first_id = 0) {
  InitFrame frame;
  frame.t = t;
  for (int64_t id = first_id; id < first_id + 20; ++id) {
    const double angle = 0.02 * static_cast<double>(id) + pixels / kPixelsPerRadian;
    frame.bearings.emplace_back(id, Eigen::Vector3d(std::sin(angle), 0.0, std::cos(angle)));
  }
  return frame;
}

// Images at 20 Hz over [0, duration]; the features turn by pixels_per_second.
StationarityDetector detectorAfter(double duration, double pixels_per_second) {
  StationarityDetector detector(ZeroVelocityOptions{}, kPixelsPerRadian);
  for (int i = 0; i <= std::lround(duration * 20.0); ++i) {
    detector.addFrame(shiftedFrame(i / 20.0, pixels_per_second * i / 20.0));
  }
  return detector;
}

// How many of the 20 Hz images over [0, duration] count as still, the features creeping by pixels_per_second.
int imagesHeld(double duration, double pixels_per_second) {
  const std::vector<ImuSample> imu = stillImu(duration);
  StationarityDetector detector(ZeroVelocityOptions{}, kPixelsPerRadian);
  int held = 0;
  for (int i = 0; i <= std::lround(duration * 20.0); ++i) {
    detector.addFrame(shiftedFrame(i / 20.0, pixels_per_second * i / 20.0));
    held += detector.isStationary(imu, kAccBias) ? 1 : 0;
  }
  return held;
}

FilterState stateAt(const NavState& nav, bool fej) {
  ImuInitState init;
  init.nav = nav;
  init.gyro_bias = kGyroBias;
  init.acc_bias = kAccBias;
  init.P = Matrix15d::Identity() * 1e-2;
  StateOptions options;
  options.fej = fej;
  return FilterState(init, Sophus::SO3d(), Eigen::Vector3d::Zero(), 0.0, options,
                     Eigen::Matrix<double, 7, 7>::Identity() * 1e-4);
}

TEST(StationarityDetector, AcceptsAStillDevice) {
  EXPECT_TRUE(detectorAfter(2.0, 0.0).isStationary(stillImu(2.0), kAccBias));
}

TEST(StationarityDetector, RefusesBeforeTheWindowIsCovered) {
  EXPECT_FALSE(detectorAfter(0.5, 0.0).isStationary(stillImu(0.5), kAccBias));
}

TEST(StationarityDetector, RefusesConstantVelocityThatOnlyTheImagesShow) {
  EXPECT_FALSE(detectorAfter(2.0, 5.0).isStationary(stillImu(2.0), kAccBias));
}

// Accelerometer of a still device whose motors shake it by +-amplitude, sample by sample.
std::vector<ImuSample> vibratingImu(double duration, double amplitude) {
  std::vector<ImuSample> imu = stillImu(duration);
  for (size_t i = 0; i < imu.size(); ++i) imu[i].acc.x() += i % 2 == 0 ? amplitude : -amplitude;
  return imu;
}

TEST(StationarityDetector, AcceptsIdlingMotors) {
  EXPECT_TRUE(detectorAfter(2.0, 0.0).isStationary(vibratingImu(2.0, 1.4), kAccBias));
}

// In fast travel the near points are gone within the window; one far point stays where it was.
TEST(StationarityDetector, OneFarPointIsNoRest) {
  StationarityDetector detector(ZeroVelocityOptions{}, kPixelsPerRadian);
  for (int i = 0; i <= 40; ++i) {
    InitFrame frame = shiftedFrame(i / 20.0, 0.0);
    for (std::size_t k = 1; k < frame.bearings.size(); ++k) frame.bearings[k].first += 1000 * (i + 1);
    detector.addFrame(frame);
  }

  EXPECT_FALSE(detector.imagesRest());
}

TEST(StationarityDetector, SeesRestInTheImagesButNotInTravel) {
  EXPECT_TRUE(detectorAfter(2.0, 0.0).imagesRest());
  EXPECT_FALSE(detectorAfter(2.0, 20.0).imagesRest());
  EXPECT_FALSE(detectorAfter(0.2, 0.0).imagesRest());
}

// A slow swell: its mean over an image interval changes, though the device stands.
TEST(StationarityDetector, StaysInAStopWhileVibrationSwells) {
  std::vector<ImuSample> imu = stillImu(4.0);
  for (ImuSample& s : imu) s.acc.x() += 0.1 * std::sin(2.0 * M_PI * 3.1 * s.t) * std::sin(2.0 * M_PI * 0.7 * s.t);
  StationarityDetector detector(ZeroVelocityOptions{}, kPixelsPerRadian);

  int refused = 0;
  for (int i = 0; i <= 80; ++i) {
    detector.addFrame(shiftedFrame(i / 20.0, 0.0));
    refused += i >= 20 && !detector.isStationary(imu, kAccBias) ? 1 : 0;
  }

  EXPECT_EQ(refused, 0);
}

// 1 m/s^2 from 3 s on. The images may take half a second to show it; until then the readings must not get used to it.
TEST(StationarityDetector, DoesNotTakeADepartureForVibration) {
  std::vector<ImuSample> imu = stillImu(3.5);
  for (ImuSample& s : imu) s.acc.x() += s.t >= 3.0 ? 1.0 : 0.0;
  StationarityDetector detector = detectorAfter(3.0, 0.0);

  int held = 0;
  for (int i = 1; i <= 10; ++i) {
    detector.addFrame(shiftedFrame(3.0 + i / 20.0, 0.0));
    held += detector.isStationary(imu, kAccBias) ? 1 : 0;
  }

  EXPECT_EQ(held, 0);
}

TEST(StationarityDetector, RefusesStrongAcceleration) {
  EXPECT_FALSE(detectorAfter(2.0, 0.0).isStationary(vibratingImu(2.0, 3.0), kAccBias));
}

TEST(StationarityDetector, RefusesWhenMostTracksAreNew) {
  StationarityDetector detector = detectorAfter(2.0, 0.0);
  InitFrame frame;
  frame.t = 2.05;
  for (int64_t id = 15; id < 40; ++id) {  // 5 of 25 tracks survive, unmoved
    const double angle = 0.02 * static_cast<double>(id);
    frame.bearings.emplace_back(id, Eigen::Vector3d(std::sin(angle), 0.0, std::cos(angle)));
  }
  detector.addFrame(std::move(frame));

  EXPECT_FALSE(detector.isStationary(stillImu(2.1), kAccBias));
}

TEST(StationarityDetector, RefusesTheFirstImageOfADeparture) {
  std::vector<ImuSample> imu = stillImu(2.0);
  for (ImuSample& s : imu) {
    if (s.t > 1.95) s.acc.x() += 0.2;
  }

  EXPECT_FALSE(detectorAfter(2.0, 0.0).isStationary(imu, kAccBias));
}

// A drone idling on a table: the images swing by +-1.2 px at 3 Hz.
TEST(StationarityDetector, AcceptsAShakeThatAveragesOut) {
  StationarityDetector detector(ZeroVelocityOptions{}, kPixelsPerRadian);
  for (int i = 0; i <= 40; ++i) detector.addFrame(shiftedFrame(i / 20.0, 1.2 * std::sin(2.0 * M_PI * 3.0 * i / 20.0)));

  EXPECT_TRUE(detector.isStationary(stillImu(2.0), kAccBias));
}

TEST(StationarityDetector, RefusesAShakeBeyondItsLimit) {
  StationarityDetector detector(ZeroVelocityOptions{}, kPixelsPerRadian);
  for (int i = 0; i <= 40; ++i) detector.addFrame(shiftedFrame(i / 20.0, i % 2 == 0 ? 2.0 : -2.0));

  EXPECT_FALSE(detector.isStationary(stillImu(2.0), kAccBias));
}

// A cart at 0.05 m/s in front of a scene 20 m away.
TEST(StationarityDetector, NeverHoldsASlowCart) { EXPECT_EQ(imagesHeld(10.0, 1.15), 0); }

// A creep that loses a feature every 0.1 s, so that none lasts longer than 2 s.
TEST(StationarityDetector, BoundsCreepThatKeepsLosingFeatures) {
  const std::vector<ImuSample> imu = stillImu(20.0);
  StationarityDetector detector(ZeroVelocityOptions{}, kPixelsPerRadian);
  int held = 0;
  for (int i = 0; i <= 400; ++i) {
    detector.addFrame(shiftedFrame(i / 20.0, 0.6 * i / 20.0, i / 2));
    held += detector.isStationary(imu, kAccBias) ? 1 : 0;
  }

  EXPECT_LT(held, 401 / 2);
}

// Rest, then 0.6 m/s^2 in front of a scene 20 m away: 0.5 s after the start the images have moved by 1.7 px.
TEST(StationarityDetector, ReleasesADepartureWithinHalfASecond) {
  StationarityDetector detector = detectorAfter(3.0, 0.0);
  for (int i = 1; i <= 10; ++i) detector.addFrame(shiftedFrame(3.0 + i / 20.0, 6.75 * std::pow(i / 20.0, 2)));

  EXPECT_FALSE(detector.isStationary(stillImu(3.5), kAccBias));
}

// The same 0.6 px displacement extends to 1.2 px over a new window, and to 0.8 px over the longer stop.
TEST(StationarityDetector, StaysInAStopItWouldNotEnter) {
  const std::vector<ImuSample> imu = stillImu(4.0);
  StationarityDetector stopped = detectorAfter(1.5, 0.0), arriving(ZeroVelocityOptions{}, kPixelsPerRadian);
  for (int i = 0; i <= 10; ++i) arriving.addFrame(shiftedFrame(0.5 + i / 20.0, 0.0));
  for (int i = 1; i <= 10; ++i) {
    stopped.addFrame(shiftedFrame(1.5 + i / 20.0, 0.6));
    arriving.addFrame(shiftedFrame(1.0 + i / 20.0, 0.6));
  }

  EXPECT_TRUE(stopped.isStationary(imu, kAccBias));
  EXPECT_FALSE(arriving.isStationary(imu, kAccBias));
}

TEST(StationarityDetector, BoundsCreepTooSlowForOneWindow) {
  const std::vector<ImuSample> imu = stillImu(20.0);
  int held = 0;
  for (int i = 40; i <= 400; i += 1) held += detectorAfter(i / 20.0, 0.8).isStationary(imu, kAccBias) ? 1 : 0;

  EXPECT_LT(held, 361 / 2);
}

TEST(ZeroVelocityUpdate, LeavesTheTrueStateUnchanged) {
  FilterState s = stateAt(tiltedNav(), true);

  ASSERT_TRUE(zeroVelocityUpdate(s, stillImu(0.05), 0.05, ImuNoise{}, ZeroVelocityOptions{}));

  EXPECT_DOUBLE_EQ(s.t, 0.05);
  EXPECT_NEAR((s.nav.p_GI - tiltedNav().p_GI).norm(), 0.0, 1e-12);
  EXPECT_NEAR((s.nav.R_GI.inverse() * tiltedNav().R_GI).log().norm(), 0.0, 1e-12);
  EXPECT_NEAR(s.nav.v_GI.norm(), 0.0, 1e-12);
}

TEST(ZeroVelocityUpdate, RemovesAVelocityErrorAndTheTilt) {
  NavState wrong = tiltedNav();
  wrong.v_GI = Eigen::Vector3d(0.05, -0.05, 0.02);
  wrong.R_GI = Sophus::SO3d::rotX(0.02) * wrong.R_GI;
  FilterState s = stateAt(wrong, false);
  const std::vector<ImuSample> imu = stillImu(1.0);

  for (int i = 1; i <= 20; ++i) ASSERT_TRUE(zeroVelocityUpdate(s, imu, i * 0.05, ImuNoise{}, ZeroVelocityOptions{}));

  const Eigen::Vector3d force = s.nav.R_GI.inverse() * -kGravity + s.acc_bias;
  EXPECT_LT(s.nav.v_GI.norm(), 1e-3);
  EXPECT_NEAR((force - imu.back().acc).norm(), 0.0, 2e-3);
}

TEST(ZeroVelocityUpdate, StopsAStateThatMovesFast) {
  NavState moving = tiltedNav();
  moving.v_GI = Eigen::Vector3d(2.0, 0.0, 0.0);
  FilterState s = stateAt(moving, true);
  const std::vector<ImuSample> imu = stillImu(1.0);

  for (int i = 1; i <= 20; ++i) ASSERT_TRUE(zeroVelocityUpdate(s, imu, i * 0.05, ImuNoise{}, ZeroVelocityOptions{}));

  EXPECT_LT(s.nav.v_GI.norm(), 0.03);
}

TEST(ZeroVelocityUpdate, CorrectsAnOverconfidentVelocity) {
  NavState wrong = tiltedNav();
  wrong.v_GI = Eigen::Vector3d(0.1, 0.0, 0.0);
  FilterState s = stateAt(wrong, true);
  s.P *= 1e-4;  // 1 mm/s sigma, 100 times smaller than the error
  const std::vector<ImuSample> imu = stillImu(15.0);

  for (int i = 1; i <= 300; ++i) ASSERT_TRUE(zeroVelocityUpdate(s, imu, i * 0.05, ImuNoise{}, ZeroVelocityOptions{}));

  EXPECT_LT(s.nav.v_GI.norm(), 0.03);
}

// The unobservable yaw direction at the linearization point gains no information, although it moves.
TEST(ZeroVelocityUpdate, AddsNoYawInformationWhenTheFirstEstimateMoves) {
  using namespace imu_err;
  NavState moving = tiltedNav();
  moving.v_GI = Eigen::Vector3d(0.3, -0.1, 0.0);
  FilterState s = stateAt(moving, true);
  const Eigen::Vector3d z = Eigen::Vector3d::UnitZ();
  Eigen::VectorXd n = Eigen::VectorXd::Zero(s.dim());
  n.segment<3>(kTheta) = moving.R_GI.inverse() * z;
  n.segment<3>(kP) = z.cross(moving.p_GI);
  n.segment<3>(kV) = z.cross(moving.v_GI);
  const double before = n.dot(s.P.ldlt().solve(n));

  ASSERT_TRUE(zeroVelocityUpdate(s, stillImu(0.05), 0.05, ImuNoise{}, ZeroVelocityOptions{}));

  EXPECT_LE(n.dot(s.P.ldlt().solve(n)), before * (1.0 + 1e-9));
}

TEST(ZeroVelocityUpdate, KeepsTheVelocityUncertaintyOfTheResidualMotion) {
  FilterState s = stateAt(tiltedNav(), true);
  const std::vector<ImuSample> imu = stillImu(10.0);

  for (int i = 1; i <= 200; ++i) ASSERT_TRUE(zeroVelocityUpdate(s, imu, i * 0.05, ImuNoise{}, ZeroVelocityOptions{}));

  EXPECT_GT(std::sqrt(s.P(imu_err::kV, imu_err::kV)), 0.5 * ZeroVelocityOptions{}.velocity_sigma);
}

// Yaw about gravity stays unobserved: the information of the update has none of it.
TEST(ZeroVelocityUpdate, DoesNotReduceTheYawUncertainty) {
  FilterState s = stateAt(tiltedNav(), true);
  const Eigen::Vector3d up = tiltedNav().R_GI.inverse() * Eigen::Vector3d::UnitZ();
  const double before = up.dot(s.P.topLeftCorner<3, 3>() * up);

  ASSERT_TRUE(zeroVelocityUpdate(s, stillImu(0.05), 0.05, ImuNoise{}, ZeroVelocityOptions{}));

  EXPECT_NEAR(up.dot(s.P.topLeftCorner<3, 3>() * up), before, 1e-12);
}

TEST(ZeroVelocityUpdate, KeepsTheFirstEstimateLinearizationPoint) {
  NavState wrong = tiltedNav();
  wrong.v_GI = Eigen::Vector3d(0.05, 0.0, 0.0);
  FilterState s = stateAt(wrong, true);

  ASSERT_TRUE(zeroVelocityUpdate(s, stillImu(0.05), 0.05, ImuNoise{}, ZeroVelocityOptions{}));

  EXPECT_EQ(s.nav_fej.v_GI, wrong.v_GI);
  EXPECT_TRUE(s.Phi_last.isIdentity());
}

}  // namespace
}  // namespace msckf::filter
