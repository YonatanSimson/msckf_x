// When the filter counts as settled after a start at rest: only once the device has moved away.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "filter_fixture.h"
#include "msckf/filter/msckf.h"

namespace msckf::filter {
namespace {

constexpr double kGravity = 9.81;
constexpr double kRestTime = 2.0;     // s
constexpr double kSwayRate = 2.5;     // rad/s
constexpr double kHopInterval = 4.0;  // s, a hop of 1 s and a stop
constexpr double kDuration = 8.0;     // s

// How the device leaves its rest: from kRestTime on, with constant rates.
struct Departure {
  double acceleration = 0.0;  // m/s^2, along x
  double turn_rate = 0.0;     // rad/s, about z
  double sway = 0.0;          // m, to and fro along x: 1.3 times this to either side, starting at zero velocity
  double hop = 0.0;           // m along x in 1 s, then a stop, every kHopInterval
};

// Hops done by a time after the rest, with a part of one: smooth, at zero velocity on both ends.
double hopsDone(double moving) {
  const double started = std::floor(moving / kHopInterval);
  const double u = std::min(1.0, moving - started * kHopInterval);
  return started + u - std::sin(2.0 * M_PI * u) / (2.0 * M_PI);
}

double hopAcceleration(double moving) {
  const double u = moving - std::floor(moving / kHopInterval) * kHopInterval;
  return u < 1.0 ? 2.0 * M_PI * std::sin(2.0 * M_PI * u) : 0.0;
}

Sophus::SE3d poseAt(const Departure& d, double t) {
  const double moving = std::max(0.0, t - kRestTime);
  const double phase = kSwayRate * moving;
  const double x = 0.5 * d.acceleration * moving * moving + d.sway * (std::sin(phase) - 0.5 * std::sin(2.0 * phase)) +
                   d.hop * hopsDone(moving);
  return {Sophus::SO3d::rotZ(d.turn_rate * moving), Eigen::Vector3d(x, 0.0, 0.0)};
}

ImuSample imuAt(const Departure& d, double t) {
  if (t < kRestTime) return {t, Eigen::Vector3d::Zero(), Eigen::Vector3d(0.0, 0.0, kGravity)};
  const double phase = kSwayRate * (t - kRestTime);
  const double swaying = d.sway * kSwayRate * kSwayRate * (2.0 * std::sin(2.0 * phase) - std::sin(phase));
  const Eigen::Vector3d force(d.acceleration + swaying + d.hop * hopAcceleration(t - kRestTime), 0.0, kGravity);
  return {t, Eigen::Vector3d(0.0, 0.0, d.turn_rate), poseAt(d, t).so3().inverse() * force};
}

// A field of points in front of the upward-looking camera, at depths of 3 to 6 m.
std::vector<FeatureObservation> observe(const CameraModel& cam, const Sophus::SE3d& T_GC) {
  std::vector<FeatureObservation> out;
  for (int k = 0; k < 169; ++k) {
    const Eigen::Vector3d p_G(0.5 * (k % 13 - 6), 0.5 * (k / 13 - 6), 3.0 + k % 4);
    Eigen::Vector2d uv;
    if (cam.project(T_GC.inverse() * p_G, uv)) out.push_back({k, uv});
  }
  return out;
}

struct TimedResult {
  double t;
  FrameResult frame;
};

// The filter on noise-free data: kRestTime at rest, then the departure, for `duration` s in all.
std::vector<TimedResult> runFromRest(const Departure& departure, const MsckfOptions& options, double duration = 5.0) {
  ImuInitState init;
  init.P = 1e-4 * Matrix15d::Identity();
  const CameraModelPtr cam = camera();
  Msckf filter(cam, init, Sophus::SO3d(), Eigen::Vector3d::Zero(), 0.0, 1e-8 * Eigen::Matrix<double, 7, 7>::Identity(),
               options);
  for (int k = 0; k <= 200.0 * duration + 40; ++k) filter.addImu(imuAt(departure, k / 200.0));
  std::vector<TimedResult> out;
  for (int f = 1; f <= 20.0 * duration; ++f) {
    const double t = f / 20.0;
    out.push_back({t, filter.addImage(t, observe(*cam, poseAt(departure, t)))});
  }
  return out;
}

MsckfOptions waitingFor(double travel_m) {
  MsckfOptions options;
  options.landmarks.max_landmarks = 20;
  options.settled_velocity_sigma = 0.2;
  options.settled_travel_m = travel_m;
  return options;
}

// Distance to the start at the first settled image; negative without one.
double travelWhenSettled(const Departure& departure, const std::vector<TimedResult>& results) {
  for (const TimedResult& r : results) {
    if (r.frame.settled) return poseAt(departure, r.t).translation().norm();
  }
  return -1.0;
}

TEST(SettledTravel, WithoutItTheFilterSettlesBeforeItHasMovedMuch) {
  const Departure takeoff{1.0, 0.0, 0.0, 0.0};

  const double travel = travelWhenSettled(takeoff, runFromRest(takeoff, waitingFor(0.0)));

  EXPECT_GE(travel, 0.0);
  EXPECT_LT(travel, 0.5);
}

TEST(SettledTravel, SettlesAfterTakeoffOnceFarEnough) {
  const Departure takeoff{1.0, 0.0, 0.0, 0.0};

  const double travel = travelWhenSettled(takeoff, runFromRest(takeoff, waitingFor(1.0)));

  EXPECT_NEAR(travel, 1.0, 0.15);  // at up to 1.5 m/s, 7.5 cm per image
}

TEST(SettledTravel, NoLandmarkBeforeEnoughMotionAndSomeAfter) {
  const Departure takeoff{1.0, 0.0, 0.0, 0.0};

  const std::vector<TimedResult> results = runFromRest(takeoff, waitingFor(1.0));

  for (const TimedResult& r : results) {
    if (!r.frame.settled) EXPECT_EQ(r.frame.landmarks.added, 0) << "at " << r.t << " s";
  }
  EXPECT_GT(results.back().frame.landmarks.in_state, 0);
}

// Never more than 0.4 m from the start, but the two ends are 0.8 m apart: enough of a baseline.
TEST(SettledTravel, MovingToAndFroCounts) {
  const Departure sway{0.0, 0.0, 0.3, 0.0};

  const std::vector<TimedResult> results = runFromRest(sway, waitingFor(0.5));

  EXPECT_TRUE(results.back().frame.settled);
}

// Two hops of 0.3 m with a stop between them: neither spans 0.5 m.
TEST(SettledTravel, AStopRestartsTheMeasurement) {
  const Departure hops{0.0, 0.0, 0.0, 0.3};

  const std::vector<TimedResult> results = runFromRest(hops, waitingFor(0.5), kDuration);

  EXPECT_TRUE(results[109].frame.zero_velocity);  // 5.5 s, between the hops
  EXPECT_LT(travelWhenSettled(hops, results), 0.0);
}

TEST(SettledTravel, ALaterStopDoesNotUnsettle) {
  const Departure hops{0.0, 0.0, 0.0, 0.3};

  const std::vector<TimedResult> results = runFromRest(hops, waitingFor(0.2), kDuration);

  EXPECT_TRUE(results[109].frame.zero_velocity);
  const auto first = std::find_if(results.begin(), results.end(), [](const TimedResult& r) { return r.frame.settled; });
  ASSERT_NE(first, results.end());
  EXPECT_LT(first->t, kRestTime + 1.5);  // in the first hop
  EXPECT_TRUE(std::all_of(first, results.end(), [](const TimedResult& r) { return r.frame.settled; }));
}

TEST(SettledTravel, TurningInPlaceIsNoTravel) {
  const Departure turn{0.0, 0.5, 0.0, 0.0};

  const std::vector<TimedResult> results = runFromRest(turn, waitingFor(0.5));

  EXPECT_FALSE(results.back().frame.zero_velocity);
  EXPECT_LT(travelWhenSettled(turn, results), 0.0);
}

TEST(SettledTravel, TheWaitIsLimitedInTimeAndRestDoesNotCount) {
  const Departure turn{0.0, 0.5, 0.0, 0.0};
  MsckfOptions options = waitingFor(0.5);
  options.settled_max_wait = 2.0;

  const std::vector<TimedResult> results = runFromRest(turn, options);

  const auto settled =
      std::find_if(results.begin(), results.end(), [](const TimedResult& r) { return r.frame.settled; });
  ASSERT_NE(settled, results.end());
  EXPECT_GT(settled->t, options.settled_max_wait + 0.5);  // the first second at rest passes as motion
  EXPECT_LE(settled->t, options.settled_max_wait + kRestTime);
}

}  // namespace
}  // namespace msckf::filter
