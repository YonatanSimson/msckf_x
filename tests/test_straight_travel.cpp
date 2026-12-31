// The straight travel state: entered and left with hysteresis, and the cone of features it ignores.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

#include "filter_fixture.h"
#include "msckf/filter/sim_run.h"
#include "msckf/filter/straight_travel.h"

namespace msckf::filter {
namespace {

constexpr double kStep = 0.05;  // s, an image

struct Motion {
  double acceleration = 0.0;   // m/s^2, along x
  double rotation_rate = 0.0;  // rad/s, about z
  double speed = 1.0;          // m/s, before the first step
};

void travel(StraightTravelDetector& detector, const Motion& motion, double duration) {
  NavState before;
  before.v_GI.x() = motion.speed;
  for (int i = 0; i < std::lround(duration / kStep); ++i) {
    NavState after = before;
    after.v_GI.x() += motion.acceleration * kStep;
    after.R_GI = before.R_GI * Sophus::SO3d::rotZ(motion.rotation_rate * kStep);
    detector.addPropagation(kStep, before, after);
    before = after;
  }
}

StraightTravelDetector enteredState() {
  StraightTravelDetector detector{StraightTravelOptions{}};
  travel(detector, {}, 2.0);
  EXPECT_TRUE(detector.isStraight());
  return detector;
}

TEST(StraightTravel, EntersOnlyAfterTheWindowAndTheHold) {
  StraightTravelDetector detector{StraightTravelOptions{}};

  travel(detector, {}, 1.4);
  EXPECT_FALSE(detector.isStraight());
  travel(detector, {}, 0.2);
  EXPECT_TRUE(detector.isStraight());
}

TEST(StraightTravel, StaysInAMotionItWouldNotEnter) {
  const Motion slight_turn{0.0, 0.075, 1.0};
  StraightTravelDetector outside{StraightTravelOptions{}};
  StraightTravelDetector inside = enteredState();

  travel(outside, slight_turn, 5.0);
  travel(inside, slight_turn, 5.0);

  EXPECT_FALSE(outside.isStraight());
  EXPECT_TRUE(inside.isStraight());
}

TEST(StraightTravel, SurvivesAShortDisturbance) {
  StraightTravelDetector detector = enteredState();

  travel(detector, {0.0, 1.0, 1.0}, 0.15);
  travel(detector, {0.0, -1.0, 1.0}, 0.15);
  travel(detector, {}, 0.5);

  EXPECT_TRUE(detector.isStraight());
}

TEST(StraightTravel, EndsInATurn) {
  StraightTravelDetector detector = enteredState();

  travel(detector, {0.0, 0.25, 1.0}, 1.0);

  EXPECT_FALSE(detector.isStraight());
}

TEST(StraightTravel, NeedsAConstantSpeed) {
  StraightTravelDetector detector{StraightTravelOptions{}};

  travel(detector, {1.0, 0.0, 1.0}, 5.0);

  EXPECT_FALSE(detector.isStraight());
}

TEST(StraightTravel, EndsAtOnceAtAStop) {
  StraightTravelDetector detector = enteredState();

  detector.stop();

  EXPECT_FALSE(detector.isStraight());
}

TEST(InTravelCone, HoldsAheadAndBehind) {
  const Eigen::Vector3d ahead = Eigen::Vector3d::UnitZ();
  const double cone = 20.0 * M_PI / 180.0;
  const auto at = [](double deg) {
    return Eigen::Vector3d(std::sin(deg * M_PI / 180.0), 0.0, std::cos(deg * M_PI / 180.0));
  };

  EXPECT_TRUE(inTravelCone(at(19.0), ahead, cone));
  EXPECT_FALSE(inTravelCone(at(21.0), ahead, cone));
  EXPECT_TRUE(inTravelCone(at(165.0), ahead, cone));
}

std::vector<SimEpoch> simulateCart(double duration, const StraightTravelOptions& straight_travel) {
  SimConfig c = defaultSimConfig(Scenario::kCart);
  c.duration = duration;
  const auto cam = camera();
  const Simulator sim(c, makeScenario(Scenario::kCart, duration + 1.0, 1), cam);
  MsckfOptions options;
  options.landmarks.max_landmarks = 50;
  options.straight_travel = straight_travel;
  SimRunConfig config;
  config.start = SimStart::kStatic;
  return runFilterOnSimulation(sim, cam, sim.run(), options, config);
}

// Turns at 0.25 rad/s, and straights of 20 m along x: at y = 0, and 4 m to the side.
TEST(StraightTravel, HoldsOnTheCartsStraightsAndNotInItsTurn) {
  int straight = 0, held_on_straight = 0, held_in_turn = 0;
  for (const SimEpoch& e : simulateCart(40.0, {})) {
    const Eigen::Vector3d p = e.T_true.translation();
    const bool cruising = p.x() > 4.0 && p.x() < 17.0;
    const bool turning = p.y() > 1.0 && p.y() < 3.0;
    straight += cruising;
    held_on_straight += cruising && e.straight_travel;
    held_in_turn += turning && e.straight_travel;
  }

  ASSERT_GT(straight, 200);
  EXPECT_GT(held_on_straight, 0.95 * straight);
  EXPECT_EQ(held_in_turn, 0);
}

TEST(StraightTravel, IgnoresLandmarksInTheCone) {
  StraightTravelOptions ignore_20;
  ignore_20.cone_deg = 20.0;

  double smallest = 90.0;
  for (const SimEpoch& e : simulateCart(12.0, ignore_20)) {
    if (!e.straight_travel) continue;
    for (const LandmarkError& l : e.landmarks) {
      if (l.angle_deg >= 0.0) smallest = std::min(smallest, l.angle_deg);  // negative: no direction, almost still
    }
  }

  EXPECT_GT(smallest, 18.0);  // seen from the estimated pose, and the true velocity wobbles
}

// Mean speed, px per image, at which features on the cart's first straight move away from the direction of travel's
// pixel.
double meanOutwardFlow(const Sophus::SO3d& R_IC) {
  SimConfig c = defaultSimConfig(Scenario::kCart);
  c.duration = 12.0;
  c.pixel_noise = 0.0;
  c.R_IC = R_IC;
  const auto cam = camera();
  const SimData run = Simulator(c, makeScenario(Scenario::kCart, 13.0, 1), cam).run();
  const Eigen::Vector3d along = R_IC.inverse() * Eigen::Vector3d::UnitX();
  Eigen::Vector2d center;
  EXPECT_TRUE(cam->project(along * (along.z() > 0.0 ? 1.0 : -1.0), center));
  std::map<int64_t, double> before;
  for (const auto& o : run.frames[200].observations) before[o.landmark_id] = (o.uv - center).norm();
  double sum = 0.0;
  int count = 0;
  for (const auto& o : run.frames[205].observations) {
    const auto it = before.find(o.landmark_id);
    if (it == before.end()) continue;
    sum += ((o.uv - center).norm() - it->second) / 5.0;
    ++count;
  }
  EXPECT_GT(count, 20);
  return sum / count;
}

TEST(RearFacing, FeaturesMoveInwardsInsteadOfOutwards) {
  const Sophus::SO3d front = defaultSimConfig(Scenario::kCart).R_IC;

  EXPECT_GT(meanOutwardFlow(front), 0.5);
  EXPECT_LT(meanOutwardFlow(rearFacing(front)), -0.5);
}

}  // namespace
}  // namespace msckf::filter
