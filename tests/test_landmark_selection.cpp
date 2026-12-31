// Which points join the state: by angle to the line of travel, and by how far travel moved them in the image.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <vector>

#include "filter_fixture.h"
#include "msckf/filter/landmark_selection.h"
#include "msckf/filter/sim_run.h"

namespace msckf::filter {
namespace {

constexpr double kDegree = M_PI / 180.0;

// Two clones 1 m apart along x with the camera on the IMU, looking along z.
FilterState movedAlongX() {
  FilterState s(ImuInitState{}, Sophus::SO3d(), Eigen::Vector3d::Zero(), 0.0, StateOptions{},
                Eigen::Matrix<double, 7, 7>::Identity());
  s.addClone(0.0, Eigen::Vector3d::Zero());
  s.nav.p_GI.x() = 1.0;
  s.addClone(1.0, Eigen::Vector3d::Zero());
  return s;
}

FeatureTrack seenAt(double angle_from_x) {
  return {0, {1.0}, {Eigen::Vector2d::Zero()}, {Eigen::Vector3d(std::cos(angle_from_x), 0.0, std::sin(angle_from_x))}};
}

std::vector<SimEpoch> simulateCart(const LandmarkSelection& selection) {
  SimConfig c = defaultSimConfig(Scenario::kCart);
  c.duration = 6.0;
  const auto cam = camera();
  const Simulator sim(c, makeScenario(Scenario::kCart, 7.0, 1), cam);
  MsckfOptions options;
  options.landmarks.max_landmarks = 50;
  options.landmarks.selection = selection;
  SimRunConfig config;
  config.start = SimStart::kStatic;
  return runFilterOnSimulation(sim, cam, sim.run(), options, config);
}

double smallestAngleDeg(const std::vector<SimEpoch>& epochs) {
  double smallest = 90.0;
  for (const SimEpoch& e : epochs) {
    for (const LandmarkError& l : e.landmarks) {
      if (l.angle_deg >= 0.0) smallest = std::min(smallest, l.angle_deg);
    }
  }
  return smallest;
}

TEST(AngleToTravel, IsTheSameAheadAndBehind) {
  const FilterState s = movedAlongX();

  EXPECT_NEAR(angleToTravel(s, seenAt(20.0 * kDegree)), 20.0 * kDegree, 1e-9);
  EXPECT_NEAR(angleToTravel(s, seenAt(160.0 * kDegree)), 20.0 * kDegree, 1e-9);
}

TEST(AngleToTravel, IsARightAngleWithoutTravel) {
  FilterState s(ImuInitState{}, Sophus::SO3d(), Eigen::Vector3d::Zero(), 0.0, StateOptions{},
                Eigen::Matrix<double, 7, 7>::Identity());
  s.addClone(1.0, Eigen::Vector3d::Zero());

  EXPECT_DOUBLE_EQ(angleToTravel(s, seenAt(0.0)), M_PI / 2.0);
}

// A point at p, as the oldest and the newest clone see it.
FeatureTrack trackOf(int64_t id, const FilterState& s, const Eigen::Vector3d& p) {
  FeatureTrack track{id, {}, {}, {}};
  for (const Clone& c : {s.clones().front(), s.clones().back()}) {
    track.t_cam.push_back(c.t_cam);
    track.uv.push_back(Eigen::Vector2d::Zero());
    track.bearing.push_back((c.R_GI.inverse() * (p - c.p_GI)).normalized());
  }
  return track;
}

TEST(TranslationParallax, LeavesTheRotationOut) {
  FilterState s = movedAlongX();
  const double straight = translationParallax(s, trackOf(0, s, {0.5, 0.0, 2.0}));
  FilterState turned(ImuInitState{}, Sophus::SO3d(), Eigen::Vector3d::Zero(), 0.0, StateOptions{},
                     Eigen::Matrix<double, 7, 7>::Identity());
  turned.addClone(0.0, Eigen::Vector3d::Zero());
  turned.nav.p_GI.x() = 1.0;
  turned.nav.R_GI = Sophus::SO3d::rotY(0.4);
  turned.addClone(1.0, Eigen::Vector3d::Zero());

  EXPECT_NEAR(straight, 2.0 * std::atan(0.25), 1e-9);
  EXPECT_NEAR(translationParallax(turned, trackOf(0, turned, {0.5, 0.0, 2.0})), straight, 1e-9);
}

TEST(PathBend, IsTheSagittaOverTheChord) {
  FilterState s(ImuInitState{}, Sophus::SO3d(), Eigen::Vector3d::Zero(), 0.0, StateOptions{},
                Eigen::Matrix<double, 7, 7>::Identity());
  s.addClone(0.0, Eigen::Vector3d::Zero());
  s.nav.p_GI = Eigen::Vector3d(1.0, 0.1, 0.0);
  s.addClone(1.0, Eigen::Vector3d::Zero());
  s.nav.p_GI = Eigen::Vector3d(2.0, 0.0, 0.0);
  s.addClone(2.0, Eigen::Vector3d::Zero());

  EXPECT_NEAR(pathBend(s), 0.05, 1e-12);
  EXPECT_NEAR(pathBend(movedAlongX()), 0.0, 1e-12);
}

TEST(SelectLandmarks, TakesTheOnesThatMovedMostFirst) {
  const FilterState s = movedAlongX();
  const FeatureTrack far = trackOf(1, s, {0.5, 0.0, 50.0}), middle = trackOf(2, s, {0.5, 0.0, 10.0}),
                     close = trackOf(3, s, {0.5, 0.0, 2.0});
  LandmarkSelection by_motion;
  by_motion.min_motion_px = 0.0;

  EXPECT_EQ(selectLandmarks(s, {&far, &middle, &close}, by_motion, 400.0, 2), (std::set<int64_t>{2, 3}));
  EXPECT_EQ(selectLandmarks(s, {&far, &middle, &close}, {}, 400.0, 2), (std::set<int64_t>{1, 2}));
}

TEST(SelectLandmarks, LeavesOutPointsThatBarelyMoved) {
  const FilterState s = movedAlongX();
  const FeatureTrack far = trackOf(1, s, {0.5, 0.0, 50.0}), close = trackOf(2, s, {0.5, 0.0, 2.0});
  LandmarkSelection by_motion;
  by_motion.min_motion_px = 20.0;  // the far one moves 8 px

  EXPECT_EQ(selectLandmarks(s, {&far, &close}, by_motion, 400.0, 50), (std::set<int64_t>{2}));
}

TEST(SelectLandmarks, TheRuleOnMotionEndsWhereThePathBends) {
  FilterState s(ImuInitState{}, Sophus::SO3d(), Eigen::Vector3d::Zero(), 0.0, StateOptions{},
                Eigen::Matrix<double, 7, 7>::Identity());
  s.addClone(0.0, Eigen::Vector3d::Zero());
  s.nav.p_GI = Eigen::Vector3d(0.5, 0.1, 0.0);
  s.addClone(0.5, Eigen::Vector3d::Zero());
  s.nav.p_GI = Eigen::Vector3d(1.0, 0.0, 0.0);
  s.addClone(1.0, Eigen::Vector3d::Zero());
  const FeatureTrack far = trackOf(1, s, {0.5, 0.0, 50.0});
  LandmarkSelection on_straights;
  on_straights.min_motion_px = 20.0;
  on_straights.max_bend = 0.02;

  EXPECT_EQ(selectLandmarks(s, {&far}, on_straights, 400.0, 50).size(), 1U);
  on_straights.max_bend = std::numeric_limits<double>::infinity();
  EXPECT_TRUE(selectLandmarks(s, {&far}, on_straights, 400.0, 50).empty());
}

TEST(LandmarkSelection, KeepsPointsNearTheLineOfTravelOut) {
  EXPECT_LT(smallestAngleDeg(simulateCart({})), 15.0);
  EXPECT_GT(smallestAngleDeg(simulateCart({30.0})), 25.0);
}

}  // namespace
}  // namespace msckf::filter
