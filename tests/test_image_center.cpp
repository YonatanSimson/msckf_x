// The image center as a filter state: absent by default, found when the published one is off, and claimed honestly.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "filter_fixture.h"
#include "msckf/filter/sim_run.h"
#include "msckf/sim/scenarios.h"

namespace msckf::filter {
namespace {

constexpr double kCenterSigma = 3.0;  // px

std::vector<SimEpoch> simulate(uint64_t seed) {
  SimConfig c = defaultSimConfig(Scenario::kHandheld);
  c.duration = 12.0;
  c.seed = seed;
  const auto cam = camera();
  const Simulator sim(c, makeScenario(Scenario::kHandheld, 13.0, 1), cam);
  MsckfOptions options;
  options.state.image_center_sigma = kCenterSigma;
  options.update.pixel_noise = c.pixel_noise;
  options.landmarks.max_landmarks = 50;
  SimRunConfig config;
  config.seed = 1000 + seed;
  return runFilterOnSimulation(sim, cam, sim.run(), options, config);
}

TEST(ImageCenter, IsNoStateByDefault) {
  const FilterState s(ImuInitState{}, Sophus::SO3d(), Eigen::Vector3d::Zero(), 0.0, StateOptions{},
                      Eigen::Matrix<double, 7, 7>::Identity());

  EXPECT_EQ(s.imageCenterIndex(), -1);
  EXPECT_EQ(s.dim(), 22);
}

TEST(ImageCenter, StartsAtTheModelsWithItsSigma) {
  StateOptions options;
  options.image_center_sigma = kCenterSigma;

  const FilterState s(ImuInitState{}, Sophus::SO3d(), Eigen::Vector3d::Zero(), 0.0, options,
                      Eigen::Matrix<double, 7, 7>::Identity());

  EXPECT_EQ(s.imageCenterIndex(), 22);
  EXPECT_EQ(s.landmarkIndex(0), 24);
  EXPECT_EQ(s.image_center_offset.norm(), 0.0);
  EXPECT_DOUBLE_EQ(s.P(22, 22), kCenterSigma * kCenterSigma);
}

// Four runs whose true center is drawn with a sigma of 3 px per axis, with long-lived landmarks as on real data.
TEST(ImageCenter, FoundInSimulationWithAnHonestSigma) {
  double squared_start = 0.0, squared_end = 0.0, nees = 0.0;
  constexpr int kRuns = 4;
  for (uint64_t seed = 1; seed <= kRuns; ++seed) {
    const std::vector<SimEpoch> epochs = simulate(seed);
    ASSERT_FALSE(epochs.empty());
    squared_start += epochs.front().center_err.squaredNorm();
    squared_end += epochs.back().center_err.squaredNorm();
    nees += epochs.back().center_nees / 2.0;
  }

  EXPECT_LT(std::sqrt(squared_end), 0.35 * std::sqrt(squared_start));
  EXPECT_LT(nees / kRuns, 3.0);
  EXPECT_GT(nees / kRuns, 0.2);
}

TEST(SimRun, CameraPositionErrorFitsItsClaim) {
  double nees = 0.0;
  constexpr int kRuns = 4;

  for (uint64_t seed = 1; seed <= kRuns; ++seed) nees += simulate(seed).back().nees_ext_p / 3.0;

  EXPECT_LT(nees / kRuns, 3.0);
  EXPECT_GT(nees / kRuns, 0.2);
}

}  // namespace
}  // namespace msckf::filter
