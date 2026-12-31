// The survey drive: 21 parallel passes, without a stop, a kink or a jump in acceleration.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

#include "msckf/sim/scenarios.h"
#include "msckf/sim/survey_path.h"

namespace msckf {
namespace {

constexpr double kStep = 0.01;  // s

constexpr double kDuration = 662.0;

std::vector<SurveyPose> drive(uint64_t seed = 3) { return driveSurvey(SurveyPlan{}, kDuration, kStep, seed); }

TEST(SurveyPath, CoversTheAreaAndLeavesItByOneMeterAtMost) {
  for (uint64_t seed = 1; seed <= 20; ++seed) {
    const std::vector<SurveyPose> poses = drive(seed);
    double min_x = 0.0, max_x = 0.0, max_y = 0.0;
    for (const SurveyPose& pose : poses) {
      min_x = std::min(min_x, pose.p.x());
      max_x = std::max(max_x, pose.p.x());
      if (pose.pass < 20) max_y = std::max(max_y, pose.p.y());
    }

    EXPECT_EQ(poses.back().pass, 20);  // on the last pass, the 21st
    EXPECT_NEAR(min_x, -1.0, 0.02);
    EXPECT_NEAR(max_x, 21.0, 0.02);
    EXPECT_NEAR(max_y, 20.0, 2.0);
  }
}

// What a bicycle can steer: the rear axle turns by at most tan(45 deg) / wheelbase per meter.
TEST(SurveyPath, TurnsWithinTheSteeringLimit) {
  const SurveyPlan plan;
  const std::vector<SurveyPose> poses = drive();

  double sharpest = 0.0;
  for (size_t i = 0; i + 1 < poses.size(); ++i) {
    if (poses[i].speed < 0.1) continue;
    sharpest = std::max(sharpest, std::abs(poses[i + 1].yaw - poses[i].yaw) / (kStep * poses[i].speed));
  }

  const double limit = std::tan(plan.max_steering_deg * M_PI / 180.0) / plan.wheelbase;
  EXPECT_LT(sharpest, 1.02 * limit);
  EXPECT_GT(sharpest, 0.98 * limit);
}

TEST(SurveyPath, PassesAreParallelAndAboutOneMeterApart) {
  std::map<int, double> y_of_pass;
  for (const SurveyPose& pose : drive()) {
    const bool middle_of_pass = pose.p.x() > 8.0 && pose.p.x() < 12.0 && std::abs(std::sin(pose.yaw)) < 0.01;
    if (!middle_of_pass) continue;
    const double y = y_of_pass.try_emplace(pose.pass, pose.p.y()).first->second;
    EXPECT_NEAR(pose.p.y(), y, 0.01);
    EXPECT_NEAR(std::cos(pose.yaw), pose.pass % 2 == 0 ? 1.0 : -1.0, 1e-6);
  }

  double narrowest = 2.0, widest = 0.0;
  for (size_t n = 1; n < y_of_pass.size(); ++n) {
    const double spacing = y_of_pass.at(static_cast<int>(n)) - y_of_pass.at(static_cast<int>(n) - 1);
    narrowest = std::min(narrowest, spacing);
    widest = std::max(widest, spacing);
  }
  EXPECT_GT(narrowest, 0.89);
  EXPECT_LT(widest, 1.11);
  EXPECT_GT(widest - narrowest, 0.05);
}

TEST(SurveyPath, NeverStopsAfterTheStart) {
  const SurveyPlan plan;
  const std::vector<SurveyPose> poses = drive();
  const auto moving = static_cast<size_t>((plan.max_rest + plan.start_time) / kStep);

  EXPECT_EQ(poses[static_cast<size_t>(plan.min_rest / kStep) - 1].speed, 0.0);
  for (size_t i = moving; i < poses.size(); ++i) EXPECT_GT(poses[i].speed, 0.4);
}

// A turn of constant radius would jump by 0.5 rad/s, a trapezoidal speed by 0.5 m/s^2.
TEST(SurveyPath, YawRateAndAccelerationAreContinuous) {
  const std::vector<SurveyPose> poses = drive();
  const auto yaw_rate = [&](size_t i) { return (poses[i + 1].yaw - poses[i].yaw) / kStep; };
  const auto acceleration = [&](size_t i) { return (poses[i + 1].speed - poses[i].speed) / kStep; };

  double yaw_rate_jump = 0.0, acceleration_jump = 0.0;
  for (size_t i = 0; i + 2 < poses.size(); ++i) {
    yaw_rate_jump = std::max(yaw_rate_jump, std::abs(yaw_rate(i + 1) - yaw_rate(i)));
    acceleration_jump = std::max(acceleration_jump, std::abs(acceleration(i + 1) - acceleration(i)));
  }

  EXPECT_LT(yaw_rate_jump, 0.02);
  EXPECT_LT(acceleration_jump, 0.04);
}

TEST(SurveyPath, IsAScenarioOnTheGround) {
  const TrajectoryPtr path = makeScenario(parseScenario("survey"), 30.0, 1);

  EXPECT_GE(path->maxTime(), 30.0);
  EXPECT_EQ(path->evaluate(1.0).v_GI.norm(), 0.0);
  for (double t = 0.0; t < 30.0; t += 0.05) EXPECT_NEAR(path->evaluate(t).p_GI.z(), 0.8, 0.005);
}

}  // namespace
}  // namespace msckf
