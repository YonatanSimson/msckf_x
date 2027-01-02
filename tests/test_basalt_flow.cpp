// Vendored Basalt optical flow (BasaltFlowTracker): sub-pixel tracking of a
// texture under a known image motion, for both flow types, and detection
// restricted to the camera model's valid region when asked. Agreement with
// the unmodified Basalt on real sequences is checked by
// python/basalt_flow_check.py.

#include <gtest/gtest.h>

#include "msckf/camera/double_sphere.h"
#include "msckf/camera/pinhole_radtan.h"
#include "msckf/vision/basalt_flow.h"
#include "synthetic_texture.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace msckf::vision {
namespace {

using test::texture;

struct ShiftCase {
  const char* name;
  BasaltFlowConfig::Type type;
  int pattern;
  double max_rmse_px;
};

class BasaltFlowShift : public ::testing::TestWithParam<ShiftCase> {};

TEST_P(BasaltFlowShift, TracksKnownTranslationSubPixel) {
  constexpr int W = 640, H = 480;
  Eigen::VectorXd k(9);
  k << 400, 400, 320, 240, 0, 0, 0, 0, 0;
  auto camera = std::make_shared<PinholeRadtan>(W, H, k);
  const cv::Mat tex = texture(W + 200, H + 200, 3);
  BasaltFlowConfig cfg;
  cfg.type = GetParam().type;
  cfg.pattern = GetParam().pattern;
  BasaltFlowTracker tracker(camera, cfg);

  // Frame n shows the texture shifted by n * (1.37, -0.61) px (sub-pixel,
  // bilinear), so a feature at uv in frame 0 sits at uv + n * shift.
  const Eigen::Vector2d shift(1.37, -0.61);
  std::map<int64_t, Eigen::Vector2d> origin;  // feature id -> uv minus its accumulated shift
  double sq = 0.0;
  int count = 0, interior_drops = 0;
  for (int n = 0; n < 30; ++n) {
    cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, n * shift.x() - 100, 0, 1, n * shift.y() - 100);
    cv::Mat frame;
    cv::warpAffine(tex, frame, M, cv::Size(W, H), cv::INTER_LINEAR, cv::BORDER_REFLECT);
    frame.convertTo(frame, CV_8U);
    const auto& feats = tracker.process(frame);
    for (const auto& f : feats) {
      if (f.age == 0) {
        origin[f.id] = f.uv - n * shift;
        continue;
      }
      const Eigen::Vector2d e = f.uv - (origin.at(f.id) + n * shift);
      sq += e.squaredNorm();
      ++count;
    }
    if (n > 0) {
      // One feature per 50 px cell: 12 x 9 cells, minus Basalt's 19 px edge margin.
      EXPECT_GE(tracker.stats().tracked, 70) << n;
      // Points leave through the image edges as the texture shifts; away
      // from them, only weak corners should fail (forward-backward).
      for (const auto& d : tracker.dropped()) {
        const Eigen::Vector2d& p = d.last.uv;
        interior_drops += std::min({p.x(), p.y(), W - p.x(), H - p.y()}) > 25.0;
      }
    }
  }
  const double rmse = std::sqrt(sq / count);
  std::cout << "[ info ] " << GetParam().name << ": "
            << count << " tracked observations, RMSE " << rmse << " px, " << interior_drops
            << " dropped away from the edges\n";
  EXPECT_GT(count, 2000);
  EXPECT_LT(interior_drops, 0.02 * count);
  EXPECT_LT(rmse, GetParam().max_rmse_px);
}

INSTANTIATE_TEST_SUITE_P(Types, BasaltFlowShift,
                         ::testing::Values(ShiftCase{"FrameToFrame", BasaltFlowConfig::Type::kFrameToFrame, 51, 0.05},
                                           ShiftCase{"Patch", BasaltFlowConfig::Type::kPatch, 51, 0.05},
                                           ShiftCase{"ElevenPixels", BasaltFlowConfig::Type::kFrameToFrame, 11, 0.06}),
                         [](const auto& info) { return info.param.name; });

/// Shows the texture, then the texture moved by shift; returns how many points were tracked to within 0.5 px.
int trackedAfterJump(const BasaltFlowConfig& cfg, const Eigen::Vector2d& shift) {
  constexpr int W = 640, H = 480;
  Eigen::VectorXd k(9);
  k << 400, 400, 320, 240, 0, 0, 0, 0, 0;
  BasaltFlowTracker tracker(std::make_shared<PinholeRadtan>(W, H, k), cfg);
  const cv::Mat tex = texture(W + 200, H + 200, 3);
  std::map<int64_t, Eigen::Vector2d> start;
  int good = 0;
  for (int n = 0; n < 2; ++n) {
    const cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, n * shift.x() - 100, 0, 1, n * shift.y() - 100);
    cv::Mat frame;
    cv::warpAffine(tex, frame, M, cv::Size(W, H), cv::INTER_LINEAR, cv::BORDER_REFLECT);
    frame.convertTo(frame, CV_8U);
    for (const auto& f : tracker.process(frame)) {
      if (n == 0) start[f.id] = f.uv;
      else if (f.age > 0) good += (f.uv - start.at(f.id) - shift).norm() < 0.5;
    }
  }
  return good;
}

TEST(BasaltFlow, SkippingFailedLevelsKeepsPointsNearTheBorder) {
  BasaltFlowConfig cfg;
  cfg.levels = 5;  // the coarsest patch covers most of the image
  const int dropped_at_any_level = trackedAfterJump(cfg, {1.5, -0.5});

  cfg.skip_failed_levels = true;
  const int skipping = trackedAfterJump(cfg, {1.5, -0.5});

  EXPECT_GT(skipping, 70);
  EXPECT_GT(skipping, dropped_at_any_level + 20);
}

TEST(BasaltFlow, BackwardFromStartKeepsMorePointsInALargeMotion) {
  BasaltFlowConfig cfg;
  const int from_new_position = trackedAfterJump(cfg, {20.0, 11.0});

  cfg.backward_from_start = true;

  EXPECT_GT(trackedAfterJump(cfg, {20.0, 11.0}), from_new_position + 5);
}

TEST(BasaltFlow, BackwardFromStartStillRejectsWrongMatches) {
  constexpr int W = 640, H = 480;
  Eigen::VectorXd k(9);
  k << 400, 400, 320, 240, 0, 0, 0, 0, 0;
  BasaltFlowConfig cfg;
  cfg.backward_from_start = true;
  BasaltFlowTracker tracker(std::make_shared<PinholeRadtan>(W, H, k), cfg);
  cv::Mat scene, other_scene;
  texture(W, H, 3).convertTo(scene, CV_8U);
  texture(W, H, 4).convertTo(other_scene, CV_8U);
  const size_t detected = tracker.process(scene).size();

  tracker.process(other_scene);

  EXPECT_GT(detected, 70u);
  EXPECT_LT(tracker.stats().tracked, 5);
}

/// The scene moves sideways, a square in it also moves down: returns the points tracked in and around the square.
std::pair<int, int> trackedInAndAroundAMovingSquare(const BasaltFlowConfig& cfg) {
  constexpr int W = 640, H = 480;
  const cv::Rect square(240, 160, 160, 160);
  Eigen::VectorXd k(9);
  k << 400, 400, 320, 240, 0, 0, 0, 0, 0;
  BasaltFlowTracker tracker(std::make_shared<PinholeRadtan>(W, H, k), cfg);
  const cv::Mat tex = texture(W + 200, H + 200, 3);
  cv::Mat before, after;
  tex(cv::Rect(100, 100, W, H)).convertTo(before, CV_8U);
  tex(cv::Rect(96, 100, W, H)).convertTo(after, CV_8U);
  before(square - cv::Point(4, 5)).copyTo(after(square));
  tracker.process(before);
  std::pair<int, int> in_and_around{0, 0};
  for (const auto& f : tracker.process(after)) {
    if (f.age == 0) continue;
    ++(square.contains(cv::Point(f.uv.x(), f.uv.y())) ? in_and_around.first : in_and_around.second);
  }
  return in_and_around;
}

TEST(BasaltFlow, EpipolarCheckDropsWhatMovesOnItsOwn) {
  BasaltFlowConfig cfg;
  const auto [in_unchecked, around_unchecked] = trackedInAndAroundAMovingSquare(cfg);

  cfg.epipolar_threshold_px = 1.0;
  const auto [in, around] = trackedInAndAroundAMovingSquare(cfg);

  EXPECT_GE(in_unchecked, 5);
  EXPECT_LE(in, 1);
  EXPECT_GE(around, around_unchecked - 5);
}

BasaltFlowConfig largePatchInTheDark() {
  BasaltFlowConfig cfg;
  cfg.dark_pattern = 11;
  cfg.darkness = {15.0, 30.0};
  cfg.dark_loss_above = cfg.dark_loss_below = 0.0;
  return cfg;
}

/// Whether the dark pattern is in use after some images, each `brightness` times as bright. New scenes lose the points.
bool darkPatternAfter(double brightness, bool new_scenes) {
  constexpr int W = 640, H = 480;
  Eigen::VectorXd k(9);
  k << 400, 400, 320, 240, 0, 0, 0, 0, 0;
  BasaltFlowConfig cfg = largePatchInTheDark();
  cfg.dark_loss_above = 0.5;
  cfg.dark_loss_below = 0.35;
  cfg.backward_from_start = true;
  BasaltFlowTracker tracker(std::make_shared<PinholeRadtan>(W, H, k), cfg);
  for (int n = 0; n < 4; ++n) {
    cv::Mat frame;
    texture(W, H, new_scenes ? 3 + n : 3).convertTo(frame, CV_8U, brightness);
    tracker.process(frame);
  }
  return tracker.dark();
}

/// The places of the points in the last of three images, each shifted by 3 px and `brightness` times as bright.
std::vector<Eigen::Vector2d> placesAfterShifts(const BasaltFlowConfig& cfg, double brightness) {
  constexpr int W = 640, H = 480;
  Eigen::VectorXd k(9);
  k << 400, 400, 320, 240, 0, 0, 0, 0, 0;
  BasaltFlowTracker tracker(std::make_shared<PinholeRadtan>(W, H, k), cfg);
  const cv::Mat tex = texture(W + 200, H + 200, 3);
  for (int n = 0; n < 3; ++n) {
    cv::Mat frame;
    tex(cv::Rect(100 - 3 * n, 100, W, H)).convertTo(frame, CV_8U, brightness);
    tracker.process(frame);
  }
  std::vector<Eigen::Vector2d> out;
  for (const auto& f : tracker.features()) out.push_back(f.uv);
  return out;
}

TEST(BasaltFlow, UsesTheDarkPatternInTheDarkOnly) {
  BasaltFlowConfig always_large;
  always_large.pattern = 11;

  EXPECT_EQ(placesAfterShifts(largePatchInTheDark(), 0.08), placesAfterShifts(always_large, 0.08));
  EXPECT_EQ(placesAfterShifts(largePatchInTheDark(), 1.0), placesAfterShifts({}, 1.0));
  EXPECT_NE(placesAfterShifts({}, 0.08), placesAfterShifts(always_large, 0.08));
}

TEST(BasaltFlow, UsesTheDarkPatternOnlyWhenItIsDarkAndPointsAreLost) {
  EXPECT_TRUE(darkPatternAfter(0.08, true));
  EXPECT_FALSE(darkPatternAfter(0.08, false));
  EXPECT_FALSE(darkPatternAfter(1.0, true));
}

TEST(BasaltFlow, LeavesTheDarkPatternWhenPointsAreNoLongerLost) {
  Eigen::VectorXd k(9);
  k << 400, 400, 320, 240, 0, 0, 0, 0, 0;
  BasaltFlowConfig cfg = largePatchInTheDark();
  cfg.dark_loss_above = 0.5;
  cfg.dark_loss_below = 0.35;
  cfg.backward_from_start = true;
  BasaltFlowTracker tracker(std::make_shared<PinholeRadtan>(640, 480, k), cfg);
  const auto show = [&](unsigned seed) {
    cv::Mat frame;
    texture(640, 480, seed).convertTo(frame, CV_8U, 1.0, -140.0);  // bright spots on black: many corners
    tracker.process(frame);
  };
  for (unsigned scene = 1; scene <= 4; ++scene) show(scene);
  const bool dark_while_losing = tracker.dark();

  for (int n = 0; n < 40; ++n) show(4);

  EXPECT_TRUE(dark_while_losing);
  EXPECT_FALSE(tracker.dark());
}

TEST(BasaltFlow, KeepsItsPointsWhenTheLightGoesOut) {
  constexpr int W = 640, H = 480;
  Eigen::VectorXd k(9);
  k << 400, 400, 320, 240, 0, 0, 0, 0, 0;
  BasaltFlowTracker tracker(std::make_shared<PinholeRadtan>(W, H, k), largePatchInTheDark());
  const cv::Mat tex = texture(W + 200, H + 200, 3);
  cv::Mat bright, dark;
  tex(cv::Rect(100, 100, W, H)).convertTo(bright, CV_8U);
  tex(cv::Rect(97, 100, W, H)).convertTo(dark, CV_8U, 0.08);
  tracker.process(bright);
  const bool dark_at_first = tracker.dark();

  tracker.process(dark);

  EXPECT_FALSE(dark_at_first);
  EXPECT_TRUE(tracker.dark());
  EXPECT_GT(tracker.stats().tracked, 60);
}

TEST(BasaltFlow, RefusesADarkPatternItCannotSwitchTo) {
  Eigen::VectorXd k(9);
  k << 400, 400, 320, 240, 0, 0, 0, 0, 0;
  const auto camera = std::make_shared<PinholeRadtan>(640, 480, k);
  BasaltFlowConfig no_limits = largePatchInTheDark(), stored_patches = no_limits, swapped = no_limits;
  swapped.dark_loss_below = 0.5;
  no_limits.darkness = {};
  stored_patches.type = BasaltFlowConfig::Type::kPatch;

  EXPECT_THROW(BasaltFlowTracker(camera, no_limits), std::invalid_argument);
  EXPECT_THROW(BasaltFlowTracker(camera, stored_patches), std::invalid_argument);
  EXPECT_THROW(BasaltFlowTracker(camera, swapped), std::invalid_argument);
}

TEST(BasaltFlow, MasksTheValidRegionWhenAsked) {
  // Double Sphere with a short focal length: the sensor corners lie outside
  // the model's domain (r^2 > 1 / (2 alpha - 1) for alpha > 0.5).
  Eigen::VectorXd k(6);
  k << 120.0, 120.0, 255.0, 256.9, -0.17, 0.59;
  auto camera = std::make_shared<DoubleSphere>(512, 512, k);
  const cv::Mat tex = texture(512, 512, 9);
  cv::Mat frame;
  tex.convertTo(frame, CV_8U);

  BasaltFlowConfig cfg;
  cfg.grid_size = 30;
  cfg.mask_valid_region = true;
  BasaltFlowTracker masked(camera, cfg);
  const auto& feats = masked.process(frame);
  EXPECT_GT(feats.size(), 100u);
  for (const auto& f : feats) {
    EXPECT_TRUE(camera->validPixel(f.uv));
    EXPECT_NEAR(f.bearing.norm(), 1.0, 1e-12);
  }

  // Basalt itself detects everywhere the texture has corners, here also in
  // the invalid sensor corners, whose bearings are then NaN.
  cfg.mask_valid_region = false;
  BasaltFlowTracker unmasked(camera, cfg);
  int outside = 0;
  for (const auto& f : unmasked.process(frame)) {
    if (!camera->validPixel(f.uv)) {
      ++outside;
      EXPECT_TRUE(f.bearing.array().isNaN().all());
    }
  }
  ASSERT_FALSE(camera->validPixel(Eigen::Vector2d(5, 5)));
  EXPECT_GT(outside, 0);
}

}  // namespace
}  // namespace msckf::vision
