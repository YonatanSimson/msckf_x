// Telling dark images from bright ones.

#include <gtest/gtest.h>

#include "msckf/vision/image.h"

#include <opencv2/core.hpp>

#include <stdexcept>
#include <vector>

namespace msckf::vision {
namespace {

/// Whether it is dark after each image, with the limits 15 and 30.
std::vector<bool> darkAfter(const std::vector<double>& brightness) {
  DarknessSwitch darkness({15.0, 30.0});
  std::vector<bool> out;
  for (const double b : brightness) {
    darkness.follow(b);
    out.push_back(darkness.dark());
  }
  return out;
}

TEST(MedianBrightness, IsOnTheSameScaleFor16BitImages) {
  EXPECT_EQ(medianBrightness(cv::Mat(48, 64, CV_8U, cv::Scalar(23))), 23.0);
  EXPECT_EQ(medianBrightness(cv::Mat(48, 64, CV_16U, cv::Scalar(23 * 256))), 23.0);
}

TEST(MedianBrightness, IgnoresAFewBrightLamps) {
  cv::Mat image(48, 64, CV_8U, cv::Scalar(5));
  image.rowRange(0, 10).setTo(255);

  EXPECT_EQ(medianBrightness(image), 5.0);
}

TEST(DarknessSwitch, StartsBrightBetweenTheLimits) { EXPECT_EQ(darkAfter({22}), std::vector<bool>{false}); }

TEST(DarknessSwitch, DoesNotSwitchBetweenTheLimits) {
  EXPECT_EQ(darkAfter({8, 20, 29, 31, 16}), (std::vector<bool>{true, true, true, false, false}));
}

TEST(DarknessSwitch, RefusesLimitsWithoutAGap) {
  EXPECT_THROW(DarknessSwitch({30.0, 30.0}), std::invalid_argument);
}

}  // namespace
}  // namespace msckf::vision
