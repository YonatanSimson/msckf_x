#pragma once

#include <opencv2/core/mat.hpp>

namespace msckf::vision {

// 8-bit single-channel view of an image: 16-bit images keep their high byte,
// colour images are converted to grey; 8-bit grey passes through unchanged.
cv::Mat toGray8(const cv::Mat& image);

/// Median brightness of an image, 0 to 255 also for 16-bit ones.
double medianBrightness(const cv::Mat& image);

/// When it counts as dark, by the median brightness of the image.
struct DarknessOptions {
  double dark_below = 0.0;    ///< it gets dark once the image is darker than this; 0: off
  double bright_above = 0.0;  ///< and bright once it is brighter than this. The gap between the two avoids flicker
};

/// Tells dark from bright over a recording, without flicker.
class DarknessSwitch {
 public:
  /// @throws std::invalid_argument when bright_above is not above dark_below
  explicit DarknessSwitch(const DarknessOptions& options);
  /// Takes the next image's brightness in. Between the two limits nothing changes; a recording starts bright there.
  void follow(double brightness);
  bool dark() const { return dark_; }

 private:
  DarknessOptions options_;
  bool dark_ = false;
};

}  // namespace msckf::vision
