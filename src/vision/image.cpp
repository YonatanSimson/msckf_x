#include "msckf/vision/image.h"

#include <opencv2/imgproc.hpp>

#include <array>
#include <stdexcept>

namespace msckf::vision {

cv::Mat toGray8(const cv::Mat& image) {
  cv::Mat gray = image;
  if (gray.channels() == 3) cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);
  if (gray.channels() == 4) cv::cvtColor(gray, gray, cv::COLOR_BGRA2GRAY);
  if (gray.depth() == CV_16U) gray.convertTo(gray, CV_8U, 1.0 / 256.0);
  if (gray.type() != CV_8UC1) throw std::runtime_error("toGray8: unsupported image type");
  return gray;
}

double medianBrightness(const cv::Mat& image) {
  const cv::Mat gray = toGray8(image);
  std::array<size_t, 256> count{};
  for (int y = 0; y < gray.rows; ++y) {
    const uint8_t* row = gray.ptr<uint8_t>(y);
    for (int x = 0; x < gray.cols; ++x) ++count[row[x]];
  }
  int b = 0;
  for (size_t below = count[0]; 2 * below < gray.total(); below += count[b]) ++b;
  return b;
}

DarknessSwitch::DarknessSwitch(const DarknessOptions& options) : options_(options) {
  if (options.bright_above <= options.dark_below) {
    throw std::invalid_argument("DarknessSwitch: bright_above must be above dark_below");
  }
}

void DarknessSwitch::follow(double brightness) {
  if (brightness < options_.dark_below) dark_ = true;
  if (brightness > options_.bright_above) dark_ = false;
}

}  // namespace msckf::vision
