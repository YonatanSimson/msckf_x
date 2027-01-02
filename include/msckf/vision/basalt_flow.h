#pragma once

#include "msckf/vision/feature_tracker.h"
#include "msckf/vision/image.h"

#include <memory>

namespace msckf::vision {

// Basalt's optical flow front end (Usenko et al., BSD-3; vendored in
// src/vision/basalt_flow.cpp, see the license there), adopted as our tracker
// (plan, Stage 1, "Head-to-head against Basalt"). Per frame:
//
//  1. Track: every live point is aligned into the new image by
//     inverse-compositional Gauss-Newton on an SE2 warp of a sparse patch
//     (mean-normalized intensities), coarse to fine over the pyramid,
//     starting at its previous position. kFrameToFrame aligns the patch of
//     the previous frame; kPatch the patch of the detection frame.
//  2. Forward-backward: the point is aligned back; kept if the round trip
//     ends within sqrt(max_recovered_dist2) px of where it started.
//  3. Detect: one FAST corner in every grid cell without a live point.
//
// Defaults are Basalt's VioConfig defaults; Basalt's shipped EuRoC and TUM-VI
// configs use max_recovered_dist2 = 0.04 and grid 50 / 40 px. With the
// defaults (no valid-region mask) the output equals Basalt's own (gated by
// python/basalt_flow_check.py against the unmodified Basalt module).
struct BasaltFlowConfig {
  enum class Type { kFrameToFrame, kPatch };
  Type type = Type::kFrameToFrame;
  int grid_size = 50;                // detection cell, px
  float max_recovered_dist2 = 0.09f;  // forward-backward, px^2
  // 24, 50, 51 or 52 (Basalt's; 51 is 8 x 8 px), or 11 (ours, 11 px wide)
  int pattern = 51;
  /// Not in Basalt: the pattern in noisy dark images (kFrameToFrame only), which ask for more pixels. 0: no change.
  /// Dark alone is not enough: with a part of the image still lit, the points sit there, and the usual pattern is
  /// better.
  int dark_pattern = 0;
  DarknessOptions darkness;        ///< when it is dark; must be set with dark_pattern
  double dark_loss_above = 0.5;    ///< dark_pattern starts once more than this share of the points is lost per image
  double dark_loss_below = 0.35;   ///< and ends once less than this is. Both 0: whenever it is dark
  int max_iterations = 5;            // Gauss-Newton iterations per level
  int levels = 3;                    // pyramid levels above full resolution
  // Not in Basalt: drop points outside the camera model's valid region
  // (eroded by border_px) and do not detect there.
  bool mask_valid_region = false;
  int border_px = 8;
  // Not in Basalt: skip a coarser pyramid level where the alignment fails, mostly because the patch reaches over the
  // image border, instead of losing the point. Full resolution must always succeed.
  bool skip_failed_levels = false;
  // Not in Basalt: the backward pass starts at the old position instead of the new one. It then tests the match and
  // not whether the whole motion can be found a second time. No use with kPatch: the detection patch always finds
  // itself at the old position, so nothing would be tested.
  bool backward_from_start = false;
  // Not in Basalt: drop the points off the epipolar geometry between consecutive images by more than this, px at the
  // image center (FeatureTracker::rejectEpipolarOutliers). 0 turns it off.
  double epipolar_threshold_px = 0.0;
};

class BasaltFlowTracker : public FeatureTracker {
 public:
  /// @throws std::invalid_argument for an unknown pattern, or a dark_pattern with wrong limits or not kFrameToFrame
  explicit BasaltFlowTracker(CameraModelPtr camera, const BasaltFlowConfig& config = {});
  ~BasaltFlowTracker() override;

  // 8- or 16-bit, grey or colour. 8-bit values are shifted to the high byte,
  // as Basalt's dataset readers do. A feature's bearing is NaN when the camera
  // model cannot unproject its pixel (only without mask_valid_region).
  const std::vector<TrackedFeature>& process(const cv::Mat& image) override;

  /// Whether dark_pattern followed the points into the last image.
  bool dark() const;

  struct Impl;

 private:
  /// Drops the tracked points off the epipolar geometry between the last image and this one.
  void dropEpipolarOutliers();

  BasaltFlowConfig config_;
  bool dark_ = false;
  std::unique_ptr<Impl> impl_;
};

}  // namespace msckf::vision
