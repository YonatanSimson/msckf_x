#pragma once

#include "msckf/camera/camera_model.h"
#include "msckf/filter/feature_update.h"
#include "msckf/filter/filter_state.h"
#include "msckf/filter/landmark_selection.h"

#include <vector>

namespace msckf::filter {

/// Long-lived landmarks: a feature seen in the whole window joins the state instead of being used up, and
/// every later image that sees it updates the filter directly. Needs FEJ: without it the many updates of one point
/// give false certainty about yaw (EuRoC: 1.6x the error of no landmarks).
struct LandmarkOptions {
  int max_landmarks = 0;            ///< in the state; 0 keeps none
  int max_rejections = 2;           ///< gate failures in a row that remove one
  /// px per image: how far the tracker slides over the scene, as a random walk. Without it the filter counts one
  /// drifting track as independent evidence in every image, and gets too sure of its yaw. Approximate: converted to
  /// an angle at the image center, and taken as seen from the anchor, so too large once the camera has come closer.
  double drift_px = 0.0;
  LandmarkSelection selection;      ///< of the points that join
  double max_depth_change = 0.3;    ///< with FEJ: relative change of rho from its first estimate that removes one
};

struct LandmarkStats {
  int in_state = 0;  ///< after the image
  int added = 0;
  int removed = 0;   ///< for any reason: lost, rejected, behind its anchor, or far from its first estimate
  int used = 0;      ///< observations of known landmarks that passed the gate
  int rejected_chi2 = 0;
  double nis = 0.0;  ///< sum over the used observations (E = 2 each)
};

/// Tracking drift since the last image that updated the landmarks: adds a random walk step to the direction of every
/// landmark, in radians. None is added while the device stands still.
void addTrackingDrift(FilterState& s, double sigma_rad);

/// Kalman update with one image's observations of known landmarks, at the newest clone: two rows each, gated one by
/// one. Tracks hold one observation each, and their ids must be landmarks'.
void landmarkUpdate(FilterState& s, const CameraModel& camera, const std::vector<FeatureTrack>& seen,
                    const UpdateOptions& options, LandmarkStats* stats);

/// Removes the landmarks that were not seen (their id is not in the sorted list).
void removeLostLandmarks(FilterState& s, const std::vector<int64_t>& seen_ids, LandmarkStats* stats);

/// Removes the landmarks that failed the gate too often, went behind their anchor or, with FEJ, left the first
/// estimate their Jacobians use.
void removeBadLandmarks(FilterState& s, const LandmarkOptions& options, LandmarkStats* stats);

/// Uses a track like featureUpdate does and also keeps its point as a landmark: after the QR of H_f the first three
/// rows give the point's covariance, the others update the state. Without three independent feature rows (no depth)
/// it is a plain feature update.
UpdateStats addLandmarkFromTrack(FilterState& s, const CameraModel& camera, const FeatureTrack& track,
                                 const UpdateOptions& options, LandmarkStats* stats);

}  // namespace msckf::filter
