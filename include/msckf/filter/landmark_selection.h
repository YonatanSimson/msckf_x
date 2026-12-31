#pragma once

#include "msckf/filter/feature_update.h"
#include "msckf/filter/filter_state.h"

#include <cstdint>
#include <limits>
#include <set>
#include <vector>

namespace msckf::filter {

/// Which of the points seen in the whole window may join the state as landmarks. The defaults let all join.
struct LandmarkSelection {
  /// Points closer than this to the line of travel, ahead or behind, do not join.
  double min_travel_angle_deg = 0.0;
  /// Points that moved less than this over the window, rotation removed, do not join, and those that moved most
  /// join first. Negative: no such rule.
  double min_motion_px = -1.0;
  /// The rule on motion holds while the window's path is straighter than this (pathBend). Infinity: always.
  double max_bend = std::numeric_limits<double>::infinity();
};

/// Angle (rad, 0 to pi/2) between a track's last bearing, seen from the newest clone, and the line from the oldest to
/// the newest clone. pi/2 when these are too close to give a line.
double angleToTravel(const FilterState& s, const FeatureTrack& track);

/// Angle (rad) by which the device's translation moved a point over the window: between the first and the last bearing
/// of a track seen in every clone, with the rotation between the oldest and the newest clone removed.
double translationParallax(const FilterState& s, const FeatureTrack& track);

/// Largest distance of a clone from the line through the oldest and the newest one, over the length between these.
/// 0 is straight; infinity when they are too close to give a line.
double pathBend(const FilterState& s);

/// Ids of the candidates that join, at most `room`. Candidates are seen in every clone.
std::set<int64_t> selectLandmarks(const FilterState& s, const std::vector<const FeatureTrack*>& candidates,
                                  const LandmarkSelection& selection, double pixels_per_radian, int room);

}  // namespace msckf::filter
