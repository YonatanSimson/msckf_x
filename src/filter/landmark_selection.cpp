#include "msckf/filter/landmark_selection.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <utility>

namespace msckf::filter {

namespace {

constexpr double kMinTravel = 0.02;  // m, over the window

Eigen::Vector3d travelOf(const FilterState& s) { return s.clones().back().p_GI - s.clones().front().p_GI; }

Eigen::Vector3d globalRay(const FilterState& s, const Clone& clone, const Eigen::Vector3d& bearing) {
  return clone.R_GI * (s.R_IC * bearing);
}

// The tracks that moved at least min_px, the ones that moved most first.
std::vector<const FeatureTrack*> byMotion(const FilterState& s, const std::vector<const FeatureTrack*>& tracks,
                                          double min_px, double pixels_per_radian) {
  std::vector<std::pair<double, const FeatureTrack*>> moved;
  for (const FeatureTrack* track : tracks) {
    const double px = translationParallax(s, *track) * pixels_per_radian;
    if (px >= min_px) moved.emplace_back(px, track);
  }
  std::stable_sort(moved.begin(), moved.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  std::vector<const FeatureTrack*> out;
  for (const auto& [px, track] : moved) out.push_back(track);
  return out;
}

}  // namespace

double angleToTravel(const FilterState& s, const FeatureTrack& track) {
  const Eigen::Vector3d travel = travelOf(s);
  if (travel.norm() < kMinTravel) return M_PI / 2.0;
  const Eigen::Vector3d ray = globalRay(s, s.clones().back(), track.bearing.back());
  return std::acos(std::min(1.0, std::abs(ray.dot(travel.normalized()))));
}

double translationParallax(const FilterState& s, const FeatureTrack& track) {
  const Eigen::Vector3d first = globalRay(s, s.clones().front(), track.bearing.front());
  const Eigen::Vector3d last = globalRay(s, s.clones().back(), track.bearing.back());
  return std::atan2(first.cross(last).norm(), first.dot(last));
}

double pathBend(const FilterState& s) {
  const Eigen::Vector3d travel = travelOf(s);
  if (travel.norm() < kMinTravel) return std::numeric_limits<double>::infinity();
  double farthest = 0.0;
  for (const Clone& clone : s.clones()) {
    const Eigen::Vector3d from_oldest = clone.p_GI - s.clones().front().p_GI;
    farthest = std::max(farthest, from_oldest.cross(travel.normalized()).norm());
  }
  return farthest / travel.norm();
}

std::set<int64_t> selectLandmarks(const FilterState& s, const std::vector<const FeatureTrack*>& candidates,
                                  const LandmarkSelection& selection, double pixels_per_radian, int room) {
  std::vector<const FeatureTrack*> joining = candidates;
  if (selection.min_travel_angle_deg > 0.0) {
    const double min_angle = selection.min_travel_angle_deg * M_PI / 180.0;
    const auto near_line = [&](const FeatureTrack* track) { return angleToTravel(s, *track) < min_angle; };
    joining.erase(std::remove_if(joining.begin(), joining.end(), near_line), joining.end());
  }
  if (selection.min_motion_px >= 0.0 && pathBend(s) <= selection.max_bend) {
    joining = byMotion(s, joining, selection.min_motion_px, pixels_per_radian);
  }
  std::set<int64_t> ids;
  for (const FeatureTrack* track : joining) {
    if (static_cast<int>(ids.size()) >= room) break;
    ids.insert(track->id);
  }
  return ids;
}

}  // namespace msckf::filter
