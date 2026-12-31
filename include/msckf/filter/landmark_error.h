#pragma once

#include "msckf/filter/filter_state.h"
#include "msckf/sim/simulator.h"

#include <vector>

namespace msckf::filter {

/// How well a landmark is known as seen from the device, against what the filter claims. From the device, not in the
/// global frame, so that the drift of position and yaw does not count.
struct LandmarkError {
  int64_t id = 0;
  double angle_deg = -1.0;    ///< true angle to the line of travel, 0 to 90; -1 when the device stands still
  double range_error = 0.0;   ///< (true - estimated) / estimated distance
  double range_sigma = 0.0;   ///< its claimed standard deviation
  double nees = 0.0;          ///< of the position from the device, 3 dof
};

/// The errors of every landmark in the state. The simulated landmarks' ids are their indices.
std::vector<LandmarkError> landmarkErrors(const FilterState& s, const NavState& truth,
                                          const std::vector<msckf::Landmark>& true_landmarks);

}  // namespace msckf::filter
