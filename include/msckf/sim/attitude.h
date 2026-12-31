#pragma once

#include <sophus/so3.hpp>

namespace msckf {

/// Rotation from the body (x forward, y left, z up) to the world: roll, then pitch, then yaw (rad).
inline Sophus::SO3d fromRollPitchYaw(double roll, double pitch, double yaw) {
  return Sophus::SO3d::rotZ(yaw) * Sophus::SO3d::rotY(pitch) * Sophus::SO3d::rotX(roll);
}

}  // namespace msckf
