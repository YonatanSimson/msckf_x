#pragma once

#include "msckf/camera/camera_model.h"
#include "msckf/filter/sim_run.h"
#include "msckf/init/imu_init_state.h"
#include "msckf/sim/simulator.h"

#include <sophus/se3.hpp>

#include <functional>
#include <vector>

namespace msckf::filter {

/// Zero-mean normal vector with this sigma per axis.
using Draw = std::function<Eigen::Vector3d(double sigma)>;

/// What the start's errors are drawn from.
struct StartNoise {
  const ImuNoise& imu;
  const SimRunConfig& config;
  const Draw& draw;
};

/// The camera as the filter believes it to be.
struct SimCameraClaim {
  CameraModelPtr camera;
  Sophus::SE3d T_IC;
  Eigen::Vector2d center_shift;  ///< px, added to every observation
  double time_offset;            ///< s, t_imu = t_cam + time_offset
  double pixel_sigma;            ///< px
};

/// The truth at the first IMU sample at or after t.
const GroundTruth& truthAt(const SimData& d, double t);

/// The true state g0 minus an error drawn from the initial covariance: true = estimate (+) error.
ImuInitState perturbedStart(const GroundTruth& g0, const SimRunConfig& config, const Draw& draw);

/// Static initialization at g0's time, expressed in the simulation's frame (see alignToTruth). For a device held
/// level. @throws std::runtime_error when the device moves.
ImuInitState staticStart(const std::vector<ImuSample>& imu, const GroundTruth& g0, const StartNoise& noise);

/// The start of a real run (msckf_run): the first initialization that succeeds from t_start on, at rest or in motion,
/// tried every 0.5 s. In its own frame; see alignToTruth. @throws std::runtime_error when none does within 60 s.
ImuInitState estimatedStart(const SimData& data, const SimCameraClaim& claim, const StartNoise& noise);

/// For scoring only: expresses a start in the simulation's frame. The origin and yaw of a filter's own frame are
/// arbitrary, so in the common frame they carry no error at the start: the covariance loses both, and the part of the
/// velocity error that was a yaw error. What is measured from there on is drift.
void alignToTruth(const NavState& truth, ImuInitState* init);

}  // namespace msckf::filter
