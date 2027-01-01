#pragma once

#include "msckf/camera/camera_model.h"
#include "msckf/sim/trajectory.h"

#include <cstdint>
#include <string>

namespace msckf {

enum class Scenario {
  kHandheld,      // rich excitation in a room
  kCart,          // slow, planar, pushed (+-0.15 m/s surges at 0.6 Hz), exact stops, U-turns
  kFastRotation,  // rotation rates up to ~5 rad/s, small translation
  kCar,           // KITTI-like driving: 8-12 m/s cruise, braking for 90 deg turns, rolling start
  kFigure8,       // analytic Lissajous figure-8 (LissajousConfig defaults), 2 s static start and 2 s ramp
  kSurvey,        // the survey cart: back and forth over parallel 20 m passes without stopping (SurveyPlan)
  kDrone,         // an FPV drone: take-off, 20 laps of a fast figure-8, landing at the start (DroneFlight)
};

std::string toString(Scenario scenario);

/// Scenario from its command-line name: handheld, cart, fast_rotation, car, figure8, survey or drone.
/// @throws std::invalid_argument for any other name.
Scenario parseScenario(const std::string& name);

/// The camera of the simulations unless told otherwise: EuRoC cam0 (pinhole, radial-tangential, 752 x 480), which sees
/// about 93 x 60 degrees.
CameraModelPtr simulatedCamera();

/// An equidistant fisheye (Kannala-Brandt without distortion), 1920 x 1080: 150 degrees over the width and 84 over the
/// height, 733 px per radian.
CameraModelPtr simulatedFisheye();

/// The camera the scenario is meant for: the fisheye for the cart, the survey and the drone, EuRoC's for the others.
CameraModelPtr scenarioCamera(Scenario scenario);

/// Camera from its command-line name: euroc or fisheye150.
/// @throws std::invalid_argument for any other name.
CameraModelPtr parseCamera(const std::string& name);

struct SimConfig;

/// Multiplies the density of every kind of landmark: a wider camera sees more of them.
void scaleLandmarkDensity(SimConfig& config, double scale);

// Simulator settings that suit the scenario: handheld, fast rotation and the
// figure-8 are indoor rooms with a ceiling; the cart is outdoors (ground and
// distant walls, no ceiling); the drone flies in a hall, its camera pitched up by 45 degrees against the frame. The
// figure-8 and the drone draw turn-on biases.
SimConfig defaultSimConfig(Scenario scenario);

/// The same camera turned to look backwards, as when the device drives in reverse: features move towards the point
/// the device comes from instead of away from the one it goes to.
Sophus::SO3d rearFacing(const Sophus::SO3d& R_IC);

// IMU-frame convention for all scenarios: x forward, y left, z up.
// The spline covers at least [0, duration].
TrajectoryPtr makeScenario(Scenario scenario, double duration, uint64_t seed);

}  // namespace msckf
