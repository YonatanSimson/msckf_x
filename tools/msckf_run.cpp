// MSCKF on a recorded sequence (plan, Stage 3: "MSCKF on real data").
//
//   msckf_run --euroc DIR --tracks tracks.csv --out DIR [--cam cam0] [--camchain YAML] [--imu-yaml YAML]
//             [--gt CSV --bias zero|gt|gyro-gt|acc-gt --init estimate|gt] [--imu-noise-scale K] [--pixel-sigma PX]
//             [--gyro-bias-sigma RPS] [--acc-bias-sigma MPS2]
//             [--filter-imu-noise-scale K] [--filter-pixel-sigma PX] [--clones N] [--no-fej] [--no-zupt]
//             [--in-place] [--landmarks N] [--landmark-drift PX] [--settled-velocity-sigma MPS]
//             [--settled-travel M] [--image-center-sigma PX] [--travel-cone DEG | --travel-cone-landmarks DEG]
//
// Sequences in EuRoC layout (EuRoC, TUM-VI, LaMAria and KITTI conversions)
// with the front end's tracks (tracker_eval tracks). Initializes with the
// Stage 1b pipeline (initializeDynamic, retried every 0.5 s until it
// succeeds), then runs the filter on every later image.
//
// Biases: zero, or with --bias gt EuRoC's ground-truth biases at the start
// (the initializer's "prior calibration"; the filter estimates them after).
// --gyro-bias-sigma, --acc-bias-sigma: how far off those priors may be; the
// default is 0.1 rad/s and 0.1 m/s^2 with --bias zero, wide enough for an uncalibrated IMU (EuRoC's gyro bias is
// 0.08 rad/s), and a prior calibration's otherwise.
// --in-place: a device held in place but turning is a start, too; by default it waits until the device
// stands still or moves, because without parallax the filter drifts on the IMU alone.
// With --init gt (diagnosis) the filter starts at EuRoC's ground-truth state
// nearest after the time the initialization reached; run.csv then still has the
// initialization's own errors. --filter-* give the filter its own noise; the
// default is the initialization's.
// --landmarks N: keep up to N long-lived landmarks in the state (default 50, and none with --no-fej: without FEJ they
// make the filter too sure of its yaw. Giving both is for diagnosis).
// --landmark-drift: tracking drift of the landmarks the filter expects, px per image (default 0).
// --settled-velocity-sigma: FEJ and landmarks wait until the velocity is known this well (default 0.2 m/s; inf: no wait).
// --settled-travel: they also wait until the motion since the start or the last stop spanned this much, m (default 0.5),
// or for 10 s without the zero-velocity update.
// --image-center-sigma: estimate the image center (cx, cy) too, this far from the calibration's at one sigma, px
// (default 0: not estimated). The initialization keeps the calibration's center. On real data the claimed sigma is far
// too small: do not read the estimate as a calibration.
// --travel-cone: while the device travels straight at a constant speed, ignore the features within DEG of the direction
// of travel, ahead and behind (default 0: use all features). 20 suits carts and cars, which mostly drive straight.
// --travel-cone-landmarks: only keep them from becoming landmarks.
// The defaults are the setting that passed the goal check
// (python/msckf_gates/stage3_goal_check.py), without the noise, which each dataset has to give.
// The extrinsic and time offset start at the calibration (Kalibr's timeshift_cam_imu,
// when the camchain or sensor.yaml has it) and are estimated.
//
// Output in --out:
//   est.txt     IMU pose per image (TUM format, IMU clock), for msckf_eval
//   frames.csv  per image: features, used, rejections, rows, NIS, time, whether the zero-velocity
//               update handled it, and with --gt (yaw and position aligned at the start) the NEES
//               of the orientation and position (3 dof each), tilt (2) and yaw (1), and the tilt
//               and yaw errors; landmarks in the state, added, used and rejected by the gate, and their NIS;
//               the velocity's sigma before the update (IMU frame), whether the filter was settled and whether
//               it took the motion as straight travel; the image center's offset from the calibration and its sigmas, px (0 when it is not estimated);
//               the extrinsic's change from the calibration (rotation in the camera frame, deg; translation in
//               the IMU frame, cm) and the rotation's sigmas, deg
//   run.csv     initialization time and kind, images processed, divergence, and with
//               EuRoC's state ground truth the initialization's errors against it

#include "msckf/calib/kalibr_io.h"
#include "msckf/eval/trajectory.h"
#include "msckf/eval/trajectory_nees.h"
#include "msckf/filter/msckf.h"
#include "msckf/init/dynamic_init.h"
#include "msckf/init/ground_truth_init.h"
#include "msckf/io/euroc.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <string>

namespace fs = std::filesystem;
using namespace msckf;

namespace {

struct Args {
  std::string euroc, cam = "cam0", camchain, tracks, imu_yaml, gt;
  double min_baseline_m = filter::UpdateOptions{}.min_baseline_m;
  double zupt_shake_px = filter::ZeroVelocityOptions{}.max_shake_px;
  double settled_velocity_sigma = 0.2;  // m/s
  double settled_travel_m = 0.5;
  double image_center_sigma = filter::StateOptions{}.image_center_sigma;
  std::string bias = "zero", init = "estimate", out = "msckf_run_out";
  double imu_noise_scale = 1.0, pixel_sigma = 1.0;
  std::optional<double> filter_imu_noise_scale, filter_pixel_sigma;  // default: the initialization's
  std::optional<double> gyro_bias_sigma, acc_bias_sigma;  // default: kUnknownBiasSigma or the config's
  double landmark_drift_px = filter::LandmarkOptions{}.drift_px;
  filter::StraightTravelOptions straight_travel;
  int clones = filter::MsckfOptions{}.max_clones;
  std::optional<int> landmarks;  // default: kLandmarks with FEJ, else none
  bool fej = true, zupt = true, in_place = false;
};

struct Sequence {
  calib::KalibrCamera camera;
  std::vector<ImuSample> imu;
  std::vector<io::TrackedFrame> frames;
  ImuNoise noise;
  std::vector<io::EurocState> truth;  // EuRoC's state ground truth; empty for pose-only files or without --gt
};

struct Initialization {
  ImuInitState state;
  std::string kind;  // static, in_place, linear, dynamic
};

constexpr int kLandmarks = 50;
constexpr double kUnknownBiasSigma = 0.1;  // rad/s and m/s^2, around zero biases
constexpr double kRetryStep = 0.5;   // s between initialization attempts
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
const eval::TrajectoryNeesSample kNoNees{{kNaN, kNaN, kNaN}, {kNaN, kNaN, kNaN, kNaN}};  // no ground truth
constexpr double kMaxPosition = 1e4;  // m; beyond this the filter has diverged

ImuNoise loadImuNoise(const Args& a) {
  if (a.imu_yaml.empty()) {
    std::cerr << "\n****************************************************************\n"
              << "WARNING: no --imu-yaml given: using the built-in EuRoC IMU noise\n"
              << "         densities. Wrong for any other IMU; pass its Kalibr yaml.\n"
              << "****************************************************************\n\n";
  }
  return a.imu_yaml.empty() ? ImuNoise{} : calib::loadKalibrImu(a.imu_yaml);
}

ImuNoise scaled(ImuNoise noise, double scale) {
  noise.gyro_noise *= scale;
  noise.acc_noise *= scale;
  noise.gyro_bias_walk *= scale;
  noise.acc_bias_walk *= scale;
  return noise;
}

Sequence loadSequence(const Args& a) {
  Sequence s;
  s.camera = calib::loadSequenceCamera(a.euroc, a.cam, a.camchain);
  if (!s.camera.has_T_IC) throw std::runtime_error("camera has no extrinsic (T_cam_imu / T_BS)");
  s.imu = io::readEurocImu((fs::path(a.euroc) / "mav0" / "imu0" / "data.csv").string());
  s.frames = io::readTracks(a.tracks);
  // Camera times onto the IMU clock with the calibrated shift; t_d then estimates the remainder.
  for (io::TrackedFrame& f : s.frames) f.t += s.camera.timeshift_cam_imu;
  if (s.frames.empty() || s.imu.empty()) throw std::runtime_error("no images or no IMU samples");
  if (a.init != "estimate" && a.init != "gt") throw std::invalid_argument("--init " + a.init);
  if (!a.gt.empty()) s.truth = io::readEurocStates(a.gt);
  if ((a.bias != "zero" || a.init == "gt") && s.truth.empty()) {
    throw std::runtime_error("--bias other than zero and --init gt need EuRoC's state ground truth");
  }
  s.noise = loadImuNoise(a);
  return s;
}

std::vector<InitFrame> initFrames(const Sequence& s) {
  std::vector<InitFrame> out;
  for (const io::TrackedFrame& tf : s.frames) {
    InitFrame& fr = out.emplace_back();
    fr.t = tf.t;
    for (const auto& [id, uv] : tf.uv) {
      Eigen::Vector3d b;
      if (s.camera.model->unproject(uv, b)) fr.bearings.emplace_back(id, b);
    }
  }
  return out;
}

std::string initKind(const DynamicInitResult& r) {
  return r.in_place ? "in_place" : r.is_static ? "static" : r.linear_only ? "linear" : "dynamic";
}

/// Sets how far the biases may be from the prior: the given sigmas, else wide ones for zero biases.
void setBiasSigmas(const Args& a, DynamicInitConfig* cfg) {
  const auto sigma = [&](const std::optional<double>& given) {
    return given || a.bias != "zero" ? given : std::optional<double>(kUnknownBiasSigma);
  };
  if (const auto gyro = sigma(a.gyro_bias_sigma)) cfg->refinement.gyro_bias_sigma = *gyro;
  if (const auto acc = sigma(a.acc_bias_sigma)) cfg->refinement.acc_bias_sigma = cfg->static_init.acc_bias_sigma = *acc;
}

// The first successful initialization from the start, one attempt every kRetryStep.
Initialization initialize(const Sequence& s, const Args& a) {
  const std::vector<InitFrame> frames = initFrames(s);
  const double pixels_per_radian = pixelsPerRadian(*s.camera.model);
  DynamicInitConfig cfg;
  cfg.pixels_per_radian = pixels_per_radian;
  cfg.try_in_place = a.in_place;
  cfg.refinement.bearing_sigma = a.pixel_sigma / pixels_per_radian;
  setBiasSigmas(a, &cfg);
  const double t_end = std::min(frames.back().t, s.imu.back().t) - cfg.max_window;
  for (double t0 = std::max(frames.front().t, s.imu.front().t) + 0.5; t0 < t_end; t0 += kRetryStep) {
    const auto [bg, ba] = biasPrior(a.bias, s.truth, t0);
    const DynamicInitResult r = initializeDynamic(s.imu, frames, t0, s.camera.T_IC, bg, ba,
                                                  scaled(s.noise, a.imu_noise_scale), cfg);
    if (r.ok) return {r.refinement.state, initKind(r)};
  }
  throw std::runtime_error("initialization failed on the whole sequence");
}

filter::MsckfOptions filterOptions(const Sequence& s, const Args& a) {
  filter::MsckfOptions options;
  options.noise = scaled(s.noise, a.filter_imu_noise_scale.value_or(a.imu_noise_scale));
  options.max_clones = a.clones;
  options.landmarks.max_landmarks = a.landmarks.value_or(a.fej ? kLandmarks : 0);
  options.landmarks.drift_px = a.landmark_drift_px;
  options.settled_velocity_sigma = a.settled_velocity_sigma;
  options.settled_travel_m = a.settled_travel_m;
  options.straight_travel = a.straight_travel;
  options.state.fej = a.fej;
  options.state.image_center_sigma = a.image_center_sigma;
  options.zero_velocity.enabled = a.zupt;
  options.zero_velocity.max_shake_px = a.zupt_shake_px;
  options.update.min_baseline_m = a.min_baseline_m;
  options.update.pixel_noise = a.filter_pixel_sigma.value_or(a.pixel_sigma);
  return options;
}

// Extrinsic rotation, translation and time offset sigmas: calibrated values.
Eigen::Matrix<double, 7, 7> calibrationCovariance() {
  Eigen::Matrix<double, 7, 1> sd;
  sd << Eigen::Vector3d::Constant(0.5 * M_PI / 180.0), Eigen::Vector3d::Constant(0.01), 0.005;
  return sd.cwiseAbs2().asDiagonal();
}

// The image center's offset and its two sigmas, px.
void writeImageCenter(std::ostream& csv, const filter::FilterState& s) {
  const int c = s.imageCenterIndex();
  Eigen::Vector2d sigma = Eigen::Vector2d::Zero();
  if (c >= 0) sigma = s.P.diagonal().segment<2>(c).cwiseSqrt();
  csv << ',' << s.image_center_offset.x() << ',' << s.image_center_offset.y() << ',' << sigma.x() << ',' << sigma.y();
}

// The extrinsic's change from the calibration: Log(R_calib^T R) in the camera frame, deg, and the translation in the
// IMU frame, cm; then the rotation's sigmas, deg.
void writeExtrinsic(std::ostream& csv, const filter::FilterState& s, const Sophus::SE3d& T_IC_calib) {
  const Eigen::Vector3d turn = (T_IC_calib.so3().inverse() * s.R_IC).log() * 180.0 / M_PI;
  const Eigen::Vector3d shift = 100.0 * (s.p_IC - T_IC_calib.translation());
  const Eigen::Vector3d sigma = s.P.diagonal().segment<3>(s.extrinsicIndex()).cwiseSqrt() * 180.0 / M_PI;
  for (const Eigen::Vector3d& v : {turn, shift, sigma}) csv << ',' << v.x() << ',' << v.y() << ',' << v.z();
}

void writeFrame(std::ostream& csv, double t, const filter::FrameResult& r, const eval::TrajectoryNeesSample& nees) {
  const filter::UpdateStats& u = r.update;
  csv << t << ',' << u.features << ',' << u.used << ',' << u.rejected_triangulation << ',' << u.rejected_chi2 << ','
      << u.rows << ',' << u.nis << ',' << r.time_ms << ','
      << r.zero_velocity << ',' << nees.pose.orientation << ',' << nees.pose.position << ',' << nees.attitude.tilt
      << ',' << nees.attitude.yaw << ',' << nees.attitude.tilt_error * 180.0 / M_PI << ','
      << nees.attitude.yaw_error * 180.0 / M_PI << ',' << r.landmarks.in_state << ',' << r.landmarks.added << ','
      << r.landmarks.used << ',' << r.landmarks.rejected_chi2 << ',' << r.landmarks.nis << ','
      << r.velocity_sigma << ',' << r.settled << ',' << r.straight_travel;
}

bool diverged(const filter::FilterState& s) {
  return !s.nav.p_GI.allFinite() || !s.P.allFinite() || s.nav.p_GI.norm() > kMaxPosition;
}

// Runs the filter on every image after the initialization; returns the images
// processed and whether it diverged.
std::pair<int, bool> runFilter(const Sequence& s, const Initialization& init, const Args& a) {
  const Sophus::SE3d& T_IC = s.camera.T_IC;
  filter::Msckf msckf(s.camera.model, init.state, T_IC.so3(), T_IC.translation(), 0.0, calibrationCovariance(),
                      filterOptions(s, a));
  std::ofstream csv(fs::path(a.out) / "frames.csv");
  csv << "t,features,used,rejected_triangulation,rejected_chi2,rows,nis,time_ms,zero_velocity,"
         "nees_ori,nees_pos,nees_tilt,nees_yaw,tilt_err_deg,yaw_err_deg,"
         "landmarks,landmarks_added,landmarks_used,landmarks_rejected,landmark_nis,velocity_sigma,settled,straight_travel,"
         "center_dx,center_dy,center_sigma_x,center_sigma_y,"
         "ext_rx,ext_ry,ext_rz,ext_dx,ext_dy,ext_dz,ext_sigma_rx,ext_sigma_ry,ext_sigma_rz\n"
      << std::setprecision(15);
  eval::TrajectoryNees nees(a.gt.empty() ? eval::Trajectory{} : eval::readEurocGroundTruth(a.gt));
  eval::Trajectory est;
  size_t imu_i = 0;
  int images = 0;
  bool div = false;
  for (const io::TrackedFrame& tf : s.frames) {
    const double t_img = tf.t + msckf.state().t_d;
    if (t_img <= init.state.t) continue;
    // Up to the first sample past the image time (+10 ms), whatever the IMU rate.
    while (imu_i < s.imu.size() && (imu_i == 0 || s.imu[imu_i - 1].t <= t_img + 0.01)) msckf.addImu(s.imu[imu_i++]);
    if (s.imu.back().t < t_img) break;
    std::vector<filter::FeatureObservation> obs;
    for (const auto& [id, uv] : tf.uv) obs.push_back({id, uv});
    const filter::FrameResult result = msckf.addImage(tf.t, obs);
    const double t_pose = tf.t + msckf.state().t_d;
    writeFrame(csv, tf.t, result, nees.evaluate(t_pose, result.T_GI, result.cov_pose).value_or(kNoNees));
    writeImageCenter(csv, msckf.state());
    writeExtrinsic(csv, msckf.state(), T_IC);
    csv << '\n';
    ++images;
    if ((div = diverged(msckf.state()))) break;
    est.push_back({t_pose, result.T_GI});
  }
  eval::writeTum((fs::path(a.out) / "est.txt").string(), est);
  return {images, div};
}

constexpr const char* kInitErrorColumns =
    ",init_gt_gap_s,init_tilt_err_deg,init_vel_err_mps,init_bg_err_rps,init_ba_err_mps2,"
    "init_tilt_sigma_deg,init_vel_sigma_mps";

// The initialization's errors, its own sigmas, and the gap to the ground-truth state compared with.
void writeInitError(std::ostream& csv, const ImuInitState& estimate, const io::EurocState& truth) {
  const InitStateError e = initStateError(estimate, truth);
  const double tilt_sigma = std::sqrt(estimate.P.diagonal().segment<3>(imu_err::kTheta).sum()) * 180.0 / M_PI;
  const double velocity_sigma = std::sqrt(estimate.P.diagonal().segment<3>(imu_err::kV).sum());
  csv << ',' << truth.t - estimate.t << ',' << e.tilt_deg << ',' << e.velocity_mps << ',' << e.gyro_bias_rps << ','
      << e.acc_bias_mps2 << ',' << tilt_sigma << ',' << velocity_sigma;
}

int run(const Args& a) {
  if (a.euroc.empty() || a.tracks.empty()) throw std::invalid_argument("--euroc and --tracks are required");
  fs::create_directories(a.out);
  const Sequence s = loadSequence(a);
  const Initialization init = initialize(s, a);
  const std::optional<io::EurocState> truth =
      s.truth.empty() ? std::nullopt : std::optional(groundTruthAtOrAfter(s.truth, init.state.t));
  const Initialization start =
      a.init == "gt" ? Initialization{groundTruthInit(*truth), "gt"} : init;
  const auto [images, div] = runFilter(s, start, a);
  std::ofstream csv(fs::path(a.out) / "run.csv");
  csv << "t_init,init,images,diverged" << (truth ? kInitErrorColumns : "") << '\n'
      << std::setprecision(15) << start.state.t << ',' << start.kind << ',' << images << ',' << div;
  if (truth) writeInitError(csv, init.state, *truth);
  csv << '\n';
  std::cout << "initialized at " << start.state.t << " s (" << start.kind << "); " << images << " images"
            << (div ? ", DIVERGED" : "") << "\n";
  return 0;
}

Args parseArgs(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--euroc") a.euroc = next();
    else if (arg == "--cam") a.cam = next();
    else if (arg == "--camchain") a.camchain = next();
    else if (arg == "--tracks") a.tracks = next();
    else if (arg == "--imu-yaml") a.imu_yaml = next();
    else if (arg == "--gt") a.gt = next();
    else if (arg == "--bias") a.bias = next();
    else if (arg == "--init") a.init = next();
    else if (arg == "--imu-noise-scale") a.imu_noise_scale = std::stod(next());
    else if (arg == "--pixel-sigma") a.pixel_sigma = std::stod(next());
    else if (arg == "--filter-imu-noise-scale") a.filter_imu_noise_scale = std::stod(next());
    else if (arg == "--filter-pixel-sigma") a.filter_pixel_sigma = std::stod(next());
    else if (arg == "--gyro-bias-sigma") a.gyro_bias_sigma = std::stod(next());
    else if (arg == "--acc-bias-sigma") a.acc_bias_sigma = std::stod(next());
    else if (arg == "--clones") a.clones = std::stoi(next());
    else if (arg == "--settled-velocity-sigma") a.settled_velocity_sigma = std::stod(next());
    else if (arg == "--settled-travel") a.settled_travel_m = std::stod(next());
    else if (arg == "--image-center-sigma") a.image_center_sigma = std::stod(next());
    else if (arg == "--travel-cone") a.straight_travel.cone_deg = std::stod(next());
    else if (arg == "--travel-cone-landmarks") {
      a.straight_travel.cone_deg = std::stod(next());
      a.straight_travel.scope = filter::ConeScope::kNewLandmarks;
    }
    else if (arg == "--landmarks") a.landmarks = std::stoi(next());
    else if (arg == "--landmark-drift") a.landmark_drift_px = std::stod(next());
    else if (arg == "--min-baseline") a.min_baseline_m = std::stod(next());
    else if (arg == "--zupt-shake") a.zupt_shake_px = std::stod(next());
    else if (arg == "--no-fej") a.fej = false;
    else if (arg == "--no-zupt") a.zupt = false;
    else if (arg == "--in-place") a.in_place = true;
    else if (arg == "--out") a.out = next();
    else throw std::invalid_argument("unknown option " + arg);
  }
  return a;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(parseArgs(argc, argv));
  } catch (const std::exception& e) {
    std::cerr << "msckf_run: " << e.what() << "\n";
    return 2;
  }
}
