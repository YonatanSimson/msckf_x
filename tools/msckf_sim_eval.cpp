// Runs the MSCKF on simulated scenarios, Monte Carlo over IMU noise, pixel
// noise and the initial error (plan, Stage 3 metrics: consistency, calibration
// convergence). Every run shares the trajectory (scenario seed 1), or with
// --vary-path run r drives that of seed r. Run r uses noise seed r, from --first-run
// (default 1) on, so that parts of a set can run at the same time.
//
//   msckf_sim_eval [--scenario handheld|cart|fast_rotation|car|survey] [--runs N] [--first-run R] [--duration S]
//                  [--no-fej] [--no-extrinsic] [--no-time-offset] [--clones N]
//                  [--landmarks N] [--landmark-min-angle DEG] [--landmark-min-motion PX] [--landmark-max-bend RATIO]
//                  [--travel-cone DEG | --travel-cone-landmarks DEG] [--landmark-stats]
//                  [--camera euroc|fisheye150] [--landmark-density K] [--trajectory] [--rear-camera]
//                  [--landmark-drift PX] [--settled-velocity-sigma MPS] [--pixel-noise PX]
//                  [--settled-travel M] [--image-center-sigma PX] [--pixel-walk PX] [--zupt-shake PX]
//                  [--min-parallax DEG] [--init-scale K]
//                  [--depth-stats] [--oracle-jacobians] [--oracle-selection] [--filter-noise-scale K]
//                  [--no-perturb] [--static-start | --estimated-start] [--start-time S] [--vary-path] --out DIR
//
// --static-start: start from static initialization, not from the truth with drawn errors. Needs a scenario at rest in
// its first second (cart, survey). --estimated-start: msckf_run's initialization, which finds out by itself whether the
// device moves; with --start-time after the drive has begun, a start in motion.
//
// Output: epochs.csv, one row per run and image: true speed, errors of the newest clone
// (rotation in deg, position in m), velocity error (m/s), pose / orientation /
// position / velocity NEES, calibration errors, observations in the image,
// update statistics and time, image center error (px) and its NEES, NEES of the camera's position. --image-center-sigma
// moves each run's true center by a draw with this sigma and lets the filter estimate it.
// With --depth-stats, depth.csv: log(estimated / true depth) of every used feature.
// With --landmark-stats, landmarks.csv: error and claim of each landmark in the state (LandmarkError), every second.
// With --trajectory, trajectory.csv: true and estimated position and its claimed sigma per axis (m), every image,
// whether the filter took it as straight travel or standing still, and the true attitude.
// --travel-cone ignores the features within DEG of the direction of travel while the device travels straight;
// --travel-cone-landmarks only keeps them from becoming landmarks.
// --landmark-density multiplies the number of points in the scene.
// --rear-camera turns the camera to look backwards.
// The Stage 3 gate (python/msckf_gates/stage3_sim.py) computes the metrics.

#include "msckf/eval/nees.h"
#include "msckf/filter/sim_run.h"
#include "msckf/sim/scenarios.h"

#include <Eigen/Cholesky>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace fs = std::filesystem;
using namespace msckf;

namespace {

struct Args {
  // px. The simulated 1 px white noise alone spreads the disparity to about 3 px; the real tracker stays below 0.5.
  double zupt_shake_px = filter::ZeroVelocityOptions{}.max_shake_px;
  std::string scenario = "handheld", out = "msckf_sim_out";
  std::string camera;  // empty: scenarioCamera
  double landmark_density = 1.0;   // times the scenario's
  double landmark_drift_px = 0.0;  // that the filter expects
  filter::LandmarkSelection selection;
  filter::StraightTravelOptions straight_travel;
  bool landmark_stats = false, trajectory = false, rear_camera = false, vary_path = false;
  int runs = 20, first_run = 1, clones = 11, landmarks = 0;
  double pixel_walk = 0.0;  // tracking drift per image, which the filter does not know of
  double duration = 60.0, pixel_noise = -1.0, min_parallax_deg = filter::UpdateOptions{}.min_parallax_deg;
  double filter_noise_scale = 1.0;  // filter's pixel sigma / simulated
  double init_scale = 1.0;  // scales every initial sigma (SimRunConfig)
  double settled_velocity_sigma = filter::MsckfOptions{}.settled_velocity_sigma;
  double settled_travel_m = filter::MsckfOptions{}.settled_travel_m;
  double image_center_sigma = 0.0;  // px; of the simulated error and of the filter's prior
  bool depth_stats = false, oracle_jacobians = false, oracle_selection = false;  // diagnosis, with the true landmarks
  bool fej = true, extrinsic = true, time_offset = true, perturb = true;
  filter::SimStart start = filter::SimStart::kDrawn;
  double start_time = filter::SimRunConfig{}.t_start;
};

constexpr int kLandmarkStatsEvery = 20;  // images, 1 s

std::ofstream openLandmarkCsv(const fs::path& dir) {
  std::ofstream csv(dir / "landmarks.csv");
  csv << "run,t,id,angle_deg,range_error,range_sigma,nees\n";
  return csv;
}

void writeLandmarks(std::ostream& csv, int run, const std::vector<filter::SimEpoch>& epochs) {
  for (size_t i = 0; i < epochs.size(); i += kLandmarkStatsEvery) {
    for (const filter::LandmarkError& l : epochs[i].landmarks) {
      csv << run << ',' << epochs[i].t << ',' << l.id << ',' << l.angle_deg << ',' << l.range_error << ','
          << l.range_sigma << ',' << l.nees << '\n';
    }
  }
}

std::ofstream openTrajectoryCsv(const fs::path& dir) {
  std::ofstream csv(dir / "trajectory.csv");
  csv << "run,t,x,y,z,x_est,y_est,z_est,x_sigma,y_sigma,z_sigma,straight_travel,zero_velocity,"
         "qx,qy,qz,qw\n" << std::setprecision(10);
  return csv;
}

void writeTrajectory(std::ostream& csv, int run, const std::vector<filter::SimEpoch>& epochs) {
  const Eigen::IOFormat comma(Eigen::StreamPrecision, Eigen::DontAlignCols, ",", ",");
  for (const filter::SimEpoch& e : epochs) {
    const Eigen::Vector3d sigma = e.cov_pose.diagonal().tail<3>().cwiseSqrt();
    csv << run << ',' << e.t << ',' << e.T_true.translation().format(comma) << ','
        << e.T_est.translation().format(comma) << ',' << sigma.format(comma) << ',' << e.straight_travel << ','
        << e.zero_velocity << ',' << e.T_true.unit_quaternion().coeffs().format(comma) << '\n';
  }
}

int run(const Args& a) {
  const Scenario scenario = parseScenario(a.scenario);
  const CameraModelPtr camera = a.camera.empty() ? scenarioCamera(scenario) : parseCamera(a.camera);
  filter::MsckfOptions options;
  options.state.fej = a.fej;
  options.state.estimate_extrinsic = a.extrinsic;
  options.state.estimate_time_offset = a.time_offset;
  options.state.image_center_sigma = a.image_center_sigma;
  options.max_clones = a.clones;
  options.landmarks.max_landmarks = a.landmarks;
  options.landmarks.drift_px = a.landmark_drift_px;
  options.landmarks.selection = a.selection;
  options.straight_travel = a.straight_travel;
  options.settled_velocity_sigma = a.settled_velocity_sigma;
  options.settled_travel_m = a.settled_travel_m;
  options.update.min_parallax_deg = a.min_parallax_deg;
  options.zero_velocity.max_shake_px = a.zupt_shake_px;

  fs::create_directories(a.out);
  std::ofstream csv(fs::path(a.out) / "epochs.csv");
  csv << "run,t,speed_mps,rot_err_deg,pos_err_m,pos_err_z_m,vel_err_mps,nees_pose,nees_ori,nees_pos,nees_vel,"
         "nees_bg,nees_ba,ext_rot_err_deg,ext_pos_err_m,td_err_ms,observations,features,used,"
         "rejected_triangulation,rejected_chi2,rows,nis,time_ms,center_err_px,center_nees,nees_ext_pos\n"
      << std::setprecision(10);
  std::ofstream depth_csv;
  if (a.depth_stats) {
    depth_csv.open(fs::path(a.out) / "depth.csv");
    depth_csv << "run,t,depth_log_ratio\n";
  }
  std::ofstream trajectory_csv;
  if (a.trajectory) trajectory_csv = openTrajectoryCsv(a.out);
  std::ofstream landmark_csv;
  if (a.landmark_stats) landmark_csv = openLandmarkCsv(a.out);
  for (int r = a.first_run; r < a.first_run + a.runs; ++r) {
    SimConfig c = defaultSimConfig(scenario);
    c.duration = a.duration + 2.0;
    scaleLandmarkDensity(c, a.landmark_density);
    if (a.rear_camera) c.R_IC = rearFacing(c.R_IC);
    c.seed = static_cast<uint64_t>(r);
    if (a.pixel_noise >= 0.0) c.pixel_noise = a.pixel_noise;
    c.pixel_walk = a.pixel_walk;
    options.update.pixel_noise = std::max(c.pixel_noise, 0.1) * a.filter_noise_scale;
    const Simulator sim(c, makeScenario(scenario, c.duration + 1.0, a.vary_path ? c.seed : 1), camera);
    const SimData data = sim.run();
    options.update.oracle_jacobians = a.oracle_jacobians;
    options.update.oracle_selection = a.oracle_selection;
    if (a.depth_stats || a.oracle_jacobians || a.oracle_selection) {
      options.update.landmark_oracle = [&data](int64_t id, Eigen::Vector3d* p) {
        if (id < 0 || id >= static_cast<int64_t>(data.landmarks.size())) return false;
        *p = data.landmarks[static_cast<size_t>(id)].p_G;  // ids are indices
        return true;
      };
    }
    filter::SimRunConfig rc;
    rc.seed = static_cast<uint64_t>(1000 + r);
    rc.perturb = a.perturb;
    rc.start = a.start;
    rc.t_start = a.start_time;
    for (double* s : {&rc.sigma_theta, &rc.sigma_p, &rc.sigma_v, &rc.sigma_bg, &rc.sigma_ba, &rc.sigma_ext_theta,
                      &rc.sigma_ext_p, &rc.sigma_td, &rc.static_acc_bias_sigma}) {
      *s *= a.init_scale;
    }
    const auto epochs = filter::runFilterOnSimulation(sim, camera, data, options, rc);
    options.update.landmark_oracle = nullptr;  // it refers to this run's data
    if (a.trajectory) writeTrajectory(trajectory_csv, r, epochs);
    if (a.landmark_stats) writeLandmarks(landmark_csv, r, epochs);
    double sum_pose = 0.0;
    for (const auto& e : epochs) {
      const eval::PoseNees n = eval::poseNees(e.T_est, e.cov_pose, e.T_true);
      const Eigen::Vector3d dv = e.v_true - e.v_est;
      const double nees_v = dv.dot(e.cov_v.ldlt().solve(dv));
      const Eigen::Vector3d dth = (e.T_est.so3().inverse() * e.T_true.so3()).log();
      sum_pose += n.pose;
      if (a.depth_stats) {
        for (double d : e.update.depth_log_ratio) depth_csv << r << ',' << e.t << ',' << d << '\n';
      }
      csv << r << ',' << e.t << ',' << e.v_true.norm() << ',' << dth.norm() * 180.0 / M_PI << ','
          << (e.T_true.translation() - e.T_est.translation()).norm() << ','
          << e.T_true.translation().z() - e.T_est.translation().z() << ',' << dv.norm() << ',' << n.pose << ','
          << n.orientation << ',' << n.position << ',' << nees_v << ',' << e.nees_bg << ',' << e.nees_ba << ',' << e.ext_theta_err.norm() * 180.0 / M_PI
          << ',' << e.ext_p_err.norm() << ',' << e.td_err * 1e3 << ',' << e.observations << ',' << e.update.features << ','
          << e.update.used << ',' << e.update.rejected_triangulation << ',' << e.update.rejected_chi2 << ','
          << e.update.rows << ',' << e.update.nis << ',' << e.time_ms << ',' << e.center_err.norm()
          << ',' << e.center_nees << ',' << e.nees_ext_p << '\n';
    }
    if (!epochs.empty()) {
      const auto& l = epochs.back();
      std::cout << "run " << r << ": " << epochs.size() << " images, final pos err "
                << (l.T_true.translation() - l.T_est.translation()).norm() << " m, mean pose NEES "
                << sum_pose / static_cast<double>(epochs.size()) << '\n';
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      const auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
        return argv[++i];
      };
      if (arg == "--scenario") a.scenario = next();
      else if (arg == "--runs") a.runs = std::stoi(next());
      else if (arg == "--first-run") a.first_run = std::stoi(next());
      else if (arg == "--duration") a.duration = std::stod(next());
      else if (arg == "--clones") a.clones = std::stoi(next());
      else if (arg == "--settled-velocity-sigma") a.settled_velocity_sigma = std::stod(next());
      else if (arg == "--settled-travel") a.settled_travel_m = std::stod(next());
      else if (arg == "--image-center-sigma") a.image_center_sigma = std::stod(next());
      else if (arg == "--landmarks") a.landmarks = std::stoi(next());
      else if (arg == "--landmark-min-angle") a.selection.min_travel_angle_deg = std::stod(next());
      else if (arg == "--landmark-min-motion") a.selection.min_motion_px = std::stod(next());
      else if (arg == "--landmark-max-bend") a.selection.max_bend = std::stod(next());
      else if (arg == "--travel-cone") a.straight_travel.cone_deg = std::stod(next());
      else if (arg == "--travel-cone-landmarks") {
        a.straight_travel.cone_deg = std::stod(next());
        a.straight_travel.scope = filter::ConeScope::kNewLandmarks;
      }
      else if (arg == "--camera") a.camera = next();
      else if (arg == "--landmark-density") a.landmark_density = std::stod(next());
      else if (arg == "--rear-camera") a.rear_camera = true;
      else if (arg == "--trajectory") a.trajectory = true;
      else if (arg == "--landmark-stats") a.landmark_stats = true;
      else if (arg == "--landmark-drift") a.landmark_drift_px = std::stod(next());
      else if (arg == "--pixel-noise") a.pixel_noise = std::stod(next());
      else if (arg == "--pixel-walk") a.pixel_walk = std::stod(next());
      else if (arg == "--min-parallax") a.min_parallax_deg = std::stod(next());
      else if (arg == "--zupt-shake") a.zupt_shake_px = std::stod(next());
      else if (arg == "--filter-noise-scale") a.filter_noise_scale = std::stod(next());
      else if (arg == "--init-scale") a.init_scale = std::stod(next());
      else if (arg == "--depth-stats") a.depth_stats = true;
      else if (arg == "--oracle-jacobians") a.oracle_jacobians = true;
      else if (arg == "--oracle-selection") a.oracle_selection = true;
      else if (arg == "--no-fej") a.fej = false;
      else if (arg == "--no-extrinsic") a.extrinsic = false;
      else if (arg == "--no-time-offset") a.time_offset = false;
      else if (arg == "--no-perturb") a.perturb = false;
      else if (arg == "--static-start") a.start = filter::SimStart::kStatic;
      else if (arg == "--estimated-start") a.start = filter::SimStart::kEstimated;
      else if (arg == "--vary-path") a.vary_path = true;
      else if (arg == "--start-time") a.start_time = std::stod(next());
      else if (arg == "--out") a.out = next();
      else throw std::invalid_argument("unknown argument " + arg);
    }
    return run(a);
  } catch (const std::exception& e) {
    std::cerr << "msckf_sim_eval: " << e.what() << '\n';
    return 1;
  }
}
