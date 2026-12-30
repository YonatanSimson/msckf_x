// NEES of a finished run of any filter that recorded its pose covariance, computed as msckf_run does for ours.
//
//   msckf_nees --est EST --gt EUROC_CSV --out NEES_CSV
//
// EST: "t tx ty tz qx qy qz qw Pr11 Pr12 Pr13 Pr22 Pr23 Pr33 Pt11 ... Pt33" (OpenVINS's recorder, openvio_poses).
// NEES_CSV: per pose the ground truth covers, but the first: t, NEES of orientation and position (3 dof each), tilt (2)
// and yaw (1), and the yaw error. Yaw and position are aligned at that first one.

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>

#include "msckf/eval/trajectory_nees.h"

/// Exits non-zero on bad arguments, unreadable input or when no pose has ground truth.
int main(int argc, char** argv) {
  using namespace msckf::eval;
  std::map<std::string, std::string> files;
  for (int i = 1; i + 1 < argc; i += 2) files[argv[i]] = argv[i + 1];
  if (argc != 7 || !files.count("--est") || !files.count("--gt") || !files.count("--out")) {
    std::cerr << "usage: msckf_nees --est EST --gt EUROC_CSV --out NEES_CSV\n";
    return 2;
  }
  try {
    TrajectoryNees nees(readEurocGroundTruth(files["--gt"]));
    std::ofstream csv(files["--out"]);
    csv << "t,nees_ori,nees_pos,nees_tilt,nees_yaw,yaw_err_deg\n" << std::setprecision(15);
    int scored = 0;
    for (const UncertainPose& p : readUncertainPoses(files["--est"])) {
      const auto n = nees.evaluate(p.t, p.T_GI, p.cov);
      if (!n) continue;
      ++scored;
      csv << p.t << ',' << n->pose.orientation << ',' << n->pose.position << ',' << n->attitude.tilt << ','
          << n->attitude.yaw << ',' << n->attitude.yaw_error * 180.0 / M_PI << '\n';
    }
    return scored > 0 && csv ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "msckf_nees: " << e.what() << "\n";
    return 1;
  }
}
