// Runs OpenVIO (MIT) on a prepared sequence and writes its poses with their covariance, for msckf_nees.
//
//   openvio_poses DATASET_DIR CONFIG_FILE EST [section.key=value ...]
//
// EST: "t tx ty tz qx qy qz qw" as OpenVIO's own output, then the upper triangles of the orientation's (body frame)
// and the position's covariance, row by row.
#include "vio/geometry/lie_group.h"
#include "vio/pipeline/config_loader.h"
#include "vio/pipeline/odometry_pipeline.h"

#include <Eigen/Geometry>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

/// Appends the upper triangle of the 3x3 block of P that starts at (at, at).
void writeUpperTriangle(std::ofstream& out, const Eigen::MatrixXd& P, int at) {
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) out << ' ' << std::scientific << P(at + i, at + j);
  }
}

/// Appends the estimator's pose; its error state starts with [dtheta, dp].
void writePose(std::ofstream& out, const vio::Estimator& estimator) {
  static const Eigen::IOFormat kSingleSpaces(Eigen::StreamPrecision, Eigen::DontAlignCols);
  const Eigen::Quaterniond q(vio::jpl::ToRotation(estimator.orientation()).transpose());
  out << std::fixed << estimator.timestamp() << ' ' << estimator.position().transpose().format(kSingleSpaces) << ' '
      << q.coeffs().transpose().format(kSingleSpaces);
  writeUpperTriangle(out, estimator.covariance(), 0);
  writeUpperTriangle(out, estimator.covariance(), 3);
  out << '\n';
}

}  // namespace

/// Exits non-zero when OpenVIO fails; the file is then incomplete.
int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "openvio_poses DATASET_DIR CONFIG_FILE EST [section.key=value ...]\n";
    return 2;
  }
  vio::ConfigLoader config;
  if (!config.Read(argv[2], std::vector<std::string>(argv + 4, argv + argc)) || !config.Check()) return 2;
  std::ofstream out(argv[3]);
  out << std::setprecision(9);
  vio::OdometryPipeline pipeline(config.odometry, argv[1], "");
  pipeline.AddCallback(vio::OdometryPipeline::kFrameCallback, [&] {
    if (pipeline.odometry().report().has_state) writePose(out, pipeline.odometry().estimator());
  });
  const bool ok = pipeline.Run();
  out.flush();
  return ok && out ? 0 : 1;
}
