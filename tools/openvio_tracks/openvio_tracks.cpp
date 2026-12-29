// Runs OpenVIO (MIT) on a prepared sequence and writes the features it tracks in tracker_eval's tracks.csv format.
//
//   openvio_tracks DATASET_DIR CONFIG_FILE TRACKS_CSV [section.key=value ...]
#include "vio/pipeline/config_loader.h"
#include "vio/pipeline/odometry_pipeline.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

/// Appends one row per feature seen in the image: frame, t_ns, track, u, v (raw pixels).
void writeFrame(std::ofstream& out, const vio::FrameReport& report) {
  const long long t_ns = std::llround(report.timestamp * 1e9);
  for (const vio::PixelObservation& o : report.observations) {
    out << report.index << ',' << t_ns << ',' << o.id << ',' << o.pixel.x() << ',' << o.pixel.y() << '\n';
  }
}

}  // namespace

/// Exits non-zero when OpenVIO fails, an unreadable image included; the CSV is then incomplete.
int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "openvio_tracks DATASET_DIR CONFIG_FILE TRACKS_CSV [section.key=value ...]\n";
    return 2;
  }
  vio::ConfigLoader config;
  if (!config.Read(argv[2], std::vector<std::string>(argv + 4, argv + argc)) || !config.Check()) return 2;
  std::ofstream out(argv[3]);
  out.precision(9);
  out << "frame,t_ns,track,u,v\n";
  vio::OdometryPipeline pipeline(config.odometry, argv[1], "");
  pipeline.AddCallback(vio::OdometryPipeline::kFrameCallback, [&] { writeFrame(out, pipeline.odometry().report()); });
  const bool ok = pipeline.Run();
  out.flush();
  return ok && out ? 0 : 1;
}
