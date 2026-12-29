// Runs OKVIS2 (BSD) on a EuRoC sequence and writes the features it tracks in tracker_eval's tracks.csv format.
//
//   okvis2_tracks CONFIG_YAML MAV0_DIR VOCABULARY_DIR TRACKS_CSV
//
// A feature is a keypoint of camera 0 that OKVIS2 has matched to a landmark and kept after optimizing the image; the
// track is the landmark. OKVIS2 matches descriptors to its map, so a track can pause and come back.
#include <okvis/DatasetReader.hpp>
#include <okvis/ThreadedSlam.hpp>
#include <okvis/ViParametersReader.hpp>

#include <chrono>
#include <fstream>
#include <functional>
#include <iostream>
#include <thread>

namespace {

using Matches = okvis::ViVisualizer::VisualizationData;
using MatchQueue = okvis::threadsafe::Queue<Matches::Ptr>;

// WARNING: OKVIS2 has no public access to its matches. An explicit template instantiation may name private members, so
// this reaches the queue that feeds its debug display without a change to OKVIS2.
MatchQueue& matchesOf(okvis::ThreadedSlam& slam);
okvis::ViParameters& parametersOf(okvis::ThreadedSlam& slam);

template <MatchQueue okvis::ThreadedSlam::*Queue, okvis::ViParameters okvis::ThreadedSlam::*Parameters>
struct Access {
  /// The queue of OKVIS2's debug display, one entry per processed image.
  friend MatchQueue& matchesOf(okvis::ThreadedSlam& slam) { return slam.*Queue; }
  /// The settings OKVIS2 runs with.
  friend okvis::ViParameters& parametersOf(okvis::ThreadedSlam& slam) { return slam.*Parameters; }
};
template struct Access<&okvis::ThreadedSlam::visualisationData_, &okvis::ThreadedSlam::parameters_>;

/// Appends one row per matched feature of camera 0: frame, t_ns, track, u, v (raw pixels).
void writeFrame(std::ofstream& out, int frame, const Matches& matches) {
  const uint64_t t_ns = matches.currentFrames->timestamp().toNSec();
  for (const okvis::Observation& o : matches.observations) {
    if (o.cameraIdx != 0 || o.landmarkId.value() == 0) continue;
    out << frame << ',' << t_ns << ',' << o.landmarkId.value() << ',' << o.keypointMeasurement.x() << ','
        << o.keypointMeasurement.y() << '\n';
  }
}

/// The matches of the image just processed; empty when OKVIS2 did not optimize it. Its own PopTimeout is of no use here:
/// it fails at once for a second or more.
Matches::Ptr waitForMatches(okvis::ThreadedSlam& slam) {
  using Clock = std::chrono::steady_clock;
  Matches::Ptr matches;
  const Clock::time_point deadline = Clock::now() + std::chrono::seconds(2);
  while (!matchesOf(slam).PopNonBlocking(&matches) && Clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  return matches;
}

/// Feeds the sequence to OKVIS2 and writes every processed image; returns the number of images written.
int exportTracks(okvis::DatasetReader& reader, okvis::ThreadedSlam& slam, std::ofstream& out) {
  using namespace std::placeholders;
  reader.setImuCallback(std::bind(&okvis::ThreadedSlam::addImuMeasurement, &slam, _1, _2, _3));
  reader.setImagesCallback(std::bind(&okvis::ThreadedSlam::addImages, &slam, _1, _2, _3));
  reader.startStreaming();
  int frame = 0;
  constexpr int kIdlePolls = 5000;  // about a second without a new image: the images still queued are done
  for (int idle = 0; idle < kIdlePolls;) {
    if (!slam.processFrame()) {
      idle = reader.isStreaming() ? 0 : idle + 1;
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      continue;
    }
    idle = 0;
    // Waiting for every image keeps the one-entry queue from dropping any.
    if (const Matches::Ptr matches = waitForMatches(slam)) writeFrame(out, frame++, *matches);
  }
  return frame;
}

}  // namespace

/// Exits non-zero when nothing was tracked or the file could not be written.
int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "okvis2_tracks CONFIG_YAML MAV0_DIR VOCABULARY_DIR TRACKS_CSV\n";
    return 2;
  }
  google::InitGoogleLogging(argv[0]);
  okvis::ViParameters parameters;
  okvis::ViParametersReader(argv[1]).getParameters(parameters);
  std::string vocabulary = argv[3];
  okvis::ThreadedSlam slam(parameters, vocabulary);
  slam.setBlocking(true);
  // Turned on after construction, so that OKVIS2 fills the queue but starts no thread that empties it.
  parametersOf(slam).output.display_matches = true;
  std::ofstream out(argv[4]);
  out.precision(9);
  out << "frame,t_ns,track,u,v\n";
  okvis::DatasetReader reader(argv[2], parameters.nCameraSystem.numCameras(), parameters.camera.sync_cameras,
                              okvis::Duration(0.0));
  const int frames = exportTracks(reader, slam, out);
  slam.stopThreading();
  out.flush();
  std::cout << frames << " images\n";
  return frames > 0 && out ? 0 : 1;
}
