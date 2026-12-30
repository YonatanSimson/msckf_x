#pragma once

// A filter state with clones along a simulated run, and a landmark every clone sees.

#include "msckf/camera/pinhole_radtan.h"
#include "msckf/filter/feature_update.h"
#include "msckf/filter/propagator.h"
#include "msckf/sim/scenarios.h"
#include "msckf/sim/simulator.h"

#include <gtest/gtest.h>

#include <limits>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace msckf::filter {

inline CameraModelPtr camera() {
  Eigen::VectorXd k(9);
  k << 458.654, 457.296, 367.215, 248.375, -0.28340811, 0.07395907, 0.00019359, 1.76187114e-05, 0.0;
  return std::make_shared<PinholeRadtan>(752, 480, k);
}

struct Fixture {
  SimData data;
  FilterState state;
  FeatureTrack track;
  std::vector<size_t> clone_of_obs;
  AnchoredPoint f;
};

// Noise-free handheld run; clones at five frames 0.2 s apart and a landmark
// seen in all. The image center is a state when its sigma is positive.
inline Fixture makeFixture(bool fej, double image_center_sigma = 0.0) {
  SimConfig c = defaultSimConfig(Scenario::kHandheld);
  c.duration = 4.0;
  c.imu_noise_enabled = false;
  c.pixel_noise = 0.0;
  const auto cam = camera();
  const Simulator sim(c, makeScenario(Scenario::kHandheld, 5.0, 7), cam);
  SimData d = sim.run();
  ImuInitState init;
  init.t = d.frames[20].t_cam;
  init.nav = sim.trueState(init.t);
  init.P.setIdentity();
  StateOptions options;
  options.fej = fej;
  options.image_center_sigma = image_center_sigma;
  FilterState s(init, c.R_IC, c.p_IC, c.time_offset, options, Eigen::Matrix<double, 7, 7>::Identity());
  std::map<int64_t, int> seen;
  for (int f = 20; f < 40; f += 4) {
    const Eigen::Vector3d omega = propagate(s, d.imu, d.frames[f].t_cam, ImuNoise{});
    s.addClone(d.frames[f].t_cam, omega);
    for (const auto& o : d.frames[f].observations) ++seen[o.landmark_id];
  }
  // The nearest landmark seen in all five: the best-conditioned triangulation.
  int64_t id = -1;
  double nearest = std::numeric_limits<double>::infinity();
  for (const auto& [lid, n] : seen) {
    const double dist = (d.landmarks[lid].p_G - init.nav.p_GI).norm();
    if (n == 5 && dist < nearest) id = lid, nearest = dist;
  }
  EXPECT_GE(id, 0);
  FeatureTrack tr;
  tr.id = id;
  std::vector<size_t> clones;
  for (int f = 20; f < 40; f += 4) {
    for (const auto& o : d.frames[f].observations) {
      if (o.landmark_id != id) continue;
      tr.t_cam.push_back(d.frames[f].t_cam);
      tr.uv.push_back(o.uv);
      Eigen::Vector3d b;
      cam->unproject(o.uv, b);
      tr.bearing.push_back(b);
      clones.push_back(static_cast<size_t>((f - 20) / 4));
    }
  }
  Eigen::Vector3d p_f = Eigen::Vector3d::Zero();
  for (const auto& l : d.landmarks) {
    if (l.id == id) p_f = l.p_G;
  }
  const Clone& anchor = s.clones().front();
  const Sophus::SE3d T_GA = Sophus::SE3d(anchor.R_GI, anchor.p_GI) * Sophus::SE3d(s.R_IC, s.p_IC);
  const AnchoredPoint f = AnchoredPoint::fromPoint(T_GA, p_f);
  return {std::move(d), std::move(s), tr, clones, f};
}

}  // namespace msckf::filter
