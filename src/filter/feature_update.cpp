#include "msckf/filter/feature_update.h"

#include "msckf/eval/nees.h"
#include "msckf/geometry/triangulation.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <optional>
#include <utility>

namespace msckf::filter {

namespace {

// Largest distance from the first camera position to another one.
double maxBaseline(const std::vector<Sophus::SE3d>& T_GC) {
  double best = 0.0;
  for (const Sophus::SE3d& T : T_GC) best = std::max(best, (T.translation() - T_GC.front().translation()).norm());
  return best;
}

// A track's observations that have a clone.
struct WindowTrack {
  FeatureTrack obs;
  std::vector<size_t> clone_of_obs;
  std::vector<Sophus::SE3d> T_GC;
};

// The bearings are taken anew when the image center is estimated: it may have moved since the image.
WindowTrack observationsInWindow(const FilterState& s, const CameraModel& camera, const FeatureTrack& track) {
  const Sophus::SE3d T_IC(s.R_IC, s.p_IC);
  const auto earlier = [](const Clone& c, double t) { return c.t_cam < t; };
  WindowTrack out;
  out.obs.id = track.id;
  for (size_t k = 0; k < track.t_cam.size(); ++k) {
    const auto it = std::lower_bound(s.clones().begin(), s.clones().end(), track.t_cam[k], earlier);
    if (it == s.clones().end() || it->t_cam != track.t_cam[k]) continue;
    Eigen::Vector3d bearing = track.bearing[k];
    if (s.imageCenterIndex() >= 0 && !camera.unproject(track.uv[k] - s.image_center_offset, bearing)) continue;
    out.obs.t_cam.push_back(track.t_cam[k]);
    out.obs.uv.push_back(track.uv[k]);
    out.obs.bearing.push_back(bearing);
    out.clone_of_obs.push_back(static_cast<size_t>(it - s.clones().begin()));
    out.T_GC.push_back(Sophus::SE3d(it->R_GI, it->p_GI) * T_IC);
  }
  return out;
}

}  // namespace

UpdateStats& UpdateStats::operator+=(const UpdateStats& o) {
  features += o.features;
  used += o.used;
  rejected_triangulation += o.rejected_triangulation;
  rejected_chi2 += o.rejected_chi2;
  rows += o.rows;
  nis += o.nis;
  depth_log_ratio.insert(depth_log_ratio.end(), o.depth_log_ratio.begin(), o.depth_log_ratio.end());
  return *this;
}

double chi2Quantile(double probability, int dof) {
  static std::mutex mutex;
  static std::map<std::pair<double, int>, double> cache;
  const std::lock_guard<std::mutex> lock(mutex);
  const auto key = std::make_pair(probability, dof);
  auto it = cache.find(key);
  if (it == cache.end()) it = cache.emplace(key, eval::chiSquareQuantile(probability, dof)).first;
  return it->second;
}

bool linearizeFeature(const FilterState& s, const CameraModel& camera, const FeatureTrack& track,
                      const std::vector<size_t>& clone_of_obs, const AnchoredPoint& f, FeatureJacobian* out,
                      const AnchoredPoint* f_lin) {
  const int m = static_cast<int>(clone_of_obs.size());
  out->H_x = Eigen::MatrixXd::Zero(2 * m, s.dim());
  out->H_f = Eigen::MatrixXd::Zero(2 * m, 3);
  out->r = Eigen::VectorXd::Zero(2 * m);
  const Eigen::Matrix3d R_CI = s.R_IC.inverse().matrix();
  const AnchoredPoint& fl = f_lin ? *f_lin : f;
  const double rho = fl.x.z();
  const bool fej = s.options().fej;
  for (int j = 0; j < m; ++j) {
    const Clone& c = s.clones()[clone_of_obs[j]];
    // Residual at the current estimates; h = rho p_C projects like p_C.
    const Eigen::Vector3d h = R_CI * (c.R_GI.inverse() * f.scaledFrom(c.p_GI) - f.x.z() * s.p_IC);
    Eigen::Vector2d uv;
    if (!camera.project(h, uv)) return false;
    out->r.segment<2>(2 * j) = track.uv[j] - uv - s.image_center_offset;
    // Jacobians at the linearization point: with FEJ the clone's first
    // estimates (see Clone).
    const Sophus::SO3d& R_GI = fej ? c.R_GI_fej : c.R_GI;
    const Eigen::Vector3d& p_GI = fej ? c.p_GI_fej : c.p_GI;
    const Eigen::Matrix3d R_IG = R_GI.inverse().matrix();
    const Eigen::Vector3d q_I = R_IG * fl.scaledFrom(p_GI);  // rho p_I
    const Eigen::Vector3d h_lin = R_CI * (q_I - rho * s.p_IC);
    Eigen::Vector2d uv_lin;
    Matrix23d J;
    if (!camera.project(h_lin, uv_lin, &J)) return false;
    const int ci = s.cloneIndex(clone_of_obs[j]);
    out->H_x.block<2, 3>(2 * j, ci) = J * R_CI * Sophus::SO3d::hat(q_I);
    out->H_x.block<2, 3>(2 * j, ci + 3) = -rho * J * R_CI * R_IG;
    Eigen::Matrix3d dh_dx;
    dh_dx << R_IG * fl.T_GA.so3().matrix().leftCols<2>(), R_IG * (fl.T_GA.translation() - p_GI) - s.p_IC;
    out->H_f.block<2, 3>(2 * j, 0) = J * R_CI * dh_dx;
    if (const int e = s.extrinsicIndex(); e >= 0) {
      out->H_x.block<2, 3>(2 * j, e) = J * Sophus::SO3d::hat(h_lin);
      out->H_x.block<2, 3>(2 * j, e + 3) = -rho * J * R_CI;
    }
    if (const int o = s.imageCenterIndex(); o >= 0) out->H_x.block<2, 2>(2 * j, o).setIdentity();
  }
  return true;
}

ProjectedResidual projectOutFeature(FeatureJacobian fj) {
  Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(fj.H_f);
  qr.setThreshold(1e-9);
  fj.H_x.applyOnTheLeft(qr.householderQ().transpose());
  fj.r.applyOnTheLeft(qr.householderQ().transpose());
  const auto rows = fj.r.size() - qr.rank();
  return {fj.H_x.bottomRows(rows), fj.r.tail(rows)};
}

void kalmanUpdate(FilterState& s, const Eigen::MatrixXd& H, const Eigen::VectorXd& r, double variance) {
  const Eigen::MatrixXd PHt = s.P * H.transpose();
  const Eigen::MatrixXd S = H * PHt + variance * Eigen::MatrixXd::Identity(H.rows(), H.rows());
  const Eigen::MatrixXd K = S.ldlt().solve(PHt.transpose()).transpose();
  // (I - K H) P (I - K H)^T + variance K K^T, multiplied out so that no product is states x states x states.
  s.P -= K * PHt.transpose();
  const Eigen::MatrixXd PHt_after = s.P * H.transpose();
  s.P += (variance * K - PHt_after) * K.transpose();
  s.symmetrize();
  s.inject(K * r);
}

void stackedUpdate(FilterState& s, const std::vector<ProjectedResidual>& residuals, double variance) {
  Eigen::Index rows = 0;
  for (const ProjectedResidual& m : residuals) rows += m.r_o.size();
  Eigen::MatrixXd H(rows, s.dim());
  Eigen::VectorXd r(rows);
  Eigen::Index row = 0;
  for (const ProjectedResidual& m : residuals) {
    H.middleRows(row, m.r_o.size()) = m.H_o;
    r.segment(row, m.r_o.size()) = m.r_o;
    row += m.r_o.size();
  }
  // Compress: H = Q [T; 0], keep T and the matching part of Q^T r.
  if (H.rows() > H.cols()) {
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(H);
    const Eigen::VectorXd Qtr = qr.householderQ().transpose() * r;
    const int n = static_cast<int>(H.cols());
    H = qr.matrixQR().topRows(n).triangularView<Eigen::Upper>();
    r = Qtr.head(n);
  }
  kalmanUpdate(s, H, r, variance);
}

double mahalanobisSquared(const FilterState& s, const ProjectedResidual& m, const std::vector<int>& columns,
                          double variance) {
  const auto rows = m.r_o.size();
  const Eigen::MatrixXd H_c = m.H_o(Eigen::all, columns);
  const Eigen::MatrixXd S =
      H_c * s.P(columns, columns) * H_c.transpose() + variance * Eigen::MatrixXd::Identity(rows, rows);
  return m.r_o.dot(S.ldlt().solve(m.r_o));
}

std::vector<int> observedColumns(const FilterState& s, const std::vector<size_t>& clone_of_obs) {
  std::vector<int> columns;
  for (size_t c : clone_of_obs) {
    for (int k = 0; k < 6; ++k) columns.push_back(s.cloneIndex(c) + k);
  }
  if (const int e = s.extrinsicIndex(); e >= 0) {
    for (int k = 0; k < 6; ++k) columns.push_back(e + k);
  }
  if (const int o = s.imageCenterIndex(); o >= 0) columns.insert(columns.end(), {o, o + 1});
  return columns;
}

bool passesGate(const FilterState& s, const ProjectedResidual& m, const LinearizedTrack& track,
                const UpdateOptions& options, UpdateStats* stats) {
  const int rows = static_cast<int>(m.r_o.size());
  const double gamma = mahalanobisSquared(s, m, track.columns, options.pixel_noise * options.pixel_noise);
  if (gamma > chi2Quantile(options.chi2_probability, rows)) {
    ++stats->rejected_chi2;
    return false;
  }
  ++stats->used;
  stats->rows += rows;
  stats->nis += gamma;
  if (track.depth_log_ratio) stats->depth_log_ratio.push_back(*track.depth_log_ratio);
  return true;
}

std::optional<LinearizedTrack> linearizeTrack(const FilterState& s, const CameraModel& camera,
                                              const FeatureTrack& track, const UpdateOptions& options,
                                              UpdateStats* stats) {
  const WindowTrack window = observationsInWindow(s, camera, track);
  const std::vector<Sophus::SE3d>& T_GC = window.T_GC;
  // Two observations at least: 2M - 3 rows remain after the nullspace projection.
  if (static_cast<int>(T_GC.size()) < std::max(options.min_observations, 2)) return std::nullopt;
  ++stats->features;

  // One estimate of the point, triangulated from the current clones, for
  // the residual and every Jacobian (MSCKF 2.0).
  LinearizedTrack out;
  Eigen::Vector3d p_true;
  double parallax = 0.0;
  const bool have_true = options.landmark_oracle && options.landmark_oracle(track.id, &p_true);
  const bool ok = triangulate(T_GC, window.obs.bearing, &out.f, &parallax);
  if (have_true && options.oracle_selection) {
    std::vector<Eigen::Vector3d> rays;
    for (const Sophus::SE3d& T : T_GC) rays.push_back(p_true - T.translation());
    parallax = maxRayAngleDeg(rays);
  }
  AnchoredPoint f_lin = out.f;
  if (ok && have_true && options.oracle_jacobians) f_lin = AnchoredPoint::fromPoint(out.f.T_GA, p_true);
  if (!ok || parallax < options.min_parallax_deg || maxBaseline(T_GC) < options.min_baseline_m ||
      !linearizeFeature(s, camera, window.obs, window.clone_of_obs, out.f, &out.fj, &f_lin)) {
    ++stats->rejected_triangulation;
    return std::nullopt;
  }
  out.columns = observedColumns(s, window.clone_of_obs);
  if (have_true && out.f.x.z() > 0.0) {
    const Sophus::SE3d T_CG = T_GC.front().inverse();
    out.depth_log_ratio = std::log((T_CG * out.f.point()).norm() / (T_CG * p_true).norm());
  }
  return out;
}

UpdateStats featureUpdate(FilterState& s, const CameraModel& camera, const std::vector<FeatureTrack>& tracks,
                          const UpdateOptions& options) {
  UpdateStats stats;
  std::vector<ProjectedResidual> accepted;
  for (const FeatureTrack& track : tracks) {
    std::optional<LinearizedTrack> linearized = linearizeTrack(s, camera, track, options, &stats);
    if (!linearized) continue;
    ProjectedResidual projected = projectOutFeature(std::move(linearized->fj));
    if (passesGate(s, projected, *linearized, options, &stats)) accepted.push_back(std::move(projected));
  }
  if (!accepted.empty()) stackedUpdate(s, accepted, options.pixel_noise * options.pixel_noise);
  return stats;
}

}  // namespace msckf::filter
