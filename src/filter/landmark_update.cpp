#include "msckf/filter/landmark_update.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <utility>

namespace msckf::filter {

namespace {

// The smallest over the largest diagonal entry of R below which H_f gives no depth.
constexpr double kMinRankRatio = 1e-9;

std::map<int64_t, size_t> landmarkPositions(const FilterState& s) {
  std::map<int64_t, size_t> out;
  for (size_t i = 0; i < s.landmarks().size(); ++i) out[s.landmarks()[i].id] = i;
  return out;
}

struct LandmarkMeasurement {
  ProjectedResidual rows;  // two, nothing projected out: the landmark is in the state
  std::vector<int> columns;
};

// Landmark i seen in the newest clone; false outside the camera model's valid region.
bool linearizeLandmark(const FilterState& s, const CameraModel& camera, size_t i, const FeatureTrack& seen,
                       LandmarkMeasurement* out) {
  const Landmark& landmark = s.landmarks()[i];
  const size_t newest = s.clones().size() - 1;
  FeatureJacobian fj;
  const AnchoredPoint& f_lin = s.options().fej ? landmark.f_fej : landmark.f;
  if (!linearizeFeature(s, camera, seen, {newest}, landmark.f, &fj, &f_lin)) return false;
  fj.H_x.middleCols<3>(s.landmarkIndex(i)) = fj.H_f;
  out->rows = {std::move(fj.H_x), std::move(fj.r)};
  out->columns = observedColumns(s, {newest});
  for (int k = 0; k < 3; ++k) out->columns.push_back(s.landmarkIndex(i) + k);
  return true;
}

// Removes the landmarks for which bad(landmark) holds.
template <typename Predicate>
void removeLandmarksIf(FilterState& s, Predicate bad, LandmarkStats* stats) {
  for (size_t i = s.landmarks().size(); i-- > 0;) {
    if (!bad(s.landmarks()[i])) continue;
    s.removeLandmark(i);
    ++stats->removed;
  }
}

// H_x, H_f and r rotated by the QR of H_f: the first three rows hold the feature.
struct SeparatedTrack {
  Eigen::Matrix3d H_f;  // upper triangular
  Eigen::Matrix<double, 3, Eigen::Dynamic> H_x;
  Eigen::Vector3d r;
  ProjectedResidual rest;  // rows without the feature
};

SeparatedTrack separateFeature(FeatureJacobian fj) {
  const Eigen::HouseholderQR<Eigen::MatrixXd> qr(fj.H_f);
  fj.H_x.applyOnTheLeft(qr.householderQ().transpose());
  fj.r.applyOnTheLeft(qr.householderQ().transpose());
  const auto rows = fj.r.size() - 3;
  const Eigen::Matrix3d R = qr.matrixQR().topRows<3>().triangularView<Eigen::Upper>();
  return {R, fj.H_x.topRows(3), fj.r.head<3>(), {fj.H_x.bottomRows(rows), fj.r.tail(rows)}};
}

bool hasDepth(const Eigen::Matrix3d& H_f) {
  const Eigen::Vector3d d = H_f.diagonal().cwiseAbs();
  return d.minCoeff() > kMinRankRatio * d.maxCoeff();
}

// From r = H_x dx + H_f df + n: df = H_f^-1 (r - H_x dx - n), whose mean H_f^-1 r is small but not 0, because the
// triangulation minimizes the bearing error and r is in pixels.
Landmark landmarkOf(int64_t id, const AnchoredPoint& f, const SeparatedTrack& t) {
  Landmark out{id, f, f, 0};
  out.f.x += t.H_f.triangularView<Eigen::Upper>().solve(t.r);
  return out;
}

LandmarkCovariance landmarkCovariance(const FilterState& s, const SeparatedTrack& t, double variance) {
  const Eigen::Matrix3d H_f_inv = t.H_f.triangularView<Eigen::Upper>().solve(Eigen::Matrix3d::Identity());
  const Eigen::Matrix<double, 3, Eigen::Dynamic> A = H_f_inv * t.H_x;
  LandmarkCovariance cov;
  cov.P_fx = -A * s.P;
  cov.P_ff = -cov.P_fx * A.transpose() + variance * H_f_inv * H_f_inv.transpose();
  return cov;
}

// The rows with zero columns for a landmark added at column `at`.
Eigen::MatrixXd withLandmarkColumns(const Eigen::MatrixXd& H, int at) {
  Eigen::MatrixXd out = Eigen::MatrixXd::Zero(H.rows(), H.cols() + 3);
  out.leftCols(at) = H.leftCols(at);
  out.rightCols(H.cols() - at) = H.rightCols(H.cols() - at);
  return out;
}

}  // namespace

void addTrackingDrift(FilterState& s, double sigma_rad) {
  for (size_t i = 0; i < s.landmarks().size(); ++i) {
    s.P.diagonal().segment<2>(s.landmarkIndex(i)).array() += sigma_rad * sigma_rad;  // x/z and y/z, not the depth
  }
}

void landmarkUpdate(FilterState& s, const CameraModel& camera, const std::vector<FeatureTrack>& seen,
                    const UpdateOptions& options, LandmarkStats* stats) {
  const double sigma2 = options.pixel_noise * options.pixel_noise;
  const double gate = chi2Quantile(options.chi2_probability, 2);
  const std::map<int64_t, size_t> positions = landmarkPositions(s);
  std::vector<ProjectedResidual> accepted;
  for (const FeatureTrack& o : seen) {
    const size_t i = positions.at(o.id);
    LandmarkMeasurement m;
    const double gamma = linearizeLandmark(s, camera, i, o, &m) ? mahalanobisSquared(s, m.rows, m.columns, sigma2)
                                                                 : std::numeric_limits<double>::infinity();
    const bool passed = gamma <= gate;
    s.recordGate(i, passed);
    if (!passed) {
      ++stats->rejected_chi2;
      continue;
    }
    ++stats->used;
    stats->nis += gamma;
    accepted.push_back(std::move(m.rows));
  }
  if (!accepted.empty()) stackedUpdate(s, accepted, sigma2);
}

void removeLostLandmarks(FilterState& s, const std::vector<int64_t>& seen_ids, LandmarkStats* stats) {
  removeLandmarksIf(
      s, [&](const Landmark& l) { return !std::binary_search(seen_ids.begin(), seen_ids.end(), l.id); }, stats);
}

void removeBadLandmarks(FilterState& s, const LandmarkOptions& options, LandmarkStats* stats) {
  const bool fej = s.options().fej;
  const auto bad = [&](const Landmark& l) {
    const double rho = l.f.x.z(), rho_first = l.f_fej.x.z();
    return l.rejections >= options.max_rejections || !(rho > 0.0) ||
           (fej && std::abs(rho / rho_first - 1.0) > options.max_depth_change);
  };
  removeLandmarksIf(s, bad, stats);
}

UpdateStats addLandmarkFromTrack(FilterState& s, const CameraModel& camera, const FeatureTrack& track,
                                 const UpdateOptions& options, LandmarkStats* stats) {
  UpdateStats out;
  const double sigma2 = options.pixel_noise * options.pixel_noise;
  const std::optional<LinearizedTrack> linearized = linearizeTrack(s, camera, track, options, &out);
  if (!linearized) return out;
  SeparatedTrack separated = separateFeature(linearized->fj);
  if (!hasDepth(separated.H_f) || !(linearized->f.x.z() > 0.0)) return featureUpdate(s, camera, {track}, options);

  if (!passesGate(s, separated.rest, *linearized, options, &out)) return out;

  const int at = s.landmarkIndex(s.landmarks().size());
  s.addLandmark(landmarkOf(track.id, linearized->f, separated), landmarkCovariance(s, separated, sigma2));
  ++stats->added;
  separated.rest.H_o = withLandmarkColumns(separated.rest.H_o, at);
  stackedUpdate(s, {separated.rest}, sigma2);
  return out;
}

}  // namespace msckf::filter
