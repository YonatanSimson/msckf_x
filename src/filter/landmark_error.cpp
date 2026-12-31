#include "msckf/filter/landmark_error.h"

#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>

namespace msckf::filter {

namespace {

constexpr double kStandingStill = 0.05;  // m/s

struct RelativePoint {
  Eigen::Vector3d p_I;
  Eigen::Matrix3d cov;
};

/// The derivative of the global point with respect to (alpha, beta, rho).
Eigen::Matrix3d pointJacobian(const AnchoredPoint& f) {
  const double rho = f.x.z();
  Eigen::Matrix3d J = Eigen::Matrix3d::Zero();
  J(0, 0) = J(1, 1) = 1.0 / rho;
  J.col(2) = -Eigen::Vector3d(f.x.x(), f.x.y(), 1.0) / (rho * rho);
  return f.T_GA.rotationMatrix() * J;
}

/// Landmark i in the IMU frame, and the covariance of its error there.
RelativePoint relativePoint(const FilterState& s, size_t i) {
  using namespace imu_err;
  const AnchoredPoint& f = s.landmarks()[i].f;
  const Eigen::Matrix3d R_IG = s.nav.R_GI.inverse().matrix();
  RelativePoint out;
  out.p_I = R_IG * (f.point() - s.nav.p_GI);
  Eigen::Matrix<double, 3, Eigen::Dynamic> H = Eigen::Matrix<double, 3, Eigen::Dynamic>::Zero(3, s.dim());
  H.middleCols<3>(kTheta) = Sophus::SO3d::hat(out.p_I);
  H.middleCols<3>(kP) = -R_IG;
  H.middleCols<3>(s.landmarkIndex(i)) = R_IG * pointJacobian(f);
  out.cov = H * s.P * H.transpose();
  return out;
}

double angleToTravelDeg(const Eigen::Vector3d& direction, const Eigen::Vector3d& velocity) {
  if (velocity.norm() < kStandingStill) return -1.0;
  const double cosine = std::abs(direction.normalized().dot(velocity.normalized()));
  return std::acos(std::min(1.0, cosine)) * 180.0 / M_PI;
}

}  // namespace

std::vector<LandmarkError> landmarkErrors(const FilterState& s, const NavState& truth,
                                          const std::vector<msckf::Landmark>& true_landmarks) {
  std::vector<LandmarkError> out;
  for (size_t i = 0; i < s.landmarks().size(); ++i) {
    const int64_t id = s.landmarks()[i].id;
    const Eigen::Vector3d from_device = true_landmarks.at(static_cast<size_t>(id)).p_G - truth.p_GI;
    const RelativePoint estimate = relativePoint(s, i);
    const Eigen::Vector3d error = truth.R_GI.inverse() * from_device - estimate.p_I;
    const double range = estimate.p_I.norm();
    const Eigen::Vector3d along = estimate.p_I / range;
    out.push_back({id, angleToTravelDeg(from_device, truth.v_GI), (from_device.norm() - range) / range,
                   std::sqrt(along.dot(estimate.cov * along)) / range, error.dot(estimate.cov.ldlt().solve(error))});
  }
  return out;
}

}  // namespace msckf::filter
