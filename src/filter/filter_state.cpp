#include "msckf/filter/filter_state.h"

#include <Eigen/Eigenvalues>

#include <cmath>
#include <utility>
#include <vector>

namespace msckf::filter {

FilterState::FilterState(const ImuInitState& init, const Sophus::SO3d& R_IC_in, const Eigen::Vector3d& p_IC_in,
                         double t_d_in, const StateOptions& options, const Eigen::Matrix<double, 7, 7>& calib_cov)
    : t(init.t),
      nav(init.nav),
      nav_fej(init.nav),
      gyro_bias(init.gyro_bias),
      acc_bias(init.acc_bias),
      R_IC(R_IC_in),
      p_IC(p_IC_in),
      t_d(t_d_in),
      options_(options) {
  // Calibration rows of calib_cov kept: extrinsic [0, 6), time offset 6.
  std::vector<int> keep;
  if (options_.estimate_extrinsic) {
    for (int i = 0; i < 6; ++i) keep.push_back(i);
  }
  if (options_.estimate_time_offset) keep.push_back(6);
  landmarks_start_ = imu_err::kDim + static_cast<int>(keep.size());
  if (options_.image_center_sigma > 0.0) landmarks_start_ += 2;
  P = Eigen::MatrixXd::Zero(landmarks_start_, landmarks_start_);
  P.topLeftCorner<imu_err::kDim, imu_err::kDim>() = init.P;
  for (size_t i = 0; i < keep.size(); ++i) {
    for (size_t j = 0; j < keep.size(); ++j) P(imu_err::kDim + i, imu_err::kDim + j) = calib_cov(keep[i], keep[j]);
  }
  if (const int c = imageCenterIndex(); c >= 0) {
    P.diagonal().segment<2>(c).setConstant(options_.image_center_sigma * options_.image_center_sigma);
  }
}

int FilterState::timeOffsetIndex() const {
  if (!options_.estimate_time_offset) return -1;
  return imu_err::kDim + (options_.estimate_extrinsic ? 6 : 0);
}

void FilterState::inject(const Eigen::VectorXd& dx) {
  using namespace imu_err;
  nav.R_GI = nav.R_GI * Sophus::SO3d::exp(dx.segment<3>(kTheta));
  nav.p_GI += dx.segment<3>(kP);
  nav.v_GI += dx.segment<3>(kV);
  gyro_bias += dx.segment<3>(kBg);
  acc_bias += dx.segment<3>(kBa);
  if (const int e = extrinsicIndex(); e >= 0) {
    R_IC = R_IC * Sophus::SO3d::exp(dx.segment<3>(e));
    p_IC += dx.segment<3>(e + 3);
  }
  if (const int d = timeOffsetIndex(); d >= 0) t_d += dx(d);
  if (const int c = imageCenterIndex(); c >= 0) image_center_offset += dx.segment<2>(c);
  for (size_t i = 0; i < landmarks_.size(); ++i) landmarks_[i].f.x += dx.segment<3>(landmarkIndex(i));
  for (size_t i = 0; i < clones_.size(); ++i) {
    const int c = cloneIndex(i);
    clones_[i].R_GI = clones_[i].R_GI * Sophus::SO3d::exp(dx.segment<3>(c));
    clones_[i].p_GI += dx.segment<3>(c + 3);
  }
}

double FilterState::bodyVelocitySigma() const {
  using namespace imu_err;
  const Eigen::Matrix3d R_IG = nav.R_GI.inverse().matrix();
  Eigen::Matrix<double, 3, 9> J = Eigen::Matrix<double, 3, 9>::Zero();  // of R_GI^T v in [dtheta, dp, dv]
  J.block<3, 3>(0, kTheta) = Sophus::SO3d::hat(R_IG * nav.v_GI);
  J.block<3, 3>(0, kV) = R_IG;
  const Eigen::Matrix3d cov = J * P.topLeftCorner<9, 9>() * J.transpose();
  return std::sqrt(Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(cov).eigenvalues().maxCoeff());
}

void FilterState::resetFirstEstimates() {
  nav_fej = nav;
  for (Clone& c : clones_) {
    c.R_GI_fej = c.R_GI;
    c.p_GI_fej = c.p_GI;
  }
  for (Landmark& l : landmarks_) l.f_fej = l.f;
}

void FilterState::addClone(double t_cam, const Eigen::Vector3d& omega) {
  using namespace imu_err;
  const int n = dim();
  // Clone error = J * state error: [dtheta + omega dt_d; dp + v dt_d].
  Eigen::MatrixXd J = Eigen::MatrixXd::Zero(6, n);
  J.block<3, 3>(0, kTheta).setIdentity();
  J.block<3, 3>(3, kP).setIdentity();
  if (const int d = timeOffsetIndex(); d >= 0) {
    J.block<3, 1>(0, d) = omega;
    J.block<3, 1>(3, d) = nav.v_GI;
  }
  const Eigen::MatrixXd PJt = P * J.transpose();
  Eigen::MatrixXd P_new(n + 6, n + 6);
  P_new.topLeftCorner(n, n) = P;
  P_new.topRightCorner(n, 6) = PJt;
  P_new.bottomLeftCorner(6, n) = PJt.transpose();
  P_new.bottomRightCorner(6, 6) = J * PJt;
  P = std::move(P_new);
  clones_.push_back({t_cam, nav.R_GI, nav.p_GI, nav.R_GI, nav.p_GI});
}

void FilterState::marginalizeClone(size_t i) {
  removeBlock(cloneIndex(i), 6);
  clones_.erase(clones_.begin() + static_cast<long>(i));
}

void FilterState::addLandmark(const Landmark& landmark, const LandmarkCovariance& cov) {
  const int n = dim();
  const int at = landmarkIndex(landmarks_.size());
  const int tail = n - at;
  Eigen::MatrixXd P_new(n + 3, n + 3);
  P_new.topLeftCorner(at, at) = P.topLeftCorner(at, at);
  P_new.topRightCorner(at, tail) = P.topRightCorner(at, tail);
  P_new.bottomLeftCorner(tail, at) = P.bottomLeftCorner(tail, at);
  P_new.bottomRightCorner(tail, tail) = P.bottomRightCorner(tail, tail);
  P_new.block(at, 0, 3, at) = cov.P_fx.leftCols(at);
  P_new.block(at, at + 3, 3, tail) = cov.P_fx.rightCols(tail);
  P_new.block(0, at, at, 3) = cov.P_fx.leftCols(at).transpose();
  P_new.block(at + 3, at, tail, 3) = cov.P_fx.rightCols(tail).transpose();
  P_new.block<3, 3>(at, at) = cov.P_ff;
  P = std::move(P_new);
  landmarks_.push_back(landmark);
}

void FilterState::removeLandmark(size_t i) {
  removeBlock(landmarkIndex(i), 3);
  landmarks_.erase(landmarks_.begin() + static_cast<long>(i));
}

void FilterState::recordGate(size_t i, bool passed) {
  landmarks_[i].rejections = passed ? 0 : landmarks_[i].rejections + 1;
}

void FilterState::removeBlock(int start, int size) {
  const int n = dim();
  const int tail = n - start - size;
  Eigen::MatrixXd P_new(n - size, n - size);
  P_new.topLeftCorner(start, start) = P.topLeftCorner(start, start);
  P_new.topRightCorner(start, tail) = P.topRightCorner(start, tail);
  P_new.bottomLeftCorner(tail, start) = P.bottomLeftCorner(tail, start);
  P_new.bottomRightCorner(tail, tail) = P.bottomRightCorner(tail, tail);
  P = std::move(P_new);
}

}  // namespace msckf::filter
