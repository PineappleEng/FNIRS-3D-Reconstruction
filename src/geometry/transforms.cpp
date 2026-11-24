#include "fhr/geometry/transforms.hpp"

#include <Eigen/SVD>

namespace fhr {

Rigid3 Rigid3::Inverse() const {
  const Eigen::Quaterniond q_inv = rotation.conjugate();
  return {q_inv, -(q_inv * translation)};
}

Matrix34d Rigid3::ToMatrix34() const {
  Matrix34d m;
  m.leftCols<3>() = rotation.toRotationMatrix();
  m.col(3) = translation;
  return m;
}

Eigen::Matrix4d Rigid3::ToMatrix4() const {
  Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
  m.topRows<3>() = ToMatrix34();
  return m;
}

Rigid3 Rigid3::FromMatrix4(const Eigen::Matrix4d& m) {
  const Eigen::Matrix3d r = m.topLeftCorner<3, 3>();
  return {Eigen::Quaterniond(r).normalized(), m.topRightCorner<3, 1>()};
}

Rigid3 operator*(const Rigid3& c_from_b, const Rigid3& b_from_a) {
  return {(c_from_b.rotation * b_from_a.rotation).normalized(),
          c_from_b.rotation * b_from_a.translation + c_from_b.translation};
}

Sim3 Sim3::Inverse() const {
  const Eigen::Quaterniond q_inv = rotation.conjugate();
  const double s_inv = 1.0 / scale;
  return {s_inv, q_inv, -(s_inv * (q_inv * translation))};
}

Eigen::Matrix4d Sim3::ToMatrix4() const {
  Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
  m.topLeftCorner<3, 3>() = scale * rotation.toRotationMatrix();
  m.topRightCorner<3, 1>() = translation;
  return m;
}

Rigid3 TransformPose(const Rigid3& cam_from_old_world, const Sim3& new_from_old_world) {
  const Eigen::Quaterniond r_new = (cam_from_old_world.rotation * new_from_old_world.rotation.conjugate()).normalized();
  const Eigen::Vector3d t_new =
      new_from_old_world.scale * cam_from_old_world.translation - r_new * new_from_old_world.translation;
  return {r_new, t_new};
}

Eigen::Vector3d CameraCenter(const Rigid3& cam_from_world) {
  return -(cam_from_world.rotation.conjugate() * cam_from_world.translation);
}

bool EstimateSim3Umeyama(const Eigen::Matrix3Xd& src, const Eigen::Matrix3Xd& dst, Sim3* dst_from_src) {
  if (src.cols() != dst.cols() || src.cols() < 3) {
    return false;
  }
  const auto n = static_cast<double>(src.cols());
  const Eigen::Vector3d mu_src = src.rowwise().mean();
  const Eigen::Vector3d mu_dst = dst.rowwise().mean();
  const Eigen::Matrix3Xd src_c = src.colwise() - mu_src;
  const Eigen::Matrix3Xd dst_c = dst.colwise() - mu_dst;
  const double var_src = src_c.squaredNorm() / n;
  if (var_src < 1e-18) {
    return false;
  }
  const Eigen::Matrix3d cov = dst_c * src_c.transpose() / n;
  const Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Eigen::Vector3d sv = svd.singularValues();
  // Rank check: need at least two non-zero singular values (non-collinear).
  if (sv(1) < 1e-12 * std::max(1.0, sv(0))) {
    return false;
  }
  Eigen::Matrix3d s_mat = Eigen::Matrix3d::Identity();
  if (svd.matrixU().determinant() * svd.matrixV().determinant() < 0) {
    s_mat(2, 2) = -1.0;
  }
  const Eigen::Matrix3d r = svd.matrixU() * s_mat * svd.matrixV().transpose();
  const double scale = (sv.asDiagonal() * s_mat).trace() / var_src;
  const Eigen::Vector3d t = mu_dst - scale * r * mu_src;
  *dst_from_src = Sim3(scale, Eigen::Quaterniond(r), t);
  return true;
}

}  // namespace fhr
