#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace fhr {

using Matrix34d = Eigen::Matrix<double, 3, 4>;

/// Rigid transform b_from_a: x_b = R * x_a + t.
///
/// Naming follows COLMAP: `cam_from_world` maps world points into the camera
/// frame (a.k.a. world-to-camera / extrinsics). The quaternion is a unit
/// Hamilton quaternion (Eigen convention, stored internally as x,y,z,w but
/// always serialised as w,x,y,z in this project).
struct Rigid3 {
  Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
  Eigen::Vector3d translation = Eigen::Vector3d::Zero();

  Rigid3() = default;
  Rigid3(const Eigen::Quaterniond& q, const Eigen::Vector3d& t) : rotation(q.normalized()), translation(t) {}

  [[nodiscard]] Eigen::Vector3d operator*(const Eigen::Vector3d& x) const { return rotation * x + translation; }
  [[nodiscard]] Rigid3 Inverse() const;
  [[nodiscard]] Matrix34d ToMatrix34() const;
  [[nodiscard]] Eigen::Matrix4d ToMatrix4() const;
  static Rigid3 FromMatrix4(const Eigen::Matrix4d& m);
};

/// c_from_a = c_from_b * b_from_a
Rigid3 operator*(const Rigid3& c_from_b, const Rigid3& b_from_a);

/// Similarity transform b_from_a: x_b = s * R * x_a + t.
struct Sim3 {
  double scale = 1.0;
  Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
  Eigen::Vector3d translation = Eigen::Vector3d::Zero();

  Sim3() = default;
  Sim3(double s, const Eigen::Quaterniond& q, const Eigen::Vector3d& t)
      : scale(s), rotation(q.normalized()), translation(t) {}

  static Sim3 PureScale(double s) { return {s, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()}; }

  [[nodiscard]] Eigen::Vector3d operator*(const Eigen::Vector3d& x) const {
    return scale * (rotation * x) + translation;
  }
  [[nodiscard]] Sim3 Inverse() const;
  [[nodiscard]] Eigen::Matrix4d ToMatrix4() const;
};

/// Re-express a camera pose after the world frame has been transformed by
/// `new_from_old_world`. Camera-frame coordinates are scaled by s as well, so
/// projections are invariant:  R' = R_c R^T,  t' = s t_c - R' t.
Rigid3 TransformPose(const Rigid3& cam_from_old_world, const Sim3& new_from_old_world);

/// Camera centre in world coordinates for a cam_from_world pose.
Eigen::Vector3d CameraCenter(const Rigid3& cam_from_world);

/// Least-squares similarity dst ≈ S * src (Umeyama 1991). Requires >= 3
/// non-collinear correspondences. Returns false if degenerate.
bool EstimateSim3Umeyama(const Eigen::Matrix3Xd& src, const Eigen::Matrix3Xd& dst, Sim3* dst_from_src);

}  // namespace fhr
