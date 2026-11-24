#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "fhr/geometry/camera_model.hpp"
#include "fhr/geometry/transforms.hpp"

namespace fhr {

inline constexpr std::int64_t kInvalidPoint3DId = -1;

struct Point2D {
  Eigen::Vector2d xy;  // COLMAP pixel convention
  std::int64_t point3d_id = kInvalidPoint3DId;
};

struct Image {
  std::uint32_t id = 0;
  std::string name;  // relative to the image directory
  std::uint32_t camera_id = 0;
  Rigid3 cam_from_world;
  std::vector<Point2D> points2d;
};

struct TrackElement {
  std::uint32_t image_id = 0;
  std::uint32_t point2d_idx = 0;
};

struct Point3D {
  std::int64_t id = 0;
  Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
  Eigen::Matrix<std::uint8_t, 3, 1> rgb = Eigen::Matrix<std::uint8_t, 3, 1>::Zero();
  double error = -1.0;  // mean reprojection error in px as stored by COLMAP
  std::vector<TrackElement> track;
};

/// Backend-independent sparse reconstruction (only registered images).
/// Mirrors COLMAP's text model; used by scale estimation, pose export and QA
/// so those can be tested without linking COLMAP.
struct SparseModel {
  std::map<std::uint32_t, Camera> cameras;
  std::map<std::uint32_t, Image> images;
  std::map<std::int64_t, Point3D> points3d;

  [[nodiscard]] const Image* FindImageByName(const std::string& name) const;
  [[nodiscard]] std::size_t NumObservations() const;
  /// Mean reprojection error recomputed from cameras, poses and tracks.
  [[nodiscard]] double ComputeMeanReprojectionError() const;
  /// Apply x' = S x to points and re-express camera poses accordingly.
  void Transform(const Sim3& new_from_old);
  /// Throws ValidationError on dangling references or invalid cameras.
  void Validate() const;
};

}  // namespace fhr
