#pragma once

#include <filesystem>
#include <map>
#include <optional>
#include <string>

#include <Eigen/Core>
#include <nlohmann/json.hpp>

#include "fhr/core/sparse_model.hpp"
#include "fhr/geometry/camera_model.hpp"
#include "fhr/geometry/transforms.hpp"

namespace fhr {

/// Human-readable world-frame description from scale_report.json (its
/// "alignment" object); null/missing -> arbitrary SfM frame.
std::string WorldFrameDescription(const nlohmann::json& scale_report);

/// Self-describing camera pose file ("fhr.camera_poses", version 1).
///
/// CONVENTIONS (also embedded verbatim in every file under "conventions"):
///  - World frame: the reconstruction frame, right-handed, metric, units =
///    millimetres. Its origin/orientation are arbitrary (defined by SfM); it
///    is NOT an anatomical frame.
///  - Camera frame: right-handed; +X right, +Y down, +Z forward (optical axis),
///    i.e. the OpenCV/COLMAP convention.
///  - world_to_camera (a.k.a. extrinsics, COLMAP cam_from_world):
///        X_cam = R * X_world + t,  4x4 = [[R, t], [0, 0, 0, 1]].
///  - camera_to_world = inverse(world_to_camera); its last column is the
///    camera centre in world coordinates.
///  - Matrices are row-major nested arrays: M[row][col].
///  - World frame: see "conventions.world_frame" (Z-up when align.method =
///    camera_up, otherwise the arbitrary SfM frame).
///  - Quaternions are unit Hamilton quaternions ordered [w, x, y, z]
///    representing R of world_to_camera (same as COLMAP images.txt).
///  - Pixels: COLMAP convention, the centre of the top-left pixel is (0.5, 0.5).
///    For OpenCV (centre of top-left pixel = (0, 0)) subtract 0.5 from cx, cy
///    ("intrinsics.cx_opencv" / "cy_opencv" are provided for convenience).
///  - Projection: x_n = X_cam.xy / X_cam.z; apply the model's distortion
///    (COLMAP equations, see "camera.model"); u = fx * x_d + cx, v = fy * y_d + cy.
nlohmann::json ConventionsJson(const std::string& world_frame = WorldFrameDescription(nlohmann::json()));

struct PoseExportMetadata {
  std::string variant;             // "distorted" (original images) | "undistorted" (pinhole)
  std::string image_dir_relative;  // relative to the JSON file
  double scale_mm_per_model_unit = 1.0;
  bool metric = false;
  double scale_relative_uncertainty = 0.0;
  std::string world_frame = WorldFrameDescription(nlohmann::json());
};

nlohmann::json BuildPoseJson(const SparseModel& model, const PoseExportMetadata& meta);

/// Reader (used by the example app and tests).
struct PosedImage {
  std::string name;
  Camera camera;
  Rigid3 world_to_camera;  // cam_from_world
};

struct PoseSet {
  std::string variant;
  std::string units;
  std::map<std::string, PosedImage> images;  // by image name

  /// Project a world point (mm) into image `name`; nullopt if behind the
  /// camera or the name is unknown. COLMAP pixel convention.
  [[nodiscard]] std::optional<Eigen::Vector2d> Project(const std::string& name, const Eigen::Vector3d& x_world) const;
};

PoseSet ParsePoseJson(const nlohmann::json& j);
PoseSet LoadPoseJson(const std::filesystem::path& path);

}  // namespace fhr
