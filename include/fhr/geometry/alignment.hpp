#pragma once

#include <string>
#include <vector>

#include <Eigen/Core>
#include <nlohmann/json.hpp>

#include "fhr/geometry/transforms.hpp"

namespace fhr {

struct CameraUpOptions {
  /// A photo is consistent with a vertical candidate if the vertical lies
  /// within this angle of its image plane's "level" constraint (handheld
  /// horizon tilt).
  double level_tolerance_deg = 5.0;
  /// Camera-centre plane is used as a cross-check only if it is well defined:
  /// smallest / middle PCA eigenvalue below this ratio (0 = perfect plane).
  double max_plane_eigen_ratio = 0.25;
  /// Mark the estimate unreliable when the (well-defined) camera-centre plane
  /// normal and the level-horizon vertical disagree by more than this.
  double max_disagreement_deg = 20.0;
};

/// Vertical (Z-up) alignment of an SfM world frame from the cameras alone.
///
/// vertical: "level horizon" model. A handheld photo's horizon is level, so
///   the vertical is perpendicular to the photo's horizontal image axis: +X
///   for an upright (or upside-down) photo, +Y for one taken rotated by 90
///   degrees. Independent of camera pitch (looking down at the crown does not
///   bias it). Robust consensus over camera pairs, then least squares over
///   the consistent photos. Sign: majority of upright photos (image -Y = up).
/// cross-check: normal of the plane through the camera centres (ring capture).
/// origin: least-squares point closest to all optical axes (the point the
///   cameras look at, i.e. roughly the head centre).
/// Rotation about the vertical (yaw) is NOT observable this way; it is the
/// minimal rotation taking the vertical to +Z.
struct CameraUpAlignment {
  bool valid = false;
  Eigen::Vector3d up_world = Eigen::Vector3d::UnitZ();     // in the input frame
  Eigen::Vector3d origin_world = Eigen::Vector3d::Zero();  // in the input frame
  Rigid3 aligned_from_world;  // x_aligned = R (x - origin), R*up = +Z
  int num_cameras = 0;
  int num_level_inliers = 0;      // photos consistent with the vertical
  int num_rotated_photos = 0;     // of those: taken rotated by 90 degrees
  int num_sign_votes = 0;         // upright photos that voted for the sign
  double sign_agreement = 0.0;    // fraction of sign votes agreeing
  double median_horizon_tilt_deg = 0.0;
  double constraint_spread = 0.0; // 2nd eigenvalue / n of the level constraints (0 = vertical undetermined)
  bool plane_checked = false;
  double plane_eigen_ratio = 0.0;
  double plane_vs_level_deg = 0.0;
  std::vector<std::string> warnings;

  [[nodiscard]] nlohmann::json ToJson() const;
};

/// Throws ValidationError for fewer than 3 cameras.
CameraUpAlignment EstimateCameraUpAlignment(const std::vector<Rigid3>& cam_from_world,
                                            const CameraUpOptions& options = {});

}  // namespace fhr
