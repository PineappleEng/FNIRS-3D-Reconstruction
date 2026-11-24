#pragma once

#include <optional>
#include <vector>

#include <Eigen/Core>

#include "fhr/geometry/camera_model.hpp"
#include "fhr/geometry/transforms.hpp"

namespace fhr {

/// One 2D observation of a 3D point in a calibrated, posed image.
struct RayObservation {
  const Camera* camera = nullptr;
  Rigid3 cam_from_world;
  Eigen::Vector2d pixel;  // COLMAP pixel convention
};

struct TriangulationOptions {
  double min_triangulation_angle_deg = 2.0;
  double max_reprojection_error_px = 4.0;
  int refine_iterations = 10;  // Gauss-Newton on reprojection error; 0 = DLT only
};

struct TriangulatedPoint {
  Eigen::Vector3d xyz;
  double mean_reprojection_error_px = 0.0;
  double max_reprojection_error_px = 0.0;
  double max_triangulation_angle_deg = 0.0;
  int num_views = 0;
};

/// Multi-view triangulation: linear DLT on undistorted normalised coordinates,
/// followed by Gauss-Newton refinement of the pixel reprojection error.
/// Returns nullopt if < 2 views, cheirality fails, angle too small, or the
/// reprojection error exceeds the threshold.
std::optional<TriangulatedPoint> TriangulateMultiView(const std::vector<RayObservation>& obs,
                                                      const TriangulationOptions& options = {});

/// Reprojection error in pixels (inf if behind camera).
double ReprojectionError(const RayObservation& obs, const Eigen::Vector3d& xyz);

}  // namespace fhr
