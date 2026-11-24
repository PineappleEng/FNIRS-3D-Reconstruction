#pragma once

#include <cstddef>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <nlohmann/json.hpp>

#include "fhr/io/ply_io.hpp"

namespace fhr {

struct MeshStats {
  std::size_t num_vertices = 0;
  std::size_t num_faces = 0;
  std::size_t num_components = 0;
  std::size_t num_boundary_edges = 0;     // edges used by exactly one face
  std::size_t num_nonmanifold_edges = 0;  // edges used by > 2 faces
  std::size_t num_degenerate_faces = 0;
  double surface_area = 0.0;  // units^2
  double volume = 0.0;        // signed-volume magnitude (meaningful only if closed)
  Eigen::Vector3d bbox_min = Eigen::Vector3d::Zero();
  Eigen::Vector3d bbox_max = Eigen::Vector3d::Zero();
  double mean_edge_length = 0.0;
  [[nodiscard]] bool IsWatertight() const {
    return num_faces > 0 && num_boundary_edges == 0 && num_nonmanifold_edges == 0;
  }
  [[nodiscard]] nlohmann::json ToJson() const;
};

MeshStats ComputeMeshStats(const TriangleMesh& mesh);

struct MeshCleanupOptions {
  bool remove_degenerate_faces = true;
  bool remove_unreferenced_vertices = true;
  bool keep_largest_component = true;
  /// Additionally keep other components with >= this fraction of the largest
  /// component's faces (0 = keep only the largest).
  double min_component_fraction = 0.0;
  /// If > 0, remove faces whose centroid lies farther than
  /// factor * (robust radius) from the robust centre of the vertices.
  double crop_radius_factor = 0.0;
};

/// In-place cleanup. Returns a JSON summary of what was removed.
nlohmann::json CleanupMesh(TriangleMesh& mesh, const MeshCleanupOptions& options);

/// Apply x' = S x to vertices and rotate normals.
void TransformMesh(TriangleMesh& mesh, double scale, const Eigen::Matrix3d& rotation,
                   const Eigen::Vector3d& translation);

}  // namespace fhr
