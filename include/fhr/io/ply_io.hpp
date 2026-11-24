#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

#include <Eigen/Core>

namespace fhr {

/// Minimal triangle mesh / point cloud container (faces empty for clouds).
/// Units are whatever the producing stage used: after the scale stage, mm.
struct TriangleMesh {
  std::vector<Eigen::Vector3d> vertices;
  std::vector<Eigen::Vector3f> normals;             // optional, per vertex
  std::vector<std::array<std::uint8_t, 3>> colors;  // optional, per vertex
  std::vector<Eigen::Vector3i> faces;               // triangles only

  [[nodiscard]] bool HasNormals() const { return !normals.empty() && normals.size() == vertices.size(); }
  [[nodiscard]] bool HasColors() const { return !colors.empty() && colors.size() == vertices.size(); }
};

/// Reads ASCII and binary_little_endian PLY with vertex x/y/z [nx ny nz]
/// [red green blue] and face vertex_indices (or vertex_index) lists. Polygons
/// with > 3 vertices are fan-triangulated. Other elements/properties are skipped.
TriangleMesh ReadPly(const std::filesystem::path& path);

/// Writes binary_little_endian PLY (double precision vertices to preserve
/// sub-mm accuracy far from the origin; float normals; uchar colours).
void WritePly(const std::filesystem::path& path, const TriangleMesh& mesh, bool double_precision = true);

/// Writes OBJ with optional per-vertex colours ("v x y z r g b", colour in
/// [0,1]; MeshLab/Open3D/Blender-compatible extension) and normals.
void WriteObj(const std::filesystem::path& path, const TriangleMesh& mesh);

}  // namespace fhr
