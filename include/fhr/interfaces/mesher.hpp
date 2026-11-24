#pragma once

#include <filesystem>
#include <string>

#include <nlohmann/json.hpp>

namespace fhr {

struct MeshRequest {
  std::filesystem::path dense_ply;        // fused cloud from IDenseReconstructor
  std::filesystem::path undistorted_dir;  // for visibility-aware meshers
  std::filesystem::path work_dir;
  std::filesystem::path output_ply;  // raw surface mesh (untextured)
  std::filesystem::path log_dir;
};

/// Surface reconstruction (Screened Poisson, Delaunay/graph-cut, ...).
class IMesher {
 public:
  virtual ~IMesher() = default;
  [[nodiscard]] virtual std::string Name() const = 0;
  virtual nlohmann::json Mesh(const MeshRequest& request) = 0;
};

struct TextureRequest {
  std::filesystem::path mesh_ply;         // cleaned metric mesh
  std::filesystem::path undistorted_dir;  // calibrated undistorted images
  std::filesystem::path work_dir;
  std::filesystem::path output_dir;  // receives textured OBJ (+mtl+png) and PLY
  std::filesystem::path log_dir;
};

/// Multi-view texture atlas generation for an existing mesh.
class ITexturer {
 public:
  virtual ~ITexturer() = default;
  [[nodiscard]] virtual std::string Name() const = 0;
  virtual nlohmann::json Texture(const TextureRequest& request) = 0;
};

}  // namespace fhr
