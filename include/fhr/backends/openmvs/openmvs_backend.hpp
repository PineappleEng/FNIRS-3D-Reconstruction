#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "fhr/interfaces/dense_reconstructor.hpp"
#include "fhr/interfaces/mesher.hpp"

namespace fhr {

class Config;

/// Locations of the OpenMVS command-line tools. OpenMVS is driven through its
/// CLI (fork/execv, no shell) rather than linked: its library API is not
/// stable/installed consistently across versions, while the CLI is.
///
/// CLI flags verified against `--help` of OpenMVS v2.4.0 (InterfaceCOLMAP,
/// DensifyPointCloud, ReconstructMesh, RefineMesh, TextureMesh). Re-check when
/// upgrading OpenMVS.
struct OpenMvsTools {
  std::filesystem::path bin_dir;
  std::filesystem::path interface_colmap;
  std::filesystem::path densify;
  std::filesystem::path reconstruct_mesh;
  std::filesystem::path refine_mesh;
  std::filesystem::path texture_mesh;

  static OpenMvsTools Locate(const std::filesystem::path& bin_dir);
  [[nodiscard]] bool HasTexturing() const { return !interface_colmap.empty() && !texture_mesh.empty(); }
  /// Throws BackendUnavailableError if a tool is missing.
  [[nodiscard]] std::filesystem::path Require(const std::filesystem::path& tool, const char* name) const;
};

/// Converts the COLMAP undistorted workspace into an OpenMVS scene.
std::filesystem::path MakeOpenMvsScene(const OpenMvsTools& tools, const std::filesystem::path& undistorted_dir,
                                       const std::filesystem::path& work_dir, const std::filesystem::path& log_dir);

class OpenMvsDenseReconstructor final : public IDenseReconstructor {
 public:
  OpenMvsDenseReconstructor(const Config& config, OpenMvsTools tools);
  [[nodiscard]] std::string Name() const override { return "openmvs"; }
  nlohmann::json Reconstruct(const DenseRequest& request) override;

 private:
  OpenMvsTools tools_;
  int resolution_level_;
  int number_views_;
  int max_image_size_;
  std::vector<std::string> extra_args_;
};

/// Delaunay + graph-cut meshing (ReconstructMesh) with optional RefineMesh.
/// Requires dense.backend=openmvs (uses <dense>/scene_dense.mvs).
class OpenMvsMesher final : public IMesher {
 public:
  OpenMvsMesher(const Config& config, OpenMvsTools tools);
  [[nodiscard]] std::string Name() const override { return "openmvs"; }
  nlohmann::json Mesh(const MeshRequest& request) override;

 private:
  OpenMvsTools tools_;
  bool refine_;
};

class OpenMvsTexturer final : public ITexturer {
 public:
  OpenMvsTexturer(const Config& config, OpenMvsTools tools);
  [[nodiscard]] std::string Name() const override { return "openmvs"; }
  nlohmann::json Texture(const TextureRequest& request) override;

 private:
  OpenMvsTools tools_;
  double decimate_;
};

}  // namespace fhr
