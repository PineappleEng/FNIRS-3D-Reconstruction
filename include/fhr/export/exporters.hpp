#pragma once

#include <memory>
#include <vector>

#include "fhr/interfaces/exporter.hpp"

namespace fhr {

/// Output folder layout (all lengths in mm):
///   output/
///     metadata.json                    units, conventions, file index, scan_id
///     mesh/head_mesh.ply|.obj          cleaned surface mesh (vertex colours)
///     mesh/textured/...                textured mesh if a texturer ran
///     dense/dense_cloud.ply            fused dense point cloud
///     cameras/poses_distorted.json     poses + full intrinsics for original images
///     cameras/poses_undistorted.json   poses + PINHOLE intrinsics for undistorted images
///     cameras/colmap_distorted/{text,binary}/   COLMAP model (metric)
///     cameras/colmap_undistorted/{text,binary}/ COLMAP model (metric, PINHOLE)
///     images_undistorted/              undistorted images (metadata stripped)
///     qa_report.json|.txt, scale_report.json, provenance.json, run_config.json

class PoseJsonExporter final : public IExporter {
 public:
  [[nodiscard]] std::string Name() const override { return "pose_json"; }
  nlohmann::json Export(const ExportContext& ctx) override;
};

class ColmapModelExporter final : public IExporter {
 public:
  [[nodiscard]] std::string Name() const override { return "colmap_model"; }
  nlohmann::json Export(const ExportContext& ctx) override;
};

class MeshExporter final : public IExporter {
 public:
  [[nodiscard]] std::string Name() const override { return "mesh"; }
  nlohmann::json Export(const ExportContext& ctx) override;
};

class UndistortedImageExporter final : public IExporter {
 public:
  [[nodiscard]] std::string Name() const override { return "undistorted_images"; }
  nlohmann::json Export(const ExportContext& ctx) override;
};

/// The default exporter set, honouring config `export.*` switches.
std::vector<std::unique_ptr<IExporter>> CreateDefaultExporters(const Config& config);

}  // namespace fhr
