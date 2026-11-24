#pragma once

#include <filesystem>
#include <string>

#include <nlohmann/json.hpp>

namespace fhr {

class Config;

/// Everything an exporter may read. All inputs are already metric (mm).
struct ExportContext {
  const Config* config = nullptr;
  std::filesystem::path workspace;
  std::filesystem::path output_dir;
  std::filesystem::path metric_model_dir;  // distorted cameras (text + binary)
  std::filesystem::path undistorted_dir;   // COLMAP dense workspace (images/, sparse/)
  std::filesystem::path dense_ply;
  std::filesystem::path mesh_ply;      // cleaned mesh
  std::filesystem::path textured_dir;  // optional textured mesh output (may not exist)
  std::filesystem::path scale_report;  // scale_report.json
};

/// Writes one family of deliverables into the output folder. The pipeline
/// runs a list of exporters (pose JSON, COLMAP model, meshes, images, ...).
class IExporter {
 public:
  virtual ~IExporter() = default;
  [[nodiscard]] virtual std::string Name() const = 0;
  virtual nlohmann::json Export(const ExportContext& ctx) = 0;
};

}  // namespace fhr
