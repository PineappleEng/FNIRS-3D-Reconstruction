#include "fhr/export/exporters.hpp"

#include <algorithm>

#include <spdlog/spdlog.h>

#include "fhr/core/config.hpp"
#include "fhr/core/error.hpp"
#include "fhr/export/pose_io.hpp"
#include "fhr/io/colmap_text_io.hpp"
#include "fhr/io/file_utils.hpp"
#include "fhr/io/image_metadata.hpp"
#include "fhr/io/ply_io.hpp"

namespace fhr {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

json ReadScaleReport(const ExportContext& ctx) {
  FHR_CHECK_T(StageError, fs::exists(ctx.scale_report), "scale_report.json missing; run the scale stage first");
  return ReadJsonFile(ctx.scale_report);
}

PoseExportMetadata MetaFromScale(const json& scale, const std::string& variant, const std::string& image_dir) {
  PoseExportMetadata m;
  m.variant = variant;
  m.world_frame = WorldFrameDescription(scale);
  m.image_dir_relative = image_dir;
  m.metric = scale.at("valid").get<bool>();
  m.scale_mm_per_model_unit = scale.at("scale_mm_per_model_unit").get<double>();
  m.scale_relative_uncertainty = scale.at("relative_uncertainty").get<double>();
  return m;
}

void CopyModelFiles(const fs::path& src, const fs::path& dst, const std::vector<std::string>& names) {
  fs::create_directories(dst);
  for (const auto& n : names) {
    if (fs::exists(src / n)) fs::copy_file(src / n, dst / n, fs::copy_options::overwrite_existing);
  }
}

}  // namespace

json PoseJsonExporter::Export(const ExportContext& ctx) {
  const json scale = ReadScaleReport(ctx);
  const fs::path cam_dir = ctx.output_dir / "cameras";
  json summary;

  const SparseModel distorted = ReadColmapTextModel(ctx.metric_model_dir);
  WriteJsonAtomic(cam_dir / "poses_distorted.json",
                  BuildPoseJson(distorted, MetaFromScale(scale, "distorted",
                                                         "workspace:images (anonymised originals; not exported)")));
  summary["distorted_images"] = distorted.images.size();

  const fs::path und_sparse = ctx.undistorted_dir / "sparse";
  FHR_CHECK_T(StageError, HasColmapTextModel(und_sparse),
              "undistorted text model missing (undistort stage must write sparse/*.txt)");
  const SparseModel undistorted = ReadColmapTextModel(und_sparse);
  for (const auto& [id, c] : undistorted.cameras) {
    FHR_CHECK_T(ValidationError, c.IsPinhole(), "undistorted camera " << id << " is not a pinhole model");
  }
  WriteJsonAtomic(cam_dir / "poses_undistorted.json",
                  BuildPoseJson(undistorted, MetaFromScale(scale, "undistorted", "../images_undistorted")));
  summary["undistorted_images"] = undistorted.images.size();
  return summary;
}

json ColmapModelExporter::Export(const ExportContext& ctx) {
  const auto& cfg = *ctx.config;
  const std::vector<std::string> txt = {"cameras.txt", "images.txt", "points3D.txt", "rigs.txt", "frames.txt"};
  const std::vector<std::string> bin = {"cameras.bin", "images.bin", "points3D.bin", "rigs.bin", "frames.bin"};
  const fs::path base = ctx.output_dir / "cameras";
  json summary;
  const std::vector<std::pair<std::string, fs::path>> models = {{"colmap_distorted", ctx.metric_model_dir},
                                                                {"colmap_undistorted", ctx.undistorted_dir / "sparse"}};
  for (const auto& [name, src] : models) {
    if (cfg.Get<bool>("export.colmap_text")) CopyModelFiles(src, base / name / "text", txt);
    if (cfg.Get<bool>("export.colmap_binary")) {
      FHR_CHECK_T(StageError, fs::exists(src / "cameras.bin"),
                  "binary COLMAP model missing in " << name << " (requires the COLMAP backend)");
      CopyModelFiles(src, base / name / "binary", bin);
    }
    summary[name] = true;
  }
  return summary;
}

json MeshExporter::Export(const ExportContext& ctx) {
  const auto& cfg = *ctx.config;
  json summary;
  const TriangleMesh mesh = ReadPly(ctx.mesh_ply);
  const fs::path mesh_dir = ctx.output_dir / "mesh";
  for (const auto& fmt : cfg.Section("export.mesh_formats")) {
    const auto f = fmt.get<std::string>();
    if (f == "ply") {
      WritePly(mesh_dir / "head_mesh.ply", mesh, /*double_precision=*/true);
    } else if (f == "obj") {
      WriteObj(mesh_dir / "head_mesh.obj", mesh);
    } else {
      FHR_THROW(ConfigError, "unsupported export.mesh_formats entry '" << f << "' (ply|obj)");
    }
  }
  summary["mesh_vertices"] = mesh.vertices.size();
  summary["mesh_faces"] = mesh.faces.size();

  if (!ctx.textured_dir.empty() && fs::exists(ctx.textured_dir)) {
    fs::create_directories(mesh_dir / "textured");
    fs::copy(ctx.textured_dir, mesh_dir / "textured",
             fs::copy_options::recursive | fs::copy_options::overwrite_existing);
    summary["textured"] = true;
  } else {
    summary["textured"] = false;
  }

  fs::create_directories(ctx.output_dir / "dense");
  fs::copy_file(ctx.dense_ply, ctx.output_dir / "dense" / "dense_cloud.ply", fs::copy_options::overwrite_existing);
  return summary;
}

json UndistortedImageExporter::Export(const ExportContext& ctx) {
  const bool strip = ctx.config->Get<bool>("privacy.strip_image_metadata");
  const fs::path src = ctx.undistorted_dir / "images";
  const fs::path dst = ctx.output_dir / "images_undistorted";
  fs::create_directories(dst);
  std::size_t stripped = 0, unchanged = 0, unsupported = 0;
  for (const auto& e : fs::recursive_directory_iterator(src)) {
    if (!e.is_regular_file()) continue;
    const fs::path rel = fs::relative(e.path(), src);
    const fs::path out = dst / rel;
    fs::create_directories(out.parent_path());
    if (strip) {
      switch (StripImageMetadata(e.path(), out)) {
        case StripResult::kStripped:
          ++stripped;
          break;
        case StripResult::kUnchanged:
          ++unchanged;
          break;
        case StripResult::kUnsupportedFormat:
          ++unsupported;
          break;
      }
    } else {
      fs::copy_file(e.path(), out, fs::copy_options::overwrite_existing);
    }
  }
  if (unsupported > 0) {
    spdlog::warn("{} exported image(s) are in a format whose metadata cannot be stripped losslessly (use JPEG/PNG)",
                 unsupported);
  }
  return {{"metadata_stripped", stripped},
          {"metadata_absent", unchanged},
          {"metadata_strip_unsupported", unsupported},
          {"strip_enabled", strip}};
}

std::vector<std::unique_ptr<IExporter>> CreateDefaultExporters(const Config& config) {
  std::vector<std::unique_ptr<IExporter>> e;
  e.push_back(std::make_unique<PoseJsonExporter>());
  if (config.Get<bool>("export.colmap_text") || config.Get<bool>("export.colmap_binary")) {
    e.push_back(std::make_unique<ColmapModelExporter>());
  }
  e.push_back(std::make_unique<MeshExporter>());
  if (config.Get<bool>("export.undistorted_images")) e.push_back(std::make_unique<UndistortedImageExporter>());
  return e;
}

}  // namespace fhr
