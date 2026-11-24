#pragma once

#include <filesystem>

namespace fhr {

/// Fixed workspace layout. Everything inside uses anonymised names.
///   <ws>/manifest.json, run_config.json, provenance.json
///   <ws>/logs/                    pipeline.log, colmap/openmvs tool logs
///   <ws>/private/ (0700)          name_map.json (workspace name -> original name)
///   <ws>/images/                  ingested copies (img_0001.jpg, ...)
///   <ws>/masks/                   optional masks (<image>.png)
///   <ws>/database.db              feature/match database
///   <ws>/sparse/raw/              SfM model (arbitrary scale)
///   <ws>/sparse/metric/           SfM model scaled to mm
///   <ws>/undistorted/             COLMAP dense workspace (images/, sparse/, stereo/)
///   <ws>/dense/                   fused.ply (+ backend scratch)
///   <ws>/mesh/                    mesh_raw.ply, mesh_clean.ply, textured/
///   <ws>/reports/                 ingest/scale/qa reports
struct WorkspaceLayout {
  std::filesystem::path root;

  explicit WorkspaceLayout(std::filesystem::path r) : root(std::move(r)) {}

  [[nodiscard]] std::filesystem::path logs() const { return root / "logs"; }
  [[nodiscard]] std::filesystem::path private_dir() const { return root / "private"; }
  [[nodiscard]] std::filesystem::path name_map() const { return private_dir() / "name_map.json"; }
  [[nodiscard]] std::filesystem::path images() const { return root / "images"; }
  [[nodiscard]] std::filesystem::path masks() const { return root / "masks"; }
  [[nodiscard]] std::filesystem::path database() const { return root / "database.db"; }
  [[nodiscard]] std::filesystem::path sparse_raw() const { return root / "sparse" / "raw"; }
  [[nodiscard]] std::filesystem::path sparse_metric() const { return root / "sparse" / "metric"; }
  [[nodiscard]] std::filesystem::path undistorted() const { return root / "undistorted"; }
  [[nodiscard]] std::filesystem::path dense_dir() const { return root / "dense"; }
  [[nodiscard]] std::filesystem::path dense_ply() const { return dense_dir() / "fused.ply"; }
  [[nodiscard]] std::filesystem::path mesh_dir() const { return root / "mesh"; }
  [[nodiscard]] std::filesystem::path mesh_raw() const { return mesh_dir() / "mesh_raw.ply"; }
  [[nodiscard]] std::filesystem::path mesh_clean() const { return mesh_dir() / "mesh_clean.ply"; }
  [[nodiscard]] std::filesystem::path textured_dir() const { return mesh_dir() / "textured"; }
  [[nodiscard]] std::filesystem::path reports() const { return root / "reports"; }
  [[nodiscard]] std::filesystem::path images_manifest() const { return reports() / "images.json"; }
  [[nodiscard]] std::filesystem::path scale_report() const { return reports() / "scale_report.json"; }

  /// Path relative to root, generic separators (for the manifest).
  [[nodiscard]] std::string Rel(const std::filesystem::path& p) const {
    return std::filesystem::relative(p, root).generic_string();
  }
};

}  // namespace fhr
