#pragma once

#include <filesystem>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

#include "fhr/mesh/mesh_processing.hpp"

namespace fhr {

class Config;

/// Inputs gathered by the pipeline (each optional so a partial run can still
/// produce a report that clearly shows what is missing).
struct QaInputs {
  std::string scan_id;
  std::size_t num_input_images = 0;
  std::optional<std::size_t> num_registered_images;
  std::optional<double> mean_reprojection_error_px;
  std::optional<std::size_t> num_sparse_points;
  std::optional<double> mean_track_length;
  std::optional<std::size_t> num_dense_points;
  std::optional<MeshStats> mesh_stats;
  nlohmann::json scale_report;    // ScaleEstimate::ToJson() (null if missing)
  nlohmann::json export_summary;  // from exporters (metadata stripping, ...)
};

struct QaCheck {
  std::string name;
  bool passed = false;
  std::string detail;
};

struct QaReport {
  bool passed = false;
  std::vector<QaCheck> checks;
  nlohmann::json metrics;

  [[nodiscard]] nlohmann::json ToJson() const;
  [[nodiscard]] std::string ToText() const;
};

/// Evaluates metrics against `qa.*` thresholds (and scale.max_relative_uncertainty).
QaReport BuildQaReport(const QaInputs& in, const Config& config);

}  // namespace fhr
