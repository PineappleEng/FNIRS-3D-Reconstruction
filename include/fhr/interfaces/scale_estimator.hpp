#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "fhr/core/sparse_model.hpp"

namespace fhr {

/// One independent physical measurement contributing to the scale.
struct ScaleMeasurement {
  std::string source;            // e.g. "aruco:7", "charuco:0", "bar:10-11", "baseline:cam0-cam1@0003"
  double known_mm = 0.0;         // reference length (or layout size) in mm
  double measured_model = 0.0;   // corresponding length in model units
  double scale = 0.0;            // mm per model unit
  double residual_rms_mm = 0.0;  // post-alignment residual (targets with >= 3 points)
  int num_points = 0;
  bool inlier = true;
};

struct ScaleEstimate {
  bool valid = false;
  std::string method;
  double scale = 1.0;                 // mm per model unit; apply x_mm = scale * x_model
  double std_dev = 0.0;               // spread across independent measurements
  double std_error = 0.0;             // uncertainty of the mean
  double relative_uncertainty = 0.0;  // max(std_error, std_dev_single)/scale, see .cpp
  std::size_t num_measurements = 0;
  std::size_t num_inliers = 0;
  std::vector<ScaleMeasurement> measurements;
  std::vector<std::string> warnings;
  nlohmann::json details = nlohmann::json::object();

  [[nodiscard]] nlohmann::json ToJson() const;
};

struct ScaleContext {
  std::filesystem::path image_dir;  // original (distorted) images, as used by the model
};

/// Recovers the metric scale of an up-to-scale SfM model.
class IScaleEstimator {
 public:
  virtual ~IScaleEstimator() = default;
  [[nodiscard]] virtual std::string Name() const = 0;
  virtual ScaleEstimate Estimate(const SparseModel& model, const ScaleContext& ctx) = 0;
};

}  // namespace fhr
