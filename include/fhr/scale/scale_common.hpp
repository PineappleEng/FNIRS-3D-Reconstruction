#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <nlohmann/json.hpp>

#include "fhr/core/sparse_model.hpp"
#include "fhr/geometry/triangulation.hpp"
#include "fhr/interfaces/scale_estimator.hpp"

namespace fhr {

struct ScaleAggregationOptions {
  double outlier_k_sigma = 3.0;
  double max_relative_uncertainty = 0.002;
  std::size_t min_measurements = 2;
};

ScaleAggregationOptions ScaleAggregationOptionsFromJson(const nlohmann::json& scale_section);
TriangulationOptions TriangulationOptionsFromJson(const nlohmann::json& tri_section, int* min_views);

/// Robustly combine independent measurements into a ScaleEstimate:
/// median/MAD outlier rejection, inlier mean, std across measurements and
/// standard error of the mean. If only one inlier exists, `single_std_dev`
/// (e.g. a bootstrap estimate) is used as the uncertainty. Adds warnings for
/// too few measurements, rejected outliers and excessive uncertainty.
ScaleEstimate AggregateScaleMeasurements(std::vector<ScaleMeasurement> measurements, const std::string& method,
                                         const ScaleAggregationOptions& options, double single_std_dev = 0.0);

/// Triangulate a point from (image name, pixel) observations in `model`.
/// Unregistered images are skipped. Returns nullopt if it fails the options.
std::optional<TriangulatedPoint> TriangulateFromNamedObservations(
    const SparseModel& model, const std::vector<std::pair<std::string, Eigen::Vector2d>>& observations,
    const TriangulationOptions& options);

/// Creates the estimator selected by config scale.method. `detector` is only
/// needed for "marker" (may be nullptr otherwise; throws if missing).
class IMarkerDetector;
std::unique_ptr<IScaleEstimator> CreateScaleEstimator(const nlohmann::json& scale_section,
                                                      std::shared_ptr<IMarkerDetector> detector);

/// Fallback when no metric reference exists: scale 1, valid=false.
class NoScaleEstimator final : public IScaleEstimator {
 public:
  [[nodiscard]] std::string Name() const override { return "none"; }
  ScaleEstimate Estimate(const SparseModel& model, const ScaleContext& ctx) override;
};

}  // namespace fhr
