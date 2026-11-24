#pragma once

#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <nlohmann/json.hpp>

#include "fhr/interfaces/scale_estimator.hpp"
#include "fhr/scale/scale_common.hpp"

namespace fhr {

/// A user-identified 3D point: either an existing sparse point id, or
/// >= 2 pixel observations in (workspace-named) images that are triangulated.
struct ManualPointSpec {
  std::optional<std::int64_t> point3d_id;
  std::vector<std::pair<std::string, Eigen::Vector2d>> observations;  // COLMAP pixel convention
};

struct ManualDistance {
  ManualPointSpec a;
  ManualPointSpec b;
  double distance_mm = 0.0;
  std::string label;
};

/// Config format (scale.manual.distances[]):
/// { "label": "caliper_nasion_inion", "distance_mm": 187.4,
///   "point_a": { "observations": [ {"image": "img_0003.jpg", "x": 1022.5, "y": 811.0,
///                                   "pixel_convention": "opencv"}, ... ] },
///   "point_b": { "point3d_id": 12345 } }
/// pixel_convention: "colmap" (default) or "opencv" (+0.5 applied).
class ManualScaleEstimator final : public IScaleEstimator {
 public:
  explicit ManualScaleEstimator(const nlohmann::json& scale_section);
  [[nodiscard]] std::string Name() const override { return "manual"; }
  ScaleEstimate Estimate(const SparseModel& model, const ScaleContext& ctx) override;

 private:
  std::optional<Eigen::Vector3d> Resolve(const SparseModel& model, const ManualPointSpec& p) const;

  std::vector<ManualDistance> distances_;
  TriangulationOptions tri_options_;
  int min_views_ = 2;
  ScaleAggregationOptions agg_options_;
};

}  // namespace fhr
