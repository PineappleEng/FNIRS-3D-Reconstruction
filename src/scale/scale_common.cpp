#include "fhr/scale/scale_common.hpp"

#include <cmath>
#include <sstream>

#include "fhr/core/error.hpp"
#include "fhr/geometry/robust_stats.hpp"
#include "fhr/interfaces/marker_detector.hpp"
#include "fhr/scale/manual_scale_estimator.hpp"
#include "fhr/scale/marker_scale_estimator.hpp"
#include "fhr/scale/rig_scale_estimator.hpp"

namespace fhr {

nlohmann::json ScaleEstimate::ToJson() const {
  nlohmann::json j;
  j["valid"] = valid;
  j["method"] = method;
  j["units"] = "millimetre";
  j["scale_mm_per_model_unit"] = scale;
  j["std_dev"] = std_dev;
  j["std_error"] = std_error;
  j["relative_uncertainty"] = relative_uncertainty;
  j["num_measurements"] = num_measurements;
  j["num_inliers"] = num_inliers;
  j["warnings"] = warnings;
  j["measurements"] = nlohmann::json::array();
  for (const auto& m : measurements) {
    j["measurements"].push_back({{"source", m.source},
                                 {"known_mm", m.known_mm},
                                 {"measured_model_units", m.measured_model},
                                 {"scale", m.scale},
                                 {"residual_rms_mm", m.residual_rms_mm},
                                 {"num_points", m.num_points},
                                 {"inlier", m.inlier}});
  }
  j["details"] = details;
  return j;
}

ScaleAggregationOptions ScaleAggregationOptionsFromJson(const nlohmann::json& s) {
  ScaleAggregationOptions o;
  o.outlier_k_sigma = s.at("outlier_k_sigma").get<double>();
  o.max_relative_uncertainty = s.at("max_relative_uncertainty").get<double>();
  o.min_measurements = s.at("min_measurements").get<std::size_t>();
  return o;
}

TriangulationOptions TriangulationOptionsFromJson(const nlohmann::json& t, int* min_views) {
  TriangulationOptions o;
  o.min_triangulation_angle_deg = t.at("min_angle_deg").get<double>();
  o.max_reprojection_error_px = t.at("max_reprojection_error_px").get<double>();
  if (min_views) *min_views = t.at("min_views").get<int>();
  return o;
}

ScaleEstimate AggregateScaleMeasurements(std::vector<ScaleMeasurement> measurements, const std::string& method,
                                         const ScaleAggregationOptions& o, double single_std_dev) {
  ScaleEstimate est;
  est.method = method;
  est.num_measurements = measurements.size();
  if (measurements.empty()) {
    est.valid = false;
    est.warnings.push_back("no usable scale measurements");
    return est;
  }
  std::vector<double> samples;
  samples.reserve(measurements.size());
  for (const auto& m : measurements) {
    FHR_CHECK_T(NumericalError, std::isfinite(m.scale) && m.scale > 0, "invalid scale sample from " << m.source);
    samples.push_back(m.scale);
  }
  // Allow 0.05% spread before calling anything an outlier: protects against
  // over-rejection when measurements are almost identical (MAD ~ 0).
  const RobustEstimate r = RobustMean(samples, o.outlier_k_sigma, 5e-4);
  std::ostringstream rejected;
  for (std::size_t i = 0; i < measurements.size(); ++i) {
    measurements[i].inlier = r.inlier_mask[i];
    if (!r.inlier_mask[i]) rejected << measurements[i].source << " ";
  }
  est.scale = r.value;
  est.num_inliers = r.n_inliers;
  if (r.n_inliers >= 2) {
    est.std_dev = r.std_dev;
    est.std_error = r.std_error;
  } else {
    est.std_dev = single_std_dev;
    est.std_error = single_std_dev;
    est.warnings.push_back(
        "only one inlier measurement: uncertainty is the within-target estimate only and does not capture "
        "target manufacturing/print-size errors");
  }
  est.relative_uncertainty = est.std_error / est.scale;
  est.measurements = std::move(measurements);
  est.valid = true;

  if (est.num_inliers < o.min_measurements) {
    std::ostringstream os;
    os << "only " << est.num_inliers << " inlier measurement(s), " << o.min_measurements << " required for a reliable "
       << "uncertainty estimate";
    est.warnings.push_back(os.str());
  }
  if (!rejected.str().empty()) {
    est.warnings.push_back("rejected outlier measurements: " + rejected.str());
  }
  if (est.relative_uncertainty > o.max_relative_uncertainty) {
    std::ostringstream os;
    os << "relative scale uncertainty " << est.relative_uncertainty << " exceeds threshold "
       << o.max_relative_uncertainty << " (at 200 mm head size this is " << 200.0 * est.relative_uncertainty << " mm)";
    est.warnings.push_back(os.str());
  }
  est.details["robust_median"] = r.median;
  return est;
}

std::optional<TriangulatedPoint> TriangulateFromNamedObservations(
    const SparseModel& model, const std::vector<std::pair<std::string, Eigen::Vector2d>>& observations,
    const TriangulationOptions& options) {
  std::vector<RayObservation> rays;
  for (const auto& [name, px] : observations) {
    const Image* img = model.FindImageByName(name);
    if (img == nullptr) continue;  // not registered
    rays.push_back({&model.cameras.at(img->camera_id), img->cam_from_world, px});
  }
  return TriangulateMultiView(rays, options);
}

ScaleEstimate NoScaleEstimator::Estimate(const SparseModel& /*model*/, const ScaleContext& /*ctx*/) {
  ScaleEstimate e;
  e.method = "none";
  e.valid = false;
  e.scale = 1.0;
  e.warnings.push_back("scale.method=none: outputs are NOT in metric units");
  return e;
}

std::unique_ptr<IScaleEstimator> CreateScaleEstimator(const nlohmann::json& s, std::shared_ptr<IMarkerDetector> det) {
  const auto method = s.at("method").get<std::string>();
  if (method == "marker") {
    FHR_CHECK_T(BackendUnavailableError, det != nullptr,
                "scale.method=marker requires a marker detector (build with OpenCV >= 4.7: FHR_WITH_OPENCV=ON)");
    return std::make_unique<MarkerScaleEstimator>(s, std::move(det));
  }
  if (method == "rig") return std::make_unique<RigScaleEstimator>(s);
  if (method == "manual") return std::make_unique<ManualScaleEstimator>(s);
  if (method == "none") return std::make_unique<NoScaleEstimator>();
  FHR_THROW(ConfigError, "unknown scale.method '" << method << "'");
}

}  // namespace fhr
