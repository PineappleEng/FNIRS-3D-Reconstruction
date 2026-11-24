#include "fhr/scale/manual_scale_estimator.hpp"

#include "fhr/core/error.hpp"
#include "fhr/geometry/camera_model.hpp"

namespace fhr {

using nlohmann::json;

namespace {
ManualPointSpec ParsePoint(const json& j) {
  ManualPointSpec p;
  if (j.contains("point3d_id")) p.point3d_id = j.at("point3d_id").get<std::int64_t>();
  if (j.contains("observations")) {
    for (const auto& o : j.at("observations")) {
      const std::string conv = o.value("pixel_convention", "colmap");
      FHR_CHECK_T(ConfigError, conv == "colmap" || conv == "opencv", "pixel_convention must be colmap|opencv");
      const double off = conv == "opencv" ? kOpenCVToColmapPixelOffset : 0.0;
      p.observations.emplace_back(o.at("image").get<std::string>(),
                                  Eigen::Vector2d(o.at("x").get<double>() + off, o.at("y").get<double>() + off));
    }
  }
  FHR_CHECK_T(ConfigError, p.point3d_id.has_value() || p.observations.size() >= 2,
              "manual scale point needs point3d_id or >= 2 observations");
  return p;
}
}  // namespace

ManualScaleEstimator::ManualScaleEstimator(const json& s) {
  agg_options_ = ScaleAggregationOptionsFromJson(s);
  tri_options_ = TriangulationOptionsFromJson(s.at("triangulation"), nullptr);
  // Hand-picked points: two views are accepted (scale.triangulation.min_views
  // applies to automatically detected markers only).
  min_views_ = 2;
  int idx = 0;
  for (const auto& d : s.at("manual").at("distances")) {
    ManualDistance md;
    md.a = ParsePoint(d.at("point_a"));
    md.b = ParsePoint(d.at("point_b"));
    md.distance_mm = d.at("distance_mm").get<double>();
    md.label = d.value("label", "distance_" + std::to_string(idx));
    FHR_CHECK_T(ConfigError, md.distance_mm > 0, "manual distance_mm must be > 0");
    distances_.push_back(md);
    ++idx;
  }
}

std::optional<Eigen::Vector3d> ManualScaleEstimator::Resolve(const SparseModel& model, const ManualPointSpec& p) const {
  if (p.point3d_id) {
    const auto it = model.points3d.find(*p.point3d_id);
    if (it == model.points3d.end()) return std::nullopt;
    return it->second.xyz;
  }
  const auto tp = TriangulateFromNamedObservations(model, p.observations, tri_options_);
  if (!tp || tp->num_views < min_views_) return std::nullopt;
  return tp->xyz;
}

ScaleEstimate ManualScaleEstimator::Estimate(const SparseModel& model, const ScaleContext& /*ctx*/) {
  std::vector<ScaleMeasurement> meas;
  std::vector<std::string> failed;
  for (const auto& d : distances_) {
    const auto a = Resolve(model, d.a);
    const auto b = Resolve(model, d.b);
    if (!a || !b || (*a - *b).norm() <= 0) {
      failed.push_back(d.label);
      continue;
    }
    ScaleMeasurement m;
    m.source = "manual:" + d.label;
    m.known_mm = d.distance_mm;
    m.measured_model = (*a - *b).norm();
    m.scale = d.distance_mm / m.measured_model;
    m.num_points = 2;
    meas.push_back(m);
  }
  ScaleEstimate est = AggregateScaleMeasurements(std::move(meas), "manual", agg_options_);
  for (const auto& f : failed) {
    est.warnings.push_back("manual distance '" + f +
                           "' could not be resolved (unregistered images, bad clicks or "
                           "unknown point3d_id)");
  }
  return est;
}

}  // namespace fhr
