#include "fhr/scale/rig_scale_estimator.hpp"

#include "fhr/core/error.hpp"

namespace fhr {

using nlohmann::json;

RigScaleEstimator::RigScaleEstimator(const json& s) {
  agg_options_ = ScaleAggregationOptionsFromJson(s);
  const json& r = s.at("rig");
  try {
    regex_ = std::regex(r.at("image_regex").get<std::string>());
  } catch (const std::regex_error& e) {
    FHR_THROW(ConfigError, "scale.rig.image_regex is not a valid regex: " << e.what());
  }
  FHR_CHECK_T(ConfigError, regex_.mark_count() >= 2, "scale.rig.image_regex needs 2 capture groups (camera, frame)");

  for (const auto& b : r.at("baselines")) {
    KnownBaseline kb{b.at("camera_a").get<std::string>(), b.at("camera_b").get<std::string>(),
                     b.at("distance_mm").get<double>()};
    FHR_CHECK_T(ConfigError, kb.distance_mm > 0 && kb.camera_a != kb.camera_b, "invalid rig baseline");
    baselines_.push_back(kb);
  }
  const json& centers = r.at("camera_centers_mm");
  std::vector<std::pair<std::string, Eigen::Vector3d>> c;
  for (auto it = centers.begin(); it != centers.end(); ++it) {
    const auto v = it.value().get<std::vector<double>>();
    FHR_CHECK_T(ConfigError, v.size() == 3, "scale.rig.camera_centers_mm entries must be [x, y, z]");
    c.emplace_back(it.key(), Eigen::Vector3d(v[0], v[1], v[2]));
  }
  for (std::size_t i = 0; i < c.size(); ++i) {
    for (std::size_t j = i + 1; j < c.size(); ++j) {
      baselines_.push_back({c[i].first, c[j].first, (c[i].second - c[j].second).norm()});
    }
  }
  FHR_CHECK_T(ConfigError, !baselines_.empty(), "rig scale needs at least one baseline");
}

ScaleEstimate RigScaleEstimator::Estimate(const SparseModel& model, const ScaleContext& /*ctx*/) {
  // frame -> camera label -> centre
  std::map<std::string, std::map<std::string, Eigen::Vector3d>> frames;
  std::size_t unmatched = 0;
  for (const auto& [id, img] : model.images) {
    const auto mit = name_map_.find(img.name);
    const std::string& name = mit != name_map_.end() ? mit->second : img.name;
    std::smatch m;
    if (!std::regex_match(name, m, regex_)) {
      ++unmatched;
      continue;
    }
    frames[m[2].str()][m[1].str()] = CameraCenter(img.cam_from_world);
  }

  std::vector<ScaleMeasurement> meas;
  for (const auto& [frame, cams] : frames) {
    for (const auto& b : baselines_) {
      const auto a = cams.find(b.camera_a);
      const auto c = cams.find(b.camera_b);
      if (a == cams.end() || c == cams.end()) continue;
      const double d = (a->second - c->second).norm();
      if (d <= 0) continue;
      ScaleMeasurement sm;
      sm.source = "baseline:" + b.camera_a + "-" + b.camera_b + "@" + frame;
      sm.known_mm = b.distance_mm;
      sm.measured_model = d;
      sm.scale = b.distance_mm / d;
      sm.num_points = 2;
      meas.push_back(sm);
    }
  }
  ScaleEstimate est = AggregateScaleMeasurements(std::move(meas), "rig", agg_options_);
  est.details["frames"] = frames.size();
  est.details["images_not_matching_regex"] = unmatched;
  if (unmatched > 0) {
    est.warnings.push_back(std::to_string(unmatched) + " registered image(s) did not match scale.rig.image_regex");
  }
  return est;
}

}  // namespace fhr
