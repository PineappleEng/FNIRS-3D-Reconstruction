#include "fhr/scale/marker_scale_estimator.hpp"

#include <cmath>
#include <random>
#include <set>

#include <spdlog/spdlog.h>

#include "fhr/core/error.hpp"
#include "fhr/geometry/transforms.hpp"

namespace fhr {

namespace fs = std::filesystem;
using nlohmann::json;

TargetLayout MakeArucoLayout(int marker_id, double s) {
  TargetLayout t;
  t.target_id = "aruco:" + std::to_string(marker_id);
  t.points_mm[0] = {0.0, 0.0, 0.0};
  t.points_mm[1] = {s, 0.0, 0.0};
  t.points_mm[2] = {s, s, 0.0};
  t.points_mm[3] = {0.0, s, 0.0};
  return t;
}

TargetLayout MakeCharucoLayout(int board_index, const CharucoBoardSpec& spec) {
  FHR_CHECK_T(ConfigError,
              spec.squares_x >= 3 && spec.squares_y >= 3 && spec.square_mm > 0 && spec.marker_mm > 0 &&
                  spec.marker_mm < spec.square_mm,
              "invalid ChArUco board spec #" << board_index);
  TargetLayout t;
  t.target_id = "charuco:" + std::to_string(board_index);
  const int nx = spec.squares_x - 1;
  const int ny = spec.squares_y - 1;
  for (int row = 0; row < ny; ++row) {
    for (int col = 0; col < nx; ++col) {
      t.points_mm[row * nx + col] = {(col + 1) * spec.square_mm, (row + 1) * spec.square_mm, 0.0};
    }
  }
  return t;
}

MarkerScaleEstimator::MarkerScaleEstimator(const json& s, std::shared_ptr<IMarkerDetector> detector)
    : detector_(std::move(detector)) {
  agg_options_ = ScaleAggregationOptionsFromJson(s);
  tri_options_ = TriangulationOptionsFromJson(s.at("triangulation"), &min_views_);
  const json& m = s.at("marker");
  ransac_threshold_mm_ = m.at("ransac_threshold_mm").get<double>();
  ransac_iterations_ = m.at("ransac_iterations").get<int>();
  bootstrap_samples_ = m.at("bootstrap_samples").get<int>();
  FHR_CHECK_T(ConfigError, ransac_threshold_mm_ > 0 && ransac_iterations_ > 0, "invalid marker RANSAC settings");

  std::set<int> aruco_ids;
  for (const auto& e : m.at("aruco_markers")) {
    const double size = e.at("size_mm").get<double>();
    FHR_CHECK_T(ConfigError, size > 0, "aruco marker size_mm must be > 0");
    std::vector<int> ids;
    if (e.contains("id")) ids.push_back(e.at("id").get<int>());
    if (e.contains("ids")) {
      for (const auto& i : e.at("ids")) ids.push_back(i.get<int>());
    }
    FHR_CHECK_T(ConfigError, !ids.empty(), "aruco_markers entry needs 'id' or 'ids'");
    for (int id : ids) {
      FHR_CHECK_T(ConfigError, aruco_ids.insert(id).second, "duplicate ArUco id " << id << " in aruco_markers");
      layouts_.push_back(MakeArucoLayout(id, size));
    }
  }
  int board_idx = 0;
  for (const auto& b : m.at("charuco_boards")) {
    CharucoBoardSpec spec;
    spec.squares_x = b.at("squares_x").get<int>();
    spec.squares_y = b.at("squares_y").get<int>();
    spec.square_mm = b.at("square_mm").get<double>();
    spec.marker_mm = b.at("marker_mm").get<double>();
    layouts_.push_back(MakeCharucoLayout(board_idx++, spec));
  }
  for (const auto& b : m.at("scale_bars")) {
    ScaleBar bar{b.at("marker_a").get<int>(), b.at("marker_b").get<int>(), b.at("distance_mm").get<double>()};
    FHR_CHECK_T(ConfigError, bar.distance_mm > 0 && bar.marker_a != bar.marker_b, "invalid scale bar");
    bars_.push_back(bar);
  }
}

ScaleEstimate MarkerScaleEstimator::Estimate(const SparseModel& model, const ScaleContext& ctx) {
  FHR_CHECK_T(StageError, detector_ != nullptr, "no marker detector");
  std::vector<TargetObservation> obs;
  for (const auto& [id, img] : model.images) {
    auto det = detector_->Detect(ctx.image_dir / img.name, img.name);
    obs.insert(obs.end(), det.begin(), det.end());
  }
  spdlog::info("Marker detection: {} target-point observations in {} registered images", obs.size(),
               model.images.size());
  ScaleEstimate est = EstimateFromObservations(model, obs);
  est.details["num_observations"] = obs.size();
  return est;
}

namespace {

struct FitResult {
  bool ok = false;
  double scale = 0.0;  // mm per model unit
  double rms_mm = 0.0;
  std::vector<int> inliers;
};

/// Fit model_from_layout (layout mm -> model units) and convert.
FitResult FitTarget(const std::vector<Eigen::Vector3d>& layout, const std::vector<Eigen::Vector3d>& model_pts,
                    const std::vector<int>& subset) {
  FitResult r;
  if (subset.size() < 3) return r;
  Eigen::Matrix3Xd src(3, subset.size()), dst(3, subset.size());
  for (std::size_t i = 0; i < subset.size(); ++i) {
    src.col(static_cast<Eigen::Index>(i)) = layout[subset[i]];
    dst.col(static_cast<Eigen::Index>(i)) = model_pts[subset[i]];
  }
  Sim3 s;
  if (!EstimateSim3Umeyama(src, dst, &s) || s.scale <= 0) return r;
  r.ok = true;
  r.scale = 1.0 / s.scale;
  double ss = 0.0;
  for (std::size_t i = 0; i < subset.size(); ++i) {
    ss += ((s * layout[subset[i]]) - model_pts[subset[i]]).squaredNorm();
  }
  r.rms_mm = std::sqrt(ss / static_cast<double>(subset.size())) * r.scale;
  r.inliers = subset;
  return r;
}

FitResult RansacFitTarget(const std::vector<Eigen::Vector3d>& layout, const std::vector<Eigen::Vector3d>& model_pts,
                          double threshold_mm, int iterations, std::mt19937& rng) {
  const int n = static_cast<int>(layout.size());
  std::vector<int> all(n);
  for (int i = 0; i < n; ++i) all[i] = i;
  if (n <= 4) return FitTarget(layout, model_pts, all);  // single marker: no redundancy for RANSAC

  std::uniform_int_distribution<int> dist(0, n - 1);
  std::vector<int> best_inliers;
  for (int it = 0; it < iterations; ++it) {
    int a = dist(rng), b = dist(rng), c = dist(rng);
    if (a == b || b == c || a == c) continue;
    const FitResult minimal = FitTarget(layout, model_pts, {a, b, c});
    if (!minimal.ok) continue;
    // Recompute the Sim3 to classify all points.
    Eigen::Matrix3Xd src(3, 3), dst(3, 3);
    src << layout[a], layout[b], layout[c];
    dst << model_pts[a], model_pts[b], model_pts[c];
    Sim3 s;
    if (!EstimateSim3Umeyama(src, dst, &s)) continue;
    std::vector<int> inl;
    for (int i = 0; i < n; ++i) {
      const double err_mm = ((s * layout[i]) - model_pts[i]).norm() / s.scale;
      if (err_mm <= threshold_mm) inl.push_back(i);
    }
    if (inl.size() > best_inliers.size()) best_inliers = std::move(inl);
  }
  if (best_inliers.size() < 3) return {};
  return FitTarget(layout, model_pts, best_inliers);
}

double BootstrapStd(const std::vector<Eigen::Vector3d>& layout, const std::vector<Eigen::Vector3d>& model_pts,
                    const std::vector<int>& inliers, int samples, std::mt19937& rng) {
  if (inliers.size() < 4 || samples < 2) return 0.0;
  std::uniform_int_distribution<std::size_t> dist(0, inliers.size() - 1);
  std::vector<double> scales;
  for (int b = 0; b < samples; ++b) {
    std::vector<int> subset;
    for (std::size_t i = 0; i < inliers.size(); ++i) subset.push_back(inliers[dist(rng)]);
    const auto f = FitTarget(layout, model_pts, subset);
    if (f.ok) scales.push_back(f.scale);
  }
  if (scales.size() < 2) return 0.0;
  double mean = 0.0;
  for (double s : scales) mean += s;
  mean /= static_cast<double>(scales.size());
  double ss = 0.0;
  for (double s : scales) ss += (s - mean) * (s - mean);
  return std::sqrt(ss / static_cast<double>(scales.size() - 1));
}

}  // namespace

ScaleEstimate MarkerScaleEstimator::EstimateFromObservations(const SparseModel& model,
                                                             const std::vector<TargetObservation>& observations) const {
  // 1. Group observations per (target, point).
  std::map<std::string, std::map<int, std::vector<std::pair<std::string, Eigen::Vector2d>>>> grouped;
  for (const auto& o : observations) grouped[o.target_id][o.point_id].emplace_back(o.image_name, o.pixel);

  // 2. Triangulate.
  std::map<std::string, std::map<int, Eigen::Vector3d>> triangulated;
  std::size_t n_tri_ok = 0, n_tri_fail = 0;
  for (const auto& [target, points] : grouped) {
    for (const auto& [pid, obs] : points) {
      if (static_cast<int>(obs.size()) < min_views_) {
        ++n_tri_fail;
        continue;
      }
      const auto tp = TriangulateFromNamedObservations(model, obs, tri_options_);
      if (!tp || tp->num_views < min_views_) {
        ++n_tri_fail;
        continue;
      }
      triangulated[target][pid] = tp->xyz;
      ++n_tri_ok;
    }
  }

  std::mt19937 rng(42);  // deterministic for reproducibility
  std::vector<ScaleMeasurement> meas;
  json per_target = json::array();
  double single_std = 0.0;

  // 3. Rigid targets.
  for (const auto& layout : layouts_) {
    const auto it = triangulated.find(layout.target_id);
    if (it == triangulated.end()) continue;
    std::vector<Eigen::Vector3d> lp, mp;
    for (const auto& [pid, x] : it->second) {
      const auto lit = layout.points_mm.find(pid);
      if (lit == layout.points_mm.end()) continue;
      lp.push_back(lit->second);
      mp.push_back(x);
    }
    if (lp.size() < 3) continue;
    const FitResult f = RansacFitTarget(lp, mp, ransac_threshold_mm_, ransac_iterations_, rng);
    if (!f.ok || f.rms_mm > ransac_threshold_mm_) {
      per_target.push_back({{"target", layout.target_id}, {"status", "rejected_fit"}, {"rms_mm", f.rms_mm}});
      continue;
    }
    const double bstd = BootstrapStd(lp, mp, f.inliers, bootstrap_samples_, rng);
    // Reference length for reporting: largest extent of the inlier layout.
    double extent = 0.0;
    for (int a : f.inliers)
      for (int b : f.inliers) extent = std::max(extent, (lp[a] - lp[b]).norm());
    ScaleMeasurement m;
    m.source = layout.target_id;
    m.known_mm = extent;
    m.measured_model = extent / f.scale;
    m.scale = f.scale;
    m.residual_rms_mm = f.rms_mm;
    m.num_points = static_cast<int>(f.inliers.size());
    meas.push_back(m);
    single_std = std::max(single_std, bstd);
    per_target.push_back({{"target", layout.target_id},
                          {"status", "ok"},
                          {"scale", f.scale},
                          {"rms_mm", f.rms_mm},
                          {"bootstrap_std", bstd},
                          {"inliers", f.inliers.size()},
                          {"points", lp.size()}});
  }

  // 4. Scale bars (centre-to-centre distance between two ArUco markers).
  auto marker_centre = [&](int id) -> std::optional<Eigen::Vector3d> {
    const auto it = triangulated.find("aruco:" + std::to_string(id));
    if (it == triangulated.end() || it->second.size() != 4) return std::nullopt;  // need all corners (unbiased)
    Eigen::Vector3d c = Eigen::Vector3d::Zero();
    for (const auto& [pid, x] : it->second) c += x;
    return c / 4.0;
  };
  for (const auto& bar : bars_) {
    const auto a = marker_centre(bar.marker_a);
    const auto b = marker_centre(bar.marker_b);
    const std::string src = "bar:" + std::to_string(bar.marker_a) + "-" + std::to_string(bar.marker_b);
    if (!a || !b) {
      per_target.push_back({{"target", src}, {"status", "not_triangulated"}});
      continue;
    }
    const double d = (*a - *b).norm();
    if (d <= 0) continue;
    ScaleMeasurement m;
    m.source = src;
    m.known_mm = bar.distance_mm;
    m.measured_model = d;
    m.scale = bar.distance_mm / d;
    m.num_points = 8;
    meas.push_back(m);
    per_target.push_back({{"target", src}, {"status", "ok"}, {"scale", m.scale}});
  }

  ScaleEstimate est = AggregateScaleMeasurements(std::move(meas), "marker", agg_options_, single_std);
  est.details["targets"] = per_target;
  est.details["triangulated_points"] = n_tri_ok;
  est.details["untriangulated_points"] = n_tri_fail;
  est.details["detected_targets"] = grouped.size();
  if (!est.valid) {
    est.warnings.push_back(
        "no configured marker/board/bar could be triangulated: check dictionary, marker ids/sizes, that targets "
        "are visible in >= " +
        std::to_string(min_views_) + " registered images, and image sharpness");
  }
  return est;
}

}  // namespace fhr
