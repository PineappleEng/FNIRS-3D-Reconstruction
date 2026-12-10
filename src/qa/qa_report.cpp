#include "fhr/qa/qa_report.hpp"

#include <iomanip>
#include <sstream>

#include "fhr/core/checkpoint.hpp"
#include "fhr/core/config.hpp"

namespace fhr {

using nlohmann::json;

namespace {
std::string Fmt(double v, int prec = 4) {
  std::ostringstream os;
  os << std::setprecision(prec) << v;
  return os.str();
}
}  // namespace

json QaReport::ToJson() const {
  json j;
  j["format"] = "fhr.qa_report";
  j["version"] = 1;
  j["generated_utc"] = UtcNowIso8601();
  j["passed"] = passed;
  j["checks"] = json::array();
  for (const auto& c : checks) j["checks"].push_back({{"name", c.name}, {"passed", c.passed}, {"detail", c.detail}});
  j["metrics"] = metrics;
  return j;
}

std::string QaReport::ToText() const {
  std::ostringstream os;
  os << "QA REPORT  scan_id=" << metrics.value("scan_id", "") << "\n";
  os << "Overall: " << (passed ? "PASS" : "FAIL") << "\n\n";
  for (const auto& c : checks) {
    os << (c.passed ? "  [PASS] " : "  [FAIL] ") << std::left << std::setw(28) << c.name << " " << c.detail << "\n";
  }
  if (metrics.contains("scale_warnings") && !metrics["scale_warnings"].empty()) {
    os << "\nScale warnings:\n";
    for (const auto& w : metrics["scale_warnings"]) os << "  - " << w.get<std::string>() << "\n";
  }
  return os.str();
}

QaReport BuildQaReport(const QaInputs& in, const Config& cfg) {
  QaReport r;
  json& m = r.metrics;
  m["scan_id"] = in.scan_id;
  m["num_input_images"] = in.num_input_images;

  auto add = [&](const std::string& name, bool ok, const std::string& detail) {
    r.checks.push_back({name, ok, detail});
  };
  auto missing = [&](const std::string& name) { add(name, false, "metric unavailable (stage not run or failed)"); };

  // Registration
  if (in.num_registered_images && in.num_input_images > 0) {
    const double frac = static_cast<double>(*in.num_registered_images) / static_cast<double>(in.num_input_images);
    m["num_registered_images"] = *in.num_registered_images;
    m["registered_fraction"] = frac;
    const double thr = cfg.Get<double>("qa.min_registered_fraction");
    add("registered_fraction", frac >= thr,
        std::to_string(*in.num_registered_images) + "/" + std::to_string(in.num_input_images) + " (>= " + Fmt(thr) +
            ")");
  } else {
    missing("registered_fraction");
  }

  if (in.mean_reprojection_error_px) {
    m["mean_reprojection_error_px"] = *in.mean_reprojection_error_px;
    const double thr = cfg.Get<double>("qa.max_mean_reprojection_error_px");
    add("mean_reprojection_error", *in.mean_reprojection_error_px <= thr,
        Fmt(*in.mean_reprojection_error_px) + " px (<= " + Fmt(thr) + ")");
  } else {
    missing("mean_reprojection_error");
  }

  if (in.num_sparse_points) {
    m["num_sparse_points"] = *in.num_sparse_points;
    if (in.mean_track_length) m["mean_track_length"] = *in.mean_track_length;
    const auto thr = cfg.Get<std::size_t>("qa.min_sparse_points");
    add("sparse_points", *in.num_sparse_points >= thr,
        std::to_string(*in.num_sparse_points) + " (>= " + std::to_string(thr) + ")");
  } else {
    missing("sparse_points");
  }

  if (in.num_dense_points) {
    m["num_dense_points"] = *in.num_dense_points;
    const auto thr = cfg.Get<std::size_t>("qa.min_dense_points");
    add("dense_points", *in.num_dense_points >= thr,
        std::to_string(*in.num_dense_points) + " (>= " + std::to_string(thr) + ")");
  } else {
    missing("dense_points");
  }

  if (in.mesh_stats) {
    m["mesh"] = in.mesh_stats->ToJson();
    const auto thr = cfg.Get<std::size_t>("qa.min_mesh_faces");
    add("mesh_faces", in.mesh_stats->num_faces >= thr,
        std::to_string(in.mesh_stats->num_faces) + " (>= " + std::to_string(thr) + ")");
    if (cfg.Get<bool>("qa.require_watertight")) {
      add("mesh_watertight", in.mesh_stats->IsWatertight(),
          std::to_string(in.mesh_stats->num_boundary_edges) + " boundary / " +
              std::to_string(in.mesh_stats->num_nonmanifold_edges) + " non-manifold edges");
    }
  } else {
    missing("mesh_faces");
  }

  // Scale
  if (!in.scale_report.is_null()) {
    const bool valid = in.scale_report.value("valid", false);
    const double rel = in.scale_report.value("relative_uncertainty", 0.0);
    const double thr = cfg.Get<double>("scale.max_relative_uncertainty");
    m["scale"] = {{"method", in.scale_report.value("method", "")},
                  {"valid", valid},
                  {"scale_mm_per_model_unit", in.scale_report.value("scale_mm_per_model_unit", 1.0)},
                  {"std_dev", in.scale_report.value("std_dev", 0.0)},
                  {"std_error", in.scale_report.value("std_error", 0.0)},
                  {"relative_uncertainty", rel},
                  {"num_inliers", in.scale_report.value("num_inliers", 0)},
                  {"error_at_200mm_mm", 200.0 * rel}};
    m["scale_warnings"] = in.scale_report.value("warnings", json::array());
    if (cfg.Get<bool>("qa.require_metric_scale")) {
      add("metric_scale", valid, valid ? "metric (mm)" : "NOT metric");
    }
    if (valid) {
      add("scale_uncertainty", rel <= thr, Fmt(rel) + " relative (<= " + Fmt(thr) + ")");
    }
  } else {
    missing("metric_scale");
  }

  // World-frame alignment (reported inside scale_report.json)
  if (const json al = in.scale_report.is_object() ? in.scale_report.value("alignment", json()) : json();
      al.is_object() && al.value("method", "none") != "none") {
    m["alignment"] = al;
    const bool ok = al.value("valid", false);
    add("vertical_alignment", ok,
        (ok ? std::string("Z-up, ") : std::string("UNRELIABLE, ")) +
            std::to_string(al.value("num_level_inliers", 0)) + "/" + std::to_string(al.value("num_cameras", 0)) +
            " photos level, median horizon tilt " + Fmt(al.value("median_horizon_tilt_deg", 0.0)) + " deg");
  }

  if (!in.export_summary.is_null()) {
    m["export"] = in.export_summary;
    const auto& img = in.export_summary.value("undistorted_images", json::object());
    if (img.value("strip_enabled", false)) {
      add("image_metadata_stripped", img.value("metadata_strip_unsupported", 0) == 0,
          std::to_string(img.value("metadata_strip_unsupported", 0)) + " image(s) with unstrippable format");
    }
  }

  r.passed = !r.checks.empty();
  for (const auto& c : r.checks) r.passed = r.passed && c.passed;
  return r;
}

}  // namespace fhr
