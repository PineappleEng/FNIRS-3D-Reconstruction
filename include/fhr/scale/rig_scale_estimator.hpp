#pragma once

#include <map>
#include <regex>
#include <string>
#include <tuple>
#include <vector>

#include <nlohmann/json.hpp>

#include "fhr/interfaces/scale_estimator.hpp"
#include "fhr/scale/scale_common.hpp"

namespace fhr {

struct KnownBaseline {
  std::string camera_a;
  std::string camera_b;
  double distance_mm = 0.0;
};

/// Calibrated multi-camera rig: image names encode (camera label, frame/shot
/// label) via `scale.rig.image_regex` (capture group 1 = camera, 2 = frame),
/// e.g. "cam3_0012.jpg" -> ("cam3", "0012"). For each frame in which both
/// cameras of a known baseline are registered, the camera-centre distance in
/// the model gives one scale sample. Baselines come from `scale.rig.baselines`
/// and/or all pairs of `scale.rig.camera_centers_mm` (camera centres in a rig
/// frame, e.g. from a prior metric rig calibration).
///
/// NOTE: with `privacy.anonymize_filenames=true` images are renamed; the regex
/// is matched against the ORIGINAL names recorded in the private name map, so
/// the pipeline passes that mapping in via SetNameMap().
class RigScaleEstimator final : public IScaleEstimator {
 public:
  explicit RigScaleEstimator(const nlohmann::json& scale_section);

  [[nodiscard]] std::string Name() const override { return "rig"; }
  ScaleEstimate Estimate(const SparseModel& model, const ScaleContext& ctx) override;

  /// workspace image name -> original name (used for regex matching only;
  /// original names are never logged).
  void SetNameMap(std::map<std::string, std::string> workspace_to_original) {
    name_map_ = std::move(workspace_to_original);
  }

  [[nodiscard]] const std::vector<KnownBaseline>& baselines() const { return baselines_; }

 private:
  std::regex regex_;
  std::vector<KnownBaseline> baselines_;
  ScaleAggregationOptions agg_options_;
  std::map<std::string, std::string> name_map_;
};

}  // namespace fhr
