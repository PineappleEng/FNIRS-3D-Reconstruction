#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <nlohmann/json.hpp>

#include "fhr/interfaces/marker_detector.hpp"
#include "fhr/interfaces/scale_estimator.hpp"
#include "fhr/scale/scale_common.hpp"

namespace fhr {

/// Known 3D layout (mm) of the points of one rigid physical target.
struct TargetLayout {
  std::string target_id;                     // "aruco:<id>" | "charuco:<board_idx>"
  std::map<int, Eigen::Vector3d> points_mm;  // point_id -> position in target frame
};

struct ScaleBar {
  int marker_a = 0;  // ArUco ids at the bar ends; distance is centre-to-centre
  int marker_b = 0;
  double distance_mm = 0.0;
};

struct CharucoBoardSpec {
  int squares_x = 0;
  int squares_y = 0;
  double square_mm = 0.0;
  double marker_mm = 0.0;
  std::string dictionary;  // empty = scale.marker.dictionary
  bool legacy_pattern = false;
};

/// ArUco corner layout: TL, TR, BR, BL (OpenCV order), z = 0.
TargetLayout MakeArucoLayout(int marker_id, double size_mm);
/// ChArUco inner-corner layout: id = row * (squares_x - 1) + col at
/// ((col + 1) * square, (row + 1) * square, 0).
/// TODO(verify): matches cv::aruco::CharucoBoard::getChessboardCorners() in
/// OpenCV 4.7+/5.x; the OpenCV detector asserts this at construction.
TargetLayout MakeCharucoLayout(int board_index, const CharucoBoardSpec& spec);

/// Marker-based metric scale:
///  1. detect target points in every registered image (IMarkerDetector),
///  2. triangulate each target point from >= min_views registered views,
///  3. per rigid target (ArUco marker / ChArUco board): RANSAC + Umeyama
///     Sim(3) fit of the known layout to the triangulated points -> one scale
///     sample per target (plus a bootstrap std over its points),
///  4. per scale bar: known centre distance / triangulated centre distance,
///  5. robust aggregation over targets (median/MAD + inlier mean).
class MarkerScaleEstimator final : public IScaleEstimator {
 public:
  MarkerScaleEstimator(const nlohmann::json& scale_section, std::shared_ptr<IMarkerDetector> detector);

  [[nodiscard]] std::string Name() const override { return "marker"; }
  ScaleEstimate Estimate(const SparseModel& model, const ScaleContext& ctx) override;

  /// Core algorithm on given observations (no image I/O). Public for tests.
  ScaleEstimate EstimateFromObservations(const SparseModel& model,
                                         const std::vector<TargetObservation>& observations) const;

  [[nodiscard]] const std::vector<TargetLayout>& layouts() const { return layouts_; }

 private:
  std::shared_ptr<IMarkerDetector> detector_;
  std::vector<TargetLayout> layouts_;
  std::vector<ScaleBar> bars_;
  TriangulationOptions tri_options_;
  int min_views_ = 3;
  double ransac_threshold_mm_ = 1.0;
  int ransac_iterations_ = 500;
  int bootstrap_samples_ = 200;
  ScaleAggregationOptions agg_options_;
};

}  // namespace fhr
