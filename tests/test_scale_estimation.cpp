// Synthetic-scene tests for metric scale recovery.
//
// The "true" scene is built in millimetres, then transformed by an arbitrary
// similarity (scale 1/37.2, rotation, translation) to emulate an up-to-scale
// SfM model. The estimators must recover 37.2 mm/unit, and applying it must
// restore metric distances.

#include <gtest/gtest.h>

#include "fhr/core/config.hpp"
#include "fhr/scale/manual_scale_estimator.hpp"
#include "fhr/scale/marker_scale_estimator.hpp"
#include "fhr/scale/rig_scale_estimator.hpp"
#include "fhr/scale/scale_common.hpp"

#include "test_utils.hpp"

using namespace fhr;
using namespace fhr::test;
using nlohmann::json;

namespace {

constexpr double kTrueScale = 37.2;  // mm per SfM unit

Sim3 ArbitrarySfmFrame() {
  // sfm_from_mm: shrink by 37.2, rotate, translate.
  const Eigen::Quaterniond q = Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.3, -1.0, 0.4).normalized()) *
                               Eigen::Quaterniond(Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitX()));
  return Sim3(1.0 / kTrueScale, q, Eigen::Vector3d(1.3, -0.4, 2.2));
}

PlacedTarget PlaceOnSphere(const TargetLayout& layout, double azimuth, double elevation, double radius) {
  const Eigen::Vector3d n(std::cos(elevation) * std::cos(azimuth), std::cos(elevation) * std::sin(azimuth),
                          std::sin(elevation));
  PlacedTarget t;
  t.layout = layout;
  t.rotation = Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d::UnitZ(), n);
  Eigen::Vector3d centre = Eigen::Vector3d::Zero();
  for (const auto& [pid, p] : layout.points_mm) centre += p;
  centre /= static_cast<double>(layout.points_mm.size());
  t.translation = radius * n - t.rotation * centre;
  return t;
}

json ScaleSection() {
  json s = Config::DefaultConfig().at("scale");
  s["method"] = "marker";
  s["marker"]["aruco_markers"] = json::array({{{"ids", {0, 1, 2, 3, 4, 5}}, {"size_mm", 30.0}}});
  s["marker"]["charuco_boards"] =
      json::array({{{"squares_x", 7}, {"squares_y", 5}, {"square_mm", 20.0}, {"marker_mm", 15.0}}});
  s["marker"]["scale_bars"] = json::array({{{"marker_a", 0}, {"marker_b", 3}, {"distance_mm", 0.0}}});
  return s;
}

struct SyntheticSetup {
  SparseModel world;  // mm
  SparseModel sfm;    // arbitrary similarity frame
  std::vector<PlacedTarget> targets;
  std::vector<TargetObservation> obs;
};

SyntheticSetup MakeSetup(double noise_px, double marker0_true_size = 30.0) {
  SyntheticSetup s;
  s.world = MakeRingScene(36);
  AddSpherePoints(s.world, 400);
  for (int i = 0; i < 6; ++i) {
    s.targets.push_back(
        PlaceOnSphere(MakeArucoLayout(i, i == 0 ? marker0_true_size : 30.0), i * M_PI / 3.0, 0.15, 100.0));
  }
  CharucoBoardSpec board{7, 5, 20.0, 15.0, "", false};
  s.targets.push_back(PlaceOnSphere(MakeCharucoLayout(0, board), 0.4, -0.5, 140.0));
  s.obs = SimulateDetections(s.world, s.targets, noise_px);
  s.sfm = s.world;
  s.sfm.Transform(ArbitrarySfmFrame());
  return s;
}

double DistanceMm(const PlacedTarget& a, const PlacedTarget& b) {
  Eigen::Vector3d ca = Eigen::Vector3d::Zero(), cb = Eigen::Vector3d::Zero();
  for (int k = 0; k < 4; ++k) {
    ca += a.World(k);
    cb += b.World(k);
  }
  return (ca - cb).norm() / 4.0;
}

}  // namespace

TEST(MarkerScale, RecoversScaleFromSyntheticScene) {
  SyntheticSetup s = MakeSetup(/*noise_px=*/0.3);
  json section = ScaleSection();
  section["marker"]["scale_bars"][0]["distance_mm"] = DistanceMm(s.targets[0], s.targets[3]);
  MarkerScaleEstimator est(section, nullptr);
  const ScaleEstimate e = est.EstimateFromObservations(s.sfm, s.obs);

  ASSERT_TRUE(e.valid) << e.ToJson().dump(2);
  EXPECT_GE(e.num_inliers, 5u);
  EXPECT_NEAR(e.scale, kTrueScale, kTrueScale * 2e-3) << e.ToJson().dump(2);
  EXPECT_GT(e.std_dev, 0.0);
  EXPECT_LT(e.relative_uncertainty, 2e-3);

  // Applying the scale restores metric camera baselines (up to rigid motion).
  SparseModel metric = s.sfm;
  metric.Transform(Sim3::PureScale(e.scale));
  const auto& a = metric.images.at(1);
  const auto& b = metric.images.at(19);
  const double d_metric = (CameraCenter(a.cam_from_world) - CameraCenter(b.cam_from_world)).norm();
  const double d_true =
      (CameraCenter(s.world.images.at(1).cam_from_world) - CameraCenter(s.world.images.at(19).cam_from_world)).norm();
  EXPECT_NEAR(d_metric, d_true, d_true * 2e-3);
  // Reprojection errors are invariant under the similarity.
  EXPECT_NEAR(metric.ComputeMeanReprojectionError(), s.sfm.ComputeMeanReprojectionError(), 1e-6);
}

TEST(MarkerScale, NoiseFreeIsExact) {
  SyntheticSetup s = MakeSetup(/*noise_px=*/0.0);
  json section = ScaleSection();
  section["marker"]["scale_bars"] = json::array();
  MarkerScaleEstimator est(section, nullptr);
  const ScaleEstimate e = est.EstimateFromObservations(s.sfm, s.obs);
  ASSERT_TRUE(e.valid);
  EXPECT_NEAR(e.scale, kTrueScale, kTrueScale * 1e-6);
}

TEST(MarkerScale, RejectsMarkerWithWrongConfiguredSize) {
  // Marker 0 is physically 36 mm but configured as 30 mm -> 20% outlier.
  SyntheticSetup s = MakeSetup(/*noise_px=*/0.2, /*marker0_true_size=*/36.0);
  json section = ScaleSection();
  section["marker"]["scale_bars"] = json::array();
  MarkerScaleEstimator est(section, nullptr);
  const ScaleEstimate e = est.EstimateFromObservations(s.sfm, s.obs);
  ASSERT_TRUE(e.valid);
  EXPECT_NEAR(e.scale, kTrueScale, kTrueScale * 3e-3);
  bool found = false;
  for (const auto& m : e.measurements) {
    if (m.source == "aruco:0") {
      found = true;
      EXPECT_FALSE(m.inlier);
    }
  }
  EXPECT_TRUE(found);
  bool warned = false;
  for (const auto& w : e.warnings) warned = warned || w.find("aruco:0") != std::string::npos;
  EXPECT_TRUE(warned);
}

TEST(MarkerScale, WarnsWhenUncertaintyExceedsThreshold) {
  SyntheticSetup s = MakeSetup(/*noise_px=*/0.5);
  json section = ScaleSection();
  section["marker"]["scale_bars"] = json::array();
  section["max_relative_uncertainty"] = 1e-9;
  MarkerScaleEstimator est(section, nullptr);
  const ScaleEstimate e = est.EstimateFromObservations(s.sfm, s.obs);
  ASSERT_TRUE(e.valid);
  bool warned = false;
  for (const auto& w : e.warnings) warned = warned || w.find("exceeds threshold") != std::string::npos;
  EXPECT_TRUE(warned);
}

TEST(MarkerScale, InvalidWhenNothingDetected) {
  SyntheticSetup s = MakeSetup(0.0);
  json section = ScaleSection();
  section["marker"]["scale_bars"] = json::array();
  MarkerScaleEstimator est(section, nullptr);
  const ScaleEstimate e = est.EstimateFromObservations(s.sfm, {});
  EXPECT_FALSE(e.valid);
  EXPECT_FALSE(e.warnings.empty());
}

TEST(RigScale, RecoversScaleFromKnownBaselines) {
  // 3-camera rig, 12 shots; rig cameras 150 mm apart vertically.
  SparseModel world;
  world.cameras[1] = MakeCamera(1);
  std::uint32_t id = 1;
  for (int shot = 0; shot < 12; ++shot) {
    const double a = 2.0 * M_PI * shot / 12;
    for (int cam = 0; cam < 3; ++cam) {
      Image img;
      img.id = id++;
      img.camera_id = 1;
      img.name = "cam" + std::to_string(cam) + "_" + std::to_string(1000 + shot) + ".jpg";
      const Eigen::Vector3d c(450 * std::cos(a), 450 * std::sin(a), -150.0 + 150.0 * cam);
      img.cam_from_world = LookAt(c, Eigen::Vector3d::Zero());
      world.images[img.id] = img;
    }
  }
  SparseModel sfm = world;
  sfm.Transform(ArbitrarySfmFrame());

  json section = Config::DefaultConfig().at("scale");
  section["rig"]["image_regex"] = "^(cam[0-9])_([0-9]+)\\.jpg$";
  section["rig"]["camera_centers_mm"] = {{"cam0", {0, 0, 0}}, {"cam1", {0, 150, 0}}, {"cam2", {0, 300, 0}}};
  RigScaleEstimator est(section);
  EXPECT_EQ(est.baselines().size(), 3u);
  const ScaleEstimate e = est.Estimate(sfm, {});
  ASSERT_TRUE(e.valid);
  EXPECT_EQ(e.num_measurements, 36u);
  EXPECT_NEAR(e.scale, kTrueScale, 1e-6 * kTrueScale);
}

TEST(ManualScale, TwoKnownPoints) {
  SparseModel world = MakeRingScene(24);
  AddSpherePoints(world, 50);
  SparseModel sfm = world;
  sfm.Transform(ArbitrarySfmFrame());
  const auto& p1 = world.points3d.begin()->second;
  const auto& p2 = std::next(world.points3d.begin(), 10)->second;
  const double d = (p1.xyz - p2.xyz).norm();

  json section = Config::DefaultConfig().at("scale");
  // Point A from its stored id; point B by "clicking" it in two images (OpenCV convention).
  json obs = json::array();
  for (int k = 0; k < 2; ++k) {
    const auto& te = p2.track[static_cast<std::size_t>(k)];
    const auto& img = world.images.at(te.image_id);
    const Eigen::Vector2d px =
        img.points2d[te.point2d_idx].xy - Eigen::Vector2d(0.5, 0.5);  // not auto: Eigen expression
    obs.push_back({{"image", img.name}, {"x", px.x()}, {"y", px.y()}, {"pixel_convention", "opencv"}});
  }
  section["manual"]["distances"] = json::array({{{"label", "test"},
                                                 {"distance_mm", d},
                                                 {"point_a", {{"point3d_id", p1.id}}},
                                                 {"point_b", {{"observations", obs}}}}});
  ManualScaleEstimator est(section);
  const ScaleEstimate e = est.Estimate(sfm, {});
  ASSERT_TRUE(e.valid) << e.ToJson().dump(2);
  EXPECT_NEAR(e.scale, kTrueScale, 1e-4 * kTrueScale);
  EXPECT_EQ(e.num_inliers, 1u);  // single measurement -> warning
  EXPECT_FALSE(e.warnings.empty());
}

TEST(ScaleAggregation, MedianMadRejectsOutlier) {
  std::vector<ScaleMeasurement> m;
  for (double s : {10.0, 10.01, 9.99, 10.02, 9.98, 14.0}) {
    ScaleMeasurement x;
    x.source = "s" + std::to_string(s);
    x.scale = s;
    m.push_back(x);
  }
  ScaleAggregationOptions o;
  const ScaleEstimate e = AggregateScaleMeasurements(m, "test", o);
  EXPECT_EQ(e.num_inliers, 5u);
  EXPECT_NEAR(e.scale, 10.0, 1e-9);
  EXPECT_NEAR(e.std_dev, std::sqrt((0.0001 * 2 + 0.0004 * 2) / 4.0), 1e-9);
}

TEST(CharucoLayout, CornerIdsRowMajor) {
  const auto l = MakeCharucoLayout(0, {5, 4, 10.0, 7.0, "", false});
  ASSERT_EQ(l.points_mm.size(), 12u);
  EXPECT_TRUE(l.points_mm.at(0).isApprox(Eigen::Vector3d(10, 10, 0)));
  EXPECT_TRUE(l.points_mm.at(3).isApprox(Eigen::Vector3d(40, 10, 0)));
  EXPECT_TRUE(l.points_mm.at(4).isApprox(Eigen::Vector3d(10, 20, 0)));
}
