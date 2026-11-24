#include <gtest/gtest.h>

#include "fhr/export/pose_io.hpp"

#include "test_utils.hpp"

using namespace fhr;
using namespace fhr::test;

TEST(PoseExport, JsonRoundTripAndProjection) {
  SparseModel m = MakeRingScene(8, CameraModelId::kOpenCV);
  PoseExportMetadata meta{"distorted", "images", 37.2, true, 0.001};
  const nlohmann::json j = BuildPoseJson(m, meta);
  EXPECT_EQ(j["units"], "millimetre");
  EXPECT_TRUE(j.contains("conventions"));
  const auto& e0 = j["images"][0];
  EXPECT_EQ(e0["camera"]["model"], "OPENCV");
  EXPECT_DOUBLE_EQ(e0["camera"]["intrinsics"]["cx_opencv"].get<double>(),
                   e0["camera"]["intrinsics"]["cx"].get<double>() - 0.5);
  EXPECT_TRUE(e0["camera"]["distortion"].contains("k1"));

  // camera_to_world * world_to_camera == I; camera_center == c2w translation.
  Eigen::Matrix4d w2c, c2w;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) {
      w2c(r, c) = e0["world_to_camera"][r][c];
      c2w(r, c) = e0["camera_to_world"][r][c];
    }
  EXPECT_TRUE((c2w * w2c).isApprox(Eigen::Matrix4d::Identity(), 1e-12));
  EXPECT_NEAR(c2w(0, 3), e0["camera_center"][0].get<double>(), 1e-9);

  const PoseSet ps = ParsePoseJson(j);
  ASSERT_EQ(ps.images.size(), 8u);
  const Eigen::Vector3d x(5, -10, 30);
  for (const auto& [id, img] : m.images) {
    const auto direct = m.cameras.at(1).ImgFromCam(img.cam_from_world * x);
    const auto via_json = ps.Project(img.name, x);
    ASSERT_TRUE(direct && via_json);
    EXPECT_NEAR((*direct - *via_json).norm(), 0.0, 1e-6);
  }
  EXPECT_FALSE(ps.Project("nope.jpg", x).has_value());
}
