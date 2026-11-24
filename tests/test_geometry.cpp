#include <gtest/gtest.h>

#include "fhr/core/error.hpp"
#include "fhr/geometry/robust_stats.hpp"
#include "fhr/geometry/transforms.hpp"
#include "fhr/geometry/triangulation.hpp"

#include "test_utils.hpp"

using namespace fhr;
using namespace fhr::test;

TEST(Transforms, RigidInverseAndCompose) {
  const Rigid3 t(Eigen::Quaterniond(Eigen::AngleAxisd(0.4, Eigen::Vector3d(1, 2, 3).normalized())),
                 Eigen::Vector3d(1, -2, 3));
  const Rigid3 id = t * t.Inverse();
  EXPECT_TRUE(id.ToMatrix4().isApprox(Eigen::Matrix4d::Identity(), 1e-12));
  EXPECT_TRUE((t.ToMatrix4() * t.Inverse().ToMatrix4()).isApprox(Eigen::Matrix4d::Identity(), 1e-12));
  EXPECT_TRUE(Rigid3::FromMatrix4(t.ToMatrix4()).ToMatrix4().isApprox(t.ToMatrix4(), 1e-12));
}

TEST(Transforms, Sim3Inverse) {
  const Sim3 s(2.5, Eigen::Quaterniond(Eigen::AngleAxisd(1.1, Eigen::Vector3d::UnitY())), Eigen::Vector3d(4, 5, 6));
  const Eigen::Vector3d x(0.3, -7, 2);
  EXPECT_TRUE((s.Inverse() * (s * x)).isApprox(x, 1e-12));
  EXPECT_TRUE((s.ToMatrix4() * s.Inverse().ToMatrix4()).isApprox(Eigen::Matrix4d::Identity(), 1e-12));
}

TEST(Transforms, TransformPosePreservesProjection) {
  const Camera cam = MakeCamera(1);
  const Rigid3 pose = LookAt(Eigen::Vector3d(400, 100, 50), Eigen::Vector3d::Zero());
  const Sim3 s(0.03, Eigen::Quaterniond(Eigen::AngleAxisd(0.3, Eigen::Vector3d(1, 1, 0).normalized())),
               Eigen::Vector3d(1, 2, 3));
  const Rigid3 pose2 = TransformPose(pose, s);
  const Eigen::Vector3d x(10, -20, 30);
  const auto p1 = cam.ImgFromCam(pose * x);
  const auto p2 = cam.ImgFromCam(pose2 * (s * x));
  ASSERT_TRUE(p1 && p2);
  EXPECT_NEAR((*p1 - *p2).norm(), 0.0, 1e-8);
  // Camera centre transforms as a point.
  EXPECT_TRUE(CameraCenter(pose2).isApprox(s * CameraCenter(pose), 1e-9));
}

TEST(Transforms, UmeyamaRecoversSimilarity) {
  const Sim3 truth(3.7, Eigen::Quaterniond(Eigen::AngleAxisd(-0.8, Eigen::Vector3d(0.2, 1, 0.1).normalized())),
                   Eigen::Vector3d(-1, 0.5, 9));
  Eigen::Matrix3Xd src(3, 10), dst(3, 10);
  for (int i = 0; i < 10; ++i) {
    src.col(i) = Eigen::Vector3d(i, (i * 7) % 5, (i * 3) % 4);
    dst.col(i) = truth * Eigen::Vector3d(src.col(i));
  }
  Sim3 est;
  ASSERT_TRUE(EstimateSim3Umeyama(src, dst, &est));
  EXPECT_NEAR(est.scale, truth.scale, 1e-10);
  EXPECT_TRUE(est.ToMatrix4().isApprox(truth.ToMatrix4(), 1e-9));
  // Collinear points are degenerate.
  Eigen::Matrix3Xd line(3, 4);
  line << 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3;
  EXPECT_FALSE(EstimateSim3Umeyama(line, line, &est));
}

class CameraModelTest : public ::testing::TestWithParam<CameraModelId> {};

TEST_P(CameraModelTest, DistortUndistortRoundTrip) {
  const Camera cam = MakeCamera(1, GetParam());
  for (double u = -0.5; u <= 0.5; u += 0.1) {
    for (double v = -0.4; v <= 0.4; v += 0.1) {
      const Eigen::Vector3d xc(u, v, 1.0);
      const auto px = cam.ImgFromCam(xc);
      ASSERT_TRUE(px.has_value());
      const auto n = cam.CamFromImg(*px);
      ASSERT_TRUE(n.has_value());
      EXPECT_NEAR(n->x(), u, 1e-9);
      EXPECT_NEAR(n->y(), v, 1e-9);
    }
  }
  EXPECT_FALSE(cam.ImgFromCam(Eigen::Vector3d(0, 0, -1)).has_value());
}

INSTANTIATE_TEST_SUITE_P(Models, CameraModelTest,
                         ::testing::Values(CameraModelId::kSimplePinhole, CameraModelId::kPinhole,
                                           CameraModelId::kSimpleRadial, CameraModelId::kOpenCV));

TEST(CameraModel, ValidationAndNames) {
  Camera c = MakeCamera(1, CameraModelId::kOpenCV);
  EXPECT_NO_THROW(c.Validate());
  EXPECT_EQ(CameraModelFromName("OPENCV"), CameraModelId::kOpenCV);
  EXPECT_THROW(CameraModelFromName("OPENCV_FISHEYE"), ValidationError);
  c.params.pop_back();
  EXPECT_THROW(c.Validate(), ValidationError);
  const Camera full{
      1, CameraModelId::kFullOpenCV, 100, 100, {100, 100, 50, 50, 0.1, 0.01, 0.001, 0.001, 0.0, 0.0, 0.0, 0.0}};
  EXPECT_EQ(full.DistortionParams().size(), 8u);
}

TEST(Triangulation, ExactAndNoisy) {
  SparseModel m = MakeRingScene(12);
  const Eigen::Vector3d x(12, -30, 45);
  std::vector<RayObservation> obs;
  for (const auto& [id, img] : m.images) {
    const auto px = m.cameras.at(1).ImgFromCam(img.cam_from_world * x);
    if (px) obs.push_back({&m.cameras.at(1), img.cam_from_world, *px});
  }
  ASSERT_GE(obs.size(), 6u);
  auto tp = TriangulateMultiView(obs);
  ASSERT_TRUE(tp.has_value());
  EXPECT_LT((tp->xyz - x).norm(), 1e-6);
  EXPECT_LT(tp->max_reprojection_error_px, 1e-6);

  std::mt19937 rng(3);
  std::normal_distribution<double> nd(0, 0.5);
  for (auto& o : obs) o.pixel += Eigen::Vector2d(nd(rng), nd(rng));
  tp = TriangulateMultiView(obs);
  ASSERT_TRUE(tp.has_value());
  EXPECT_LT((tp->xyz - x).norm(), 0.1);  // < 0.1 mm at 450 mm with 0.5 px noise

  // Two nearly identical views -> triangulation angle too small.
  std::vector<RayObservation> narrow = {obs[0], obs[0]};
  narrow[1].pixel += Eigen::Vector2d(0.1, 0);
  EXPECT_FALSE(TriangulateMultiView(narrow).has_value());
}

TEST(RobustStats, MedianAndMad) {
  EXPECT_DOUBLE_EQ(Median({3, 1, 2}), 2.0);
  EXPECT_DOUBLE_EQ(Median({4, 1, 3, 2}), 2.5);
  EXPECT_DOUBLE_EQ(MedianAbsoluteDeviation({1, 2, 3, 4, 100}), 1.0);
  EXPECT_THROW(Median({}), NumericalError);
  const auto r = RobustMean({1.0, 1.0, 1.0});
  EXPECT_EQ(r.n_inliers, 3u);
  EXPECT_DOUBLE_EQ(r.std_dev, 0.0);
}
