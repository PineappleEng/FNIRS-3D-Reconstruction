#include <cmath>
#include <random>

#include <gtest/gtest.h>

#include "fhr/core/error.hpp"
#include "fhr/geometry/alignment.hpp"
#include "test_utils.hpp"

using namespace fhr;
using fhr::test::LookAt;

namespace {

constexpr double kDeg = M_PI / 180.0;

/// Head capture in a Z-up "truth" frame: rings of upright cameras around a head
/// centred at `head`, optionally pitched (cameras looking down/up at the head).
std::vector<Rigid3> RingCapture(const Eigen::Vector3d& head, const std::vector<double>& ring_heights, int per_ring,
                                double radius, double arc_deg = 360.0) {
  std::vector<Rigid3> cams;
  for (double h : ring_heights) {
    for (int i = 0; i < per_ring; ++i) {
      const double a = arc_deg * kDeg * i / per_ring;
      const Eigen::Vector3d c = head + Eigen::Vector3d(radius * std::cos(a), radius * std::sin(a), h);
      cams.push_back(LookAt(c, head));
    }
  }
  return cams;
}

/// Express truth-frame poses in an arbitrary SfM frame: x_sfm = R x_true + t.
std::vector<Rigid3> ToSfmFrame(const std::vector<Rigid3>& cams, const Rigid3& sfm_from_true) {
  std::vector<Rigid3> out;
  for (const auto& c : cams) out.push_back(c * sfm_from_true.Inverse());
  return out;
}

Rigid3 RandomRigid(std::mt19937& rng) {
  std::normal_distribution<double> n(0.0, 1.0);
  const Eigen::Quaterniond q = Eigen::Quaterniond(n(rng), n(rng), n(rng), n(rng)).normalized();
  return {q, Eigen::Vector3d(n(rng), n(rng), n(rng)) * 300.0};
}

/// Angle between the recovered +Z (mapped back to the truth frame) and truth +Z.
double TiltErrorDeg(const CameraUpAlignment& a, const Rigid3& sfm_from_true) {
  const Eigen::Vector3d up_true = sfm_from_true.rotation.conjugate() * a.up_world;
  return std::acos(std::clamp(up_true.normalized().z(), -1.0, 1.0)) / kDeg;
}

}  // namespace

TEST(Alignment, RecoversVerticalAndHeadCentreFromTwoRings) {
  std::mt19937 rng(7);
  const Eigen::Vector3d head(10, -20, 1600);  // standing subject: head 1.6 m up
  const auto truth = RingCapture(head, {150.0, -100.0}, 24, 500.0);
  for (int trial = 0; trial < 5; ++trial) {
    const Rigid3 sfm_from_true = RandomRigid(rng);
    const CameraUpAlignment a = EstimateCameraUpAlignment(ToSfmFrame(truth, sfm_from_true));
    EXPECT_TRUE(a.valid);
    EXPECT_EQ(a.num_level_inliers, 48);
    EXPECT_TRUE(a.plane_checked);
    EXPECT_LT(a.plane_vs_level_deg, 1e-6);
    EXPECT_LT(TiltErrorDeg(a, sfm_from_true), 1e-6);
    // Origin = look-at point = head centre.
    EXPECT_LT((a.origin_world - sfm_from_true * head).norm(), 1e-6);
    // The full transform maps the head to (0,0,0) and truth +Z to +Z.
    EXPECT_LT((a.aligned_from_world * (sfm_from_true * head)).norm(), 1e-6);
    const Eigen::Vector3d z = a.aligned_from_world.rotation * (sfm_from_true.rotation * Eigen::Vector3d::UnitZ());
    EXPECT_NEAR(z.z(), 1.0, 1e-9);
  }
}

TEST(Alignment, ToleratesRotatedPhotosAndHandheldNoise) {
  std::mt19937 rng(11);
  std::normal_distribution<double> jitter(0.0, 3.0 * kDeg);   // ~3 deg handheld wobble
  std::normal_distribution<double> height(0.0, 30.0);         // +-3 cm ring height wobble
  const Eigen::Vector3d head(0, 0, 0);
  std::vector<Rigid3> truth;
  for (int i = 0; i < 40; ++i) {
    const double ang = 2 * M_PI * i / 40;
    const Eigen::Vector3d c(450 * std::cos(ang), 450 * std::sin(ang), 80 + height(rng));
    Rigid3 cam = LookAt(c, head);
    const Eigen::Quaterniond wobble = Eigen::AngleAxisd(jitter(rng), Eigen::Vector3d::UnitX()) *
                                      Eigen::AngleAxisd(jitter(rng), Eigen::Vector3d::UnitY()) *
                                      Eigen::AngleAxisd(jitter(rng), Eigen::Vector3d::UnitZ());
    cam.rotation = wobble * cam.rotation;
    cam.translation = wobble * cam.translation;  // keep the centre, rotate about it
    if (i % 10 == 3) {  // 4 photos taken in landscape (rolled 90 deg about the optical axis)
      const Eigen::Quaterniond roll(Eigen::AngleAxisd(M_PI / 2, Eigen::Vector3d::UnitZ()));
      cam.rotation = roll * cam.rotation;
      cam.translation = roll * cam.translation;
    }
    truth.push_back(cam);
  }
  const Rigid3 sfm_from_true = RandomRigid(rng);
  const CameraUpAlignment a = EstimateCameraUpAlignment(ToSfmFrame(truth, sfm_from_true));
  EXPECT_TRUE(a.valid);
  EXPECT_GE(a.num_level_inliers, 30);             // some 3-sigma wobbles exceed the 5 deg tolerance
  EXPECT_GE(a.num_rotated_photos, 3);             // the landscape shots are used, not rejected
  EXPECT_LT(TiltErrorDeg(a, sfm_from_true), 1.5);
}

TEST(Alignment, DomeCaptureWithoutRingPlane) {
  // Cameras spread over a dome (several heights, comparable to the radius):
  // no ring plane to cross-check, but level horizons still give the vertical
  // regardless of how steeply each camera looks down.
  const auto truth = RingCapture({0, 0, 0}, {-300.0, 0.0, 300.0, 450.0}, 12, 400.0);
  const Rigid3 sfm_from_true(Eigen::Quaterniond(Eigen::AngleAxisd(0.7, Eigen::Vector3d(1, 2, 3).normalized())),
                             Eigen::Vector3d(5, 6, 7));
  const CameraUpAlignment a = EstimateCameraUpAlignment(ToSfmFrame(truth, sfm_from_true));
  EXPECT_TRUE(a.valid);
  EXPECT_FALSE(a.plane_checked);
  EXPECT_LT(TiltErrorDeg(a, sfm_from_true), 1e-6);
}

TEST(Alignment, FlagsTiltedPartialArcAsUnreliable) {
  // A 90-degree arc where the photographer held the camera rolled by 30 deg:
  // plane normal and photo-up disagree -> estimate marked invalid (QA fails).
  std::vector<Rigid3> truth = RingCapture({0, 0, 0}, {0.0}, 12, 450.0, 90.0);
  const Eigen::Quaterniond roll(Eigen::AngleAxisd(30 * kDeg, Eigen::Vector3d::UnitZ()));
  for (auto& c : truth) {
    c.rotation = roll * c.rotation;
    c.translation = roll * c.translation;
  }
  const CameraUpAlignment a = EstimateCameraUpAlignment(truth);
  EXPECT_FALSE(a.valid);
  EXPECT_FALSE(a.warnings.empty());
}

TEST(Alignment, MostlySidewaysPhotosAndTopDownViews) {
  // Like the public Buddha set: a dome where most photos were taken with the
  // camera turned 90 deg (either way), plus steep top-down views. Only a
  // minority is upright; they decide the sign.
  std::mt19937 rng(3);
  std::normal_distribution<double> jitter(0.0, 1.5 * kDeg);
  std::vector<Rigid3> truth = RingCapture({0, 0, 0}, {-100.0, 150.0, 350.0, 520.0}, 15, 400.0);
  for (std::size_t i = 0; i < truth.size(); ++i) {
    const double roll = (i % 5 == 0) ? 0.0 : ((i % 2) ? M_PI / 2 : -M_PI / 2);  // 1 in 5 upright
    const Eigen::Quaterniond r = Eigen::AngleAxisd(roll + jitter(rng), Eigen::Vector3d::UnitZ()) *
                                 Eigen::AngleAxisd(jitter(rng), Eigen::Vector3d::UnitX());
    truth[i].rotation = r * truth[i].rotation;
    truth[i].translation = r * truth[i].translation;
  }
  const Rigid3 sfm_from_true = RandomRigid(rng);
  const CameraUpAlignment a = EstimateCameraUpAlignment(ToSfmFrame(truth, sfm_from_true));
  EXPECT_TRUE(a.valid) << (a.warnings.empty() ? "" : a.warnings.front());
  EXPECT_GE(a.num_rotated_photos, 40);
  EXPECT_LT(TiltErrorDeg(a, sfm_from_true), 1.0);
}

TEST(Alignment, RejectsTooFewCameras) {
  const auto truth = RingCapture({0, 0, 0}, {0.0}, 2, 450.0);
  EXPECT_THROW(EstimateCameraUpAlignment(truth), ValidationError);
}
