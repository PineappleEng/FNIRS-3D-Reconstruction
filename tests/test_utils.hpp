#pragma once

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "fhr/core/sparse_model.hpp"
#include "fhr/interfaces/marker_detector.hpp"
#include "fhr/scale/marker_scale_estimator.hpp"

#include <unistd.h>

namespace fhr::test {

inline std::filesystem::path TempDir(const std::string& name) {
  const auto p = std::filesystem::temp_directory_path() / ("fhr_test_" + name + "_" + std::to_string(::getpid()));
  std::filesystem::remove_all(p);
  std::filesystem::create_directories(p);
  return p;
}

/// cam_from_world for a camera at `center` looking at `target` (OpenCV axes:
/// +Z forward, +Y down).
inline Rigid3 LookAt(const Eigen::Vector3d& center, const Eigen::Vector3d& target,
                     const Eigen::Vector3d& world_up = Eigen::Vector3d::UnitZ()) {
  const Eigen::Vector3d z = (target - center).normalized();
  const Eigen::Vector3d x = z.cross(world_up).normalized();  // right
  const Eigen::Vector3d y = z.cross(x);                      // down
  Eigen::Matrix3d r;                                         // rows = camera axes in world coords
  r.row(0) = x;
  r.row(1) = y;
  r.row(2) = z;
  return Rigid3(Eigen::Quaterniond(r), -(r * center));
}

inline Camera MakeCamera(std::uint32_t id, CameraModelId model = CameraModelId::kOpenCV) {
  Camera c;
  c.id = id;
  c.model = model;
  c.width = 4000;
  c.height = 3000;
  switch (model) {
    case CameraModelId::kPinhole:
      c.params = {3200, 3210, 2000.5, 1499.5};
      break;
    case CameraModelId::kSimpleRadial:
      c.params = {3200, 2000.5, 1499.5, -0.05};
      break;
    case CameraModelId::kOpenCV:
      c.params = {3200, 3210, 2000.5, 1499.5, -0.08, 0.02, 0.0005, -0.0003};
      break;
    default:
      c.params = {3200, 2000.5, 1499.5};
      c.model = CameraModelId::kSimplePinhole;
      break;
  }
  return c;
}

/// A head-capture-like scene in millimetres: `n` cameras on two rings
/// (radius ~450 mm) around the origin, all looking at the head centre.
inline SparseModel MakeRingScene(int n, CameraModelId model = CameraModelId::kOpenCV,
                                 const std::string& name_prefix = "img_") {
  SparseModel m;
  m.cameras[1] = MakeCamera(1, model);
  for (int i = 0; i < n; ++i) {
    const double a = 2.0 * M_PI * i / n;
    const double z = (i % 2 == 0) ? 120.0 : -60.0;
    const Eigen::Vector3d c(450.0 * std::cos(a), 450.0 * std::sin(a), z);
    Image img;
    img.id = static_cast<std::uint32_t>(i + 1);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d.jpg", i + 1);
    img.name = name_prefix + buf;
    img.camera_id = 1;
    img.cam_from_world = LookAt(c, Eigen::Vector3d(0, 0, 20));
    m.images[img.id] = img;
  }
  return m;
}

/// Adds sparse points (on a 90 mm sphere) with tracks to `m` (noise-free).
inline void AddSpherePoints(SparseModel& m, int count, unsigned seed = 1) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> nd;
  std::int64_t pid = 1;
  for (int k = 0; k < count; ++k) {
    Eigen::Vector3d x(nd(rng), nd(rng), nd(rng));
    x = 90.0 * x.normalized();
    Point3D p;
    p.id = pid;
    p.xyz = x;
    for (auto& [iid, img] : m.images) {
      const Camera& cam = m.cameras.at(img.camera_id);
      const Eigen::Vector3d xc = img.cam_from_world * x;
      // visible if the surface normal faces the camera
      if (x.normalized().dot((CameraCenter(img.cam_from_world) - x).normalized()) < 0.2) continue;
      const auto px = cam.ImgFromCam(xc);
      if (!px || px->x() < 0 || px->y() < 0 || px->x() > cam.width || px->y() > cam.height) continue;
      img.points2d.push_back({*px, pid});
      p.track.push_back({iid, static_cast<std::uint32_t>(img.points2d.size() - 1)});
    }
    if (p.track.size() >= 2) {
      p.error = 0.0;
      m.points3d[pid++] = p;
    } else {
      for (const auto& te : p.track) m.images[te.image_id].points2d.pop_back();
    }
  }
}

/// Places a target layout (mm, z=0 plane) in the world with a pose.
struct PlacedTarget {
  TargetLayout layout;
  Eigen::Quaterniond rotation;
  Eigen::Vector3d translation;
  [[nodiscard]] Eigen::Vector3d World(int pid) const { return rotation * layout.points_mm.at(pid) + translation; }
  [[nodiscard]] Eigen::Vector3d Normal() const { return rotation * Eigen::Vector3d(0, 0, 1); }
};

/// Simulates detections: project each target point into each image where the
/// target faces the camera; Gaussian pixel noise.
inline std::vector<TargetObservation> SimulateDetections(const SparseModel& world_model,
                                                         const std::vector<PlacedTarget>& targets, double noise_px,
                                                         unsigned seed = 7) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> nd(0.0, noise_px);
  std::vector<TargetObservation> obs;
  for (const auto& [iid, img] : world_model.images) {
    const Camera& cam = world_model.cameras.at(img.camera_id);
    const Eigen::Vector3d c = CameraCenter(img.cam_from_world);
    for (const auto& t : targets) {
      const Eigen::Vector3d centre = t.World(t.layout.points_mm.begin()->first);
      // Normal may point either way (printed both sides is unrealistic; accept |cos| > 0.3).
      if (std::abs(t.Normal().dot((c - centre).normalized())) < 0.3) continue;
      if (t.Normal().dot(c - centre) < 0) continue;
      for (const auto& [pid, p] : t.layout.points_mm) {
        const auto px = cam.ImgFromCam(img.cam_from_world * t.World(pid));
        if (!px || px->x() < 0 || px->y() < 0 || px->x() > cam.width || px->y() > cam.height) continue;
        obs.push_back({img.name, t.layout.target_id, pid, *px + Eigen::Vector2d(nd(rng), nd(rng))});
      }
    }
  }
  return obs;
}

/// Writes a minimal valid-header PNG (IHDR + optional tEXt + IEND; CRCs zeroed,
/// which our header parser does not verify).
inline void WriteFakePng(const std::filesystem::path& p, std::uint32_t w, std::uint32_t h, const std::string& text) {
  std::ofstream out(p, std::ios::binary);
  const unsigned char sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  out.write(reinterpret_cast<const char*>(sig), 8);
  auto be32 = [&](std::uint32_t v) {
    const unsigned char b[4] = {static_cast<unsigned char>(v >> 24), static_cast<unsigned char>(v >> 16),
                                static_cast<unsigned char>(v >> 8), static_cast<unsigned char>(v)};
    out.write(reinterpret_cast<const char*>(b), 4);
  };
  auto chunk = [&](const char* type, const std::string& data) {
    be32(static_cast<std::uint32_t>(data.size()));
    out.write(type, 4);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    be32(0);  // CRC (not verified)
  };
  std::string ihdr(13, '\0');
  for (int i = 0; i < 4; ++i) {
    ihdr[static_cast<std::size_t>(i)] = static_cast<char>((w >> (24 - 8 * i)) & 0xff);
    ihdr[static_cast<std::size_t>(4 + i)] = static_cast<char>((h >> (24 - 8 * i)) & 0xff);
  }
  ihdr[8] = 8;  // bit depth
  ihdr[9] = 2;  // RGB
  chunk("IHDR", ihdr);
  if (!text.empty()) chunk("tEXt", std::string("Comment") + '\0' + text);
  chunk("IDAT", std::string(16, '\x11'));
  chunk("IEND", "");
}

}  // namespace fhr::test
