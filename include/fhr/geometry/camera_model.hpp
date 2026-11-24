#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace fhr {

/// Subset of COLMAP camera models supported by the core library. Parameter
/// ordering and distortion equations match COLMAP's src/colmap/sensor/models.h
/// exactly, so parameters can be passed through without conversion.
enum class CameraModelId : int {
  kSimplePinhole = 0,  // f, cx, cy
  kPinhole = 1,        // fx, fy, cx, cy
  kSimpleRadial = 2,   // f, cx, cy, k
  kRadial = 3,         // f, cx, cy, k1, k2
  kOpenCV = 4,         // fx, fy, cx, cy, k1, k2, p1, p2
  kFullOpenCV = 6,     // fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6
};

std::string CameraModelName(CameraModelId id);
CameraModelId CameraModelFromName(const std::string& name);  // throws ValidationError
std::size_t CameraModelNumParams(CameraModelId id);
/// Human-readable parameter names, e.g. {"fx","fy","cx","cy","k1",...}.
std::vector<std::string> CameraModelParamNames(CameraModelId id);

/// Pixel coordinate convention (critical when mixing COLMAP and OpenCV):
///  - COLMAP: the *centre* of the top-left pixel is at (0.5, 0.5); the image
///    spans [0, W] x [0, H].
///  - OpenCV: the centre of the top-left pixel is at (0, 0).
///  x_colmap = x_opencv + 0.5. All Camera objects in this project use the
///  COLMAP convention; conversion happens at the OpenCV boundary only.
inline constexpr double kOpenCVToColmapPixelOffset = 0.5;

struct Camera {
  std::uint32_t id = 0;
  CameraModelId model = CameraModelId::kPinhole;
  int width = 0;
  int height = 0;
  std::vector<double> params;

  [[nodiscard]] double FocalX() const;
  [[nodiscard]] double FocalY() const;
  [[nodiscard]] double PrincipalX() const;
  [[nodiscard]] double PrincipalY() const;
  /// Distortion coefficients only (may be empty for pinhole models).
  [[nodiscard]] std::vector<double> DistortionParams() const;
  [[nodiscard]] Eigen::Matrix3d CalibrationMatrix() const;
  [[nodiscard]] bool IsPinhole() const {
    return model == CameraModelId::kPinhole || model == CameraModelId::kSimplePinhole;
  }

  /// Throws ValidationError if parameter count or image size is inconsistent.
  void Validate() const;

  /// Camera-frame point -> pixel (COLMAP convention). nullopt if behind camera.
  [[nodiscard]] std::optional<Eigen::Vector2d> ImgFromCam(const Eigen::Vector3d& x_cam) const;
  /// Pixel -> normalised image plane (x/z, y/z) with distortion removed.
  /// Uses Newton iterations; returns nullopt if it fails to converge.
  [[nodiscard]] std::optional<Eigen::Vector2d> CamFromImg(const Eigen::Vector2d& pixel) const;

  /// Apply / remove lens distortion on normalised coordinates.
  [[nodiscard]] Eigen::Vector2d Distort(const Eigen::Vector2d& normalized) const;
};

}  // namespace fhr
