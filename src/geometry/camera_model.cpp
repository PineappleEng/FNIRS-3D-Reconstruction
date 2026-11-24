#include "fhr/geometry/camera_model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Dense>

#include "fhr/core/error.hpp"

namespace fhr {

std::string CameraModelName(CameraModelId id) {
  switch (id) {
    case CameraModelId::kSimplePinhole:
      return "SIMPLE_PINHOLE";
    case CameraModelId::kPinhole:
      return "PINHOLE";
    case CameraModelId::kSimpleRadial:
      return "SIMPLE_RADIAL";
    case CameraModelId::kRadial:
      return "RADIAL";
    case CameraModelId::kOpenCV:
      return "OPENCV";
    case CameraModelId::kFullOpenCV:
      return "FULL_OPENCV";
  }
  FHR_THROW(ValidationError, "Unknown camera model id " << static_cast<int>(id));
}

CameraModelId CameraModelFromName(const std::string& name) {
  for (auto id : {CameraModelId::kSimplePinhole, CameraModelId::kPinhole, CameraModelId::kSimpleRadial,
                  CameraModelId::kRadial, CameraModelId::kOpenCV, CameraModelId::kFullOpenCV}) {
    if (CameraModelName(id) == name) {
      return id;
    }
  }
  FHR_THROW(
      ValidationError, "Unsupported camera model '"
                           << name
                           << "' (supported: SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV, FULL_OPENCV)");
}

std::vector<std::string> CameraModelParamNames(CameraModelId id) {
  switch (id) {
    case CameraModelId::kSimplePinhole:
      return {"f", "cx", "cy"};
    case CameraModelId::kPinhole:
      return {"fx", "fy", "cx", "cy"};
    case CameraModelId::kSimpleRadial:
      return {"f", "cx", "cy", "k"};
    case CameraModelId::kRadial:
      return {"f", "cx", "cy", "k1", "k2"};
    case CameraModelId::kOpenCV:
      return {"fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"};
    case CameraModelId::kFullOpenCV:
      return {"fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"};
  }
  FHR_THROW(ValidationError, "Unknown camera model id");
}

std::size_t CameraModelNumParams(CameraModelId id) {
  return CameraModelParamNames(id).size();
}

namespace {
bool HasSingleFocal(CameraModelId m) {
  return m == CameraModelId::kSimplePinhole || m == CameraModelId::kSimpleRadial || m == CameraModelId::kRadial;
}
}  // namespace

double Camera::FocalX() const {
  return params.at(0);
}
double Camera::FocalY() const {
  return HasSingleFocal(model) ? params.at(0) : params.at(1);
}
double Camera::PrincipalX() const {
  return HasSingleFocal(model) ? params.at(1) : params.at(2);
}
double Camera::PrincipalY() const {
  return HasSingleFocal(model) ? params.at(2) : params.at(3);
}

std::vector<double> Camera::DistortionParams() const {
  const std::size_t first = HasSingleFocal(model) ? 3 : 4;
  if (params.size() <= first) {
    return {};
  }
  return {params.begin() + static_cast<std::ptrdiff_t>(first), params.end()};
}

Eigen::Matrix3d Camera::CalibrationMatrix() const {
  Eigen::Matrix3d k = Eigen::Matrix3d::Identity();
  k(0, 0) = FocalX();
  k(1, 1) = FocalY();
  k(0, 2) = PrincipalX();
  k(1, 2) = PrincipalY();
  return k;
}

void Camera::Validate() const {
  FHR_CHECK_T(ValidationError, params.size() == CameraModelNumParams(model),
              "camera " << id << " (" << CameraModelName(model) << ") expects " << CameraModelNumParams(model)
                        << " params, got " << params.size());
  FHR_CHECK_T(ValidationError, width > 0 && height > 0, "camera " << id << " has invalid size");
  FHR_CHECK_T(ValidationError, FocalX() > 0 && FocalY() > 0, "camera " << id << " has non-positive focal length");
  for (double p : params) {
    FHR_CHECK_T(ValidationError, std::isfinite(p), "camera " << id << " has non-finite parameter");
  }
}

Eigen::Vector2d Camera::Distort(const Eigen::Vector2d& uv) const {
  const double u = uv.x();
  const double v = uv.y();
  const double u2 = u * u;
  const double v2 = v * v;
  const double uv_ = u * v;
  const double r2 = u2 + v2;
  const auto& p = params;
  double du = 0.0;
  double dv = 0.0;
  switch (model) {
    case CameraModelId::kSimplePinhole:
    case CameraModelId::kPinhole:
      break;
    case CameraModelId::kSimpleRadial: {
      const double radial = p[3] * r2;
      du = u * radial;
      dv = v * radial;
      break;
    }
    case CameraModelId::kRadial: {
      const double radial = p[3] * r2 + p[4] * r2 * r2;
      du = u * radial;
      dv = v * radial;
      break;
    }
    case CameraModelId::kOpenCV: {
      const double k1 = p[4], k2 = p[5], p1 = p[6], p2 = p[7];
      const double radial = k1 * r2 + k2 * r2 * r2;
      du = u * radial + 2.0 * p1 * uv_ + p2 * (r2 + 2.0 * u2);
      dv = v * radial + 2.0 * p2 * uv_ + p1 * (r2 + 2.0 * v2);
      break;
    }
    case CameraModelId::kFullOpenCV: {
      const double k1 = p[4], k2 = p[5], p1 = p[6], p2 = p[7];
      const double k3 = p[8], k4 = p[9], k5 = p[10], k6 = p[11];
      const double r4 = r2 * r2;
      const double r6 = r4 * r2;
      const double radial = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (1.0 + k4 * r2 + k5 * r4 + k6 * r6);
      du = u * radial + 2.0 * p1 * uv_ + p2 * (r2 + 2.0 * u2) - u;
      dv = v * radial + 2.0 * p2 * uv_ + p1 * (r2 + 2.0 * v2) - v;
      break;
    }
  }
  return {u + du, v + dv};
}

std::optional<Eigen::Vector2d> Camera::ImgFromCam(const Eigen::Vector3d& x_cam) const {
  if (x_cam.z() <= std::numeric_limits<double>::epsilon()) {
    return std::nullopt;
  }
  const Eigen::Vector2d d = Distort(x_cam.hnormalized());
  return Eigen::Vector2d(FocalX() * d.x() + PrincipalX(), FocalY() * d.y() + PrincipalY());
}

std::optional<Eigen::Vector2d> Camera::CamFromImg(const Eigen::Vector2d& pixel) const {
  const Eigen::Vector2d target((pixel.x() - PrincipalX()) / FocalX(), (pixel.y() - PrincipalY()) / FocalY());
  if (IsPinhole()) {
    return target;
  }
  // Newton iterations with a numerical Jacobian (same approach as COLMAP's
  // IterativeUndistortion), initialised at the distorted coordinates.
  constexpr int kMaxIter = 100;
  constexpr double kEps = 1e-10;
  Eigen::Vector2d x = target;
  for (int i = 0; i < kMaxIter; ++i) {
    const Eigen::Vector2d f = Distort(x) - target;
    if (f.squaredNorm() < 1e-24) {
      return x;
    }
    Eigen::Matrix2d j;
    for (int c = 0; c < 2; ++c) {
      Eigen::Vector2d dx = Eigen::Vector2d::Zero();
      dx(c) = std::max(kEps, std::abs(x(c)) * kEps);
      j.col(c) = (Distort(x + dx) - Distort(x - dx)) / (2.0 * dx(c));
    }
    const Eigen::Vector2d step = j.partialPivLu().solve(f);
    if (!step.allFinite()) {
      return std::nullopt;
    }
    x -= step;
    if (step.squaredNorm() < 1e-28) {
      return x;
    }
  }
  if ((Distort(x) - target).norm() < 1e-8) {
    return x;
  }
  return std::nullopt;
}

}  // namespace fhr
