#include "fhr/geometry/triangulation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Dense>

namespace fhr {

double ReprojectionError(const RayObservation& obs, const Eigen::Vector3d& xyz) {
  const auto proj = obs.camera->ImgFromCam(obs.cam_from_world * xyz);
  if (!proj) {
    return std::numeric_limits<double>::infinity();
  }
  return (*proj - obs.pixel).norm();
}

namespace {

double MaxTriangulationAngleDeg(const std::vector<RayObservation>& obs, const Eigen::Vector3d& x) {
  double max_angle = 0.0;
  for (std::size_t i = 0; i < obs.size(); ++i) {
    const Eigen::Vector3d ri = (x - CameraCenter(obs[i].cam_from_world)).normalized();
    for (std::size_t j = i + 1; j < obs.size(); ++j) {
      const Eigen::Vector3d rj = (x - CameraCenter(obs[j].cam_from_world)).normalized();
      const double c = std::clamp(ri.dot(rj), -1.0, 1.0);
      max_angle = std::max(max_angle, std::acos(c));
    }
  }
  constexpr double kRadToDeg = 57.295779513082320876;
  return max_angle * kRadToDeg;
}

}  // namespace

std::optional<TriangulatedPoint> TriangulateMultiView(const std::vector<RayObservation>& obs,
                                                      const TriangulationOptions& options) {
  if (obs.size() < 2) {
    return std::nullopt;
  }
  // --- Linear DLT on normalised (undistorted) coordinates ---
  Eigen::MatrixXd a(2 * obs.size(), 4);
  for (std::size_t i = 0; i < obs.size(); ++i) {
    const auto n = obs[i].camera->CamFromImg(obs[i].pixel);
    if (!n) {
      return std::nullopt;
    }
    const Matrix34d p = obs[i].cam_from_world.ToMatrix34();
    a.row(static_cast<Eigen::Index>(2 * i)) = n->x() * p.row(2) - p.row(0);
    a.row(static_cast<Eigen::Index>(2 * i + 1)) = n->y() * p.row(2) - p.row(1);
  }
  const Eigen::JacobiSVD<Eigen::MatrixXd> svd(a, Eigen::ComputeFullV);
  const Eigen::Vector4d xh = svd.matrixV().col(3);
  if (std::abs(xh(3)) < 1e-14) {
    return std::nullopt;
  }
  Eigen::Vector3d x = xh.hnormalized();

  // --- Gauss-Newton refinement of pixel reprojection error ---
  for (int it = 0; it < options.refine_iterations; ++it) {
    Eigen::MatrixXd j(2 * obs.size(), 3);
    Eigen::VectorXd r(2 * obs.size());
    bool ok = true;
    for (std::size_t i = 0; i < obs.size() && ok; ++i) {
      const auto proj = obs[i].camera->ImgFromCam(obs[i].cam_from_world * x);
      if (!proj) {
        ok = false;
        break;
      }
      r.segment<2>(static_cast<Eigen::Index>(2 * i)) = *proj - obs[i].pixel;
      for (int c = 0; c < 3; ++c) {
        Eigen::Vector3d dx = Eigen::Vector3d::Zero();
        dx(c) = 1e-6 * std::max(1.0, x.norm());
        const auto pp = obs[i].camera->ImgFromCam(obs[i].cam_from_world * (x + dx));
        const auto pm = obs[i].camera->ImgFromCam(obs[i].cam_from_world * (x - dx));
        if (!pp || !pm) {
          ok = false;
          break;
        }
        j.block<2, 1>(static_cast<Eigen::Index>(2 * i), c) = (*pp - *pm) / (2.0 * dx(c));
      }
    }
    if (!ok) {
      break;
    }
    const Eigen::Vector3d step = (j.transpose() * j).ldlt().solve(-j.transpose() * r);
    if (!step.allFinite()) {
      break;
    }
    x += step;
    if (step.norm() < 1e-12 * std::max(1.0, x.norm())) {
      break;
    }
  }

  TriangulatedPoint out;
  out.xyz = x;
  out.num_views = static_cast<int>(obs.size());
  double sum = 0.0;
  for (const auto& o : obs) {
    const Eigen::Vector3d xc = o.cam_from_world * x;
    if (xc.z() <= 0) {
      return std::nullopt;  // cheirality
    }
    const double e = ReprojectionError(o, x);
    sum += e;
    out.max_reprojection_error_px = std::max(out.max_reprojection_error_px, e);
  }
  out.mean_reprojection_error_px = sum / static_cast<double>(obs.size());
  out.max_triangulation_angle_deg = MaxTriangulationAngleDeg(obs, x);
  if (out.max_triangulation_angle_deg < options.min_triangulation_angle_deg ||
      out.max_reprojection_error_px > options.max_reprojection_error_px) {
    return std::nullopt;
  }
  return out;
}

}  // namespace fhr
