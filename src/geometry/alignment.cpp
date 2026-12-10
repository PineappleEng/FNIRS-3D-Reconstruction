#include "fhr/geometry/alignment.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include "fhr/core/error.hpp"

namespace fhr {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;

double AngleDeg(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
  const double c = std::clamp(a.normalized().dot(b.normalized()), -1.0, 1.0);
  return std::acos(c) / kDeg;
}

double Median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
  std::nth_element(v.begin(), mid, v.end());
  return *mid;
}

struct CameraAxes {
  Eigen::Vector3d centre, x, y, z;  // camera axes in world: right, down, forward
};

/// Which image axis is horizontal for vertical v: 0 = X (upright/upside-down),
/// 1 = Y (rotated 90 deg). Returns |sin| of the horizon tilt.
double LevelResidual(const CameraAxes& c, const Eigen::Vector3d& v, int* axis) {
  const double rx = std::abs(c.x.dot(v));
  const double ry = std::abs(c.y.dot(v));
  if (axis) *axis = rx <= ry ? 0 : 1;
  return std::min(rx, ry);
}

}  // namespace

nlohmann::json CameraUpAlignment::ToJson() const {
  const Eigen::Matrix4d m = aligned_from_world.ToMatrix4();
  nlohmann::json mat = nlohmann::json::array();
  for (int r = 0; r < 4; ++r) mat.push_back({m(r, 0), m(r, 1), m(r, 2), m(r, 3)});
  return {{"method", "camera_up"},
          {"valid", valid},
          {"frame", "Z-up (+Z = estimated vertical), origin = point the cameras look at; yaw arbitrary"},
          {"up_source", "level_horizon"},
          {"up_in_sfm_frame", {up_world.x(), up_world.y(), up_world.z()}},
          {"origin_in_sfm_frame", {origin_world.x(), origin_world.y(), origin_world.z()}},
          {"aligned_from_sfm_rigid", mat},
          {"num_cameras", num_cameras},
          {"num_level_inliers", num_level_inliers},
          {"num_rotated_photos", num_rotated_photos},
          {"num_sign_votes", num_sign_votes},
          {"sign_agreement", sign_agreement},
          {"median_horizon_tilt_deg", median_horizon_tilt_deg},
          {"constraint_spread", constraint_spread},
          {"plane_checked", plane_checked},
          {"plane_eigen_ratio", plane_eigen_ratio},
          {"plane_vs_level_deg", plane_vs_level_deg},
          {"warnings", warnings}};
}

CameraUpAlignment EstimateCameraUpAlignment(const std::vector<Rigid3>& cam_from_world, const CameraUpOptions& opt) {
  FHR_CHECK_T(ValidationError, cam_from_world.size() >= 3,
              "vertical alignment needs >= 3 registered cameras, got " << cam_from_world.size());
  CameraUpAlignment a;
  const int n = static_cast<int>(cam_from_world.size());
  a.num_cameras = n;

  std::vector<CameraAxes> cams;
  cams.reserve(cam_from_world.size());
  for (const auto& p : cam_from_world) {
    const Eigen::Matrix3d r_t = p.rotation.toRotationMatrix().transpose();
    cams.push_back({CameraCenter(p), r_t.col(0), r_t.col(1), r_t.col(2)});
  }
  const double tol = std::sin(opt.level_tolerance_deg * kDeg);

  // 1. Consensus: every pair of cameras and choice of horizontal axes defines
  //    a candidate vertical (cross product); keep the one most photos agree
  //    with. Exhaustive for small sets, strided otherwise (<= ~20k pairs).
  auto count_inliers = [&](const Eigen::Vector3d& v) {
    int k = 0;
    for (const auto& c : cams) k += LevelResidual(c, v, nullptr) <= tol ? 1 : 0;
    return k;
  };
  const int stride = std::max(1, (n * n / 2) / 20000);
  Eigen::Vector3d best = Eigen::Vector3d::UnitZ();
  int best_count = -1;
  int pair_index = 0;
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if ((pair_index++ % stride) != 0) continue;
      const Eigen::Vector3d ai[2] = {cams[i].x, cams[i].y};
      const Eigen::Vector3d aj[2] = {cams[j].x, cams[j].y};
      for (const auto& u : ai) {
        for (const auto& w : aj) {
          const Eigen::Vector3d v = u.cross(w);
          if (v.norm() < std::sin(10.0 * kDeg)) continue;  // near-parallel axes: ill-conditioned
          const int k = count_inliers(v.normalized());
          if (k > best_count) {
            best_count = k;
            best = v.normalized();
          }
        }
      }
    }
  }
  FHR_CHECK_T(NumericalError, best_count > 0, "no camera pair constrains the vertical (all axes parallel?)");

  // 2. Least squares refinement over the consistent photos: v = smallest
  //    eigenvector of sum h h^T (h = each photo's horizontal axis).
  Eigen::Vector3d v = best;
  std::vector<int> inliers;
  std::vector<int> axis_of;
  Eigen::Vector3d ev = Eigen::Vector3d::Zero();
  for (int iter = 0; iter < 3; ++iter) {
    Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
    inliers.clear();
    axis_of.assign(cams.size(), 0);
    for (int i = 0; i < n; ++i) {
      int ax = 0;
      if (LevelResidual(cams[i], v, &ax) <= tol) {
        inliers.push_back(i);
        axis_of[i] = ax;
        const Eigen::Vector3d& h = ax == 0 ? cams[i].x : cams[i].y;
        m += h * h.transpose();
      }
    }
    if (inliers.size() < 2) break;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(m);
    ev = es.eigenvalues();
    Eigen::Vector3d nv = es.eigenvectors().col(0).normalized();
    if (nv.dot(v) < 0) nv = -nv;
    v = nv;
  }
  a.num_level_inliers = static_cast<int>(inliers.size());
  a.constraint_spread = inliers.empty() ? 0.0 : ev(1) / static_cast<double>(inliers.size());

  // 3. Sign from upright photos (horizontal axis = X): image up (-Y) . v > 0.
  int votes_up = 0;
  int votes = 0;
  std::vector<double> tilts;
  for (int i : inliers) {
    tilts.push_back(std::asin(std::min(1.0, LevelResidual(cams[i], v, nullptr))) / kDeg);
    if (axis_of[i] == 0) {
      const double d = -cams[i].y.dot(v);
      if (std::abs(d) > 0.2) {  // skip near-top-down views: sign is ambiguous there
        ++votes;
        votes_up += d > 0 ? 1 : 0;
      }
    } else {
      ++a.num_rotated_photos;
    }
  }
  a.median_horizon_tilt_deg = Median(tilts);
  a.num_sign_votes = votes;
  if (votes > 0) {
    if (votes_up * 2 < votes) {
      v = -v;
      votes_up = votes - votes_up;
    }
    a.sign_agreement = static_cast<double>(votes_up) / votes;
  }
  a.up_world = v;

  // 4. Cross-check with the plane through the camera centres (ring capture).
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  for (const auto& c : cams) mean += c.centre;
  mean /= static_cast<double>(n);
  Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
  for (const auto& c : cams) cov += (c.centre - mean) * (c.centre - mean).transpose();
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> pes(cov);
  const Eigen::Vector3d pev = pes.eigenvalues();
  const bool collinear = pev(1) <= 1e-6 * std::max(pev(2), 1e-300);
  a.plane_eigen_ratio = collinear ? 1.0 : pev(0) / pev(1);
  if (!collinear && a.plane_eigen_ratio <= opt.max_plane_eigen_ratio) {
    a.plane_checked = true;
    const Eigen::Vector3d pn = pes.eigenvectors().col(0);
    a.plane_vs_level_deg = std::min(AngleDeg(pn, v), AngleDeg(-pn, v));
  }

  // 5. Origin: least-squares point closest to all optical axes.
  Eigen::Matrix3d lhs = Eigen::Matrix3d::Zero();
  Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
  for (const auto& c : cams) {
    const Eigen::Matrix3d p = Eigen::Matrix3d::Identity() - c.z * c.z.transpose();
    lhs += p;
    rhs += p * c.centre;
  }
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> les(lhs);
  if (les.eigenvalues()(0) > 1e-3 * static_cast<double>(n)) {
    a.origin_world = lhs.ldlt().solve(rhs);
  } else {
    a.origin_world = mean;
    a.warnings.emplace_back("optical axes are (nearly) parallel: origin set to the mean camera centre");
  }

  const Eigen::Quaterniond q = Eigen::Quaterniond::FromTwoVectors(v, Eigen::Vector3d::UnitZ()).normalized();
  a.aligned_from_world = Rigid3(q, -(q * a.origin_world));

  // 6. Reliability.
  a.valid = true;
  auto fail = [&](const std::string& why) {
    a.valid = false;
    a.warnings.push_back(why);
  };
  if (a.num_level_inliers * 2 < n) {
    fail("only " + std::to_string(a.num_level_inliers) + " of " + std::to_string(n) +
         " photos have a level horizon for any common vertical");
  }
  if (a.constraint_spread < 0.02) {
    fail("photos look in too similar directions to determine the vertical (capture around the head)");
  }
  if (votes < 3) {
    fail("fewer than 3 upright photos: cannot tell up from down");
  } else if (a.sign_agreement < 0.8) {
    fail("upright photos disagree on which way is up (" + std::to_string(a.sign_agreement) + ")");
  }
  if (a.plane_checked && a.plane_vs_level_deg > opt.max_disagreement_deg) {
    fail("camera ring plane and the photos' level horizon disagree by " + std::to_string(a.plane_vs_level_deg) +
         " deg: ring not level or photos systematically tilted");
  }
  return a;
}

}  // namespace fhr
