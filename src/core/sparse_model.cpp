#include "fhr/core/sparse_model.hpp"

#include "fhr/core/error.hpp"

namespace fhr {

const Image* SparseModel::FindImageByName(const std::string& name) const {
  for (const auto& [id, img] : images) {
    if (img.name == name) {
      return &img;
    }
  }
  return nullptr;
}

std::size_t SparseModel::NumObservations() const {
  std::size_t n = 0;
  for (const auto& [id, p] : points3d) {
    n += p.track.size();
  }
  return n;
}

double SparseModel::ComputeMeanReprojectionError() const {
  double sum = 0.0;
  std::size_t n = 0;
  for (const auto& [pid, p] : points3d) {
    for (const auto& te : p.track) {
      const auto img_it = images.find(te.image_id);
      if (img_it == images.end() || te.point2d_idx >= img_it->second.points2d.size()) {
        continue;
      }
      const Image& img = img_it->second;
      const Camera& cam = cameras.at(img.camera_id);
      const auto proj = cam.ImgFromCam(img.cam_from_world * p.xyz);
      if (!proj) {
        continue;
      }
      sum += (*proj - img.points2d[te.point2d_idx].xy).norm();
      ++n;
    }
  }
  return n == 0 ? 0.0 : sum / static_cast<double>(n);
}

void SparseModel::Transform(const Sim3& new_from_old) {
  for (auto& [id, p] : points3d) {
    p.xyz = new_from_old * p.xyz;
  }
  for (auto& [id, img] : images) {
    img.cam_from_world = TransformPose(img.cam_from_world, new_from_old);
  }
}

void SparseModel::Validate() const {
  for (const auto& [id, cam] : cameras) {
    FHR_CHECK_T(ValidationError, id == cam.id, "camera id mismatch " << id);
    cam.Validate();
  }
  for (const auto& [id, img] : images) {
    FHR_CHECK_T(ValidationError, cameras.count(img.camera_id) == 1,
                "image " << id << " references missing camera " << img.camera_id);
  }
  for (const auto& [id, p] : points3d) {
    FHR_CHECK_T(ValidationError, p.xyz.allFinite(), "point " << id << " is not finite");
    for (const auto& te : p.track) {
      const auto it = images.find(te.image_id);
      FHR_CHECK_T(ValidationError, it != images.end(), "point " << id << " references missing image " << te.image_id);
      FHR_CHECK_T(ValidationError, te.point2d_idx < it->second.points2d.size(),
                  "point " << id << " references out-of-range point2D " << te.point2d_idx);
    }
  }
}

}  // namespace fhr
