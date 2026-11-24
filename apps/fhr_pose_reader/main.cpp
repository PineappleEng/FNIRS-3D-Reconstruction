// Example consumer of the exported camera poses.
//
//   fhr_pose_reader <output>/cameras/poses_undistorted.json [X Y Z]
//
// Loads the self-describing pose JSON, prints each camera, and projects the
// world point (X, Y, Z) [mm] - default: the centroid of all camera centres
// (for a capture orbiting the head this is close to the head) - into every
// image, reporting pixel coordinates (COLMAP convention: top-left pixel
// centre = (0.5, 0.5)) and whether the point falls inside the image.
//
// The same logic in Python lives in scripts/read_poses.py.

#include <cstdlib>
#include <iomanip>
#include <iostream>

#include "fhr/core/error.hpp"
#include "fhr/export/pose_io.hpp"

int main(int argc, char** argv) {
  if (argc != 2 && argc != 5) {
    std::cerr << "usage: " << argv[0] << " poses.json [X Y Z]\n";
    return 64;
  }
  try {
    const fhr::PoseSet poses = fhr::LoadPoseJson(argv[1]);
    std::cout << "variant=" << poses.variant << " units=" << poses.units << " images=" << poses.images.size() << "\n";

    Eigen::Vector3d x = Eigen::Vector3d::Zero();
    if (argc == 5) {
      x = {std::atof(argv[2]), std::atof(argv[3]), std::atof(argv[4])};
    } else {
      for (const auto& [name, img] : poses.images) x += fhr::CameraCenter(img.world_to_camera);
      x /= static_cast<double>(std::max<std::size_t>(1, poses.images.size()));
    }
    std::cout << std::fixed << std::setprecision(3) << "point [mm]: " << x.transpose() << "\n";

    for (const auto& [name, img] : poses.images) {
      const auto px = poses.Project(name, x);
      std::cout << std::setw(20) << name << "  " << img.camera.width << "x" << img.camera.height
                << "  fx=" << img.camera.FocalX() << "  centre=" << fhr::CameraCenter(img.world_to_camera).transpose();
      if (!px) {
        std::cout << "  -> behind camera\n";
        continue;
      }
      const bool inside = px->x() >= 0 && px->y() >= 0 && px->x() < img.camera.width && px->y() < img.camera.height;
      std::cout << "  -> (" << px->x() << ", " << px->y() << ")" << (inside ? "" : " [outside]") << "\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
