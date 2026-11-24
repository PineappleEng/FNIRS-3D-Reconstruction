#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace fhr {

/// A detected 2D point belonging to a physical calibration target.
/// target_id examples: "aruco:7", "charuco:0"; point_id: corner index
/// (ArUco: 0..3 clockwise from top-left; ChArUco: chessboard corner id).
struct TargetObservation {
  std::string image_name;
  std::string target_id;
  int point_id = 0;
  Eigen::Vector2d pixel;  // COLMAP convention (OpenCV + 0.5)
};

class IMarkerDetector {
 public:
  virtual ~IMarkerDetector() = default;
  [[nodiscard]] virtual std::string Name() const = 0;
  virtual std::vector<TargetObservation> Detect(const std::filesystem::path& image_path,
                                                const std::string& image_name) = 0;
};

}  // namespace fhr
