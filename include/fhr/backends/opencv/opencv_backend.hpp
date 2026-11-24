#pragma once

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "fhr/interfaces/marker_detector.hpp"
#include "fhr/pipeline/ingest.hpp"

namespace fhr {

/// ArUco + ChArUco detection with OpenCV >= 4.7 (objdetect ArucoDetector /
/// CharucoDetector API; verified against OpenCV 5.1 headers).
///
/// Outputs pixels in the COLMAP convention (OpenCV coordinates + 0.5).
/// Single-marker observations are emitted only for ArUco ids configured in
/// scale.marker.aruco_markers or scale.marker.scale_bars; markers that belong
/// to a ChArUco board are reported only as board corners.
///
/// Config (scale.marker):
///   dictionary: "DICT_4X4_50" | ... | "DICT_7X7_1000" | "DICT_ARUCO_ORIGINAL" | "DICT_APRILTAG_36h11"
///   charuco_boards[]: { squares_x, squares_y, square_mm, marker_mm,
///                       dictionary (optional), legacy_pattern (optional, default false),
///                       first_marker_id (optional, default 0) }
class OpenCvMarkerDetector final : public IMarkerDetector {
 public:
  explicit OpenCvMarkerDetector(const nlohmann::json& marker_section);
  ~OpenCvMarkerDetector() override;
  [[nodiscard]] std::string Name() const override { return "opencv_aruco"; }
  std::vector<TargetObservation> Detect(const std::filesystem::path& image_path,
                                        const std::string& image_name) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Decodes the image with OpenCV and computes sharpness as the variance of
/// the Laplacian on a grey image resized to max 1600 px (resolution-normalised).
ImageInspector MakeOpenCvImageInspector();

/// Maps "DICT_4X4_50"-style names to cv::aruco::PredefinedDictionaryType values.
int ArucoDictionaryFromName(const std::string& name);

}  // namespace fhr
