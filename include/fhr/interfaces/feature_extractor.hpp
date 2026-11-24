#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace fhr {

struct FeatureExtractionRequest {
  std::filesystem::path database_path;  // created if missing
  std::filesystem::path image_dir;
  std::filesystem::path mask_dir;        // empty = no masks; else <mask_dir>/<image_name>.png
  std::vector<std::string> image_names;  // relative to image_dir
  std::string camera_model = "OPENCV";   // COLMAP model name
  bool single_camera = true;             // one shared intrinsics block (same physical camera + zoom)
  std::string initial_params;            // optional comma-separated COLMAP params
  double default_focal_length_factor = 1.2;
};

/// Detects local features for every image and stores them in the matching
/// database. Implementations: ColmapFeatureExtractor (GPU SIFT).
class IFeatureExtractor {
 public:
  virtual ~IFeatureExtractor() = default;
  [[nodiscard]] virtual std::string Name() const = 0;
  /// Returns a JSON summary (e.g. images processed, mean keypoints/image).
  virtual nlohmann::json Extract(const FeatureExtractionRequest& request) = 0;
};

}  // namespace fhr
