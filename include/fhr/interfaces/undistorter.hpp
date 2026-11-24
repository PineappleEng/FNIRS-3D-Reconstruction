#pragma once

#include <filesystem>
#include <string>

#include <nlohmann/json.hpp>

namespace fhr {

struct UndistortionRequest {
  std::filesystem::path model_dir;  // metric sparse model (distorted cameras)
  std::filesystem::path image_dir;  // original images
  /// Output workspace in COLMAP "dense" layout: images/, sparse/ (PINHOLE
  /// cameras, binary + text), stereo/ (PatchMatch configs).
  std::filesystem::path output_dir;
};

class IUndistorter {
 public:
  virtual ~IUndistorter() = default;
  [[nodiscard]] virtual std::string Name() const = 0;
  virtual nlohmann::json Undistort(const UndistortionRequest& request) = 0;
};

}  // namespace fhr
