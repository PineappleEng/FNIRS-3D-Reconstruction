#pragma once

#include <filesystem>
#include <string>

#include <nlohmann/json.hpp>

#include "fhr/geometry/transforms.hpp"

namespace fhr {

struct SfMRequest {
  std::filesystem::path database_path;
  std::filesystem::path image_dir;
  /// Output: the best (most registered images) model is written here as
  /// COLMAP binary AND text (cameras/images/points3D[.bin|.txt]).
  std::filesystem::path output_model_dir;
};

/// Incremental SfM with bundle adjustment, plus model-level operations that
/// must be performed by the backend owning the native model format.
class ISfMSolver {
 public:
  virtual ~ISfMSolver() = default;
  [[nodiscard]] virtual std::string Name() const = 0;
  virtual nlohmann::json Reconstruct(const SfMRequest& request) = 0;

  /// Read model in `input_dir`, apply x' = S x to points and poses, write the
  /// result (binary + text) to `output_dir`.
  virtual void TransformModel(const std::filesystem::path& input_dir, const std::filesystem::path& output_dir,
                              const Sim3& new_from_old) = 0;
};

}  // namespace fhr
