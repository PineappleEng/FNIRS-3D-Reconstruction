#pragma once

#include <filesystem>
#include <string>

#include <nlohmann/json.hpp>

namespace fhr {

struct DenseRequest {
  std::filesystem::path undistorted_dir;  // COLMAP dense workspace from IUndistorter
  std::filesystem::path work_dir;         // scratch for depth maps / OpenMVS scene
  std::filesystem::path output_ply;       // fused point cloud (with normals + colours)
  std::filesystem::path log_dir;
};

/// Multi-view stereo depth estimation + fusion into a dense point cloud.
/// GPU-bound (COLMAP PatchMatch requires CUDA; OpenMVS can use CUDA or CPU).
class IDenseReconstructor {
 public:
  virtual ~IDenseReconstructor() = default;
  [[nodiscard]] virtual std::string Name() const = 0;
  virtual nlohmann::json Reconstruct(const DenseRequest& request) = 0;
};

}  // namespace fhr
