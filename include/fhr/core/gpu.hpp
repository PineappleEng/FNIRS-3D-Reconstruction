#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace fhr {

struct GpuDevice {
  int index = -1;  // index *within* CUDA_VISIBLE_DEVICES (what COLMAP's gpu_index uses)
  std::string name;
  std::size_t total_memory_bytes = 0;
  int compute_capability_major = 0;
  int compute_capability_minor = 0;
};

struct GpuInfo {
  bool cuda_compiled = false;        // built with FHR_HAVE_CUDA
  int runtime_version = 0;           // cudaRuntimeGetVersion
  int driver_version = 0;            // cudaDriverGetVersion
  std::string cuda_visible_devices;  // raw env var ("" if unset)
  std::vector<GpuDevice> devices;
  std::string error;  // CUDA error string if enumeration failed

  [[nodiscard]] nlohmann::json ToJson() const;
};

/// Enumerate visible CUDA devices. Never throws.
GpuInfo QueryGpus();

/// Throws GpuError with an actionable message if `require` is true and no
/// usable device is visible, or if `device_index` (COLMAP syntax: "-1" for all
/// visible, or comma-separated indices relative to CUDA_VISIBLE_DEVICES) refers
/// to a device that is not visible.
void CheckGpuRequirements(const GpuInfo& info, bool require, const std::string& device_index);

}  // namespace fhr
