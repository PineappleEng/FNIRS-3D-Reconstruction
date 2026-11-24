#include "fhr/core/gpu.hpp"

#include <cstdlib>
#include <sstream>

#include "fhr/core/error.hpp"

#ifdef FHR_HAVE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace fhr {

nlohmann::json GpuInfo::ToJson() const {
  nlohmann::json j;
  j["cuda_compiled"] = cuda_compiled;
  j["runtime_version"] = runtime_version;
  j["driver_version"] = driver_version;
  j["cuda_visible_devices"] = cuda_visible_devices;
  j["error"] = error;
  j["devices"] = nlohmann::json::array();
  for (const auto& d : devices) {
    j["devices"].push_back({{"index", d.index},
                            {"name", d.name},
                            {"total_memory_mib", d.total_memory_bytes / (1024 * 1024)},
                            {"compute_capability", std::to_string(d.compute_capability_major) + "." +
                                                       std::to_string(d.compute_capability_minor)}});
  }
  return j;
}

GpuInfo QueryGpus() {
  GpuInfo info;
  if (const char* env = std::getenv("CUDA_VISIBLE_DEVICES")) {
    info.cuda_visible_devices = env;
  }
#ifdef FHR_HAVE_CUDA
  info.cuda_compiled = true;
  cudaRuntimeGetVersion(&info.runtime_version);
  cudaDriverGetVersion(&info.driver_version);
  int count = 0;
  const cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess) {
    info.error = cudaGetErrorString(err);
    return info;
  }
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
      continue;
    }
    GpuDevice d;
    d.index = i;
    d.name = prop.name;
    d.total_memory_bytes = prop.totalGlobalMem;
    d.compute_capability_major = prop.major;
    d.compute_capability_minor = prop.minor;
    info.devices.push_back(d);
  }
#else
  info.error = "built without CUDA support (FHR_WITH_CUDA=OFF or toolkit not found)";
#endif
  return info;
}

void CheckGpuRequirements(const GpuInfo& info, bool require, const std::string& device_index) {
  if (!require) {
    return;
  }
  if (!info.cuda_compiled) {
    FHR_THROW(GpuError,
              "gpu.require=true but this binary was built without CUDA. Rebuild with CUDA, or set "
              "gpu.require=false and features/matching/dense.use_gpu=false (CPU fallback is much slower; "
              "COLMAP PatchMatch stereo has no CPU implementation - use dense.backend=openmvs).");
  }
  if (info.devices.empty()) {
    std::ostringstream os;
    os << "gpu.require=true but no CUDA device is usable";
    if (!info.error.empty()) os << " (CUDA: " << info.error << ")";
    os << ". CUDA_VISIBLE_DEVICES='" << info.cuda_visible_devices << "'. "
       << "On Slurm request a GPU (--gres=gpu:1); in Apptainer use --nv; in Docker use --gpus. "
       << "A 'driver/library version mismatch' means the node's driver is older than the container's CUDA runtime.";
    FHR_THROW(GpuError, os.str());
  }
  if (device_index == "-1" || device_index.empty()) {
    return;
  }
  std::stringstream ss(device_index);
  for (std::string tok; std::getline(ss, tok, ',');) {
    int idx = -2;
    try {
      idx = std::stoi(tok);
    } catch (const std::exception&) {
      FHR_THROW(GpuError, "gpu.device_index '" << device_index << "' is not a comma-separated list of integers");
    }
    FHR_CHECK_T(GpuError, idx >= 0 && idx < static_cast<int>(info.devices.size()),
                "gpu.device_index " << idx << " not visible: " << info.devices.size()
                                    << " device(s) visible. Indices are relative to CUDA_VISIBLE_DEVICES.");
  }
}

}  // namespace fhr
