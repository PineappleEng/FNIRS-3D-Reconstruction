#include "fhr/pipeline/provenance.hpp"

#include <Eigen/Core>
#include <spdlog/version.h>

#include "fhr/build_info.hpp"
#include "fhr/core/checkpoint.hpp"
#include "fhr/core/gpu.hpp"

#ifdef FHR_HAVE_COLMAP
#include "fhr/backends/colmap/colmap_version.hpp"
#endif
#ifdef FHR_HAVE_OPENCV
#include <opencv2/core/version.hpp>
#endif
#ifdef FHR_HAVE_YAML
#define FHR_YAML_STR "yes"
#else
#define FHR_YAML_STR "no"
#endif

namespace fhr {

nlohmann::json CollectProvenance() {
  using nlohmann::json;
  json j;
  j["generated_utc"] = UtcNowIso8601();
  j["project"] = {{"name", "fnirs_head_recon"},
                  {"version", build_info::kProjectVersion},
                  {"git_revision", build_info::kGitRevision},
                  {"git_dirty", build_info::kGitDirty},
                  {"build_type", build_info::kBuildType}};
  j["compiler"] = {{"id", build_info::kCompilerId}, {"version", build_info::kCompilerVersion}};
  j["libraries"]["eigen"] = std::to_string(EIGEN_WORLD_VERSION) + "." + std::to_string(EIGEN_MAJOR_VERSION) + "." +
                            std::to_string(EIGEN_MINOR_VERSION);
  j["libraries"]["nlohmann_json"] = std::to_string(NLOHMANN_JSON_VERSION_MAJOR) + "." +
                                    std::to_string(NLOHMANN_JSON_VERSION_MINOR) + "." +
                                    std::to_string(NLOHMANN_JSON_VERSION_PATCH);
  j["libraries"]["spdlog"] = std::to_string(SPDLOG_VER_MAJOR) + "." + std::to_string(SPDLOG_VER_MINOR) + "." +
                             std::to_string(SPDLOG_VER_PATCH);
  j["libraries"]["yaml_support"] = FHR_YAML_STR;
#ifdef FHR_HAVE_COLMAP
  j["libraries"]["colmap"] = ColmapVersionString();
  j["libraries"]["colmap_cmake_package"] = build_info::kColmapVersion;
#else
  j["libraries"]["colmap"] = "not built";
#endif
#ifdef FHR_HAVE_OPENCV
  j["libraries"]["opencv"] = CV_VERSION;
#else
  j["libraries"]["opencv"] = "not built";
#endif
  j["libraries"]["cuda_toolkit_at_build"] = build_info::kCudaToolkitVersion;
  j["gpu"] = QueryGpus().ToJson();
  // OpenMVS is invoked as external binaries; the dense/mesh stages record the
  // binary paths used. TODO: OpenMVS tools print their version in the log
  // header; parse it from logs/openmvs_*.log if you need it in provenance.
  return j;
}

}  // namespace fhr
