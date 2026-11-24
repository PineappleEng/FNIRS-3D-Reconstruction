#pragma once

#include <nlohmann/json.hpp>

namespace fhr {

/// Versions of this project and every linked library, the compiler, build
/// type, CUDA runtime/driver and visible GPUs. Written to
/// <workspace>/provenance.json and copied to the output folder so every
/// result can be traced to the exact software that produced it.
/// Contains no hostnames, user names or paths.
nlohmann::json CollectProvenance();

}  // namespace fhr
