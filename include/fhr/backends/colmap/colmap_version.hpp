#pragma once

#include <string>

namespace fhr {
/// colmap::GetVersionInfo() + " / " + colmap::GetBuildInfo().
std::string ColmapVersionString();
}  // namespace fhr
