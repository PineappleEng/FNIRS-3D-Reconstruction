#pragma once

#include <filesystem>
#include <string>

#include <spdlog/spdlog.h>

namespace fhr {

/// Initialise the default spdlog logger: console + <log_file> (if non-empty).
/// Patient-data policy: never log absolute input paths, original file names,
/// EXIF contents or anything other than the pseudonymous scan_id. Use
/// RedactPath() for any path that may leave the workspace.
void InitLogging(const std::filesystem::path& log_file, const std::string& level);

/// Global switch (set from config logging.redact_paths).
void SetPathRedaction(bool enabled);

/// If redaction is on, returns "<ws>/<path relative to base>" when `p` lies
/// inside `base` (the workspace, whose contents use anonymised names), else
/// "<external>" (input/output folders are often named after the patient, and
/// even the last path component can be identifying).
std::string RedactPath(const std::filesystem::path& p, const std::filesystem::path& base);

}  // namespace fhr
