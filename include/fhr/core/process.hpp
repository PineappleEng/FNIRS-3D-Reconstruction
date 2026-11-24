#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace fhr {

struct ProcessResult {
  int exit_code = -1;
  bool signaled = false;
  int signal = 0;
};

/// Run an external executable *without a shell* (fork + execv on POSIX).
/// stdout/stderr are appended to `log_file`. Throws StageError on spawn
/// failure or non-zero exit (unless `check` is false).
/// Used for OpenMVS command-line tools and the optional masking hook. Commands
/// run locally only; nothing here performs network access.
ProcessResult RunProcess(const std::vector<std::string>& argv, const std::filesystem::path& working_dir,
                         const std::filesystem::path& log_file, bool check = true);

}  // namespace fhr
