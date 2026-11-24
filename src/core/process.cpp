#include "fhr/core/process.hpp"

#include <cerrno>
#include <sstream>

#include <spdlog/spdlog.h>

#include "fhr/core/error.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#define FHR_POSIX 1
#endif

namespace fhr {

namespace fs = std::filesystem;

ProcessResult RunProcess(const std::vector<std::string>& argv, const fs::path& working_dir, const fs::path& log_file,
                         bool check) {
  FHR_CHECK_T(StageError, !argv.empty(), "empty command");
  // Log only the executable name: arguments may contain workspace paths.
  spdlog::info("Running external tool: {}", fs::path(argv[0]).filename().string());
#ifdef FHR_POSIX
  if (log_file.has_parent_path()) {
    fs::create_directories(log_file.parent_path());
  }
  const int log_fd = ::open(log_file.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0600);
  FHR_CHECK_T(StageError, log_fd >= 0, "cannot open tool log file");

  std::vector<char*> cargv;
  cargv.reserve(argv.size() + 1);
  for (const auto& a : argv) {
    cargv.push_back(const_cast<char*>(a.c_str()));
  }
  cargv.push_back(nullptr);

  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(log_fd);
    FHR_THROW(StageError, "fork() failed");
  }
  if (pid == 0) {
    // Child: only async-signal-safe calls from here on.
    ::dup2(log_fd, STDOUT_FILENO);
    ::dup2(log_fd, STDERR_FILENO);
    ::close(log_fd);
    if (!working_dir.empty() && ::chdir(working_dir.c_str()) != 0) {
      ::_exit(126);
    }
    // execv (not execvp): argv[0] must be a full path, no PATH lookup surprises.
    ::execv(cargv[0], cargv.data());
    ::_exit(127);
  }
  ::close(log_fd);
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      FHR_THROW(StageError, "waitpid() failed");
    }
  }
  ProcessResult r;
  if (WIFEXITED(status)) {
    r.exit_code = WEXITSTATUS(status);
  } else if (WIFSIGNALED(status)) {
    r.signaled = true;
    r.signal = WTERMSIG(status);
  }
  if (check && (r.signaled || r.exit_code != 0)) {
    std::ostringstream os;
    os << fs::path(argv[0]).filename().string() << " failed: ";
    if (r.signaled) {
      os << "killed by signal " << r.signal;
    } else if (r.exit_code == 127) {
      os << "executable not found or not executable";
    } else {
      os << "exit code " << r.exit_code;
    }
    os << " (see " << log_file.filename().string() << ")";
    FHR_THROW(StageError, os.str());
  }
  return r;
#else
  (void)working_dir;
  (void)log_file;
  (void)check;
  FHR_THROW(StageError, "RunProcess is only implemented for POSIX systems");
#endif
}

}  // namespace fhr
