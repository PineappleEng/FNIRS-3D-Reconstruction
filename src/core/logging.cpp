#include "fhr/core/logging.hpp"

#include <atomic>
#include <memory>
#include <vector>

#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "fhr/io/file_utils.hpp"

namespace fhr {

namespace fs = std::filesystem;

namespace {
std::atomic<bool> g_redact{true};
}

void SetPathRedaction(bool enabled) {
  g_redact = enabled;
}

void InitLogging(const fs::path& log_file, const std::string& level) {
  std::vector<spdlog::sink_ptr> sinks;
  sinks.push_back(std::make_shared<spdlog::sinks::stderr_color_sink_mt>());
  if (!log_file.empty()) {
    fs::create_directories(log_file.parent_path());
    sinks.push_back(std::make_shared<spdlog::sinks::basic_file_sink_mt>(log_file.string(), /*truncate=*/false));
  }
  auto logger = std::make_shared<spdlog::logger>("fhr", sinks.begin(), sinks.end());
  logger->set_level(spdlog::level::from_str(level));
  logger->set_pattern("%Y-%m-%dT%H:%M:%S.%e [%^%l%$] %v");
  logger->flush_on(spdlog::level::info);  // crash-safe logs on clusters
  spdlog::set_default_logger(logger);
  if (!log_file.empty()) {
    RestrictPermissions(log_file);
  }
}

std::string RedactPath(const fs::path& p, const fs::path& base) {
  if (!g_redact) {
    return p.string();
  }
  std::error_code ec;
  const fs::path rel = fs::relative(fs::weakly_canonical(p, ec), fs::weakly_canonical(base, ec), ec);
  if (!ec && !rel.empty() && *rel.begin() != "..") {
    return "<ws>/" + rel.generic_string();
  }
  return "<external>";
}

}  // namespace fhr
