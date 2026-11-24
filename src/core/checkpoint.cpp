#include "fhr/core/checkpoint.hpp"

#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>

#include "fhr/core/error.hpp"
#include "fhr/io/file_utils.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#define FHR_POSIX 1
#endif

namespace fhr {

namespace fs = std::filesystem;
using nlohmann::json;

std::string ToString(StageStatus s) {
  switch (s) {
    case StageStatus::kPending:
      return "pending";
    case StageStatus::kRunning:
      return "running";
    case StageStatus::kDone:
      return "done";
    case StageStatus::kFailed:
      return "failed";
  }
  return "pending";
}

StageStatus StageStatusFromString(const std::string& s) {
  if (s == "pending") return StageStatus::kPending;
  if (s == "running") return StageStatus::kRunning;
  if (s == "done") return StageStatus::kDone;
  if (s == "failed") return StageStatus::kFailed;
  FHR_THROW(IoError, "invalid stage status '" << s << "' in manifest");
}

std::string UtcNowIso8601() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm{};
#ifdef FHR_POSIX
  gmtime_r(&t, &tm);
#else
  gmtime_s(&tm, &t);
#endif
  std::ostringstream os;
  os << std::put_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
  return os.str();
}

namespace {
double ParseDuration(const std::string& start_iso, const std::string& end_iso) {
  auto parse = [](const std::string& s) {
    std::tm tm{};
    std::istringstream is(s);
    is >> std::get_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
#ifdef FHR_POSIX
    return timegm(&tm);
#else
    return _mkgmtime(&tm);
#endif
  };
  if (start_iso.empty() || end_iso.empty()) return 0.0;
  return std::difftime(parse(end_iso), parse(start_iso));
}
}  // namespace

StageManifest::StageManifest(fs::path workspace)
    : workspace_(std::move(workspace)), path_(workspace_ / "manifest.json") {}

void StageManifest::Load() {
  stages_.clear();
  if (!fs::exists(path_)) {
    return;
  }
  const json j = ReadJsonFile(path_);
  FHR_CHECK_T(IoError, j.value("format", "") == "fhr.stage_manifest", "manifest.json has unexpected format");
  for (const auto& [name, s] : j.at("stages").items()) {
    StageRecord r;
    r.name = name;
    r.status = StageStatusFromString(s.at("status").get<std::string>());
    r.fingerprint = s.value("fingerprint", "");
    r.outputs = s.value("outputs", std::vector<std::string>{});
    r.started_utc = s.value("started_utc", "");
    r.finished_utc = s.value("finished_utc", "");
    r.duration_s = s.value("duration_s", 0.0);
    r.error = s.value("error", "");
    r.summary = s.value("summary", json::object());
    r.attempts = s.value("attempts", 0);
    stages_[name] = r;
  }
}

json StageManifest::ToJson() const {
  json j;
  j["format"] = "fhr.stage_manifest";
  j["version"] = 1;
  j["updated_utc"] = UtcNowIso8601();
  j["stages"] = json::object();
  for (const auto& [name, r] : stages_) {
    j["stages"][name] = {{"status", ToString(r.status)},
                         {"fingerprint", r.fingerprint},
                         {"outputs", r.outputs},
                         {"started_utc", r.started_utc},
                         {"finished_utc", r.finished_utc},
                         {"duration_s", r.duration_s},
                         {"error", r.error},
                         {"summary", r.summary},
                         {"attempts", r.attempts}};
  }
  return j;
}

void StageManifest::Save() const {
  WriteJsonAtomic(path_, ToJson());
}

bool StageManifest::IsComplete(const std::string& stage, const std::string& expected_fingerprint) const {
  const auto it = stages_.find(stage);
  if (it == stages_.end()) return false;
  const StageRecord& r = it->second;
  if (r.status != StageStatus::kDone || r.fingerprint != expected_fingerprint) return false;
  for (const auto& o : r.outputs) {
    if (!fs::exists(workspace_ / o)) return false;
  }
  return true;
}

std::optional<StageRecord> StageManifest::Get(const std::string& stage) const {
  const auto it = stages_.find(stage);
  if (it == stages_.end()) return std::nullopt;
  return it->second;
}

void StageManifest::MarkRunning(const std::string& stage, const std::string& fingerprint) {
  StageRecord& r = stages_[stage];
  r.name = stage;
  r.status = StageStatus::kRunning;
  r.fingerprint = fingerprint;
  r.outputs.clear();
  r.error.clear();
  r.summary = json::object();
  r.started_utc = UtcNowIso8601();
  r.finished_utc.clear();
  r.duration_s = 0.0;
  ++r.attempts;
  Save();
}

void StageManifest::MarkDone(const std::string& stage, const std::vector<std::string>& outputs, const json& summary) {
  StageRecord& r = stages_.at(stage);
  for (const auto& o : outputs) {
    FHR_CHECK_T(StageError, fs::exists(workspace_ / o),
                "stage '" << stage << "' declared output '" << o << "' which does not exist");
  }
  r.status = StageStatus::kDone;
  r.outputs = outputs;
  r.summary = summary;
  r.finished_utc = UtcNowIso8601();
  r.duration_s = ParseDuration(r.started_utc, r.finished_utc);
  Save();
}

void StageManifest::MarkFailed(const std::string& stage, const std::string& error) {
  StageRecord& r = stages_[stage];
  r.name = stage;
  r.status = StageStatus::kFailed;
  r.error = error;
  r.finished_utc = UtcNowIso8601();
  r.duration_s = ParseDuration(r.started_utc, r.finished_utc);
  Save();
}

void StageManifest::Invalidate(const std::string& stage) {
  auto it = stages_.find(stage);
  if (it != stages_.end()) {
    it->second.status = StageStatus::kPending;
    it->second.fingerprint.clear();
    Save();
  }
}

WorkspaceLock::WorkspaceLock(const fs::path& workspace) {
#ifdef FHR_POSIX
  fs::create_directories(workspace);
  const fs::path lock = workspace / ".lock";
  fd_ = ::open(lock.c_str(), O_RDWR | O_CREAT, 0600);
  FHR_CHECK_T(IoError, fd_ >= 0, "cannot create workspace lock file");
  if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
    ::close(fd_);
    fd_ = -1;
    FHR_THROW(IoError, "workspace is locked by another process (another job running on the same scan?)");
  }
#else
  (void)workspace;
#endif
}

WorkspaceLock::~WorkspaceLock() {
#ifdef FHR_POSIX
  if (fd_ >= 0) {
    ::flock(fd_, LOCK_UN);
    ::close(fd_);
  }
#endif
}

}  // namespace fhr
