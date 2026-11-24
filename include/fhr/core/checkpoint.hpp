#pragma once

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace fhr {

enum class StageStatus { kPending, kRunning, kDone, kFailed };
std::string ToString(StageStatus s);
StageStatus StageStatusFromString(const std::string& s);

struct StageRecord {
  std::string name;
  StageStatus status = StageStatus::kPending;
  std::string fingerprint;           // config + upstream fingerprint chain
  std::vector<std::string> outputs;  // paths relative to workspace
  std::string started_utc;
  std::string finished_utc;
  double duration_s = 0.0;
  std::string error;                                  // last error message if failed
  nlohmann::json summary = nlohmann::json::object();  // stage-specific metrics
  int attempts = 0;
};

/// On-disk stage manifest (<workspace>/manifest.json).
///
/// A stage is considered complete iff its record is kDone, its fingerprint
/// equals the expected fingerprint (which chains the fingerprints of all
/// upstream stages, so changing an early parameter invalidates everything
/// after it), and all recorded outputs still exist. The manifest is rewritten
/// atomically after every state transition so a killed job can resume.
class StageManifest {
 public:
  explicit StageManifest(std::filesystem::path workspace);

  /// Load existing manifest if present (no-op otherwise).
  void Load();
  void Save() const;

  [[nodiscard]] bool IsComplete(const std::string& stage, const std::string& expected_fingerprint) const;
  [[nodiscard]] std::optional<StageRecord> Get(const std::string& stage) const;

  void MarkRunning(const std::string& stage, const std::string& fingerprint);
  void MarkDone(const std::string& stage, const std::vector<std::string>& outputs, const nlohmann::json& summary);
  void MarkFailed(const std::string& stage, const std::string& error);
  /// Reset a stage (and the caller should reset all downstream stages).
  void Invalidate(const std::string& stage);

  [[nodiscard]] const std::filesystem::path& path() const { return path_; }
  [[nodiscard]] nlohmann::json ToJson() const;

 private:
  std::filesystem::path workspace_;
  std::filesystem::path path_;
  std::map<std::string, StageRecord> stages_;
};

/// Exclusive advisory lock on <workspace>/.lock (flock). Prevents two jobs
/// (e.g. a requeued Slurm job and its predecessor) from writing the same
/// workspace concurrently. Throws if the lock is held.
class WorkspaceLock {
 public:
  explicit WorkspaceLock(const std::filesystem::path& workspace);
  ~WorkspaceLock();
  WorkspaceLock(const WorkspaceLock&) = delete;
  WorkspaceLock& operator=(const WorkspaceLock&) = delete;

 private:
  int fd_ = -1;
};

std::string UtcNowIso8601();

}  // namespace fhr
