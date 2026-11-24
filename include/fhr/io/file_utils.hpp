#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

#include <nlohmann/json_fwd.hpp>

namespace fhr {

/// Writes to `<path>.tmp.<pid>` and renames onto `path` on Commit(), so a job
/// killed mid-write (e.g. Slurm time limit) never leaves a truncated file that
/// a resumed run would trust. If Commit() is not called the temp file is removed.
class AtomicTextWriter {
 public:
  explicit AtomicTextWriter(std::filesystem::path path);
  ~AtomicTextWriter();
  AtomicTextWriter(const AtomicTextWriter&) = delete;
  AtomicTextWriter& operator=(const AtomicTextWriter&) = delete;

  std::ofstream& stream() { return out_; }
  void Commit();

 private:
  std::filesystem::path path_;
  std::filesystem::path tmp_;
  std::ofstream out_;
  bool committed_ = false;
};

void WriteJsonAtomic(const std::filesystem::path& path, const nlohmann::json& j, int indent = 2);
nlohmann::json ReadJsonFile(const std::filesystem::path& path);
void WriteTextAtomic(const std::filesystem::path& path, const std::string& text);

/// 64-bit FNV-1a. Used for config fingerprints and duplicate-image detection;
/// NOT a cryptographic hash.
std::uint64_t Fnv1a64(const void* data, std::size_t size, std::uint64_t seed = 0xcbf29ce484222325ULL);
std::uint64_t Fnv1a64(const std::string& s);
std::uint64_t HashFile(const std::filesystem::path& path);
std::string HexU64(std::uint64_t v);

/// chmod 0700 (dirs) / 0600 (files) on POSIX; no-op elsewhere.
void RestrictPermissions(const std::filesystem::path& path);

/// Lower-cased extension including dot, e.g. ".jpg".
std::string LowerExtension(const std::filesystem::path& p);

}  // namespace fhr
